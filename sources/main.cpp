#include "maxwell.hpp"
#include "maxgpu.hpp"
#include "render.hpp"

#include <string_view>

#include <cstdint>
#include <cstdio>
#include <vector>

static double standing_factor(uint32_t n, double spacing, double dt, uint32_t steps)
{
    const double theta = 2.0 * std::asin((dt / spacing) * std::sin(std::numbers::pi / double(n)));

    return std::cos((double(steps) + 0.5) * theta) / std::cos(0.5 * theta);
}

static maxwell::Fields<double> standing_wave(const maxwell::Grid &g, uint32_t steps = 0)
{
    maxwell::Fields<double> f(g.count);

    const double fx = standing_factor(g.nx, g.dx, g.dt, steps);
    const double fy = standing_factor(g.ny, g.dy, g.dt, steps);
    const double fz = standing_factor(g.nz, g.dz, g.dt, steps);

    constexpr double tau = 2.0 * std::numbers::pi;

    for (uint32_t z = 0; z < g.nz; ++z)
    for (uint32_t y = 0; y < g.ny; ++y)
    for (uint32_t x = 0; x < g.nx; ++x)
    {
        const auto i = g.index(x, y, z);

        const double px = tau * double(x) / g.nx;
        const double py = tau * double(y) / g.ny;
        const double pz = tau * double(z) / g.nz;

        f[maxwell::EX][i] = 0.25 * std::sin(py) * fy + 0.10 * std::cos(pz) * fz;
        f[maxwell::EY][i] = 0.20 * std::cos(px) * fx + 0.15 * std::sin(pz) * fz;
        f[maxwell::EZ][i] = 0.30 * std::sin(px) * fx + 0.12 * std::cos(py) * fy;
    }

    return f;
}


static int validate_cpml(const char *program)
{
    using namespace maxwell;
    using namespace luisa::compute;

    Context context{program};
    Device device = context.create_device("vk");
    Stream stream = device.create_stream();

    bool passed = true;

    auto field_error = [](
        const Fields<float> &gpu,
        const Fields<double> &cpu)
    {
        double error = 0.0;

        for (uint32_t c = 0; c < COMPONENT_COUNT; ++c)
        for (size_t i = 0; i < cpu.data[c].size(); ++i)
        {
            const double d = std::abs(
                double(gpu.data[c][i]) -
                cpu.data[c][i]
            );

            if (!std::isfinite(d))
                return std::numeric_limits<double>::infinity();

            error = std::max(error, d);
        }

        return error;
    };

    // --------------------------------------------
    // Test 1: Original periodic solver.
    // --------------------------------------------

    {
        const Grid g{48, 40, 32, 0.8, 1.0, 1.2};

        auto cpu = standing_wave(g);

        Simulation gpu(device, g);
        gpu.reset(stream, convert<float>(cpu));

        for (uint32_t i = 0; i < 120; ++i)
            step_cpu(g, cpu);

        gpu.step(stream, 120);

        const double error =
            field_error(gpu.download(stream), cpu);

        const bool ok = error < 2e-5;

        std::printf(
            "Periodic regression: %.9e | %s\n",
            error,
            ok ? "PASS" : "FAIL"
        );

        passed = passed && ok;
    }

    // --------------------------------------------
    // Test 2: Normal-incidence reflection.
    //
    // CPML on one axis, periodic transverse axes.
    // Compare against a larger reference domain.
    // --------------------------------------------

    for (uint32_t axis = 0; axis < 3; ++axis)
    {
        auto make_grid = [&](uint32_t n)
        {
            uint32_t dims[] = {4, 4, 4};
            dims[axis] = n;

            return Grid{
                dims[0], dims[1], dims[2]
            };
        };

        const Grid g = make_grid(128);
        const Grid large = make_grid(512);

        const auto component =
            static_cast<Component>((axis + 1u) % 3u);

        auto initial_pulse = [&](const Grid &grid)
        {
            Fields<double> f(grid.count);

            const uint32_t dims[] = {
                grid.nx, grid.ny, grid.nz
            };

            for (uint32_t z = 0; z < grid.nz; ++z)
            for (uint32_t y = 0; y < grid.ny; ++y)
            for (uint32_t x = 0; x < grid.nx; ++x)
            {
                const uint32_t p[] = {x, y, z};

                const double q =
                    double(p[axis]) -
                    double(dims[axis]) * 0.5;

                f[component][grid.index(x, y, z)] =
                    std::exp(-0.5 * q * q / 49.0) *
                    std::cos(
                        2.0 * std::numbers::pi * q / 20.0
                    );
            }

            return f;
        };

        auto probe_index = [&](
            const Grid &grid, int offset)
        {
            const uint32_t dims[] = {
                grid.nx, grid.ny, grid.nz
            };

            uint32_t p[] = {2, 2, 2};

            p[axis] = uint32_t(
                int(dims[axis] / 2u) + offset
            );

            return grid.index(p[0], p[1], p[2]);
        };

        const uint32_t probes[] = {
            probe_index(g, -24),
            probe_index(g, 24)
        };

        const uint32_t reference_probes[] = {
            probe_index(large, -24),
            probe_index(large, 24)
        };

        const CPMLConfig config{
            12u,
            1u << axis
        };

        auto cpu = initial_pulse(g);
        auto reference = initial_pulse(large);

        auto rho = charge_density(g, cpu);

        const auto current =
            make_current(g, Source{});

        CPMLCpu cpml(g, config);

        Simulation gpu(device, g);

        gpu.reset(
            stream,
            convert<float>(cpu),
            Source{},
            config
        );

        auto &buffer =
            component == EX ? gpu.ex :
            component == EY ? gpu.ey :
                              gpu.ez;

        double incident = 0.0;
        double cpu_reflection = 0.0;
        double gpu_reflection = 0.0;
        double error = 0.0;

        for (uint32_t step = 1; step <= 300; ++step)
        {
            cpml.step(cpu, rho, current, 0.0);

            step_cpu(large, reference);

            gpu.step(stream);

            float values[2]{};

            stream << buffer.view(probes[0], 1)
                          .copy_to(&values[0])
                   << buffer.view(probes[1], 1)
                          .copy_to(&values[1])
                   << synchronize();

            for (uint32_t p = 0; p < 2; ++p)
            {
                const double exact =
                    reference[component][reference_probes[p]];

                const double cpu_difference = std::abs(
                    cpu[component][probes[p]] - exact
                );

                const double gpu_difference = std::abs(
                    double(values[p]) - exact
                );

                if (!std::isfinite(cpu_difference) ||
                    !std::isfinite(gpu_difference))
                {
                    throw std::runtime_error(
                        "Non-finite CPML probe"
                    );
                }

                incident = std::max(
                    incident, std::abs(exact)
                );

                cpu_reflection = std::max(
                    cpu_reflection, cpu_difference
                );

                gpu_reflection = std::max(
                    gpu_reflection, gpu_difference
                );
            }

            if (step % 100 == 0)
            {
                error = std::max(
                    error,
                    field_error(gpu.download(stream), cpu)
                );
            }
        }

        cpu_reflection /= std::max(incident, 1e-30);
        gpu_reflection /= std::max(incident, 1e-30);

        const bool ok =
            incident > 0.1 &&
            error < 3e-5 &&
            cpu_reflection < 1e-3 &&
            gpu_reflection < 1e-3;

        std::printf(
            "\nCPML axis %c\n"
            "CPU reflection estimate: %.9e\n"
            "GPU reflection estimate: %.9e\n"
            "Maximum field error:     %.9e\n"
            "Result: %s\n",
            "XYZ"[axis],
            cpu_reflection,
            gpu_reflection,
            error,
            ok ? "PASS" : "FAIL"
        );

        passed = passed && ok;
    }

    // --------------------------------------------
    // Test 3: Three-dimensional Gaussian radiation.
    // --------------------------------------------

    {
        const Grid g{48, 48, 48};

        const CPMLConfig config{8u, 7u};

        Source src;
        src.kind = SourceKind::Pulse;
        src.support_margin = config.thickness + 2u;

        auto cpu = source_initial(g, src);

        auto rho = charge_density(g, cpu);

        const auto current = make_current(g, src);

        CPMLCpu cpml(g, config);

        Simulation gpu(device, g);

        gpu.reset(
            stream,
            convert<float>(cpu),
            src,
            config
        );

        double peak_energy = 0.0;
        double remaining_energy = 1.0;

        for (uint32_t step = 1; step <= 180; ++step)
        {
            cpml.step(
                cpu,
                rho,
                current,
                current_amplitude(src, g, step - 1)
            );

            gpu.step(stream);

            if (step != 40 &&
                step != 80 &&
                step != 120 &&
                step != 180)
            {
                continue;
            }

            const auto result = gpu.download(stream);
            const auto charge = gpu.download_charge(stream);

            const auto calculated =
                charge_density(g, result);

            double energy = 0.0;
            double charge_error = 0.0;
            double gauss = 0.0;
            double div_h = 0.0;

            for (uint32_t i = 0; i < g.count; ++i)
            {
                const double error =
                    std::abs(double(charge[i]) - rho[i]);

                if (!std::isfinite(error))
                    throw std::runtime_error(
                        "Non-finite CPML charge"
                    );

                charge_error = std::max(
                    charge_error,
                    error
                );
            }

            const uint32_t m = config.thickness + 1u;

            for (uint32_t z = m; z < g.nz - m; ++z)
            for (uint32_t y = m; y < g.ny - m; ++y)
            for (uint32_t x = m; x < g.nx - m; ++x)
            {
                const auto i = g.index(x, y, z);

                for (uint32_t c = 0; c < COMPONENT_COUNT; ++c)
                {
                    const double value = result.data[c][i];

                    energy += 0.5 * value * value;
                }

                gauss = std::max(
                    gauss,
                    std::abs(
                        calculated[i] - double(charge[i])
                    )
                );

                const auto xp = g.index(x + 1, y, z);
                const auto yp = g.index(x, y + 1, z);
                const auto zp = g.index(x, y, z + 1);

                const double dh =
                    (double(result[HX][xp]) -
                     double(result[HX][i])) / g.dx +

                    (double(result[HY][yp]) -
                     double(result[HY][i])) / g.dy +

                    (double(result[HZ][zp]) -
                     double(result[HZ][i])) / g.dz;

                div_h = std::max(div_h, std::abs(dh));
            }

            energy *= g.dx * g.dy * g.dz;

            peak_energy = std::max(
                peak_energy, energy
            );

            remaining_energy =
                energy / std::max(peak_energy, 1e-30);

            const double error =
                field_error(result, cpu);

            bool ok =
                error < 3e-5 &&
                charge_error < 3e-5 &&
                gauss < 2e-5 &&
                div_h < 2e-5 &&
                std::isfinite(energy);

            if (step == 180)
            {
                ok = ok &&
                    peak_energy > 1e-6 &&
                    remaining_energy < 1e-4;
            }

            std::printf(
                "\n3D CPML pulse | Step %u\n"
                "Field error:      %.9e\n"
                "Charge error:     %.9e\n"
                "Interior Gauss:   %.9e\n"
                "Interior div(H):  %.9e\n"
                "Interior energy:  %.9e\n"
                "Remaining energy: %.9e\n"
                "Result: %s\n",
                step,
                error,
                charge_error,
                gauss,
                div_h,
                energy,
                remaining_energy,
                ok ? "PASS" : "FAIL"
            );

            passed = passed && ok;
        }
    }

    std::printf(
        "\nCPML absorbing boundaries %s\n",
        passed ? "OK" : "FAILED"
    );

    return passed ? 0 : 1;
}


int main(int argc, char **argv)
{
    try
    {
        constexpr uint32_t steps = 120;

        const maxwell::Grid grid{
            96, 96, 96,
            1.0, 1.0, 1.0,
            0.95
        };

        return validate_cpml(argv[0]);

        return maxwell::run_viewer(
            argv[0], 
            grid, 
            maxwell::convert<float>(
                standing_wave(grid)
            )
        );    
    }
    catch (const std::exception &e)
    {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
