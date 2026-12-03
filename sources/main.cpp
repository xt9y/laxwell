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

int main(int argc, char **argv)
{
    try
    {
        constexpr uint32_t steps = 120;

        const maxwell::Grid grid{
            48, 40, 32,
            0.8, 1.0, 1.2,
            0.95
        };

        if (argc == 1)
        {
            return maxwell::run_viewer(
                argv[0], 
                grid, 
                maxwell::convert<float>(
                    standing_wave(grid)
                )
            );    
        }

        if (argc != 2 || std::string_view(argv[1]) != "--validate")
        {
            std::fprintf(stderr, "Usage: laxwell [--validate]\n");
            return 1;
        }

        const maxwell::units::Scale scale{
            .length = 1e-3,
            .electric = 1.0
        };

        std::printf("Grid %u x %u x %u\n", grid.nx, grid.ny, grid.nz);
        std::printf("Cells: %u\n", grid.count);
        std::printf("Steps: %u\n", steps);
        std::printf("dt: %.12f\n", grid.dt);
        std::printf("Physical dt: %.12e s\n", scale.time_si(grid.dt));

        // Initialize E at t = 0.
        // Initialize H at t = -dt/2.

        const auto initial = standing_wave(grid);
        const auto initial_gpu = convert<float>(initial);

        // Independent CPU FP64 reference.
        
        auto reference = initial;

        for (uint32_t i = 0; i < steps; ++i)
        {
            maxwell::step_cpu(grid, reference);
        }

        // GPU FP32 Maxwell solver.

        luisa::compute::Context context{argv[0]};
        luisa::compute::Device device = context.create_device("vk");
        luisa::compute::Stream stream = device.create_stream();

        const auto result = solve_gpu(device, stream, grid, initial_gpu, steps); 
        
        // Compare all six components.

        constexpr const char* names[] = {
            "Ex", "Ey", "Ez",
            "Hx", "Hy", "Hz"
        };

        double max_error = 0.0;
        double squared_error = 0.0;
        double squared_reference = 0.0;

        for (uint32_t c = 0; c < maxwell::COMPONENT_COUNT; ++c)
        {
            double component_error = 0.0;

            for (uint32_t i = 0; i < grid.count; ++i)
            {
                const double a = result.data[c][i];
                const double b = reference.data[c][i];

                if (!std::isfinite(a) || !std::isfinite(b)) 
                {
                    throw std::runtime_error("Non-finite field value");
                }

                const double error = std::abs(a - b);

                component_error = std::max(component_error, error);

                squared_error += error * error;
                squared_reference += b * b;
            }

            max_error = std::max(max_error, component_error);
            std::printf("%s max error: %.12e\n", names[c], component_error);
        }

        const double relative_error = std::sqrt(
            squared_error / squared_reference
        );

        // Independent analytical validation of E.

        const auto exact = standing_wave(grid, steps);

        double analytical_error = 0.0;

        for (uint32_t c = maxwell::EX; c <= maxwell::EZ; ++c)
        {
            for (uint32_t i = 0; i < grid.count; ++i)
            {
                analytical_error = std::max(
                    analytical_error,
                    std::abs(
                        reference.data[c][i] -
                        exact.data[c][i]
                    )
                );
            }
        }

        // Gauss's law validation.

        const auto cpu_div = divergence(grid, reference);
        const auto gpu_div = divergence(grid, result);

        std::printf("\nValidation\n");
        std::printf("Maximum GPU error: %.12e\n", max_error);
        std::printf("Relative L2 error: %.12e\n", relative_error);
        std::printf("Analytical CPU error: %.12e\n", analytical_error);
        std::printf("CPU div(E): %.12e\n", cpu_div[0]);
        std::printf("CPU div(H): %.12e\n", cpu_div[1]);
        std::printf("GPU div(E): %.12e\n", gpu_div[0]);
        std::printf("GPU div(H): %.12e\n", gpu_div[1]);
        
        const bool passed =
            max_error < 2e-5 &&
            relative_error < 1e-4 &&
            analytical_error < 1e-10 &&
            cpu_div[0] < 1e-10 &&
            cpu_div[1] < 1e-10 &&
            gpu_div[0] < 2e-5 &&
            gpu_div[1] < 2e-5;

        if (!passed)
        {
            std::fprintf(stderr, "\nMaxwell validation FAILED\n");
            return 1;
        }

        std::printf("\nMaxwell computational core OK\n");


        return 0;

    }
    catch (const std::exception &e)
    {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
