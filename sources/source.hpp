#pragma once

#include "maxwell.hpp"

namespace maxwell
{
    enum class SourceKind : uint32_t
    {
        None, Dipole, Pulse, Loop, Electrostatic
    };

    struct Source
    {
        SourceKind kind = SourceKind::None;

        double amplitude = 0.3;
        double frequency = 0.08;
        double width = 1.8;
        uint32_t support_margin = 0;

        double x = 0.5;
        double y = 0.5;
        double z = 0.5;
    };

    inline const char *source_name(SourceKind kind)
    {
        switch (kind)
        {
            case SourceKind::None: return "Standing waves";
            case SourceKind::Dipole: return "Electric dipole";
            case SourceKind::Pulse: return "Gaussian pulse";
            case SourceKind::Loop: return "Current loop";
            case SourceKind::Electrostatic: return "Electrostatic";
        }

        return "Unknown";
    }

    using Current = std::array<std::vector<double>, 3>;

    inline double gaussian(
        const Grid &g,
        const Source &s,
        double x, double y, double z,
        double offset_z = 0.0)
    {
        const double lx = g.nx * g.dx;
        const double ly = g.ny * g.dy;
        const double lz = g.nz * g.dz;

        const double px = std::remainder(x * g.dx - s.x * lx, lx);
        const double py = std::remainder(y * g.dy - s.y * ly, ly);
        const double pz = std::remainder(z * g.dz - s.z * lz - offset_z, lz);

        double value = std::exp(
            -(px * px + py * py + pz * pz) /
            (2.0 * s.width * s.width)
        );

        if (s.support_margin)
        {
            auto taper = [&](double position, uint32_t n)
            {
                const double distance = std::min(position, double(n) - position);
                const double t = std::clamp((distance - double(s.support_margin)) / 4.0, 0.0, 1.0);
                return t * t * (3.0 - 2.0 * t);
            };

            value *= taper(x, g.nx) *
                     taper(y, g.ny) *
                     taper(z, g.nz);
        }

        return value;
    }

    inline Current make_current(
        const Grid &g,
        const Source &s)
    {
        Current j;
        
        for (auto &component : j) 
        {
            component.resize(g.count, 0.0);
        }

        for (uint32_t z = 0; z < g.nz; ++z)
        for (uint32_t y = 0; y < g.ny; ++y)
        for (uint32_t x = 0; x < g.nx; ++x)
        {
            const auto i = g.index(x, y, z);

            if (s.kind == SourceKind::Dipole || s.kind == SourceKind::Pulse)
            {
                j[2][i] = gaussian(
                    g, s,
                    double(x),
                    double(y),
                    double(z) + 0.5
                );
            }
            else if (s.kind == SourceKind::Loop)
            {
                const double a = gaussian(g, s, x + 0.5, y + 0.5, z);
                const double ax = gaussian(g, s, x - 0.5, y + 0.5, z);
                const double ay = gaussian(g, s, x + 0.5, y - 0.5, z);

                j[0][i] = s.width * (a - ay) / g.dy;
                j[1][i] = -s.width * (a - ax) / g.dx;        
            }
        }
    
        return j;
    }

    inline double current_amplitude(
        const Source &s,
        const Grid &g,
        uint64_t tick)
    {
        const double t = double(tick) * g.dt;
        const double next = t + g.dt;

        if (s.kind == SourceKind::Dipole)
        {   
            const double omega = 2.0 * std::numbers::pi * s.frequency;

            auto polarization = [&](double time)
            {
                const double q = time * s.frequency;
                const double ramp = 1.0 - std::exp(-q * q);
                return s.amplitude / omega * ramp * std::sin(omega * time);
            };

            return (
                polarization(next) -
                polarization(t)
            ) / g.dt;
        }

        if (s.kind == SourceKind::Pulse)
        {
            const double sigma = 0.35 / s.frequency;
            const double center = 5.0 * sigma;

            auto polarization = [&](double time)
            {
                const double q =
                    (time - center) / sigma;

                return s.amplitude * sigma *
                    std::exp(-0.5 * q * q) *
                    (1.0 - std::exp(-time / sigma));
            };

            return (
                polarization(next) -
                polarization(t)
            ) / g.dt;
        }

        if (s.kind == SourceKind::Loop)
        {
            const double midpoint = t + 0.5 * g.dt;

            return s.amplitude *
                (1.0 - std::exp(
                    -midpoint * s.frequency
                ));
        }

        return 0.0;
    }

    template<typename T>
    std::vector<double> charge_density(
        const Grid &g,
        const Fields<T> &f)
    {
        std::vector<double> rho(g.count, 0.0);

        for (uint32_t z = 0; z < g.nz; ++z)
        for (uint32_t y = 0; y < g.ny; ++y)
        for (uint32_t x = 0; x < g.nx; ++x)
        {
            const auto i = g.index(x, y, z);

            const auto xm = g.index((x + g.nx - 1) % g.nx, y, z);
            const auto ym = g.index(x, (y + g.ny - 1) % g.ny, z);
            const auto zm = g.index(x, y, (z + g.nz - 1) % g.nz);

            rho[i] =
                (double(f[EX][i]) - double(f[EX][xm])) / g.dx +
                (double(f[EY][i]) - double(f[EY][ym])) / g.dy +
                (double(f[EZ][i]) - double(f[EZ][zm])) / g.dz;
        }

        return rho;
    }
    
    inline Fields<double> source_initial(
        const Grid &g,
        const Source &s)
    {
        Fields<double> f(g.count);

        if (s.kind != SourceKind::Electrostatic) return f;

        std::vector<double> potential(g.count);

        for (uint32_t z = 0; z < g.nz; ++z)
        for (uint32_t y = 0; y < g.ny; ++y)
        for (uint32_t x = 0; x < g.nx; ++x)
        {
            const auto i = g.index(x, y, z);

            potential[i] = s.amplitude * s.width * (
                gaussian(g, s, x, y, z, s.width) -
                gaussian(g, s, x, y, z, -s.width)
            );
        }

        for (uint32_t z = 0; z < g.nz; ++z)
        for (uint32_t y = 0; y < g.ny; ++y)
        for (uint32_t x = 0; x < g.nx; ++x)
        {
            const auto i = g.index(x, y, z);

            const auto xp = g.index((x + 1) % g.nx, y, z);
            const auto yp = g.index(x, (y + 1) % g.ny, z);
            const auto zp = g.index(x, y, (z + 1) % g.nz);

            f[EX][i] = -(potential[xp] - potential[i]) / g.dx;
            f[EY][i] = -(potential[yp] - potential[i]) / g.dy;
            f[EZ][i] = -(potential[zp] - potential[i]) / g.dz;
        }

        return f;
    }
    
    inline void step_sources_cpu(
        const Grid &g,
        Fields<double> &f,
        std::vector<double> &rho,
        const Current &j,
        double amplitude)
    {
        step_cpu(g, f);

        const double a = g.dt * amplitude;

        for (uint32_t z = 0; z < g.nz; ++z)
        for (uint32_t y = 0; y < g.ny; ++y)
        for (uint32_t x = 0; x < g.nx; ++x)
        {
            const auto i = g.index(x, y, z);

            const auto xm = g.index((x + g.nx - 1) % g.nx, y, z);
            const auto ym = g.index(x, (y + g.ny - 1) % g.ny, z);
            const auto zm = g.index(x, y, (z + g.nz - 1) % g.nz);

            f[EX][i] -= a * j[0][i];
            f[EY][i] -= a * j[1][i];
            f[EZ][i] -= a * j[2][i];

            rho[i] -= a * (
                (j[0][i] - j[0][xm]) / g.dx +
                (j[1][i] - j[1][ym]) / g.dy +
                (j[2][i] - j[2][zm]) / g.dz
            );
        }
    }

    template<typename T, typename R>
    double gauss_error(
        const Grid &g,
        const Fields<T> &f,
        const std::vector<R> &rho)
    {
        const auto calculated = charge_density(g, f);

        double error = 0.0;

        for (uint32_t i = 0; i < g.count; ++i)
        {
            const double e = std::abs(calculated[i] - double(rho[i]));

            if (!std::isfinite(e)) {
                return std::numeric_limits<double>::infinity();
            }

            error = std::max(error, e);
        }

        return error;
    }
}
