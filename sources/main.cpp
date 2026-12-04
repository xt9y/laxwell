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
            96, 96, 96,
            1.0, 1.0, 1.0,
            0.95
        };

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
