#pragma once

#include <luisa/core/basic_types.h>

#include "source.hpp"
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace maxwell
{
    struct CPMLConfig
    {
        uint32_t thickness = 0;
        uint32_t axes = 7;

        uint32_t mask() const
        {
            return thickness ? axes : 0u; 
        }
    };

    inline luisa::uint4 cpml_layout(
        const Grid &g,
        const CPMLConfig &config)
    {
        const uint64_t p = config.thickness;
        const uint32_t mask = config.mask();

        const uint64_t x = (mask & 1u)
            ? 4 * p * g.ny * g.nz : 0;

        const uint64_t y = (mask & 2u)
            ? 4 * p * g.nx * g.nz : 0;

        const uint64_t z = (mask & 4u)
            ? 4 * p * g.nx * g.ny : 0;

        if (x + y + z > UINT32_MAX)
        {
            throw std::overflow_error("CPML buffer too large");
        }

        return luisa::make_uint4(
            uint32_t(p),
            uint32_t(x),
            uint32_t(x + y),
            uint32_t(x + y + z)
        );
    }

    struct CPMLCoefficient
    {
        double b = 1.0;
        double a = 0.0;
        double inv_kappa = 1.0;
        bool active = false;
    };

    inline std::vector<CPMLCoefficient> cpml_coefficients(
        const Grid &g,
        const CPMLConfig &config) 
    {
        const uint32_t dims[] = {g.nx, g.ny, g.nz};
        const double spacing[] = {g.dx, g.dy, g.dz};

        const uint32_t stride = g.nx + g.ny + g.nz;
        
        if (config.axes > 7) 
        {
            throw std::invalid_argument("Invalid CPML axes");
        }

        std::vector<CPMLCoefficient> result(2 * stride);
        
        if (!config.thickness) return result;

        constexpr double order = 3.0;
        constexpr double target = 1e-8;
        constexpr double kappa_max = 4.0;
        constexpr double alpha_max = 0.05;

        for (uint32_t half = 0; half < 2; ++half)
        {
            uint32_t offset = half * stride;

            for (uint32_t axis = 0; axis < 3; ++axis)
            {
                const uint32_t n = dims[axis];

                if (!(config.mask() & (1u << axis)))
                {
                    offset += n;
                    continue;
                }

                if (2ull * config.thickness + 4 >= n)
                {
                    throw std::invalid_argument("CPML too thick for grid");
                }

                const double thickness = double(config.thickness);
                const double sigma_max =
                    -(order + 1.0) * std::log(target) /
                    (2.0 * thickness * spacing[axis]);

                for (uint32_t i = 0; i < n; ++i) 
                {
                    // E derivatives: integeer positions.
                    // H derivatives: half-cell positions.
                    
                    const double position = double(i) + (half ? 0.5 : 0.0);
                    const double distance = std::min(position, double(n) - position);

                    const double depth = std::clamp((thickness - distance) / thickness, 0.0, 1.0);
                    
                    if (depth <= 0.0) continue;

                    const double power = std::pow(depth, order);
                    const double sigma = sigma_max * power;
                    const double kappa = 1.0 + (kappa_max - 1.0) * power;
                    const double alpha = alpha_max * (1.0 - depth);
                    
                    const double b = std::exp(
                        -(sigma / kappa + alpha) * g.dt
                    );

                    const double a =
                        sigma * (b - 1.0) /
                        (kappa * (sigma + kappa * alpha));

                    result[offset + i] = {
                        b, a, 1.0 / kappa, true
                    };
                }

                offset += n;
            }
        }

        return result;
    }

    class CPMLCpu
    {
        Grid grid;
        CPMLConfig config;

        std::vector<CPMLCoefficient> coefficients;
        std::vector<double> psi_h;
        std::vector<double> psi_e;

    public:
        
        CPMLCpu(const Grid &g, const CPMLConfig &c)
            : grid(g), config(c), coefficients(cpml_coefficients(g, c)),
              psi_h(size_t(g.count) * 6, 0.0),
              psi_e(size_t(g.count) * 6, 0.0)
        {
        }

        void step(
            Fields<double> &f,
            std::vector<double> &rho,
            const Current &j,
            double amplitude)
        {
            const auto &g = grid;

            const uint32_t dims[] = {
                g.nx, g.ny, g.nz
            };

            const uint32_t offsets[] = {
                0, g.nx, g.nx + g.ny
            };

            const uint32_t stride =
                g.nx + g.ny + g.nz;

            const double scale[] = {
                g.dt / g.dx,
                g.dt / g.dy,
                g.dt / g.dz
            };

            constexpr uint32_t h_axes[] = {2, 1, 0, 2, 1, 0};
            constexpr uint32_t e_axes[] = {1, 2, 2, 0, 0, 1};

            constexpr Component h_fields[] = {EY, EZ, EZ, EX, EX, EY};
            constexpr Component e_fields[] = {HZ, HY, HX, HZ, HY, HX};

            auto update = [&](bool magnetic)
            {
                auto &memory = magnetic ? psi_h : psi_e;

                const auto *axes = magnetic ? h_axes : e_axes;
                const auto *fields = magnetic ? h_fields : e_fields;

                for (uint32_t z = 0; z < g.nz; ++z)
                for (uint32_t y = 0; y < g.ny; ++y)
                for (uint32_t x = 0; x < g.nx; ++x)
                {
                    const auto i = g.index(x, y, z);

                    const uint32_t position[] = {x, y, z};

                    double d[6]{};

                    for (uint32_t term = 0; term < 6; ++term)
                    {
                        const uint32_t axis = axes[term];
                        const uint32_t n = dims[axis];

                        uint32_t neighbor[] = {
                            x, y, z
                        };

                        const bool absorbing = (config.mask() & (1u << axis)) != 0;

                        const bool outside =
                            absorbing && (
                                magnetic
                                ? position[axis] + 1 == n
                                : position[axis] == 0
                            );

                        neighbor[axis] = magnetic
                            ? (position[axis] + 1) % n
                            : (position[axis] + n - 1) % n;

                        const auto ni = g.index(
                            neighbor[0],
                            neighbor[1],
                            neighbor[2]
                        );

                        const double center = f[fields[term]][i];

                        const double adjacent = outside ? 0.0 : f[fields[term]][ni];

                        double derivative = scale[axis] * (
                            magnetic
                            ? adjacent - center
                            : center - adjacent
                        );

                        const auto &c = coefficients[
                            (magnetic ? stride : 0) +
                            offsets[axis] +
                            position[axis]
                        ];

                        if (c.active)
                        {
                            const size_t slot = size_t(term) * g.count + i;
                            memory[slot] = c.b * memory[slot] + c.a * derivative;
                            derivative = c.inv_kappa * derivative + memory[slot];
                        }

                        d[term] = derivative;
                    }

                    if (magnetic)
                    {
                        f[HX][i] += d[0] - d[1];
                        f[HY][i] += d[2] - d[3];
                        f[HZ][i] += d[4] - d[5];

                        continue;
                    }

                    const double a = g.dt * amplitude;

                    f[EX][i] += d[0] - d[1] - a * j[0][i];
                    f[EY][i] += d[2] - d[3] - a * j[1][i];
                    f[EZ][i] += d[4] - d[5] - a * j[2][i];

                    // PEC termination at the outer boundary.
                    // The upper faces use zero-valued ghost E.

                    const bool bx = (config.mask() & 1u) && x == 0;
                    const bool by = (config.mask() & 2u) && y == 0;
                    const bool bz = (config.mask() & 4u) && z == 0;

                    if (by || bz) f[EX][i] = 0.0;
                    if (bx || bz) f[EY][i] = 0.0;
                    if (bx || by) f[EZ][i] = 0.0;

                    const auto xm = g.index((x + g.nx - 1) % g.nx, y, z);
                    const auto ym = g.index(x, (y + g.ny - 1) % g.ny, z);
                    const auto zm = g.index(x, y, (z + g.nz - 1) % g.nz);

                    rho[i] -= amplitude * (
                        scale[0] * (j[0][i] - j[0][xm]) +
                        scale[1] * (j[1][i] - j[1][ym]) +
                        scale[2] * (j[2][i] - j[2][zm])
                    );
                }
            };

            update(true);
            update(false);
        }
    };
};
