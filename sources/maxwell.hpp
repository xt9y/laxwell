#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace maxwell 
{

    namespace units 
    {
        inline constexpr double c = 299792458.0;
        inline constexpr double mu0 = 1.25663706212e-6;
        inline constexpr double eps0 = 1.0 / (mu0 * c * c);
        inline constexpr double z0 = mu0 * c;

        struct Scale
        {
            double length = 1e-3;
            double electric = 1.0;
            
            inline double position_si(double x) const
            {
                return x * length;
            }

            inline double time_si(double t) const
            {
                return t * length / c;
            }

            inline double electric_si(double e) const 
            {
                return e * electric;
            }

            inline double magnetic_si(double h) const
            {
                return h * electric / z0;
            }

            inline double flux_si(double h) const
            {
                return h * electric / c;
            }
        };
    };

    struct Grid
    {
        uint32_t nx, ny, nz;
        uint32_t count;

        double dx, dy, dz;
        double dt;

        Grid(uint32_t x, uint32_t y, uint32_t z,
             double sx = 1.0,
             double sy = 1.0,
             double sz = 1.0,
             double courant = 0.95)
            : nx(x), ny(y), nz(z),
              dx(sx), dy(sy), dz(sz) 
        {
            
            if (nx < 2 || ny < 2 || nz < 2)
            {
                throw std::invalid_argument("Invalid grid dimensions");
            }

            if (!std::isfinite(dx) || dx <= 0.0 ||
                !std::isfinite(dy) || dy <= 0.0 ||
                !std::isfinite(dz) || dz <= 0.0) 
            {
                throw std::invalid_argument("Invalid grid spacing");
            }

            if (!(courant > 0.0 && courant <= 1.0)) 
            {
                throw std::invalid_argument("Invalid Courant factor");
            }

            uint64_t xy = uint64_t(nx) * ny;

            if (xy > std::numeric_limits<uint32_t>::max() / nz) 
            {
                throw std::overflow_error("Grid too large");
            }

            count = uint32_t(xy * nz);

            dt = courant / std::sqrt(
                1.0 / (dx * dx) +
                1.0 / (dy * dy) +
                1.0 / (dz * dz)
            );

            if (!std::isfinite(dt) || dt <= 0.0) 
            {
                throw std::invalid_argument("Invalid time step");  
            }
        };

        uint32_t index(uint32_t x, uint32_t y, uint32_t z) const
        {
            return x + nx * (y + ny * z);
        }
    };

    enum Component : uint32_t
    {
        EX, EY, EZ,
        HX, HY, HZ,
        COMPONENT_COUNT
    };

    template<typename T>
    struct Fields
    {
        std::array<std::vector<T>, COMPONENT_COUNT> data;

        explicit Fields(uint32_t count)
        {
            for (auto &field : data) 
            {
                field.resize(count, T(0));
            }
        }

        auto &operator[](Component c) 
        {
            return data[c];
        }

        const auto &operator[](Component c) const
        {
            return data[c];
        }
    };

    inline void update_h(const Grid &g, Fields<double> &f)
    {
        const double sx = g.dt / g.dx;
        const double sy = g.dt / g.dy;
        const double sz = g.dt / g.dz;

        for (uint32_t z = 0; z < g.nz; ++z)
        for (uint32_t y = 0; y < g.ny; ++y)
        for (uint32_t x = 0; x < g.nx; ++x) 
        {
            const auto i = g.index(x, y, z);

            const auto xp = g.index((x + 1) % g.nx, y, z);
            const auto yp = g.index(x, (y + 1) % g.ny, z);
            const auto zp = g.index(x, y, (z + 1) % g.nz);

            f[HX][i] += sz * (f[EY][zp] - f[EY][i]) - sy * (f[EZ][yp] - f[EZ][i]);
            f[HY][i] += sx * (f[EZ][xp] - f[EZ][i]) - sz * (f[EX][zp] - f[EX][i]);
            f[HZ][i] += sy * (f[EX][yp] - f[EX][i]) - sx * (f[EY][xp] - f[EY][i]);
        }
    }

    inline void update_e(const Grid &g, Fields<double> &f)
    {
        const double sx = g.dt / g.dx;
        const double sy = g.dt / g.dy;
        const double sz = g.dt / g.dz;

        for (uint32_t z = 0; z < g.nz; ++z)
        for (uint32_t y = 0; y < g.ny; ++y)
        for (uint32_t x = 0; x < g.nx; ++x)
        {
            const auto i = g.index(x, y, z);

            const auto xm = g.index((x + g.nx - 1) % g.nx, y, z);
            const auto ym = g.index(x, (y + g.ny - 1) % g.ny, z);
            const auto zm = g.index(x, y, (z + g.nz - 1) % g.nz);

            f[EX][i] += sy * (f[HZ][i] - f[HZ][ym]) - sz * (f[HY][i] - f[HY][zm]);
            f[EY][i] += sz * (f[HX][i] - f[HX][zm]) - sx * (f[HZ][i] - f[HZ][xm]);
            f[EZ][i] += sx * (f[HY][i] - f[HY][xm]) - sy * (f[HX][i] - f[HX][ym]);
        }
    }

    inline void step_cpu(const Grid &g, Fields<double> &f)
    {
        update_h(g, f);
        update_e(g, f);
    }

    template<typename T>
    std::array<double, 2> divergence(const Grid &g, const Fields<T> &f)
    {
        double max_e = 0.0;
        double max_h = 0.0;

        for (uint32_t z = 0; z < g.nz; ++z)
        for (uint32_t y = 0; y < g.ny; ++y)
        for (uint32_t x = 0; x < g.nx; ++x)
        {
            const auto i = g.index(x, y, z);

            const auto xp = g.index((x + 1) % g.nx, y, z);
            const auto yp = g.index(x, (y + 1) % g.ny, z);
            const auto zp = g.index(x, y, (z + 1) % g.nz);

            const auto xm = g.index((x + g.nx - 1) % g.nx, y, z);
            const auto ym = g.index(x, (y + g.ny - 1) % g.ny, z);
            const auto zm = g.index(x, y, (z + g.nz - 1) % g.nz);

            const double de =
                (double(f[EX][i]) - double(f[EX][xm])) / g.dx +
                (double(f[EY][i]) - double(f[EY][ym])) / g.dy +
                (double(f[EZ][i]) - double(f[EZ][zm])) / g.dz;

            const double dh =
                (double(f[HX][xp]) - double(f[HX][i])) / g.dx +
                (double(f[HY][yp]) - double(f[HY][i])) / g.dy +
                (double(f[HZ][zp]) - double(f[HZ][i])) / g.dz;

            if (!std::isfinite(de) || !std::isfinite(dh))
            {
                const double inf = std::numeric_limits<double>::infinity();
                return {inf, inf};
            }

            max_e = std::max(max_e, std::abs(de));
            max_h = std::max(max_h, std::abs(dh));
        }

        return {max_e, max_h};
    }

    template<typename To, typename From>
    Fields<To> convert(const Fields<From> &src)
    {
        Fields<To> dst(uint32_t(src.data[0].size()));

        for (uint32_t c = 0; c < COMPONENT_COUNT; ++c)
        for (size_t i = 0; i < src.data[c].size(); ++i)
            dst.data[c][i] = static_cast<To>(src.data[c][i]);

        return dst;
    }

};
