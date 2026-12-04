#pragma once

#include "maxwell.hpp"

#include <luisa/core/basic_types.h>

namespace maxwell 
{
    inline std::vector<luisa::float4> make_geom(
        const Grid &g,
        bool enabled,
        uint32_t thickness = 0)
    {
        std::vector<luisa::float4> result(
            g.count,
            luisa::make_float4(1.f)
        );

        if (!enabled) return result;

        constexpr float epsilon = 2.25f;
        constexpr float delta = epsilon - 1.f;

        const int margin = thickness ? int(thickness) + 2 : 1;

        const int x0 = std::max(int(g.nx * 5 / 8), margin);
        const int x1 = std::max(int(g.nx * 3 / 4), int(g.nx) - margin);
        
        const int y0 = std::max(int(g.ny / 4), margin);
        const int y1 = std::max(int(g.ny * 3 / 4), int(g.ny) - margin);
        
        const int z0 = std::max(int(g.nz / 4), margin);
        const int z1 = std::max(int(g.nz * 3 / 8), int(g.nz) - margin);

        auto inside = [&](int x, int y, int z)
            -> float
        {
            return float(
                x >= x0 && x < x1 &&
                y >= y0 && y < y1 &&
                z >= z0 && z < z1 
            );
        };

        for (int z = 0; z < int(g.nz); ++z)
        for (int y = 0; y < int(g.ny); ++y)
        for (int x = 0; x < int(g.nx); ++x)
        {
            const float a = inside(x, y, z);

            const float ex = 1.f + delta * 0.25f * (
                a +
                inside(x, y - 1, z) +
                inside(x, y, z - 1) +
                inside(x, y - 1, z - 1)
            );

            const float ey = 1.f + delta * 0.25f * (
                a +
                inside(x - 1, y, z) +
                inside(x, y, z - 1) +
                inside(x - 1, y, z - 1)
            );

            const float ez = 1.f + delta * 0.25f * (
                a +
                inside(x - 1, y, z) +
                inside(x, y - 1, z) +
                inside(x - 1, y - 1, z)
            );

            result[g.index(x, y, z)] =
                luisa::make_float4(
                    ex, ey, ez,
                    1.f + delta * a
                );
        }

        return result;
    }
}
