#pragma once

#include "maxwell.hpp"

#include <luisa/luisa-compute.h>

#include <algorithm>

namespace maxwell
{
    struct BoxBounds
    {
        luisa::int4 lo = luisa::make_int4(0);
        luisa::int4 hi = luisa::make_int4(0);
    };

    inline BoxBounds make_box(
        const Grid &g,
        bool enabled,
        uint32_t thickness = 0)
    {
        if (!enabled) return {};

        const int margin = thickness ? int(thickness) + 2 : 1;

        return {
            luisa::make_int4(
                std::max(int(g.nx * 5 / 8), margin),
                std::max(int(g.ny / 4), margin),
                std::max(int(g.nz / 4), margin),
                0
            ),

            luisa::make_int4(
                int(g.nx) - margin,
                int(g.ny) - margin,
                int(g.nz) - margin,
                0
            )
        };
    }

    // CPU version: initial charge and validation.

    inline luisa::float4 box_epsilon(
        const BoxBounds &box,
        int x, int y, int z)
    {
        auto axis = [](int p, int lo, int hi)
        {
            return float(p >= lo && p < hi);
        };

        const float ax = axis(x, box.lo.x, box.hi.x);
        const float ay = axis(y, box.lo.y, box.hi.y);
        const float az = axis(z, box.lo.z, box.hi.z);

        const float bx = ax + axis(x - 1, box.lo.x, box.hi.x);
        const float by = ay + axis(y - 1, box.lo.y, box.hi.y);
        const float bz = az + axis(z - 1, box.lo.z, box.hi.z);

        constexpr float delta = 1.25f;

        return luisa::make_float4(
            1.f + delta * 0.25f * ax * by * bz,
            1.f + delta * 0.25f * ay * bx * bz,
            1.f + delta * 0.25f * az * bx * by,
            1.f + delta * ax * ay * az
        );
    }

    // GPU version: same staggered Yee-grid coefficients.

    inline luisa::compute::Float4 box_epsilon(
        luisa::compute::Int4 lo,
        luisa::compute::Int4 hi,
        luisa::compute::Int x,
        luisa::compute::Int y,
        luisa::compute::Int z)
    {
        auto axis = [](
            luisa::compute::Int p,
            luisa::compute::Int a,
            luisa::compute::Int b)
            -> luisa::compute::Float
        {
            return luisa::compute::ite(
                (p >= a) & (p < b),
                1.f,
                0.f
            );
        };

        luisa::compute::Float ax = axis(x, lo.x, hi.x);
        luisa::compute::Float ay = axis(y, lo.y, hi.y);
        luisa::compute::Float az = axis(z, lo.z, hi.z);

        luisa::compute::Float bx = ax + axis(x - 1, lo.x, hi.x);
        luisa::compute::Float by = ay + axis(y - 1, lo.y, hi.y);
        luisa::compute::Float bz = az + axis(z - 1, lo.z, hi.z);

        constexpr float delta = 1.25f;

        return luisa::compute::make_float4(
            1.f + delta * 0.25f * ax * by * bz,
            1.f + delta * 0.25f * ay * bx * bz,
            1.f + delta * 0.25f * az * bx * by,
            1.f + delta * ax * ay * az
        );
    }
}
