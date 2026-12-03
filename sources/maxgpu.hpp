
#pragma once

#include "maxwell.hpp"

#include <luisa/luisa-compute.h>

namespace maxwell
{
    inline Fields<float> solve_gpu(
        luisa::compute::Device &device,
        luisa::compute::Stream &stream,
        const Grid &g,
        const Fields<float> &initial,
        uint32_t steps)
    {
        using namespace luisa;
        using namespace luisa::compute;

        const uint32_t nx = g.nx;
        const uint32_t ny = g.ny;
        const uint32_t nz = g.nz;
        const uint32_t plane = nx * ny;

        const float sx = float(g.dt / g.dx);
        const float sy = float(g.dt / g.dy);
        const float sz = float(g.dt / g.dz);

        auto ex = device.create_buffer<float>(g.count);
        auto ey = device.create_buffer<float>(g.count);
        auto ez = device.create_buffer<float>(g.count);

        auto hx = device.create_buffer<float>(g.count);
        auto hy = device.create_buffer<float>(g.count);
        auto hz = device.create_buffer<float>(g.count);

        Kernel1D update_h = [=](
            BufferFloat ex,
            BufferFloat ey,
            BufferFloat ez,
            BufferFloat hx,
            BufferFloat hy,
            BufferFloat hz)
        {
            UInt i = dispatch_id().x;

            UInt x = i % nx;
            UInt y = (i / nx) % ny;
            UInt z = i / plane;

            UInt xp = i - x + (x + 1u) % nx;
            UInt yp = i - y * nx + ((y + 1u) % ny) * nx;
            UInt zp = i - z * plane + ((z + 1u) % nz) * plane;

            Float ex0 = ex->read(i);
            Float ey0 = ey->read(i);
            Float ez0 = ez->read(i);

            Float dhx = sz * (ey->read(zp) - ey0) - sy * (ez->read(yp) - ez0);
            Float dhy = sx * (ez->read(xp) - ez0) - sz * (ex->read(zp) - ex0);
            Float dhz = sy * (ex->read(yp) - ex0) - sx * (ey->read(xp) - ey0);

            hx->write(i, hx->read(i) + dhx);
            hy->write(i, hy->read(i) + dhy);
            hz->write(i, hz->read(i) + dhz);
        };

        Kernel1D update_e = [=](
            BufferFloat ex,
            BufferFloat ey,
            BufferFloat ez,
            BufferFloat hx,
            BufferFloat hy,
            BufferFloat hz)
        {
            UInt i = dispatch_id().x;

            UInt x = i % nx;
            UInt y = (i / nx) % ny;
            UInt z = i / plane;

            UInt xm = i - x + (x + nx - 1u) % nx;
            UInt ym = i - y * nx + ((y + ny - 1u) % ny) * nx;
            UInt zm = i - z * plane + ((z + nz - 1u) % nz) * plane;

            Float hx0 = hx->read(i);
            Float hy0 = hy->read(i);
            Float hz0 = hz->read(i);

            Float dex = sy * (hz0 - hz->read(ym)) - sz * (hy0 - hy->read(zm));
            Float dey = sz * (hx0 - hx->read(zm)) -sx * (hz0 - hz->read(xm));
            Float dez = sx * (hy0 - hy->read(xm)) - sy * (hx0 - hx->read(ym));

            ex->write(i, ex->read(i) + dex);
            ey->write(i, ey->read(i) + dey);
            ez->write(i, ez->read(i) + dez);
        };

        auto shader_h = device.compile(update_h);
        auto shader_e = device.compile(update_e);

        // Initial upload: CPU -> GPU.

        stream << ex.copy_from(initial[EX].data())
               << ey.copy_from(initial[EY].data())
               << ez.copy_from(initial[EZ].data())
               << hx.copy_from(initial[HX].data())
               << hy.copy_from(initial[HY].data())
               << hz.copy_from(initial[HZ].data())
               << synchronize();

        // All simulation state remains on the GPU.

        for (uint32_t step = 0; step < steps; ++step)
        {
            stream << shader_h(ex, ey, ez, hx, hy, hz).dispatch(g.count)
                   << shader_e(ex, ey, ez, hx, hy, hz).dispatch(g.count);
        }

        // Final download: GPU -> CPU.

        Fields<float> result(g.count);

        stream << ex.copy_to(result[EX].data())
               << ey.copy_to(result[EY].data())
               << ez.copy_to(result[EZ].data())
               << hx.copy_to(result[HX].data())
               << hy.copy_to(result[HY].data())
               << hz.copy_to(result[HZ].data())
               << synchronize();

        return result;
    }
}

