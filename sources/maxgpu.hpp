#pragma once

#include "maxwell.hpp"
#include "source.hpp"

#include <cstdint>
#include <luisa/luisa-compute.h>

namespace maxwell
{

    class Simulation
    {
        using Buffer = luisa::compute::Buffer<float>;

        using UpdateShader = luisa::compute::Shader1D<Buffer, Buffer, Buffer, Buffer, Buffer, Buffer>;
        
        using ElectricShader = luisa::compute::Shader1D<
            Buffer, Buffer, Buffer,
            Buffer, Buffer, Buffer,
            Buffer, Buffer, Buffer,
            Buffer, float
        >;

        UpdateShader shader_h;
        ElectricShader shader_e;

        Source source;
    
    public:

        const Grid grid;

        Buffer ex, ey, ez;
        Buffer hx, hy, hz;

        Buffer jx, jy, jz;
        Buffer rho;

        uint64_t ticks = 0;

        Simulation(luisa::compute::Device &device, const Grid &g)
            : grid(g),
              ex(device.create_buffer<float>(g.count)),
              ey(device.create_buffer<float>(g.count)),
              ez(device.create_buffer<float>(g.count)),
              hx(device.create_buffer<float>(g.count)),
              hy(device.create_buffer<float>(g.count)),
              hz(device.create_buffer<float>(g.count)),
              jx(device.create_buffer<float>(g.count)),
              jy(device.create_buffer<float>(g.count)),
              jz(device.create_buffer<float>(g.count)),
              rho(device.create_buffer<float>(g.count))
        {
            const uint32_t nx = g.nx;
            const uint32_t ny = g.ny;
            const uint32_t nz = g.nz;
            const uint32_t plane = nx * ny;

            const float sx = float(g.dt / g.dx);
            const float sy = float(g.dt / g.dy);
            const float sz = float(g.dt / g.dz);

            const float dt = float(g.dt);

            luisa::compute::Kernel1D update_h = [=](
                luisa::compute::BufferFloat ex, luisa::compute::BufferFloat ey, luisa::compute::BufferFloat ez,
                luisa::compute::BufferFloat hx, luisa::compute::BufferFloat hy, luisa::compute::BufferFloat hz)
            {
                luisa::compute::UInt i = luisa::compute::dispatch_id().x;

                luisa::compute::UInt x = i % nx;
                luisa::compute::UInt y = (i / nx) % ny;
                luisa::compute::UInt z = i / plane;

                luisa::compute::UInt xp = i - x + (x + 1u) % nx;
                luisa::compute::UInt yp = i - y * nx + ((y + 1u) % ny) * nx;
                luisa::compute::UInt zp = i - z * plane + ((z + 1u) % nz) * plane;

                luisa::compute:: Float ex0 = ex->read(i);
                luisa::compute::Float ey0 = ey->read(i);
                luisa::compute::Float ez0 = ez->read(i);

                luisa::compute::Float dhx = sz * (ey->read(zp) - ey0) - sy * (ez->read(yp) - ez0);
                luisa::compute::Float dhy = sx * (ez->read(xp) - ez0) - sz * (ex->read(zp) - ex0);
                luisa::compute::Float dhz = sy * (ex->read(yp) - ex0) - sx * (ey->read(xp) - ey0);

                hx->write(i, hx->read(i) + dhx);
                hy->write(i, hy->read(i) + dhy);
                hz->write(i, hz->read(i) + dhz);
            };

            luisa::compute::Kernel1D update_e = [=](
                luisa::compute::BufferFloat ex, luisa::compute::BufferFloat ey, luisa::compute::BufferFloat ez,
                luisa::compute::BufferFloat hx, luisa::compute::BufferFloat hy, luisa::compute::BufferFloat hz,
                luisa::compute::BufferFloat jx, luisa::compute::BufferFloat jy, luisa::compute::BufferFloat jz,
                luisa::compute::BufferFloat rho, luisa::compute::Float amplitude)
            {
                luisa::compute::UInt i = luisa::compute::dispatch_id().x;

                luisa::compute::UInt x = i % nx;
                luisa::compute::UInt y = (i / nx) % ny;
                luisa::compute::UInt z = i / plane;

                luisa::compute::UInt xm = i - x + (x + nx - 1u) % nx;
                luisa::compute::UInt ym = i - y * nx + ((y + ny - 1u) % ny) * nx;
                luisa::compute::UInt zm = i - z * plane + ((z + nz - 1u) % nz) * plane;

                luisa::compute::Float hx0 = hx->read(i);
                luisa::compute::Float hy0 = hy->read(i);
                luisa::compute::Float hz0 = hz->read(i);

                luisa::compute::Float dex = sy * (hz0 - hz->read(ym)) - sz * (hy0 - hy->read(zm));
                luisa::compute::Float dey = sz * (hx0 - hx->read(zm)) - sx * (hz0 - hz->read(xm));
                luisa::compute::Float dez = sx * (hy0 - hy->read(xm)) - sy * (hx0 - hx->read(ym));
                
                luisa::compute::Float jx0 = jx->read(i);
                luisa::compute::Float jy0 = jy->read(i);
                luisa::compute::Float jz0 = jz->read(i);

                luisa::compute::Float current = dt * amplitude;

                ex->write(i, ex->read(i) + dex - current * jx0);
                ey->write(i, ey->read(i) + dey - current * jy0);
                ez->write(i, ez->read(i) + dez - current * jz0);
                
                luisa::compute::Float div_j_dt =
                    sx * (jx0 - jx->read(xm)) +
                    sy * (jy0 - jy->read(ym)) +
                    sz * (jz0 - jz->read(zm));

                rho->write(i, rho->read(i) - amplitude * div_j_dt);
            };

            shader_h = device.compile(update_h);
            shader_e = device.compile(update_e);
        }
        
        void reset(
            luisa::compute::Stream &stream,
            const Fields<float> &initial,
            const Source &src = Source{})
        {
            source = src;

            const auto profile = make_current(grid, source);
            const auto charge = charge_density(grid, initial);

            const std::vector<float> px(profile[0].begin(), profile[0].end());
            const std::vector<float> py(profile[1].begin(), profile[1].end());
            const std::vector<float> pz(profile[2].begin(), profile[2].end());
            const std::vector<float> initial_rho(charge.begin(), charge.end());

            stream << ex.copy_from(initial[EX].data())
                   << ey.copy_from(initial[EY].data())
                   << ez.copy_from(initial[EZ].data())
                   << hx.copy_from(initial[HX].data())
                   << hy.copy_from(initial[HY].data())
                   << hz.copy_from(initial[HZ].data())
                   << jx.copy_from(px.data())
                   << jy.copy_from(py.data())
                   << jz.copy_from(pz.data())
                   << rho.copy_from(initial_rho.data())
                   << luisa::compute::synchronize();

            ticks = 0;
        }

        void step(
            luisa::compute::Stream &stream,
            uint32_t count = 1)
        {
            for (uint32_t i = 0; i < count; ++i)
            {
                const float amplitude = float(current_amplitude(source, grid, ticks));

                stream << shader_h(ex, ey, ez, hx, hy, hz).dispatch(grid.count)
                       << shader_e(ex, ey, ez, hx, hy, hz, jx, jy, jz, rho, amplitude).dispatch(grid.count);

                ++ticks;
            }
        }

        Fields<float> download(luisa::compute::Stream &stream)
        {
            Fields<float> result(grid.count);

            stream << ex.copy_to(result[EX].data())
                   << ey.copy_to(result[EY].data())
                   << ez.copy_to(result[EZ].data())
                   << hx.copy_to(result[HX].data())
                   << hy.copy_to(result[HY].data())
                   << hz.copy_to(result[HZ].data())
                   << luisa::compute::synchronize();

            return result;
        }

        std::vector<float> download_charge(luisa::compute::Stream &stream)
        {
            std::vector<float> result(grid.count);

            stream << rho.copy_to(result.data())
                   << luisa::compute::synchronize();

            return result;
        }
    };

    
    inline Fields<float> solve_gpu(
        luisa::compute::Device &device,
        luisa::compute::Stream &stream,
        const Grid &g,
        const Fields<float> &initial,
        uint32_t steps)
    {
        Simulation simulation(device, g);

        simulation.reset(stream, initial);
        simulation.step(stream, steps);

        return simulation.download(stream);
    }
}

