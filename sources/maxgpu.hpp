#pragma once

#include "luisa/core/basic_types.h"
#include "luisa/dsl/resource.h"
#include "luisa/dsl/var.h"
#include "maxwell.hpp"
#include "source.hpp"
#include "cpml.hpp"
#include "geometry.hpp"

#include <cstdint>
#include <luisa/luisa-compute.h>
#include <vector>

namespace maxwell
{
    
    inline luisa::compute::Float cpml_term(
        luisa::compute::BufferFloat &memory, luisa::compute::UInt slot,
        luisa::compute::Float derivative, luisa::compute::Float4 coefficient) 
    {
        luisa::compute::Float result = derivative;

        $if (coefficient.w > 0.f)
        {
            luisa::compute::Float next =
                coefficient.x * memory->read(slot) +
                coefficient.y * derivative;

            memory->write(slot, next);

            result = coefficient.z * derivative + next;
        };

        return result;
    }

    class Simulation
    {
        using Buffer = luisa::compute::Buffer<float>;

        using Buffer4 = luisa::compute::Buffer<luisa::float4>;

        using UpdateShader = luisa::compute::Shader1D<
            Buffer, Buffer, Buffer,
            Buffer, Buffer, Buffer,
            Buffer, Buffer4, uint32_t
        >;

        using ElectricShader = luisa::compute::Shader1D<
            Buffer, Buffer, Buffer,
            Buffer, Buffer, Buffer,
            Buffer, Buffer, Buffer,
            Buffer, float,
            Buffer, Buffer4, uint32_t,
            Buffer4
        >;

        UpdateShader shader_h;
        ElectricShader shader_e;

        Source source;
        CPMLConfig boundary; 
    
    public:

        const Grid grid;

        Buffer ex, ey, ez;
        Buffer hx, hy, hz;

        Buffer jx, jy, jz;
        Buffer rho;

        Buffer psi_h;
        Buffer psi_e;
        Buffer4 pml_coeff;
        Buffer4 permittivity;

        uint32_t cpml_cells() const
        {
            return boundary.thickness;
        }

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
              rho(device.create_buffer<float>(g.count)),
              psi_h(device.create_buffer<float>(size_t(g.count) * 6)),
              psi_e(device.create_buffer<float>(size_t(g.count) * 6)),
              pml_coeff(device.create_buffer<luisa::float4>(
                   2ull * (size_t(g.nx) + g.ny + g.nz)
              )),
              permittivity(device.create_buffer<luisa::float4>(
                   g.count
              ))
        {
            const uint32_t nx = g.nx;
            const uint32_t ny = g.ny;
            const uint32_t nz = g.nz;
            const uint32_t plane = nx * ny;

            const uint32_t cells = g.count;
            const uint32_t coeff_stride = nx + ny + nz;

            const float sx = float(g.dt / g.dx);
            const float sy = float(g.dt / g.dy);
            const float sz = float(g.dt / g.dz);

            const float dt = float(g.dt);

            luisa::compute::Kernel1D update_h = [=](
                luisa::compute::BufferFloat ex, luisa::compute::BufferFloat ey, luisa::compute::BufferFloat ez,
                luisa::compute::BufferFloat hx, luisa::compute::BufferFloat hy, luisa::compute::BufferFloat hz,
                luisa::compute::BufferFloat memory, luisa::compute::BufferFloat4 coefficients,
                luisa::compute::UInt mask)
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

                luisa::compute::Bool bx = ((mask & 1u) != 0u) & (x + 1u == nx);
                luisa::compute::Bool by = ((mask & 2u) != 0u) & (y + 1u == ny);
                luisa::compute::Bool bz = ((mask & 4u) != 0u) & (z + 1u == nz);

                // Forward derivatives with zero-valued exterior E.
                
                luisa::compute::Float d0 = sz * (ite(bz, 0.f, ey->read(zp)) - ey0);
                luisa::compute::Float d1 = sy * (ite(by, 0.f, ez->read(yp)) - ez0);

                luisa::compute::Float d2 = sx * (ite(bx, 0.f, ez->read(xp)) - ez0);
                luisa::compute::Float d3 = sz * (ite(bz, 0.f, ex->read(zp)) - ex0);

                luisa::compute::Float d4 = sy * (ite(by, 0.f, ex->read(yp)) - ex0);
                luisa::compute::Float d5 = sx * (ite(bx, 0.f, ey->read(xp)) - ey0);

                $if (mask != 0u)
                {
                    luisa::compute::Float4 cx = coefficients->read(coeff_stride + x);
                    luisa::compute::Float4 cy = coefficients->read(coeff_stride + nx + y);
                    luisa::compute::Float4 cz = coefficients->read(coeff_stride + nx + ny + z);

                    d0 = cpml_term(memory, i, d0, cz);
                    d1 = cpml_term(memory, cells + i, d1, cy);

                    d2 = cpml_term(memory, 2u * cells + i, d2, cx);
                    d3 = cpml_term(memory, 3u * cells + i, d3, cz);

                    d4 = cpml_term(memory, 4u * cells + i, d4, cy);
                    d5 = cpml_term(memory, 5u * cells + i, d5, cx);
                };

                luisa::compute::Float dhx = d0 - d1;
                luisa::compute::Float dhy = d2 - d3;
                luisa::compute::Float dhz = d4 - d5;

                hx->write(i, hx->read(i) + dhx);
                hy->write(i, hy->read(i) + dhy);
                hz->write(i, hz->read(i) + dhz);
            };

            luisa::compute::Kernel1D update_e = [=](
                luisa::compute::BufferFloat ex, luisa::compute::BufferFloat ey, luisa::compute::BufferFloat ez,
                luisa::compute::BufferFloat hx, luisa::compute::BufferFloat hy, luisa::compute::BufferFloat hz,
                luisa::compute::BufferFloat jx, luisa::compute::BufferFloat jy, luisa::compute::BufferFloat jz,
                luisa::compute::BufferFloat rho, luisa::compute::Float amplitude, luisa::compute::BufferFloat memory,
                luisa::compute::BufferFloat4 coefficients, luisa::compute::UInt mask,
                luisa::compute::BufferFloat4 permittivity)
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
                
                
                luisa::compute::Bool bx = ((mask & 1u) != 0u) & (x == 0u);
                luisa::compute::Bool by = ((mask & 2u) != 0u) & (y == 0u);
                luisa::compute::Bool bz = ((mask & 4u) != 0u) & (z == 0u);

                // Backward derivatives with zero-valued exterior H.

                luisa::compute::Float d0 = sy * (hz0 - ite(by, 0.f, hz->read(ym)));
                luisa::compute::Float d1 = sz * (hy0 - ite(bz, 0.f, hy->read(zm)));

                luisa::compute::Float d2 = sz * (hx0 - ite(bz, 0.f, hx->read(zm)));
                luisa::compute::Float d3 = sx * (hz0 - ite(bx, 0.f, hz->read(xm)));

                luisa::compute::Float d4 = sx * (hy0 - ite(bx, 0.f, hy->read(xm)));
                luisa::compute::Float d5 = sy * (hx0 - ite(by, 0.f, hx->read(ym)));

                $if (mask != 0u)
                {
                    luisa::compute::Float4 cx = coefficients->read(x);
                    luisa::compute::Float4 cy = coefficients->read(nx + y);
                    luisa::compute::Float4 cz = coefficients->read(nx + ny + z);

                    d0 = cpml_term(memory, i, d0, cy);
                    d1 = cpml_term(memory, cells + i, d1, cz);

                    d2 = cpml_term(memory, 2u * cells + i, d2, cz);
                    d3 = cpml_term(memory, 3u * cells + i, d3, cx);

                    d4 = cpml_term(memory, 4u * cells + i, d4, cx);
                    d5 = cpml_term(memory, 5u * cells + i, d5, cy);
                };

                luisa::compute::Float dex = d0 - d1;
                luisa::compute::Float dey = d2 - d3;
                luisa::compute::Float dez = d4 - d5;
                
                luisa::compute::Float jx0 = jx->read(i);
                luisa::compute::Float jy0 = jy->read(i);
                luisa::compute::Float jz0 = jz->read(i);

                luisa::compute::Float current = dt * amplitude;
                
                luisa::compute::Float4 eps = permittivity->read(i);

                ex->write(i, ite(by | bz, 0.f, ex->read(i) + dex - current * jx0) / eps.x);
                ey->write(i, ite(bx | bz, 0.f, ey->read(i) + dey - current * jy0) / eps.y);
                ez->write(i, ite(bx | by, 0.f, ez->read(i) + dez - current * jz0) / eps.z);
                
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
            const Source &src = Source{},
            const CPMLConfig &config = CPMLConfig{},
            bool box_enabled = false)
        {
            source = src;
            boundary = config;

            const auto coefficiencts = cpml_coefficients(grid, boundary);
            
            std::vector<luisa::float4> packed;
            packed.reserve(coefficiencts.size());

            for (const auto &c : coefficiencts)
            {
                packed.push_back(luisa::make_float4(
                    float(c.b),
                    float(c.a),
                    float(c.inv_kappa),
                    c.active ? 1.f : 0.f
                ));
            }

            const std::vector<float> zero(size_t(grid.count) * 6, 0.f);

            const auto profile = make_current(grid, source);
            
            const auto geometry = make_geom(
                grid,
                box_enabled,
                boundary.thickness
            );

            auto charge = charge_density(grid, initial);

            if (box_enabled)
            {
                auto displacement = initial;

                for (uint32_t i = 0; i < grid.count; ++i)
                {
                    displacement[EX][i] *= geometry[i].x;
                    displacement[EY][i] *= geometry[i].y;
                    displacement[EZ][i] *= geometry[i].z;
                }

                charge = charge_density(grid, displacement);
            }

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
                   << psi_h.copy_from(zero.data())
                   << psi_e.copy_from(zero.data())
                   << pml_coeff.copy_from(packed.data())
                   << permittivity.copy_from(geometry.data())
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

                stream << shader_h(
                    ex, ey, ez, 
                    hx, hy, hz, 
                    psi_h, 
                    pml_coeff, 
                    boundary.mask()
                ).dispatch(grid.count) 
                       << shader_e(
                    ex, ey, ez, 
                    hx, hy, hz, 
                    jx, jy, jz, 
                    rho, 
                    amplitude,
                    psi_e,
                    pml_coeff,
                    boundary.mask(),
                    permittivity
                ).dispatch(grid.count);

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

