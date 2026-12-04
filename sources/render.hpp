#pragma once

#include "maxgpu.hpp"
#include "camera.hpp"
#include "debug.hpp"
#include "device.hpp"

#include <luisa/gui/imgui_window.h>

#include <chrono>
#include <cstdio>

namespace maxwell
{
    inline int run_viewer(
        const char *program,
        const Grid &grid,
        const Fields<float> &initial)
    {
        constexpr uint32_t width = 1280;
        constexpr uint32_t height = 720;

        const auto resolution = luisa::compute::make_uint2(width, height);

        luisa::compute::Context context{program};
        luisa::compute::Device device = create_device(context);
        luisa::compute::Stream stream = device.create_stream(luisa::compute::StreamTag::GRAPHICS);

        luisa::compute::ImGuiWindow::Config config;
        config.size = resolution;
        config.resizable = false;
        config.vsync = true;
        config.docking = false;
        config.multi_viewport = false;

        luisa::compute::ImGuiWindow window{
            device, stream, "Laxwell", config
        };

        window.with_context([] { debug_style(); });

        Simulation simulation(device, grid);
        simulation.reset(stream, initial);
        ProcessUsageSampler usage_sampler;

        // Visualization buffer only.
        // The six physical field buffers remain unchanged.

        auto volume = device.create_buffer<luisa::compute::float4>(
            grid.count
        );

        const uint32_t nx = grid.nx;
        const uint32_t ny = grid.ny;
        const uint32_t nz = grid.nz;

        const uint32_t plane = nx * ny;

        const float sx = float(grid.dt / grid.dx);
        const float sy = float(grid.dt / grid.dy);
        const float sz = float(grid.dt / grid.dz);

        // Preserve the physical aspect ratio of the grid.
        // Scale the largest dimension to one world unit.

        const double lx = grid.nx * grid.dx;
        const double ly = grid.ny * grid.dy;
        const double lz = grid.nz * grid.dz;

        const double scale = std::max({lx, ly, lz});

        const auto extent = luisa::compute::make_float3(
            float(lx / scale),
            float(ly / scale),
            float(lz / scale)
        );

        // --------------------------------------------
        // Reconstruct centered electromagnetic fields.
        // --------------------------------------------

        luisa::compute::Kernel1D prepare_fields = [=](
            luisa::compute::BufferFloat ex, luisa::compute::BufferFloat ey, luisa::compute::BufferFloat ez,
            luisa::compute::BufferFloat hx, luisa::compute::BufferFloat hy, luisa::compute::BufferFloat hz,
            luisa::compute::BufferFloat rho,
            luisa::compute::Int4 box_lo,
            luisa::compute::Int4 box_hi,
            luisa::compute::Var<luisa::compute::Buffer<luisa::compute::float4>> output,
            luisa::compute::UInt mode, luisa::compute::UInt pml_cells)
        {
            luisa::compute::UInt i = luisa::compute::dispatch_id().x;

            luisa::compute::Float4 eps = box_epsilon(
                box_lo,
                box_hi,
                (i % nx).cast<int>(),
                ((i / nx) % ny).cast<int>(),
                (i / plane).cast<int>()
            );

            auto next_x = [&](luisa::compute::UInt j) -> luisa::compute::UInt
            {
                luisa::compute::UInt x = j % nx;
                return j - x + (x + 1u) % nx;
            };

            auto next_y = [&](luisa::compute::UInt j) -> luisa::compute::UInt
            {
                luisa::compute::UInt y = (j / nx) % ny;
                return j - y * nx + ((y + 1u) % ny) * nx;
            };

            auto next_z = [&](luisa::compute::UInt j) -> luisa::compute::UInt
            {
                luisa::compute::UInt z = j / plane;
                return j - z * plane + ((z + 1u) % nz) * plane;
            };

            luisa::compute::UInt xp = next_x(i);
            luisa::compute::UInt yp = next_y(i);
            luisa::compute::UInt zp = next_z(i);

            luisa::compute::UInt xyp = next_y(xp);
            luisa::compute::UInt xzp = next_z(xp);
            luisa::compute::UInt yzp = next_z(yp);

            // Electric field at the Yee cell center.

            luisa::compute::Float3 E = luisa::compute::make_float3(
                0.25f * (
                    ex->read(i) +
                    ex->read(yp) +
                    ex->read(zp) +
                    ex->read(yzp)
                ),

                0.25f * (
                    ey->read(i) +
                    ey->read(xp) +
                    ey->read(zp) +
                    ey->read(xzp)
                ),

                0.25f * (
                    ez->read(i) +
                    ez->read(xp) +
                    ez->read(yp) +
                    ez->read(xyp)
                )
            );

            // H currently resides at t - dt/2.
            //
            // Reconstruct H(t) using a half-step of
            // Maxwell-Faraday, without modifying H.

            auto magnetic_at = [&](luisa::compute::UInt j) -> luisa::compute::Float3
            {
                luisa::compute::UInt jx = next_x(j);
                luisa::compute::UInt jy = next_y(j);
                luisa::compute::UInt jz = next_z(j);

                luisa::compute::Float ex0 = ex->read(j);
                luisa::compute::Float ey0 = ey->read(j);
                luisa::compute::Float ez0 = ez->read(j);

                return luisa::compute::make_float3(
                    hx->read(j) + 0.5f * (
                        sz * (ey->read(jz) - ey0) -
                        sy * (ez->read(jy) - ez0)
                    ),

                    hy->read(j) + 0.5f * (
                        sx * (ez->read(jx) - ez0) -
                        sz * (ex->read(jz) - ex0)
                    ),

                    hz->read(j) + 0.5f * (
                        sy * (ex->read(jy) - ex0) -
                        sx * (ey->read(jx) - ey0)
                    )
                );
            };

            luisa::compute::Float3 h0 = magnetic_at(i);
            luisa::compute::Float3 hxp = magnetic_at(xp);
            luisa::compute::Float3 hyp = magnetic_at(yp);
            luisa::compute::Float3 hzp = magnetic_at(zp);

            luisa::compute::Float3 H =  luisa::compute::make_float3(
                0.5f * (h0.x + hxp.x),
                0.5f * (h0.y + hyp.y),
                0.5f * (h0.z + hzp.z)
            );

            luisa::compute::Float3 value = E;

            // Magnetic magnitude or direction.

            $if ((mode == 2u) | (mode == 5u))
            {
                value = H;
            };

            // Normalized electromagnetic energy density.

            $if (mode == 3u)
            {
                luisa::compute::Float epsilon = eps.w;
                luisa::compute::Float energy = 0.5f * (
                    epsilon * luisa::compute::dot(E, E) +
                    luisa::compute::dot(H, H)
                );
                value = luisa::compute::make_float3(energy, 0.f, 0.f);
            };

            // Normalized Poynting vector.

            $if (mode == 6u)
            {
                value = luisa::compute::cross(E, H);
            };
            
            $if (mode == 7u)
            {
                luisa::compute::UInt xyzp = next_z(xyp);

                luisa::compute::Float charge = 0.125f * (rho->read(i) 
                    + rho->read(xp) 
                    + rho->read(yp) 
                    + rho->read(zp) 
                    + rho->read(xyp) 
                    + rho->read(xzp) 
                    + rho->read(yzp) 
                    + rho->read(xyzp)
                );

                value = luisa::compute::make_float3(
                    charge, 0.f, 0.f
                );
            };
            
            luisa::compute::Float px = (i % nx).cast<float>() + 0.5f;
            luisa::compute::Float py = ((i / nx) % ny).cast<float>() + 0.5f;
            luisa::compute::Float pz = (i / plane).cast<float>() + 0.5f;

            luisa::compute::Float distance = luisa::compute::min(
                luisa::compute::min(px, float(nx) - px),
                luisa::compute::min(
                    luisa::compute::min(py, float(ny) - py),
                    luisa::compute::min(pz, float(nz) - pz)
                )
            );

            $if (mode == 8u)
            {
                luisa::compute::Float depth = 0.f;

                $if (pml_cells != 0u)
                {
                    depth = luisa::compute::clamp(
                        1.f - distance / pml_cells.cast<float>(),
                        0.f, 1.f
                    );
                };

                value = luisa::compute::make_float3(depth, 0.f, 0.f);
            }
            $else
            {
                $if (pml_cells != 0u) 
                {
                    $if (distance < pml_cells.cast<float>() + 1.f)
                    {
                        value = luisa::compute::make_float3(0.f);
                    };
                };
            };

            luisa::compute::Float geometry =
                luisa::compute::ite(eps.w > 1.f, 1.f, 0.f);

            output->write(i, luisa::compute::make_float4(value, geometry));
        };

        auto prepare_shader = device.compile(
            prepare_fields
        );

        // --------------------------------------------
        // Volumetric ray marching and slice rendering.
        // --------------------------------------------

        luisa::compute::Kernel2D render_volume = [=](
            luisa::compute::ImageFloat output,
            luisa::compute::Var<luisa::compute::Buffer<luisa::compute::float4>> field,
            luisa::compute::Float3 origin,
            luisa::compute::Float3 forward,
            luisa::compute::Float3 right,
            luisa::compute::Float3 up,
            luisa::compute::Float tan_fov,
            luisa::compute::UInt mode,
            luisa::compute::UInt slice_enabled,
            luisa::compute::UInt slice_axis,
            luisa::compute::Float slice_position,
            luisa::compute::UInt samples,
            luisa::compute::Float gain,
            luisa::compute::UInt show_geometry)
        {
            luisa::compute::set_block_size(8u, 8u, 1u);

            luisa::compute::UInt2 pixel = luisa::compute::dispatch_id().xy();

            const auto frame_size = luisa::compute::dispatch_size().xy();

            luisa::compute::Float frame_width = frame_size.x.cast<float>();
            luisa::compute::Float frame_height = frame_size.y.cast<float>();
            luisa::compute::Float aspect = frame_width / frame_height;

            luisa::compute::Float u =
                ((pixel.x.cast<float>() + 0.5f) /
                 frame_width * 2.0f - 1.0f)
                * aspect * tan_fov;

            luisa::compute::Float v =
                (1.0f -
                 (pixel.y.cast<float>() + 0.5f) /
                 frame_height * 2.0f)
                * tan_fov;

            luisa::compute::Float3 direction =
                luisa::compute::normalize(forward + right * u + up * v);

            // Periodic trilinear interpolation.
            //
            // The prepared values are located at cell
            // centers, hence the half-cell offset.

            auto sample = [&](luisa::compute::Float3 uv)
                -> luisa::compute::Float4
            {
                luisa::compute::Float3 q = luisa::compute::clamp(uv, 0.f, 1.f) *
                    luisa::compute::make_float3(
                        float(nx),
                        float(ny),
                        float(nz)
                    ) - 0.5f;

                luisa::compute::Float3 base = luisa::compute::floor(q);
                luisa::compute::Float3 t = q - base;

                luisa::compute::Int3 cell = luisa::compute::make_int3(base);

                luisa::compute::UInt x0 = (cell.x + int(nx)).cast<uint32_t>() % nx;
                luisa::compute::UInt y0 = (cell.y + int(ny)).cast<uint32_t>() % ny;
                luisa::compute::UInt z0 = (cell.z + int(nz)).cast<uint32_t>() % nz;

                luisa::compute::UInt x1 = (x0 + 1u) % nx;
                luisa::compute::UInt y1 = (y0 + 1u) % ny;
                luisa::compute::UInt z1 = (z0 + 1u) % nz;

                auto fetch = [&](luisa::compute::UInt x, luisa::compute::UInt y, luisa::compute::UInt z)
                        -> luisa::compute::Float4
                {
                    luisa::compute::UInt index = x + nx * (y + ny * z);
                    luisa::compute::Float4 value = field->read(index);

                    return value;
                };

                luisa::compute::Float4 a = luisa::compute::lerp(
                    fetch(x0, y0, z0),
                    fetch(x1, y0, z0),
                    t.x
                );

                luisa::compute::Float4 b = luisa::compute::lerp(
                    fetch(x0, y1, z0),
                    fetch(x1, y1, z0),
                    t.x
                );

                luisa::compute::Float4 c = luisa::compute::lerp(
                    fetch(x0, y0, z1),
                    fetch(x1, y0, z1),
                    t.x
                );

                luisa::compute::Float4 d = luisa::compute::lerp(
                    fetch(x0, y1, z1),
                    fetch(x1, y1, z1),
                    t.x
                );

                return luisa::compute::lerp(
                    luisa::compute::lerp(a, b, t.y),
                    luisa::compute::lerp(c, d, t.y),
                    t.z
                );
            };

            // Map the physical field to display colors.

            auto color_map = [&](luisa::compute::Float3 value) 
                -> luisa::compute::Float3
            {
                luisa::compute::Float magnitude = luisa::compute::length(value);

                luisa::compute::Float intensity =
                    luisa::compute::clamp(magnitude * gain, 0.f, 1.f);

                luisa::compute::Float3 cold = luisa::compute::make_float3(0.02f, 0.15f, 0.75f);
                luisa::compute::Float3 middle = luisa::compute::make_float3(0.05f, 0.85f, 1.0f);
                luisa::compute::Float3 hot = luisa::compute::make_float3(1.0f, 0.42f, 0.06f);

                luisa::compute::Float3 color = luisa::compute::lerp(
                    cold,
                    middle,
                    luisa::compute::clamp(intensity * 2.f, 0.f, 1.f)
                );

                color = luisa::compute::lerp(
                    color,
                    hot,
                    luisa::compute::clamp(intensity * 2.f - 1.f, 0.f, 1.f)
                );

                // Signed vector direction encoded as RGB.

                $if ((mode >= 4u) & (mode <= 6u))
                {
                    color = 0.5f + 0.5f * value /
                        luisa::compute::max(magnitude, 1e-6f);
                };

                $if (mode == 7u)
                {
                    color = luisa::compute::ite(
                        value.x >= 0.f,
                        luisa::compute::make_float3(1.f, 0.08f, 0.03f),
                        luisa::compute::make_float3(0.03f, 0.25f, 1.f)
                    );
                };

                $if (mode == 8u)
                {
                    color = luisa::compute::make_float3(
                        0.12f, 0.8f, 0.4f
                    );
                };

                return color;
            };

            // Ray-box intersection.

            auto safe_inverse = [](luisa::compute::Float d) -> luisa::compute::Float
            {
                luisa::compute::Float safe = luisa::compute::ite(
                    luisa::compute::abs(d) < 1e-6f,
                    luisa::compute::ite(d < 0.f, -1e-6f, 1e-6f),
                    d
                );

                return 1.0f / safe;
            };

            luisa::compute::Float3 inverse = luisa::compute::make_float3(
                safe_inverse(direction.x),
                safe_inverse(direction.y),
                safe_inverse(direction.z)
            );

            luisa::compute::Float3 box_min = luisa::compute::make_float3(0.f) - extent * 0.5f;
            luisa::compute::Float3 box_max = extent * 0.5f;

            luisa::compute::Float3 a = (box_min - origin) * inverse;
            luisa::compute::Float3 b = (box_max - origin) * inverse;

            luisa::compute::Float3 near_values = luisa::compute::min(a, b);
            luisa::compute::Float3 far_values = luisa::compute::max(a, b);

            luisa::compute::Float entry = luisa::compute::max(
                0.f,
                luisa::compute::max(
                    near_values.x,
                    luisa::compute::max(near_values.y, near_values.z)
                )
            );

            luisa::compute::Float exit = luisa::compute::min(
                far_values.x,
                luisa::compute::min(far_values.y, far_values.z)
            );

            luisa::compute::Float3 rgb = luisa::compute::make_float3(0.f);

            $if (exit > entry)
            {
                // ------------------------------
                // Cross-sectional visualization.
                // ------------------------------

                $if (slice_enabled != 0u)
                {
                    luisa::compute::Float axis_origin = origin.x;
                    luisa::compute::Float axis_direction = direction.x;
                    luisa::compute::Float axis_extent = extent.x;

                    $if (slice_axis == 1u)
                    {
                        axis_origin = origin.y;
                        axis_direction = direction.y;
                        axis_extent = extent.y;
                    }
                    $elif (slice_axis == 2u)
                    {
                        axis_origin = origin.z;
                        axis_direction = direction.z;
                        axis_extent = extent.z;
                    };

                    luisa::compute::Float slice_coordinate =
                        (slice_position - 0.5f) * axis_extent;

                    $if (luisa::compute::abs(axis_direction) > 1e-6f)
                    {
                        luisa::compute::Float t =
                            (slice_coordinate - axis_origin) / axis_direction;

                        $if ((t >= entry) & (t <= exit))
                        {
                            luisa::compute::Float3 p = origin + direction * t;
                            luisa::compute::Float3 uv = p / extent + 0.5f;
                            luisa::compute::Float4 data = sample(uv);
                            luisa::compute::Float3 value = data.xyz();

                            luisa::compute::Float intensity = luisa::compute::clamp(
                                luisa::compute::length(value) * gain,
                                0.f, 1.f
                            );

                            rgb = color_map(value) * intensity;

                            $if (show_geometry != 0u)
                            {
                                rgb = luisa::compute::lerp(
                                    rgb,
                                    luisa::compute::make_float3(0.65f, 0.75f, 0.85f),
                                    data.w * 0.2f
                                );
                            };
                        };
                    };
                }

                // ------------------------------
                // 3D volumetric visualization.
                // ------------------------------

                $else
                {
                    luisa::compute::Float step_size = (exit - entry) / samples.cast<float>();
                    luisa::compute::Float transmittance = 1.0f;

                    $for (s, samples)
                    {
                        luisa::compute::Float t = entry +
                            (s.cast<float>() + 0.5f) *
                            step_size;

                        luisa::compute::Float3 p = origin + direction * t;
                        luisa::compute::Float3 uv = p / extent + 0.5f;
                        luisa::compute::Float4 data = sample(uv);
                        luisa::compute::Float3 value = data.xyz();
                        luisa::compute::Float intensity = luisa::compute::clamp(
                            luisa::compute::length(value) * gain,
                            0.f,
                            1.f
                        );

                        // Nonlinear transfer function
                        // emphasizes stronger fields.

                        luisa::compute::Float density = intensity * intensity * 12.f;

                        $if (mode == 7u) 
                        { 
                            density = intensity * 40.f; 
                        };

                        $if (mode == 8u)
                        {
                            density = intensity * 3.f;
                        };

                        luisa::compute::Float3 color = color_map(value);

                        $if (show_geometry != 0u)
                        {
                            luisa::compute::Float geometry_density = data.w * 1.5f;

                            luisa::compute::Float3 geometry_color =
                                luisa::compute::make_float3(0.65f, 0.75f, 0.85f);

                            color = (
                                color * density +
                                geometry_color * geometry_density
                            ) / luisa::compute::max(
                                density + geometry_density,
                                1e-6f
                            );

                            density += geometry_density;
                        };

                        luisa::compute::Float opacity = 1.f - exp(-density * step_size);
                        
                        rgb += transmittance * opacity * color;

                        transmittance *= 1.f - opacity;

                        $if (transmittance < 0.01f)
                        {
                            $break;
                        };
                    };
                };
            };

            output.write(
                pixel,
                luisa::compute::make_float4(
                    luisa::compute::clamp(rgb, 0.f, 1.f),
                    1.0f
                )
            );
        };

        auto render_shader = device.compile(
            render_volume
        );

        // --------------------------------------------
        // Application state and input.
        // --------------------------------------------

        Camera camera;
        DebugState state;

        
        auto restart_source = [&]()
        {
            if ((state.cpml || state.box_enabled) && state.source.kind == SourceKind::None)
            {
                state.source.kind = SourceKind::Pulse;
                state.mode = 1u;
            }

            const CPMLConfig config{
                state.cpml ? state.pml_cells : 0u, 7u
            };

            Source src = state.source;
            src.support_margin = state.cpml ? state.pml_cells + 2u : 0u;

            if (state.cpml)
            {
                auto limit = [&](double position, uint32_t n)
                {
                    const double margin = double(state.pml_cells + 6u) / n;
                    return std::clamp(
                        position,
                        margin,
                        1.0 - margin
                    );
                };

                src.x = limit(src.x, grid.nx);
                src.y = limit(src.y, grid.ny);
                src.z = limit(src.z, grid.nz);

                state.source = src;
            }

            if (src.kind == SourceKind::None)
            {
                simulation.reset(stream, initial);
            }
            else
            {
                simulation.reset(
                    stream,
                    convert<float>(
                        source_initial(grid, src)
                    ),
                    src,
                    config,
                    state.box_enabled
                );
            }
        };


        using Clock = std::chrono::steady_clock;

        auto previous = Clock::now();
        auto report = previous;

        uint32_t frames = 0;

        while (!window.should_close())
        {
            window.prepare_frame();

            if (window.should_close())
            {
                window.render_frame();
                break;
            }

            const auto now = Clock::now();

            const float frame_dt = std::clamp(
                std::chrono::duration<float>(now - previous).count(),
                0.0f, 0.1f
            );

            previous = now;

            const auto &usage = usage_sampler.sample(
                simulation.memory_bytes() +
                volume.size() * sizeof(luisa::compute::float4)
            );

            debug_panels(state, camera, grid, simulation.ticks, usage);

            if (state.quit)
                window.set_should_close();

            const auto &io = ImGui::GetIO();

            if (!io.WantCaptureKeyboard &&
                ImGui::IsKeyPressed(ImGuiKey_Space, false))
            {
                state.paused = !state.paused;
            }

            if (ImGui::IsMousePosValid(&io.MousePos))
            {
                camera.mouse(
                    luisa::make_float2(io.MousePos.x, io.MousePos.y),
                    !io.WantCaptureMouse &&
                    ImGui::IsMouseDown(ImGuiMouseButton_Right)
                );
            }
            else
            {
                camera.mouse_initialized = false;
            }

            if (!io.WantCaptureKeyboard && !io.WantCaptureMouse)
                camera.update(frame_dt);

            if (state.reset)
            {
                restart_source();
                state.reset = false;
            }

            if (!state.paused)
            {
                simulation.step(stream, state.steps_per_frame);
            }
            else if (state.single_step)
            {
                simulation.step(stream, 1);
            }

            state.single_step = false;

            stream << prepare_shader(
                simulation.ex,
                simulation.ey,
                simulation.ez,
                simulation.hx,
                simulation.hy,
                simulation.hz,
                simulation.rho,
                simulation.box.lo,
                simulation.box.hi,
                volume,
                state.mode,
                simulation.cpml_cells()
            ).dispatch(grid.count);

            const float tan_fov = std::tan(
                camera.fov * float(std::numbers::pi) / 360.0f
            );

            auto &image = window.framebuffer();

            if (image)
            {
                stream << render_shader(
                    image,
                    volume,
                    camera.position,
                    camera.forward(),
                    camera.right(),
                    camera.up(),
                    tan_fov,
                    state.mode,
                    uint32_t(state.slice_enabled),
                    state.slice_axis,
                    state.slice_position,
                    state.samples,
                    state.gain,
                    uint32_t(state.show_geometry)
                ).dispatch(image.size());
            }

            window.render_frame();
            stream << luisa::compute::synchronize();

            ++frames;

            const auto frame_end = Clock::now();
            const float elapsed = std::chrono::duration<float>(frame_end - report).count();

            if (elapsed >= 1.0f)
            {
                state.fps = float(frames) / elapsed;
                state.frame_ms = 1000.f * elapsed / float(frames);
                frames = 0;
                report = frame_end;
            }
        }

        stream << luisa::compute::synchronize();

        return 0;
    }
}

