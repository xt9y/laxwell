#pragma once

#include "maxgpu.hpp"
#include "camera.hpp"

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
        luisa::compute::Device device = context.create_device("vk");
        luisa::compute::Stream stream = device.create_stream(luisa::compute::StreamTag::GRAPHICS);

        luisa::compute::Window window{
            "Laxwell Euqengine",
            resolution,
            false
        };

        auto swapchain = device.create_swapchain(
            stream,
            luisa::compute::SwapchainOption{
                .display = window.native_display(),
                .window = window.native_handle(),
                .size = resolution,
                .wants_hdr = false,
                .wants_vsync = true,
                .back_buffer_count = 2
            }
        );

        auto image = device.create_image<float>(
            swapchain.backend_storage(),
            resolution
        );

        Simulation simulation(device, grid);
        simulation.reset(stream, initial);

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
            luisa::compute::Var<luisa::compute::Buffer<luisa::compute::float4>> output,
            luisa::compute::UInt mode)
        {
            luisa::compute::UInt i = luisa::compute::dispatch_id().x;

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
                luisa::compute::Float energy = 0.5f * (dot(E, E) + dot(H, H));
                value = luisa::compute::make_float3(energy, 0.f, 0.f);
            };

            // Normalized Poynting vector.

            $if (mode == 6u)
            {
                value = cross(E, H);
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

            output->write(i, luisa::compute::make_float4(value, 0.0f));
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
            luisa::compute::Float slice_position,
            luisa::compute::Float gain)
        {
            luisa::compute::set_block_size(8u, 8u, 1u);

            luisa::compute::UInt2 pixel = luisa::compute::dispatch_id().xy();

            const float aspect = float(width) / float(height);

            luisa::compute::Float u =
                ((pixel.x.cast<float>() + 0.5f) /
                 float(width) * 2.0f - 1.0f)
                * aspect * tan_fov;

            luisa::compute::Float v =
                (1.0f -
                 (pixel.y.cast<float>() + 0.5f) /
                 float(height) * 2.0f)
                * tan_fov;

            luisa::compute::Float3 direction = normalize(forward + right * u + up * v);

            // Periodic trilinear interpolation.
            //
            // The prepared values are located at cell
            // centers, hence the half-cell offset.

            auto sample = [&](luisa::compute::Float3 uv) -> luisa::compute::Float3
            {
                luisa::compute::Float3 q = clamp(uv, 0.f, 1.f) *
                    luisa::compute::make_float3(
                        float(nx),
                        float(ny),
                        float(nz)
                    ) - 0.5f;

                luisa::compute::Float3 base = floor(q);
                luisa::compute::Float3 t = q - base;

                luisa::compute::Int3 cell = luisa::compute::make_int3(base);

                luisa::compute::UInt x0 = (cell.x + int(nx)).cast<uint32_t>() % nx;
                luisa::compute::UInt y0 = (cell.y + int(ny)).cast<uint32_t>() % ny;
                luisa::compute::UInt z0 = (cell.z + int(nz)).cast<uint32_t>() % nz;

                luisa::compute::UInt x1 = (x0 + 1u) % nx;
                luisa::compute::UInt y1 = (y0 + 1u) % ny;
                luisa::compute::UInt z1 = (z0 + 1u) % nz;

                auto fetch = [&](luisa::compute::UInt x, luisa::compute::UInt y, luisa::compute::UInt z) 
                        -> luisa::compute::Float3
                {
                    luisa::compute::UInt index = x + nx * (y + ny * z);
                    luisa::compute::Float4 value = field->read(index);

                    return value.xyz();
                };

                luisa::compute::Float3 a = lerp(
                    fetch(x0, y0, z0),
                    fetch(x1, y0, z0),
                    t.x
                );

                luisa::compute::Float3 b = lerp(
                    fetch(x0, y1, z0),
                    fetch(x1, y1, z0),
                    t.x
                );

                luisa::compute::Float3 c = lerp(
                    fetch(x0, y0, z1),
                    fetch(x1, y0, z1),
                    t.x
                );

                luisa::compute::Float3 d = lerp(
                    fetch(x0, y1, z1),
                    fetch(x1, y1, z1),
                    t.x
                );

                return lerp(
                    lerp(a, b, t.y),
                    lerp(c, d, t.y),
                    t.z
                );
            };

            // Map the physical field to display colors.

            auto color_map = [&](luisa::compute::Float3 value) 
                -> luisa::compute::Float3
            {
                luisa::compute::Float magnitude = length(value);

                luisa::compute::Float intensity = clamp(magnitude * gain, 0.f, 1.f);

                luisa::compute::Float3 cold = luisa::compute::make_float3(0.02f, 0.15f, 0.75f);
                luisa::compute::Float3 middle = luisa::compute::make_float3(0.05f, 0.85f, 1.0f);
                luisa::compute::Float3 hot = luisa::compute::make_float3(1.0f, 0.42f, 0.06f);

                luisa::compute::Float3 color = lerp(
                    cold,
                    middle,
                    clamp(intensity * 2.f, 0.f, 1.f)
                );

                color = lerp(
                    color,
                    hot,
                    clamp(intensity * 2.f - 1.f, 0.f, 1.f)
                );

                // Signed vector direction encoded as RGB.

                $if (mode >= 4u)
                {
                    color = 0.5f + 0.5f * value / max(magnitude, 1e-6f);
                };

                $if (mode == 7u)
                {
                    color = luisa::compute::ite(
                        value.x >= 0.f,
                        luisa::compute::make_float3(1.f, 0.08f, 0.03f),
                        luisa::compute::make_float3(0.03f, 0.25f, 1.f)
                    );
                };

                return color;
            };

            // Ray-box intersection.

            auto safe_inverse = [](luisa::compute::Float d) -> luisa::compute::Float
            {
                luisa::compute::Float safe = ite(
                    abs(d) < 1e-6f,
                    ite(d < 0.f, -1e-6f, 1e-6f),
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

            luisa::compute::Float3 near_values = min(a, b);
            luisa::compute::Float3 far_values = max(a, b);

            luisa::compute::Float entry = max(
                0.f,
                max(
                    near_values.x,
                    max(near_values.y, near_values.z)
                )
            );

            luisa::compute::Float exit = min(
                far_values.x,
                min(far_values.y, far_values.z)
            );

            luisa::compute::Float3 rgb = luisa::compute::make_float3(0.f);

            $if (exit > entry)
            {
                // ------------------------------
                // Cross-sectional visualization.
                // ------------------------------

                $if (slice_enabled != 0u)
                {
                    luisa::compute::Float slice_z = (slice_position - 0.5f) * extent.z;

                    $if (abs(direction.z) > 1e-6f)
                    {
                        luisa::compute::Float t = (slice_z - origin.z) / direction.z;

                        $if ((t >= entry) & (t <= exit))
                        {
                            luisa::compute::Float3 p = origin + direction * t;
                            luisa::compute::Float3 uv = p / extent + 0.5f;
                            luisa::compute::Float3 value = sample(uv);

                            luisa::compute::Float intensity = clamp(
                                length(value) * gain,
                                0.f, 1.f
                            );

                            rgb = color_map(value) * intensity;
                        };
                    };
                }

                // ------------------------------
                // 3D volumetric visualization.
                // ------------------------------

                $else
                {
                    constexpr uint32_t samples = 96u;

                    luisa::compute::Float step_size = (exit - entry) / float(samples);
                    luisa::compute::Float transmittance = 1.0f;

                    $for (s, samples)
                    {
                        luisa::compute::Float t = entry +
                            (s.cast<float>() + 0.5f) *
                            step_size;

                        luisa::compute::Float3 p = origin + direction * t;
                        luisa::compute::Float3 uv = p / extent + 0.5f;
                        luisa::compute::Float3 value = sample(uv);
                        luisa::compute::Float intensity = clamp(length(value) * gain, 0.f, 1.f);

                        // Nonlinear transfer function
                        // emphasizes stronger fields.

                        luisa::compute::Float density = intensity * intensity * 12.f;

                        $if (mode == 7u) 
                        { 
                            density = intensity * 40.f; 
                        };

                        luisa::compute::Float opacity = 1.f - exp(-density * step_size);
                        
                        rgb += transmittance * opacity * color_map(value);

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
                    clamp(rgb, 0.f, 1.f),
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

        bool paused = false;
        bool slice_enabled = false;
        bool single_step = false;

        uint32_t mode = 1;
        uint32_t steps_per_frame = 1;

        float slice_position = 0.5f;
        float gain = 3.0f;

        Source active_source;

        auto restart_source = [&]()
        {
            if (active_source.kind == SourceKind::None)
            {
                simulation.reset(stream, initial);
            }
            else
            {
                simulation.reset(
                    stream,
                    convert<float>(
                        source_initial(grid, active_source)
                    ),
                    active_source
                );
            }

            std::printf(
                "Source: %s | Amplitude: %.3f | "
                "Frequency parameter: %.3f | "
                "Position: %.2f %.2f %.2f\n",
                source_name(active_source.kind),
                active_source.amplitude,
                active_source.frequency,
                active_source.x,
                active_source.y,
                active_source.z
            );
        };

        const char *mode_names[] = {
            "",
            "Electric magnitude",
            "Magnetic magnitude",
            "Energy density",
            "Electric direction",
            "Magnetic direction",
            "Poynting vector",
            "Charge density"
        };

        window.set_cursor_position_callback(
            [&](luisa::compute::float2 position)
            {
                camera.mouse(
                    position,
                    camera.mouse_look ||
                    window.is_mouse_button_down(
                        luisa::compute::MOUSE_BUTTON_RIGHT
                    )
                );
            }
        );

        window.set_scroll_callback(
            [&](luisa::compute::float2 delta)
            {
                gain = std::clamp(gain * std::exp(delta.y * 0.15f), 0.1f, 100.0f);
            }
        );

        window.set_key_callback(
            [&](luisa::compute::Key key, luisa::compute::KeyModifiers, luisa::compute::Action action)
            {
                if (action != luisa::compute::ACTION_PRESSED) return;
                if (key == luisa::compute::KEY_ESCAPE) window.set_should_close();
                if (key == luisa::compute::KEY_SPACE) paused = !paused;
                if (key == luisa::compute::KEY_R) restart_source();
                if (key == luisa::compute::KEY_T) camera = Camera{};
                
                if (key >= luisa::compute::KEY_1 && key <= luisa::compute::KEY_7)
                {
                    mode = uint32_t(key - luisa::compute::KEY_1 + 1);
                }

                if (key >= luisa::compute::KEY_F1 && key <= luisa::compute::KEY_F5)
                {
                    active_source.kind = static_cast<SourceKind>(key - luisa::compute::KEY_F1);

                    switch (active_source.kind)
                    {
                        case SourceKind::None:          mode = 1; break;
                        case SourceKind::Dipole:        mode = 1; break;
                        case SourceKind::Pulse:         mode = 1; break;
                        case SourceKind::Loop:          mode = 2; break;
                        case SourceKind::Electrostatic: mode = 7; break;
                    }
        
                    restart_source();
                }
            }
        );

        // --------------------------------------------
        // Real-time GPU simulation and rendering loop.
        // --------------------------------------------

        using Clock = std::chrono::steady_clock;

        auto previous = Clock::now();
        auto report = previous;

        uint32_t frames = 0;

        while (!window.should_close())
        {
            window.poll_events();

            if (window.should_close()) 
            {
                break;
            }

            const auto now = Clock::now();

            const float frame_dt = std::clamp(
                std::chrono::duration<float>(
                    now - previous
                ).count(),
                0.0f, 0.1f
            );

            previous = now;

            camera.update(window, frame_dt);

            if (!paused)
            {
                simulation.step(stream, steps_per_frame);
            }
            else if (single_step)
            {
                simulation.step(stream, 1);
            }

            single_step = false;

            // Prepare the selected physical quantity.

            stream << prepare_shader(
                simulation.ex,
                simulation.ey,
                simulation.ez,
                simulation.hx,
                simulation.hy,
                simulation.hz,
                simulation.rho,
                volume,
                mode
            ).dispatch(grid.count);

            const float tan_fov = std::tan(
                camera.fov *
                float(std::numbers::pi) / 360.0f
            );

            // Render directly into the swapchain-compatible
            // image, without downloading simulation fields.

            stream << render_shader(
                image,
                volume,
                camera.position,
                camera.forward(),
                camera.right(),
                camera.up(),
                tan_fov,
                mode,
                uint32_t(slice_enabled),
                slice_position,
                gain
            ).dispatch(resolution);

            stream << swapchain.present(image)
                   << luisa::compute::synchronize();

            ++frames;

            const float elapsed = std::chrono::duration<float>(Clock::now() - report).count();

            if (elapsed >= 1.0f)
            {
                std::printf(
                    "FPS: %.1f | Steps: %llu | "
                    "Steps/frame: %u | Mode: %s\n",
                    float(frames) / elapsed,
                    static_cast<unsigned long long>(
                        simulation.ticks
                    ),
                    steps_per_frame,
                    mode_names[mode]
                );

                frames = 0;
                report = Clock::now();
            }
        }

        stream << luisa::compute::synchronize();

        return 0;
    }
}

