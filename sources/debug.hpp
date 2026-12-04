#pragma once

#include "camera.hpp"
#include "source.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <vector>

// The same Nuklear revision and font setup used by Untitled.
// Laxwell has one C++ translation unit, so implementation is included once.
#define NK_INCLUDE_FIXED_TYPES
#define NK_INCLUDE_STANDARD_IO
#define NK_INCLUDE_STANDARD_VARARGS
#define NK_INCLUDE_DEFAULT_ALLOCATOR
#define NK_INCLUDE_VERTEX_BUFFER_OUTPUT
#define NK_INCLUDE_FONT_BAKING
#define NK_INCLUDE_DEFAULT_FONT
#define NK_UINT_DRAW_INDEX
#define NK_IMPLEMENTATION
#include "../third-party/nuklear/nuklear.h"

namespace maxwell
{
    struct DebugState
    {
        Source source;
        
        uint32_t mode = 1;
        uint32_t steps_per_frame = 1;
        uint32_t samples = 96;
        uint32_t pml_cells = 12;    

        bool cpml = false;
        bool paused = false;
        bool single_step = false;
        bool reset = false;
        bool quit = false;
        bool slice_enabled = false;

        float slice_position = 0.5f;
        float gain = 3.0f;
        float fps = 0.0f;
        float frame_ms = 0.0f;
    };

    class DebugUI
    {
        using Float4Buffer = luisa::compute::Buffer<luisa::float4>;
        using UIntBuffer = luisa::compute::Buffer<uint32_t>;
        using FloatBuffer = luisa::compute::Buffer<float>;
        using DrawShader = luisa::compute::Shader2D<
            luisa::compute::Image<float>,
            Float4Buffer, UIntBuffer, UIntBuffer, FloatBuffer>;

        struct Vertex
        {
            float position[2];
            float uv[2];
            unsigned char color[4];
        };

        struct TileBounds
        {
            uint32_t x0, y0, x1, y1;
        };

        static constexpr uint32_t tile_size = 16;

        luisa::compute::Device &device;
        const uint32_t width, height, tiles_x, tiles_y;

        struct nk_context ctx{};
        struct nk_font_atlas atlas{};
        struct nk_draw_null_texture null_texture{};
        struct nk_buffer commands{}, vertices{}, elements{};

        FloatBuffer font;
        Float4Buffer triangles;
        UIntBuffer offsets, indices;
        DrawShader shader;

        std::vector<luisa::float4> cpu_triangles;
        std::vector<TileBounds> bounds;
        std::vector<uint32_t> cpu_offsets, cpu_indices, cursors;

        luisa::float2 mouse_position = luisa::make_float2(0.f);
        bool pointer_captured = false;

        template<typename T>
        void reserve(luisa::compute::Buffer<T> &buffer, size_t count)
        {
            if (!buffer || buffer.size() < count)
            {
                buffer = device.create_buffer<T>(
                    std::max<size_t>(count, 2 * (buffer ? buffer.size() : 256))
                );
            }
        }

        static luisa::float4 vertex_position(const Vertex &v)
        {
            return luisa::make_float4(
                v.position[0], v.position[1], v.uv[0], v.uv[1]
            );
        }

        static luisa::float4 vertex_color(const Vertex &v)
        {
            return luisa::make_float4(
                v.color[0] / 255.f, v.color[1] / 255.f,
                v.color[2] / 255.f, v.color[3] / 255.f
            );
        }

        void append_triangle(Vertex a, Vertex b, Vertex c, struct nk_rect rect)
        {
            const float area =
                (b.position[0] - a.position[0]) * (c.position[1] - a.position[1]) -
                (b.position[1] - a.position[1]) * (c.position[0] - a.position[0]);

            if (std::abs(area) < 1e-8f) return;
            if (area < 0.f) std::swap(b, c);

            const float left = std::clamp(rect.x, 0.f, float(width));
            const float top = std::clamp(rect.y, 0.f, float(height));
            const float right = std::clamp(rect.x + rect.w, 0.f, float(width));
            const float bottom = std::clamp(rect.y + rect.h, 0.f, float(height));

            const float x0 = std::max(left, std::min({a.position[0], b.position[0], c.position[0]}));
            const float y0 = std::max(top, std::min({a.position[1], b.position[1], c.position[1]}));
            const float x1 = std::min(right, std::max({a.position[0], b.position[0], c.position[0]}));
            const float y1 = std::min(bottom, std::max({a.position[1], b.position[1], c.position[1]}));

            if (x1 <= x0 || y1 <= y0) return;

            bounds.push_back({
                uint32_t(std::floor(x0)) / tile_size,
                uint32_t(std::floor(y0)) / tile_size,
                std::min(tiles_x - 1, uint32_t(std::ceil(x1) - 1.f) / tile_size),
                std::min(tiles_y - 1, uint32_t(std::ceil(y1) - 1.f) / tile_size)
            });

            cpu_triangles.push_back(vertex_position(a));
            cpu_triangles.push_back(vertex_position(b));
            cpu_triangles.push_back(vertex_position(c));
            cpu_triangles.push_back(vertex_color(a));
            cpu_triangles.push_back(vertex_color(b));
            cpu_triangles.push_back(vertex_color(c));
            cpu_triangles.push_back(luisa::make_float4(left, top, right, bottom));
        }

        void bin_triangles()
        {
            const uint32_t tile_count = tiles_x * tiles_y;
            cpu_offsets.assign(tile_count + 1, 0u);

            auto visit = [&](const TileBounds &b, auto &&fn)
            {
                for (uint32_t y = b.y0; y <= b.y1; ++y)
                for (uint32_t x = b.x0; x <= b.x1; ++x)
                    fn(x + y * tiles_x);
            };

            for (const auto &b : bounds)
                visit(b, [&](uint32_t tile) { ++cpu_offsets[tile + 1]; });

            for (uint32_t i = 1; i <= tile_count; ++i)
                cpu_offsets[i] += cpu_offsets[i - 1];

            cpu_indices.resize(cpu_offsets.back());
            cursors = cpu_offsets;

            // Preserve draw order within every tile.
            for (uint32_t i = 0; i < bounds.size(); ++i)
                visit(bounds[i], [&](uint32_t tile)
                {
                    cpu_indices[cursors[tile]++] = i;
                });
        }

        void style()
        {
            ctx.style.window.fixed_background = nk_style_item_color(nk_rgba(30, 30, 30, 90));
            ctx.style.window.border_color = nk_rgba(60, 60, 60, 150);
            ctx.style.window.padding = nk_vec2(10, 10);
            ctx.style.window.border = 1;
            ctx.style.text.color = nk_rgba(255, 255, 255, 255);
        }

        void property(const char *name, double &value, float min, float max, float step)
        {
            value = nk_propertyf(&ctx, name, min, float(value), max, step, step);
        }

    public:

        DebugUI(luisa::compute::Device &d, luisa::compute::Stream &stream,
                uint32_t w, uint32_t h)
            : device(d), width(w), height(h),
              tiles_x((w + tile_size - 1) / tile_size),
              tiles_y((h + tile_size - 1) / tile_size)
        {
            using namespace luisa;
            using namespace luisa::compute;

            nk_font_atlas_init_default(&atlas);
            nk_font_atlas_begin(&atlas);

            auto *default_font = nk_font_atlas_add_default(&atlas, 13.f, nullptr);

            int fw = 0, fh = 0;
            const auto *pixels = static_cast<const unsigned char *>(
                nk_font_atlas_bake(&atlas, &fw, &fh, NK_FONT_ATLAS_ALPHA8)
            );

            if (!default_font || !pixels || fw <= 0 || fh <= 0)
            {
                nk_font_atlas_clear(&atlas);
                throw std::runtime_error("Nuklear font atlas creation failed");
            }

            std::vector<float> alpha(size_t(fw) * size_t(fh));

            for (size_t i = 0; i < alpha.size(); ++i)
                alpha[i] = pixels[i] / 255.f;

            font = device.create_buffer<float>(alpha.size());
            stream << font.copy_from(alpha.data()) << synchronize();

            nk_font_atlas_end(&atlas, nk_handle_id(1), &null_texture);

            if (!nk_init_default(&ctx, &default_font->handle))
            {
                nk_font_atlas_clear(&atlas);
                throw std::runtime_error("Nuklear initialization failed");
            }

            nk_buffer_init_default(&commands);
            nk_buffer_init_default(&vertices);
            nk_buffer_init_default(&elements);

            style();

            const uint32_t aw = uint32_t(fw);
            const uint32_t ah = uint32_t(fh);
            const uint32_t tx = tiles_x;

            Kernel2D raster = [=](
                ImageFloat image,
                BufferFloat4 triangles,
                BufferUInt offsets,
                BufferUInt indices,
                BufferFloat font)
            {
                set_block_size(16u, 16u, 1u);

                UInt2 pixel = dispatch_id().xy();
                UInt2 tile = pixel / 16u;
                UInt i = tile.x + tile.y * tx;

                UInt begin = offsets->read(i);
                UInt end = offsets->read(i + 1u);

                $if (begin == end) { $return(); };

                Float2 q = make_float2(pixel) + 0.5f;

                // Use canonical edge orientation for watertight shared edges.
                auto edge = [](Float2 a, Float2 b, Float2 q, Float &out)
                {
                    Bool ordered = (a.y < b.y) | ((a.y == b.y) & (a.x < b.x));
                    Float2 lo = select(b, a, ordered);
                    Float2 hi = select(a, b, ordered);
                    Float raw = (hi.x - lo.x) * (q.y - lo.y) -
                                (hi.y - lo.y) * (q.x - lo.x);
                    out = select(-raw, raw, ordered);
                    Bool top_left = (b.y < a.y) | ((b.y == a.y) & (b.x > a.x));
                    return select(out > 0.f, out >= 0.f, top_left);
                };

                auto sample_font = [&](Float2 uv) -> Float
                {
                    Float x = clamp(uv.x * float(aw) - 0.5f, 0.f, float(aw - 1u));
                    Float y = clamp(uv.y * float(ah) - 0.5f, 0.f, float(ah - 1u));

                    UInt x0 = x.cast<uint32_t>();
                    UInt y0 = y.cast<uint32_t>();
                    UInt x1 = min(x0 + 1u, aw - 1u);
                    UInt y1 = min(y0 + 1u, ah - 1u);

                    Float fx = x - x0.cast<float>();
                    Float fy = y - y0.cast<float>();

                    Float a = lerp(font->read(x0 + y0 * aw), font->read(x1 + y0 * aw), fx);
                    Float b = lerp(font->read(x0 + y1 * aw), font->read(x1 + y1 * aw), fx);

                    return lerp(a, b, fy);
                };

                Float3 rgb = make_float3(0.f);
                Float transmittance = 1.f;

                // Composite back-to-front draw order in reverse, so opaque
                // foreground widgets can terminate the pixel loop early.
                $while ((end > begin) & (transmittance > 0.001f))
                {
                    end -= 1u;
                    UInt base = indices->read(end) * 7u;
                    Float4 clip = triangles->read(base + 6u);

                    $if (all(q >= clip.xy()) & all(q < clip.zw()))
                    {
                        Float4 a = triangles->read(base);
                        Float4 b = triangles->read(base + 1u);
                        Float4 c = triangles->read(base + 2u);

                        Float ea = 0.f;
                        Float eb = 0.f;
                        Float ec = 0.f;

                        Bool inside = edge(b.xy(), c.xy(), q, ea) &
                                      edge(c.xy(), a.xy(), q, eb) &
                                      edge(a.xy(), b.xy(), q, ec);

                        $if (inside)
                        {
                            Float inv_area = 1.f / max(ea + eb + ec, 1e-20f);
                            Float wa = ea * inv_area;
                            Float wb = eb * inv_area;
                            Float wc = ec * inv_area;

                            Float2 uv = wa * a.zw() + wb * b.zw() + wc * c.zw();

                            Float4 color =
                                wa * triangles->read(base + 3u) +
                                wb * triangles->read(base + 4u) +
                                wc * triangles->read(base + 5u);

                            Float alpha = clamp(color.w * sample_font(uv), 0.f, 1.f);

                            rgb += transmittance * alpha * color.xyz();
                            transmittance *= 1.f - alpha;
                        };
                    };
                };

                Float3 background = image.read(pixel).xyz();
                image.write(pixel, make_float4(rgb + transmittance * background, 1.f));
            };

            shader = device.compile(raster);
        }

        DebugUI(const DebugUI &) = delete;
        DebugUI &operator=(const DebugUI &) = delete;

        ~DebugUI()
        {
            nk_buffer_free(&commands);
            nk_buffer_free(&vertices);
            nk_buffer_free(&elements);
            nk_free(&ctx);
            nk_font_atlas_clear(&atlas);
        }

        void input_begin() { nk_input_begin(&ctx); }
        void input_end() { nk_input_end(&ctx); }

        void motion(luisa::float2 p)
        {
            mouse_position = p;
            nk_input_motion(&ctx, int(p.x), int(p.y));
        }

        void button(luisa::compute::MouseButton button, luisa::compute::Action action,
                    luisa::float2 p)
        {
            using namespace luisa::compute;

            motion(p);

            enum nk_buttons mapped;

            switch (button)
            {
                case MOUSE_BUTTON_LEFT: mapped = NK_BUTTON_LEFT; break;
                case MOUSE_BUTTON_RIGHT: mapped = NK_BUTTON_RIGHT; break;
                case MOUSE_BUTTON_MIDDLE: mapped = NK_BUTTON_MIDDLE; break;
                default: return;
            }

            const bool down = action != ACTION_RELEASED;

            if (mapped == NK_BUTTON_LEFT)
            {
                if (down)
                    pointer_captured = nk_window_is_any_hovered(&ctx);
                else
                    pointer_captured = false;
            }

            nk_input_button(&ctx, mapped, int(p.x), int(p.y), down);
        }

        void scroll(luisa::float2 delta)
        {
            nk_input_scroll(&ctx, nk_vec2(delta.x, delta.y));
        }

        // Numeric text editing only; these are not application shortcuts.
        void key(luisa::compute::Key key, luisa::compute::Action action)
        {
            using namespace luisa::compute;

            enum nk_keys mapped = NK_KEY_NONE;

            switch (key)
            {
                case KEY_BACKSPACE: mapped = NK_KEY_BACKSPACE; break;
                case KEY_DELETE: mapped = NK_KEY_DEL; break;
                case KEY_ENTER:
                case KEY_KP_ENTER: mapped = NK_KEY_ENTER; break;
                case KEY_LEFT: mapped = NK_KEY_LEFT; break;
                case KEY_RIGHT: mapped = NK_KEY_RIGHT; break;
                case KEY_HOME: mapped = NK_KEY_TEXT_LINE_START; break;
                case KEY_END: mapped = NK_KEY_TEXT_LINE_END; break;
                default: break;
            }

            if (mapped != NK_KEY_NONE) nk_input_key(&ctx, mapped, action != ACTION_RELEASED);

            if (action == ACTION_RELEASED) return;

            if (key >= KEY_0 && key <= KEY_9) nk_input_unicode(&ctx, nk_rune('0' + key - KEY_0));
            if (key >= KEY_KP_0 && key <= KEY_KP_9) nk_input_unicode(&ctx, nk_rune('0' + key - KEY_KP_0));
            if (key == KEY_MINUS || key == KEY_KP_SUBTRACT) nk_input_unicode(&ctx, '-');
            if (key == KEY_PERIOD || key == KEY_KP_DECIMAL) nk_input_unicode(&ctx, '.');
        }

        bool pointer_blocked() const
        {
            return pointer_captured || nk_item_is_any_active(&ctx);
        }

        luisa::float2 mouse() const { return mouse_position; }

        void panels(DebugState &state, Camera &camera, const Grid &grid, uint64_t ticks)
        {
            constexpr nk_flags flags =
                NK_WINDOW_TITLE | NK_WINDOW_BORDER | NK_WINDOW_MOVABLE |
                NK_WINDOW_MINIMIZABLE | NK_WINDOW_SCROLL_AUTO_HIDE;

            const char *sources[] = {
                "Standing waves", "Electric dipole", "Gaussian pulse",
                "Current loop", "Electrostatic"
            };

            const char *views[] = {
                "Electric magnitude", "Magnetic magnitude", "Energy density",
                "Electric direction", "Magnetic direction", "Poynting vector",
                "Charge density", "CPML layer"
            };

            if (nk_begin(&ctx, "Simulation", nk_rect(20, 20, 310, 420), flags))
            {
                nk_layout_row_dynamic(&ctx, 20, 1);
                nk_label(&ctx, "Source", NK_TEXT_LEFT);

                int selected = nk_combo(&ctx, sources, 5, int(state.source.kind),
                                        20, nk_vec2(280, 130));

                if (selected != int(state.source.kind))
                {
                    state.source.kind = static_cast<SourceKind>(selected);
                    if (state.source.kind == SourceKind::None) state.cpml = false;
                    state.mode = state.source.kind == SourceKind::Loop ? 2u :
                        state.source.kind == SourceKind::Electrostatic ? 7u : 1u;
                    state.reset = true;
                }

                nk_layout_row_dynamic(&ctx, 20, 3);

                if (nk_button_label(&ctx, state.paused ? "Resume" : "Pause"))
                    state.paused = !state.paused;

                if (nk_button_label(&ctx, "Step"))
                {
                    state.paused = true;
                    state.single_step = true;
                }

                if (nk_button_label(&ctx, "Reset")) 
                {
                    state.reset = true;
                }

                nk_layout_row_dynamic(&ctx, 20, 1);
                state.steps_per_frame = uint32_t(
                    nk_propertyi(
                        &ctx, "Steps/frame", 1, 
                        int(state.steps_per_frame), 
                        128, 1, 1.f
                    )
                );

                if (nk_tree_push(&ctx, NK_TREE_NODE, "Source properties", NK_MAXIMIZED))
                {
                    nk_layout_row_dynamic(&ctx, 20, 1);
                    property("Amplitude", state.source.amplitude, 0.001f, 10.f, 0.01f);
                    property("Frequency", state.source.frequency, 0.025f, 0.1f, 0.001f);
                    property("Width", state.source.width, 1.2f, 4.f, 0.1f);

                    nk_layout_row_dynamic(&ctx, 20, 3);
                    property("X", state.source.x, 0.1f, 0.9f, 0.01f);
                    property("Y", state.source.y, 0.1f, 0.9f, 0.01f);
                    property("Z", state.source.z, 0.1f, 0.9f, 0.01f);

                    nk_layout_row_dynamic(&ctx, 20, 1);
                    if (nk_button_label(&ctx, "Apply / restart source")) state.reset = true;

                    nk_tree_pop(&ctx);
                }
                
                if (nk_tree_push(&ctx, NK_TREE_NODE, "Boundaries", NK_MAXIMIZED))
                {
                    nk_layout_row_dynamic(&ctx, 20, 1);

                    const char *boundaries[] = {
                        "Periodic",
                        "CPML absorbing"
                    };

                    const int selected = nk_combo(&ctx,
                        boundaries, 2, state.cpml ? 1 : 0, 20,
                        nk_vec2(280, 80)
                    );

                    if ((selected == 1) != state.cpml)
                    {
                        state.cpml = selected == 1;
                        state.reset = true;
                    }

                    if (state.cpml)
                    {
                        const uint32_t smallest = std::min({grid.nx, grid.ny, grid.nz});
                        const int max_thickness = int(std::min(20u, smallest / 2u - 5u));

                        const uint32_t thickness = uint32_t(
                            nk_propertyi(
                                &ctx,
                                "Thickness",
                                4,
                                std::min(int(state.pml_cells), max_thickness),
                                max_thickness,
                                1,
                                1.f
                            )
                        );

                        if (thickness != state.pml_cells)
                        {
                            state.pml_cells = thickness;
                            state.reset = true;
                        }

                        if (nk_button_label(&ctx, "Inspect CPML layer"))
                            state.mode = 8u;
                    }

                    nk_tree_pop(&ctx);
                }

                if (nk_tree_push(&ctx, NK_TREE_NODE, "Grid", NK_MAXIMIZED))
                {
                    nk_layout_row_dynamic(&ctx, 20, 1);
                    nk_labelf(&ctx, NK_TEXT_LEFT, "%u x %u x %u", grid.nx, grid.ny, grid.nz);
                    nk_labelf(&ctx, NK_TEXT_LEFT, "Cells: %u", grid.count);
                    nk_labelf(&ctx, NK_TEXT_LEFT, "dt: %.6f", grid.dt);
                    nk_label(&ctx, state.cpml ? "Boundary: CPML" : "Boundary: Periodic", NK_TEXT_LEFT);
                    if (state.cpml)
                    {
                        nk_labelf(&ctx, NK_TEXT_LEFT, "Interior: %u x %u x %u",
                            grid.nx - 2u * state.pml_cells,
                            grid.ny - 2u * state.pml_cells,
                            grid.nz - 2u * state.pml_cells
                        );
                    }
                    

                    nk_tree_pop(&ctx);
                }

                nk_layout_row_dynamic(&ctx, 20, 1);
                if (nk_button_label(&ctx, "Quit")) state.quit = true;
            }
            nk_end(&ctx);

            if (nk_begin(&ctx, "Rendering", nk_rect(float(width) - 320.f, 20, 300, 330), flags))
            {
                nk_layout_row_dynamic(&ctx, 20, 1);
                nk_label(&ctx, "Debug views", NK_TEXT_LEFT);

                state.mode = uint32_t(
                    nk_combo(
                        &ctx, views, 8, 
                        int(state.mode - 1u), 20, 
                        nk_vec2(270, 180)
                    )
                ) + 1u;

                nk_layout_row_dynamic(&ctx, 20, 1);
                state.gain = nk_propertyf(&ctx, "Gain", 0.1f, state.gain, 100.f, 0.1f, 0.1f);
                state.samples = uint32_t(nk_propertyi(&ctx, "Samples", 16, int(state.samples), 256, 8, 1.f));

                nk_bool slice = state.slice_enabled;
                nk_checkbox_label(&ctx, "Cross section", &slice);
                state.slice_enabled = slice;

                if (state.slice_enabled)
                    state.slice_position = nk_propertyf(&ctx, "Slice Z", 0.f, state.slice_position, 1.f, 0.01f, 0.01f);

                if (nk_tree_push(&ctx, NK_TREE_NODE, "Camera", NK_MAXIMIZED))
                {
                    nk_layout_row_dynamic(&ctx, 20, 1);
                    camera.fov = nk_propertyf(&ctx, "FOV", 20.f, camera.fov, 100.f, 1.f, 0.5f);
                    camera.speed = nk_propertyf(&ctx, "Speed", 0.1f, camera.speed, 10.f, 0.1f, 0.05f);
                    camera.sensitivity = nk_propertyf(&ctx, "Sensitivity", 0.0005f, camera.sensitivity, 0.015f, 0.0005f, 0.0001f);

                    if (nk_button_label(&ctx, "Reset camera")) camera = Camera{};

                    nk_tree_pop(&ctx);
                }
            }
            nk_end(&ctx);

            if (nk_begin(&ctx, "Performance", nk_rect(float(width) - 320.f, float(height) - 190.f, 300, 170), flags))
            {
                nk_layout_row_dynamic(&ctx, 20, 1);
                nk_labelf(&ctx, NK_TEXT_LEFT, "FPS: %.1f", double(state.fps));
                nk_labelf(&ctx, NK_TEXT_LEFT, "Frame: %.2f ms", double(state.frame_ms));
                nk_labelf(&ctx, NK_TEXT_LEFT, "Steps: %llu", static_cast<unsigned long long>(ticks));
                nk_labelf(&ctx, NK_TEXT_LEFT, "Simulated t: %.6e s", double(ticks) * grid.dt * units::Scale{}.length / units::c);
                nk_label(&ctx, "Vulkan / FP32", NK_TEXT_LEFT);
            }
            nk_end(&ctx);
        }

        // Called after volume rendering and before presentation. The caller
        // synchronizes the stream once per frame, keeping upload data alive.
        void render(luisa::compute::Stream &stream, luisa::compute::Image<float> &image)
        {
            static const struct nk_draw_vertex_layout_element layout[] = {
                {NK_VERTEX_POSITION, NK_FORMAT_FLOAT, offsetof(Vertex, position)},
                {NK_VERTEX_TEXCOORD, NK_FORMAT_FLOAT, offsetof(Vertex, uv)},
                {NK_VERTEX_COLOR, NK_FORMAT_R8G8B8A8, offsetof(Vertex, color)},
                {NK_VERTEX_LAYOUT_END}
            };

            struct nk_convert_config config{};
            config.vertex_layout = layout;
            config.vertex_size = sizeof(Vertex);
            config.vertex_alignment = alignof(Vertex);
            config.tex_null = null_texture;
            config.circle_segment_count = 22;
            config.arc_segment_count = 22;
            config.curve_segment_count = 22;
            config.global_alpha = 1.f;
            config.shape_AA = NK_ANTI_ALIASING_ON;
            config.line_AA = NK_ANTI_ALIASING_ON;

            nk_buffer_clear(&commands);
            nk_buffer_clear(&vertices);
            nk_buffer_clear(&elements);

            const auto result = nk_convert(&ctx, &commands, &vertices, &elements, &config);

            if (result != NK_CONVERT_SUCCESS)
            {
                nk_clear(&ctx);
                throw std::runtime_error("Nuklear draw conversion failed");
            }

            cpu_triangles.clear();
            bounds.clear();

            const auto *v = static_cast<const Vertex *>(nk_buffer_memory_const(&vertices));
            const auto *e = static_cast<const nk_draw_index *>(nk_buffer_memory_const(&elements));

            const size_t vertex_count = vertices.allocated / sizeof(Vertex);
            const size_t element_count = elements.allocated / sizeof(nk_draw_index);

            size_t index = 0;
            const struct nk_draw_command *cmd;

            nk_draw_foreach(cmd, &ctx, &commands)
            {
                if (cmd->elem_count % 3u || index + cmd->elem_count > element_count) 
                {
                    throw std::runtime_error("Invalid Nuklear index range");
                }

                for (size_t end = index + cmd->elem_count; index < end; index += 3)
                {
                    const auto a = e[index];
                    const auto b = e[index + 1];
                    const auto c = e[index + 2];

                    if (a >= vertex_count || b >= vertex_count || c >= vertex_count)
                    { 
                        throw std::runtime_error("Invalid Nuklear vertex index");
                    }

                    // All current widgets use the same atlas (including its white pixel).
                    append_triangle(v[a], v[b], v[c], cmd->clip_rect);
                }
            }

            nk_clear(&ctx);

            if (bounds.empty()) return;

            bin_triangles();

            reserve(triangles, cpu_triangles.size());
            reserve(offsets, cpu_offsets.size());
            reserve(indices, cpu_indices.size());

            stream << triangles.view(0, cpu_triangles.size()).copy_from(cpu_triangles.data())
                   << offsets.view(0, cpu_offsets.size()).copy_from(cpu_offsets.data())
                   << indices.view(0, cpu_indices.size()).copy_from(cpu_indices.data())
                   << shader(image, triangles, offsets, indices, font).dispatch(width, height);
        }
    };
}
