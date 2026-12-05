#pragma once

#include "camera.hpp"
#include "device.hpp"
#include "source.hpp"

#include <algorithm>
#include <imgui.h>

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
        bool box_enabled = false;
        bool show_geometry = false;

        uint32_t slice_axis = 2;
        float slice_position = 0.5f;
        float gain = 3.0f;
        float fps = 0.0f;
        float frame_ms = 0.0f;
    };

    inline void debug_style()
    {
        ImGui::StyleColorsDark();

        auto &style = ImGui::GetStyle();

        style.WindowPadding = ImVec2(10, 10);
        style.WindowBorderSize = 1.f;
        style.WindowRounding = 0.f;
        style.FrameRounding = 2.f;
        style.ItemSpacing = ImVec2(6, 5);

        style.Colors[ImGuiCol_WindowBg] = ImVec4(30.f / 255.f, 30.f / 255.f, 30.f / 255.f, 90.f / 255.f);
        style.Colors[ImGuiCol_Border] = ImVec4(60.f / 255.f, 60.f / 255.f, 60.f / 255.f, 150.f / 255.f);
        style.Colors[ImGuiCol_Text] = ImVec4(1, 1, 1, 1);
    }

    inline void debug_property(const char *label, double &value,
                               double min, double max, float speed)
    {
        ImGui::DragScalar(
            label, ImGuiDataType_Double, &value,
            speed, &min, &max, "%.3f",
            ImGuiSliderFlags_AlwaysClamp
        );
    }

    inline bool debug_uint(const char *label, uint32_t &value,
                           int min, int max, float speed = 1.f)
    {
        int selected = int(value);

        const bool changed = ImGui::DragInt(
            label, &selected, speed, min, max, "%d",
            ImGuiSliderFlags_AlwaysClamp
        );

        if (changed) value = uint32_t(std::clamp(selected, min, max));

        return changed;
    }

#define DEBUG_VIEWS_COUNT 8

    inline void debug_panels(
        DebugState &state,
        Camera &camera,
        const Grid &grid,
        uint64_t ticks,
        const ProcessUsage &usage)
    {
        const char *sources[] = {
            "Standing waves", "Electric dipole", "Gaussian pulse",
            "Current loop", "Electrostatic"
        };

        const char *views[] = {
            "Electric magnitude", "Magnetic magnitude", "Energy density",
            "Electric direction", "Magnetic direction", "Poynting vector",
            "Charge density", "CPML layer"
        };

        const auto display = ImGui::GetIO().DisplaySize;

        ImGui::SetNextWindowPos(ImVec2(20, 20), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(310, 460), ImGuiCond_FirstUseEver);

        if (ImGui::Begin("Simulation"))
        {
            int source = int(state.source.kind);

            if (ImGui::Combo("Source", &source, sources, 5))
            {
                state.source.kind = static_cast<SourceKind>(source);

                if (state.source.kind == SourceKind::None) state.cpml = false;

                state.mode = 
                    state.source.kind == SourceKind::Loop ? 2u :
                    state.source.kind == SourceKind::Electrostatic ? 7u : 1u;

                state.reset = true;
            }

            if (ImGui::Button(state.paused ? "Resume" : "Pause")) state.paused = !state.paused;

            ImGui::SameLine();

            if (ImGui::Button("Step"))
            {
                state.paused = true;
                state.single_step = true;
            }

            ImGui::SameLine();

            if (ImGui::Button("Reset")) state.reset = true;

            debug_uint("Steps/frame", state.steps_per_frame, 1, 128);

            if (ImGui::CollapsingHeader("Source properties", ImGuiTreeNodeFlags_DefaultOpen))
            {
                debug_property("Amplitude", state.source.amplitude, 0.001, 10.0, 0.01f);
                debug_property("Frequency", state.source.frequency, 0.025, 0.1, 0.001f);
                debug_property("Width", state.source.width, 1.2, 4.0, 0.1f);

                debug_property("X", state.source.x, 0.1, 0.9, 0.01f);
                debug_property("Y", state.source.y, 0.1, 0.9, 0.01f);
                debug_property("Z", state.source.z, 0.1, 0.9, 0.01f);

                if (ImGui::Button("Apply / restart source")) state.reset = true;
            }

            if (ImGui::CollapsingHeader("Boundaries", ImGuiTreeNodeFlags_DefaultOpen))
            {
                const char *boundaries[] = {
                    "Periodic", "CPML absorbing"
                };

                int boundary = state.cpml ? 1 : 0;

                if (ImGui::Combo("Boundary", &boundary, boundaries, 2))
                {
                    state.cpml = boundary == 1;
                    state.reset = true;
                }

                if (state.cpml)
                {
                    const uint32_t smallest = std::min({grid.nx, grid.ny, grid.nz});
                    const int maximum = int(std::min(20u, smallest / 2u - 5u));

                    if (debug_uint("Thickness", state.pml_cells, 4, maximum)) state.reset = true;
                    if (ImGui::Button("Inspect CPML layer")) state.mode = 8u;
                }
            }

            if (ImGui::CollapsingHeader("Geometry", ImGuiTreeNodeFlags_DefaultOpen))
            {
                if (ImGui::Checkbox("Dielectric box", &state.box_enabled)) state.reset = true;
                if (state.box_enabled)
                {
                    ImGui::Text("Permittivity: 2.25");
                    ImGui::Text("Refractive index: 1.5");
                    ImGui::Checkbox("Inspect geometry", &state.show_geometry);
                }
            }

            if (ImGui::CollapsingHeader("Grid", ImGuiTreeNodeFlags_DefaultOpen))
            {
                ImGui::Text("%u x %u x %u", grid.nx, grid.ny, grid.nz);
                ImGui::Text("Cells: %u", grid.count);
                ImGui::Text("dt: %.6f", grid.dt);

                if (state.cpml)
                {
                    ImGui::Text(
                        "Interior: %u x %u x %u",
                        grid.nx - 2u * state.pml_cells,
                        grid.ny - 2u * state.pml_cells,
                        grid.nz - 2u * state.pml_cells
                    );
                }
            }

            if (ImGui::Button("Quit")) state.quit = true;
        }
        ImGui::End();

        ImGui::SetNextWindowPos(ImVec2(display.x - 320.f, 20), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(300, 330), ImGuiCond_FirstUseEver);

        if (ImGui::Begin("Rendering"))
        {
            int mode = int(state.mode - 1u);

            if (ImGui::Combo("Debug view", &mode, views, DEBUG_VIEWS_COUNT)) state.mode = uint32_t(mode + 1);

            ImGui::DragFloat("Gain", &state.gain, 0.1f, 0.1f, 100.f, "%.2f", ImGuiSliderFlags_AlwaysClamp);

            debug_uint("Samples", state.samples, 16, 256, 8.f);

            ImGui::Checkbox("Cross section", &state.slice_enabled);

            if (state.slice_enabled)
            {
                const char *axes[] = {
                    "X (left to right)",
                    "Y (top to bottom)",
                    "Z (front to back)"
                };

                int axis = int(state.slice_axis);
                if (ImGui::Combo("Axis", &axis, axes, 3)) state.slice_axis = uint32_t(axis);

                ImGui::SliderFloat("Position", &state.slice_position, 0.f, 1.f);
            }

            if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen))
            {
                ImGui::DragFloat(
                    "FOV", &camera.fov, 
                    0.5f, 20.f, 100.f, 
                    "%.1f",
                    ImGuiSliderFlags_AlwaysClamp
                );

                ImGui::DragFloat(
                    "Speed", &camera.speed, 
                    0.05f, 0.1f, 10.f, 
                    "%.2f",
                    ImGuiSliderFlags_AlwaysClamp
                );

                ImGui::DragFloat(
                    "Sensitivity", &camera.sensitivity, 
                    0.0001f, 0.0005f, 0.015f, 
                    "%.4f",
                    ImGuiSliderFlags_AlwaysClamp
                );

                if (ImGui::Button("Reset camera")) camera = Camera{};
            }
        }
        ImGui::End();

        ImGui::SetNextWindowPos(
            ImVec2(display.x - 250.f, display.y - 245.f),
            ImGuiCond_Always
        );

        ImGui::SetNextWindowSize(ImVec2(225, 225), ImGuiCond_Always);

        if (ImGui::Begin("Performance"))
        {
            ImGui::Text("FPS: %.1f", double(state.fps));
            ImGui::Text("Frame: %.2f ms", double(state.frame_ms));
            ImGui::Text("Steps: %llu", static_cast<unsigned long long>(ticks));

            ImGui::Separator();
            ImGui::Columns(3, "resource_usage_columns", false);
            ImGui::SetColumnWidth(0, 67.f);
            ImGui::SetColumnWidth(1, 67.f);
            ImGui::SetColumnWidth(2, 67.f);

            ImGui::TextUnformatted("Resource");
            ImGui::NextColumn();
            ImGui::TextUnformatted("App");
            ImGui::NextColumn();
            ImGui::TextUnformatted("System");
            ImGui::NextColumn();

            ImGui::TextUnformatted("CPU");
            ImGui::NextColumn();
            if (usage.cpu_available)
                ImGui::Text("%.1f%%", usage.cpu_percent);
            else
                ImGui::TextUnformatted("—");
            ImGui::NextColumn();
            if (usage.system_cpu_available)
                ImGui::Text("%.1f%%", usage.system_cpu_percent);
            else
                ImGui::TextUnformatted("—");
            ImGui::NextColumn();

            ImGui::TextUnformatted("RAM");
            ImGui::NextColumn();
            if (usage.resident_available)
                ImGui::Text("%.1f MB", double(usage.resident_bytes) / 1e6);
            else
                ImGui::TextUnformatted("—");
            ImGui::NextColumn();
            if (usage.system_ram_available)
            {
                ImGui::Text(
                    "%.1f / %.1f GB",
                    double(usage.system_ram_used_bytes) / 1e9,
                    double(usage.system_ram_total_bytes) / 1e9
                );
            }
            else
            {
                ImGui::TextUnformatted("—");
            }
            ImGui::NextColumn();

            ImGui::TextUnformatted("GPU");
            ImGui::NextColumn();
            ImGui::Text(
                "%.2f MB buffers",
                double(usage.gpu_buffer_bytes) / 1e6
            );
            ImGui::NextColumn();
            if (usage.system_gpu_available)
                ImGui::Text("%.1f%%", usage.system_gpu_percent);
            else
                ImGui::TextUnformatted("—");
            ImGui::Columns(1);

            ImGui::Text(
                "Simulated t: %.6e s",
                double(ticks) * grid.dt * units::Scale{}.length / units::c
            );

            ImGui::TextUnformatted("Vulkan / FP32");
        }
        ImGui::End();
    }
}
