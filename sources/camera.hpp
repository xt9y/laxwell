
#pragma once

#include <luisa/luisa-compute.h>
#include <luisa/gui/window.h>

#include <algorithm>
#include <cmath>

namespace maxwell
{
    struct Camera
    {
        luisa::float3 position = luisa::make_float3(1.7f, 1.0f, 2.1f);

        float yaw = -2.46f;
        float pitch = -0.35f;

        float fov = 45.0f;
        float speed = 1.2f;
        float sensitivity = 0.003f;

        luisa::float2 last_mouse = luisa::make_float2(0.0f);

        bool mouse_initialized = false;
        bool mouse_look = false;

        luisa::float3 forward() const
        {
            return luisa::make_float3(
                std::cos(pitch) * std::sin(yaw),
                std::sin(pitch),
                std::cos(pitch) * std::cos(yaw)
            );
        }

        luisa::float3 right() const
        {
            return luisa::make_float3(
                -std::cos(yaw),
                0.0f,
                std::sin(yaw)
            );
        }

        luisa::float3 up() const
        {
            return luisa::make_float3(
                -std::sin(yaw) * std::sin(pitch),
                std::cos(pitch),
                -std::cos(yaw) * std::sin(pitch)
            );
        }

        void mouse(luisa::float2 p, bool active)
        {
            if (!mouse_initialized)
            {
                last_mouse = p;
                mouse_initialized = true;
                return;
            }

            const auto delta = p - last_mouse;
            last_mouse = p;

            if (!active) return;

            yaw -= delta.x * sensitivity;
            pitch -= delta.y * sensitivity;

            pitch = std::clamp(pitch, -1.55f, 1.55f);
        }

        void update(
            luisa::compute::Window &window,
            float dt)
        {
            const float movement = speed * dt * (window.is_key_down(luisa::compute::KEY_LEFT_SHIFT) ? 6.0f : 1.0f);

            const auto f = forward();
            const auto r = right();
            const auto u = luisa::compute::make_float3(0.f, 1.f, 0.f);

            if (window.is_key_down(luisa::compute::KEY_W)) position = position + f * movement;
            if (window.is_key_down(luisa::compute::KEY_S)) position = position - f * movement;
            if (window.is_key_down(luisa::compute::KEY_D)) position = position + r * movement;
            if (window.is_key_down(luisa::compute::KEY_A)) position = position - r * movement;
            if (window.is_key_down(luisa::compute::KEY_E)) position = position + u * movement;
            if (window.is_key_down(luisa::compute::KEY_Q)) position = position - u * movement;
        }
    };
}

