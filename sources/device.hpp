#pragma once

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef PSAPI_VERSION
#define PSAPI_VERSION 2
#endif
#include <windows.h>
#include <psapi.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <mach/task_info.h>
#include <sys/resource.h>
#endif

#include <luisa/luisa-compute.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <thread>

#ifdef __APPLE__
#include <luisa/backends/ext/vk_config_ext.h>

#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <vector>
#endif

namespace maxwell
{
    struct ProcessUsage
    {
        double cpu_percent = 0.0;
        uint64_t resident_bytes = 0u;
        uint64_t gpu_buffer_bytes = 0u;
        bool cpu_available = false;
        bool resident_available = false;
    };

    class ProcessUsageSampler
    {
    private:
        std::chrono::steady_clock::time_point last_sample{};
        double last_cpu_seconds = 0.0;
        bool has_cpu_sample = false;
        ProcessUsage usage;

        static bool process_cpu_seconds(double &seconds) noexcept
        {
#if defined(_WIN32)
            FILETIME creation{};
            FILETIME exit{};
            FILETIME kernel{};
            FILETIME user{};

            if (!::GetProcessTimes(
                    ::GetCurrentProcess(),
                    &creation,
                    &exit,
                    &kernel,
                    &user))
            {
                return false;
            }

            ULARGE_INTEGER kernel_ticks{};
            kernel_ticks.LowPart = kernel.dwLowDateTime;
            kernel_ticks.HighPart = kernel.dwHighDateTime;

            ULARGE_INTEGER user_ticks{};
            user_ticks.LowPart = user.dwLowDateTime;
            user_ticks.HighPart = user.dwHighDateTime;

            seconds = double(kernel_ticks.QuadPart + user_ticks.QuadPart) /
                10'000'000.0;
            return true;
#elif defined(__APPLE__)
            rusage usage{};
            if (::getrusage(RUSAGE_SELF, &usage) != 0) return false;

            seconds =
                double(usage.ru_utime.tv_sec) +
                double(usage.ru_utime.tv_usec) * 1e-6 +
                double(usage.ru_stime.tv_sec) +
                double(usage.ru_stime.tv_usec) * 1e-6;
            return true;
#else
            (void)seconds;
            return false;
#endif
        }

        static bool process_resident_bytes(uint64_t &bytes) noexcept
        {
#if defined(_WIN32)
            PROCESS_MEMORY_COUNTERS_EX counters{};
            counters.cb = sizeof(counters);

            if (!::GetProcessMemoryInfo(
                    ::GetCurrentProcess(),
                    reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&counters),
                    sizeof(counters)))
            {
                return false;
            }

            bytes = uint64_t(counters.WorkingSetSize);
            return true;
#elif defined(__APPLE__)
            task_vm_info_data_t info{};
            mach_msg_type_number_t count = TASK_VM_INFO_COUNT;

            if (::task_info(
                    ::mach_task_self(),
                    TASK_VM_INFO,
                    reinterpret_cast<task_info_t>(&info),
                    &count) != KERN_SUCCESS)
            {
                return false;
            }

            bytes = uint64_t(info.resident_size);
            return true;
#else
            (void)bytes;
            return false;
#endif
        }

    public:
        const ProcessUsage &sample(uint64_t gpu_buffer_bytes) noexcept
        {
            usage.gpu_buffer_bytes = gpu_buffer_bytes;

            const auto now = std::chrono::steady_clock::now();
            if (last_sample == std::chrono::steady_clock::time_point{} ||
                now - last_sample >= std::chrono::milliseconds(500))
            {
                const double elapsed = last_sample == std::chrono::steady_clock::time_point{}
                    ? 0.0
                    : std::chrono::duration<double>(now - last_sample).count();

                double cpu_seconds = 0.0;
                if (process_cpu_seconds(cpu_seconds))
                {
                    usage.cpu_available = false;

                    if (has_cpu_sample && elapsed > 0.0 && cpu_seconds >= last_cpu_seconds)
                    {
                        const uint32_t cores = std::max(
                            1u,
                            std::thread::hardware_concurrency()
                        );

                        usage.cpu_percent = std::clamp(
                            100.0 * (cpu_seconds - last_cpu_seconds) /
                                (elapsed * double(cores)),
                            0.0,
                            100.0
                        );
                        usage.cpu_available = true;
                    }

                    last_cpu_seconds = cpu_seconds;
                    has_cpu_sample = true;
                }
                else
                {
                    has_cpu_sample = false;
                    usage.cpu_available = false;
                }

                usage.resident_available =
                    process_resident_bytes(usage.resident_bytes);
                last_sample = now;
            }

            return usage;
        }
    };

#ifdef __APPLE__
    class MoltenVKConfig final : public luisa::compute::VulkanDeviceConfigExt
    {
        std::filesystem::path library;

    public:

        explicit MoltenVKConfig(std::filesystem::path path)
            : library(std::move(path))
        {
        }

        VulkanLibPath external_vulkan_lib_path() noexcept override
        {
            if (library.empty()) return {};

            return {
                library.parent_path(),
                library.filename().string()
            };
        }

        // ImGui uses bindless textures, but needs only a small heap.
        uint32_t requested_bindless_heap_capacity() const noexcept override
        {
            return 4096u;
        }

        // MoltenVK currently rejects Luisa's SPV_KHR_expect_assume output
        // after translating it to SPV_EXPECT(...) in Metal source.
        bool enable_shader_expect_assume() const noexcept override
        {
            return false;
        }
    };

    inline std::filesystem::path moltenvk_library()
    {
        namespace fs = std::filesystem;

        if (const char *override_path = std::getenv("LAXWELL_VULKAN_LIBRARY"))
        {
            if (*override_path)
            {
                const fs::path path = fs::absolute(override_path);

                if (!fs::is_regular_file(path))
                    throw std::runtime_error(
                        "LAXWELL_VULKAN_LIBRARY does not name a library file"
                    );

                return path;
            }
        }

        std::vector<fs::path> candidates;

        if (const char *sdk = std::getenv("VULKAN_SDK"))
        {
            const fs::path path(sdk);
            candidates.push_back(path / "lib/libMoltenVK.dylib");
            candidates.push_back(path / "macOS/lib/libMoltenVK.dylib");
        }

        if (const char *prefix = std::getenv("HOMEBREW_PREFIX"))
        {
            const fs::path path(prefix);
            candidates.push_back(path / "opt/molten-vk/lib/libMoltenVK.dylib");
            candidates.push_back(path / "lib/libMoltenVK.dylib");
        }

        candidates.emplace_back("/opt/homebrew/opt/molten-vk/lib/libMoltenVK.dylib");
        candidates.emplace_back("/opt/homebrew/lib/libMoltenVK.dylib");
        candidates.emplace_back("/usr/local/opt/molten-vk/lib/libMoltenVK.dylib");
        candidates.emplace_back("/usr/local/lib/libMoltenVK.dylib");

        for (const auto &path : candidates)
        {
            std::error_code error;

            if (fs::is_regular_file(path, error))
                return fs::absolute(path);
        }

        // The default Volk search also supports Vulkan loader and frameworks.
        return {};
    }
#endif

    inline luisa::compute::Device create_device(luisa::compute::Context &context)
    {
#ifdef __APPLE__
        luisa::compute::DeviceConfig config;
        config.extension = luisa::make_unique<MoltenVKConfig>(moltenvk_library());

        return context.create_device("vk", &config);
#else
        return context.create_device("vk");
#endif
    }
}
