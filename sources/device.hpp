#pragma once

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef PSAPI_VERSION
#define PSAPI_VERSION 2
#endif
#include <windows.h>
#include <pdh.h>
#include <psapi.h>
#elif defined(__APPLE__)
#include <mach/host_info.h>
#include <mach/mach.h>
#include <mach/mach_host.h>
#include <mach/task_info.h>
#include <mach/vm_statistics.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#endif

#include <luisa/luisa-compute.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cwchar>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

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
        double system_cpu_percent = 0.0;
        uint64_t system_ram_used_bytes = 0u;
        uint64_t system_ram_total_bytes = 0u;
        double system_gpu_percent = 0.0;
        bool cpu_available = false;
        bool resident_available = false;
        bool system_cpu_available = false;
        bool system_ram_available = false;
        bool system_gpu_available = false;
    };

    inline bool system_cpu_percent_from_deltas(
        uint64_t idle_delta,
        uint64_t total_delta,
        double &percent) noexcept
    {
        if (total_delta == 0u || idle_delta > total_delta) return false;
        percent = 100.0 * double(total_delta - idle_delta) / double(total_delta);
        return true;
    }

    inline bool system_ram_used_from_available(
        uint64_t total_bytes,
        uint64_t available_bytes,
        uint64_t &used_bytes) noexcept
    {
        if (total_bytes == 0u || available_bytes > total_bytes) return false;
        used_bytes = total_bytes - available_bytes;
        return true;
    }

    struct GpuEngineSample
    {
        std::wstring instance;
        double utilization_percent = 0.0;
    };

    inline bool busiest_gpu_engine_percent(
        const std::vector<GpuEngineSample> &samples,
        double &percent)
    {
        std::unordered_map<std::wstring, double> utilization_by_engine;

        for (const auto &sample : samples)
        {
            if (!std::isfinite(sample.utilization_percent) ||
                sample.utilization_percent < 0.0)
            {
                continue;
            }

            std::wstring engine = sample.instance;
            const auto luid = engine.find(L"_luid_");
            if (luid != std::wstring::npos)
            {
                engine.erase(0u, luid + 1u);
            }

            utilization_by_engine[std::move(engine)] +=
                sample.utilization_percent;
        }

        if (utilization_by_engine.empty()) return false;

        double busiest = 0.0;
        for (const auto &[engine, utilization] : utilization_by_engine)
        {
            (void)engine;
            busiest = std::max(busiest, utilization);
        }

        percent = std::min(busiest, 100.0);
        return true;
    }

    class ProcessUsageSampler
    {
    private:
        std::chrono::steady_clock::time_point last_sample{};
        double last_cpu_seconds = 0.0;
        bool has_cpu_sample = false;
        ProcessUsage usage;
        uint64_t last_system_idle_ticks = 0u;
        uint64_t last_system_total_ticks = 0u;
        bool has_system_cpu_sample = false;

#if defined(_WIN32)
        struct GpuCounter
        {
            PDH_HCOUNTER handle = nullptr;
            std::wstring instance;
        };

        PDH_HQUERY gpu_query = nullptr;
        std::vector<GpuCounter> gpu_counters;
        std::chrono::steady_clock::time_point last_gpu_counter_refresh{};
#endif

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

        static bool system_cpu_ticks(
            uint64_t &idle_ticks,
            uint64_t &total_ticks) noexcept
        {
#if defined(_WIN32)
            FILETIME idle{};
            FILETIME kernel{};
            FILETIME user{};

            if (!::GetSystemTimes(&idle, &kernel, &user)) return false;

            auto ticks = [](FILETIME value)
            {
                ULARGE_INTEGER result{};
                result.LowPart = value.dwLowDateTime;
                result.HighPart = value.dwHighDateTime;
                return uint64_t(result.QuadPart);
            };

            idle_ticks = ticks(idle);
            total_ticks = ticks(kernel) + ticks(user);
            return true;
#elif defined(__APPLE__)
            host_cpu_load_info_data_t info{};
            mach_msg_type_number_t count = HOST_CPU_LOAD_INFO_COUNT;
            const host_t host = ::mach_host_self();

            const kern_return_t result = ::host_statistics(
                host,
                HOST_CPU_LOAD_INFO,
                reinterpret_cast<host_info_t>(&info),
                &count
            );

            ::mach_port_deallocate(::mach_task_self(), host);
            if (result != KERN_SUCCESS) return false;

            idle_ticks = uint64_t(info.cpu_ticks[CPU_STATE_IDLE]);
            total_ticks =
                uint64_t(info.cpu_ticks[CPU_STATE_USER]) +
                uint64_t(info.cpu_ticks[CPU_STATE_SYSTEM]) +
                uint64_t(info.cpu_ticks[CPU_STATE_NICE]) +
                idle_ticks;
            return true;
#else
            (void)idle_ticks;
            (void)total_ticks;
            return false;
#endif
        }

        static bool system_memory_bytes(
            uint64_t &total_bytes,
            uint64_t &available_bytes) noexcept
        {
#if defined(_WIN32)
            MEMORYSTATUSEX state{};
            state.dwLength = sizeof(state);
            if (!::GlobalMemoryStatusEx(&state)) return false;

            total_bytes = uint64_t(state.ullTotalPhys);
            available_bytes = uint64_t(state.ullAvailPhys);
            return true;
#elif defined(__APPLE__)
            size_t size = sizeof(total_bytes);
            if (::sysctlbyname(
                    "hw.memsize",
                    &total_bytes,
                    &size,
                    nullptr,
                    0u) != 0)
            {
                return false;
            }

            vm_statistics64_data_t memory{};
            mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
            const host_t host = ::mach_host_self();

            const kern_return_t result = ::host_statistics64(
                host,
                HOST_VM_INFO64,
                reinterpret_cast<host_info64_t>(&memory),
                &count
            );

            vm_size_t page_size = 0u;
            const kern_return_t page_result = ::host_page_size(host, &page_size);
            ::mach_port_deallocate(::mach_task_self(), host);

            if (result != KERN_SUCCESS || page_result != KERN_SUCCESS)
                return false;

            available_bytes = std::min(
                total_bytes,
                uint64_t(memory.free_count) * uint64_t(page_size)
            );
            return true;
#else
            (void)total_bytes;
            (void)available_bytes;
            return false;
#endif
        }

#if defined(_WIN32)
        bool refresh_gpu_counters(
            std::chrono::steady_clock::time_point now)
        {
            if (gpu_query)
            {
                ::PdhCloseQuery(gpu_query);
                gpu_query = nullptr;
            }
            gpu_counters.clear();
            last_gpu_counter_refresh = now;

            PDH_HQUERY query = nullptr;
            if (::PdhOpenQueryW(nullptr, 0u, &query) != ERROR_SUCCESS)
                return false;

            PDH_HCOUNTER english_counter = nullptr;
            if (::PdhAddEnglishCounterW(
                    query,
                    L"\\GPU Engine(*)\\Utilization Percentage",
                    0u,
                    &english_counter) != ERROR_SUCCESS)
            {
                ::PdhCloseQuery(query);
                return false;
            }

            DWORD info_size = 0u;
            PDH_STATUS status = ::PdhGetCounterInfoW(
                english_counter,
                FALSE,
                &info_size,
                nullptr
            );

            if (status != PDH_MORE_DATA || info_size == 0u)
            {
                ::PdhCloseQuery(query);
                return false;
            }

            std::vector<unsigned char> info_storage(info_size);
            auto *info = reinterpret_cast<PDH_COUNTER_INFO_W *>(
                info_storage.data()
            );

            status = ::PdhGetCounterInfoW(
                english_counter,
                FALSE,
                &info_size,
                info
            );

            if (status != ERROR_SUCCESS || !info->szFullPath)
            {
                ::PdhCloseQuery(query);
                return false;
            }

            const std::wstring localized_path(info->szFullPath);
            DWORD path_size = 0u;
            status = ::PdhExpandWildCardPathW(
                nullptr,
                localized_path.c_str(),
                nullptr,
                &path_size,
                0u
            );

            if (status != PDH_MORE_DATA || path_size == 0u)
            {
                ::PdhCloseQuery(query);
                return false;
            }

            std::vector<wchar_t> paths(path_size);
            status = ::PdhExpandWildCardPathW(
                nullptr,
                localized_path.c_str(),
                paths.data(),
                &path_size,
                0u
            );

            if (status != ERROR_SUCCESS)
            {
                ::PdhCloseQuery(query);
                return false;
            }

            ::PdhRemoveCounter(english_counter);

            std::vector<GpuCounter> counters;
            for (const wchar_t *path = paths.data(); *path != L'\0';
                 path += std::wcslen(path) + 1u)
            {
                PDH_HCOUNTER counter = nullptr;
                if (::PdhAddCounterW(query, path, 0u, &counter) != ERROR_SUCCESS)
                    continue;

                const std::wstring full_path(path);
                const auto open = full_path.rfind(L'(');
                const auto close = full_path.find(L')', open);

                const std::wstring instance =
                    open != std::wstring::npos && close != std::wstring::npos
                        ? full_path.substr(open + 1u, close - open - 1u)
                        : full_path;

                counters.push_back({counter, instance});
            }

            if (counters.empty() ||
                ::PdhCollectQueryData(query) != ERROR_SUCCESS)
            {
                ::PdhCloseQuery(query);
                return false;
            }

            gpu_query = query;
            gpu_counters = std::move(counters);
            return true;
        }

        bool sample_gpu_percent()
        {
            if (!gpu_query ||
                ::PdhCollectQueryData(gpu_query) != ERROR_SUCCESS)
            {
                return false;
            }

            std::vector<GpuEngineSample> samples;
            samples.reserve(gpu_counters.size());

            for (const auto &counter : gpu_counters)
            {
                PDH_FMT_COUNTERVALUE value{};
                DWORD type = 0u;

                if (::PdhGetFormattedCounterValue(
                        counter.handle,
                        PDH_FMT_DOUBLE | PDH_FMT_NOCAP100,
                        &type,
                        &value) != ERROR_SUCCESS)
                {
                    continue;
                }

                if (value.CStatus != PDH_CSTATUS_VALID_DATA &&
                    value.CStatus != PDH_CSTATUS_NEW_DATA)
                {
                    continue;
                }

                samples.push_back({
                    counter.instance,
                    value.doubleValue
                });
            }

            return busiest_gpu_engine_percent(
                samples,
                usage.system_gpu_percent
            );
        }
#endif

        void sample_system_usage(
            std::chrono::steady_clock::time_point now)
        {
            uint64_t idle_ticks = 0u;
            uint64_t total_ticks = 0u;

            if (system_cpu_ticks(idle_ticks, total_ticks))
            {
                usage.system_cpu_available = false;
                if (has_system_cpu_sample &&
                    total_ticks >= last_system_total_ticks &&
                    idle_ticks >= last_system_idle_ticks)
                {
                    usage.system_cpu_available =
                        system_cpu_percent_from_deltas(
                            idle_ticks - last_system_idle_ticks,
                            total_ticks - last_system_total_ticks,
                            usage.system_cpu_percent
                        );
                }

                last_system_idle_ticks = idle_ticks;
                last_system_total_ticks = total_ticks;
                has_system_cpu_sample = true;
            }
            else
            {
                has_system_cpu_sample = false;
                usage.system_cpu_available = false;
            }

            uint64_t total_ram = 0u;
            uint64_t available_ram = 0u;
            usage.system_ram_available = false;

            if (system_memory_bytes(total_ram, available_ram) &&
                system_ram_used_from_available(
                    total_ram,
                    available_ram,
                    usage.system_ram_used_bytes
                ))
            {
                usage.system_ram_total_bytes = total_ram;
                usage.system_ram_available = true;
            }

#if defined(_WIN32)
            usage.system_gpu_available = false;
            if (!gpu_query ||
                now - last_gpu_counter_refresh >= std::chrono::seconds(5))
            {
                if (!refresh_gpu_counters(now)) return;
                return; // The first PDH collection primes the interval.
            }

            usage.system_gpu_available = sample_gpu_percent();
#else
            (void)now;
            usage.system_gpu_available = false;
#endif
        }

    public:
        ~ProcessUsageSampler()
        {
#if defined(_WIN32)
            if (gpu_query) ::PdhCloseQuery(gpu_query);
#endif
        }

        const ProcessUsage &sample(uint64_t gpu_buffer_bytes)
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
                sample_system_usage(now);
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
