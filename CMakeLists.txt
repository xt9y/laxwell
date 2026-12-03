cmake_minimum_required(VERSION 3.26)
project(laxwell LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Only the Vulkan backend and the C++ kernel DSL.
set(LUISA_COMPUTE_ENABLE_VULKAN ON CACHE BOOL "" FORCE)
set(LUISA_COMPUTE_ENABLE_DSL ON CACHE BOOL "" FORCE)
set(LUISA_COMPUTE_ENABLE_VK_XIR_SPIRV ON CACHE BOOL "" FORCE)
set(LUISA_COMPUTE_ENABLE_VK_AST_LLVM_SPIRV OFF CACHE BOOL "" FORCE)
set(LUISA_COMPUTE_CHECK_BACKEND_DEPENDENCIES OFF CACHE BOOL "" FORCE)
foreach(feature DX METAL METAL4 CUDA HIP FALLBACK SIMD REMOTE GUI CLANG_CXX
                DXIL_BUILDER VK_CUDA_INTEROP DX_CUDA_INTEROP
                CUDA_EXT_LCUB WAYLAND)
    set(LUISA_COMPUTE_ENABLE_${feature} OFF CACHE BOOL "" FORCE)
endforeach()
set(LUISA_COMPUTE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LUISA_COMPUTE_BUILD_IOS_LINK_TESTS OFF CACHE BOOL "" FORCE)
set(LUISA_COMPUTE_VULKAN_ENABLE_DXC_COMPATIBILITY OFF CACHE BOOL "" FORCE)

add_subdirectory(third-party/LuisaCompute)
include(third-party/LuisaCompute/scripts/setup_output_dirs.cmake)

add_executable(laxwell sources/main.cpp)
target_link_libraries(laxwell PRIVATE luisa::compute)
add_dependencies(laxwell luisa-compute-backend-vk)
set_target_properties(laxwell PROPERTIES BUILD_RPATH_USE_ORIGIN ON)

add_custom_target(laxwell_run
    COMMAND $<TARGET_FILE:laxwell>
    WORKING_DIRECTORY $<TARGET_FILE_DIR:laxwell>
    DEPENDS laxwell
    USES_TERMINAL
    VERBATIM)
