cmake_minimum_required(VERSION 3.26)
project(clauderender LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Configurations: Debug, Development (optimized with debug info, CMake's RelWithDebInfo) and Release.
get_property(_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(_multi_config)
    set(CMAKE_CONFIGURATION_TYPES "Debug;Development;Release" CACHE STRING "" FORCE)
else()
    if(NOT CMAKE_BUILD_TYPE)
        set(CMAKE_BUILD_TYPE Debug CACHE STRING "" FORCE)
    endif()
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Debug Development Release)
endif()
foreach(_flags C_FLAGS CXX_FLAGS EXE_LINKER_FLAGS SHARED_LINKER_FLAGS MODULE_LINKER_FLAGS STATIC_LINKER_FLAGS)
    if(NOT CMAKE_${_flags}_DEVELOPMENT)
        set(CMAKE_${_flags}_DEVELOPMENT "${CMAKE_${_flags}_RELWITHDEBINFO}")
    endif()
endforeach()
# System and vcpkg libraries have no Development build: use their release ones, or the only one
# they have (packages built without a build type export NOCONFIG, e.g. Arch's imgui).
set(CMAKE_MAP_IMPORTED_CONFIG_DEVELOPMENT "RelWithDebInfo;Release;None;NoConfig;")

if(WIN32)
    # windows.h (pulled in by GL, volk, ...) must not define min/max macros.
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
if(MSVC)
    add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>")   # sources are UTF-8
    # MSBuild compiles the files of a project one at a time without this. Ninja runs them in parallel
    # itself, and clang-cl does not know the option.
    if(CMAKE_GENERATOR MATCHES "Visual Studio")
        add_compile_options("$<$<COMPILE_LANG_AND_ID:C,MSVC>:/MP>" "$<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/MP>")
    endif()
endif()

# Everything lands in build/bin, plugins in build/bin/plugins; multi-config generators (Visual Studio,
# Ninja Multi-Config) use build/bin/<config>. The generator expressions stop CMake from appending a
# second per-config subfolder.
if(_multi_config)
    set(CR_BIN_DIR ${CMAKE_BINARY_DIR}/bin/$<CONFIG>)
else()
    set(CR_BIN_DIR ${CMAKE_BINARY_DIR}/bin$<0:>)
endif()
set(CR_PLUGIN_DIR ${CR_BIN_DIR}/plugins)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CR_BIN_DIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CR_BIN_DIR})

include(cmake/CrHelpers.cmake)

# ---------------------------------------------------------------------------
# System dependencies (never fetched: install them with your package manager).
# The model loaders (tinyobjloader, tinygltf) are vendored in external/.
# ---------------------------------------------------------------------------
find_package(glm CONFIG REQUIRED)
find_path(STB_INCLUDE_DIR stb_image.h PATH_SUFFIXES stb REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(imgui CONFIG REQUIRED)   # core library only: we draw it and feed it input ourselves
find_package(Threads REQUIRED)

find_package(SDL3 CONFIG QUIET)
find_package(glfw3 CONFIG QUIET)
find_package(OpenGL QUIET)
find_package(GLEW QUIET)
find_package(Vulkan QUIET)            # headers only: volk loads libvulkan at runtime
find_package(glslang CONFIG QUIET)    # GLSL -> SPIR-V at runtime
find_package(SPIRV-Tools-opt CONFIG QUIET)   # SPIR-V optimizer (inlining for the software rasterizer)
find_package(spirv_cross_core CONFIG QUIET)
find_package(spirv_cross_glsl CONFIG QUIET)
find_package(spirv_cross_hlsl CONFIG QUIET)   # SPIR-V -> HLSL for the Direct3D kernels (Windows)
find_path(SPIRV_HEADERS_INCLUDE_DIR spirv/unified1/spirv.hpp)   # opcodes for the SPIR-V interpreter
find_package(meshoptimizer CONFIG QUIET)   # optional: reorders meshes for the raster kernels

set(_sdl3_found OFF)
if(TARGET SDL3::SDL3)
    set(_sdl3_found ON)
endif()
set(_gl_found OFF)
if(OPENGL_FOUND AND GLEW_FOUND)
    set(_gl_found ON)
endif()

option(CR_BUILD_WINDOW_SDL3 "Build the SDL3 window plugin" ${_sdl3_found})
set(_glfw_found OFF)
# The GLFW plugin's GL declarations. Part of the system headers on Linux, not of the Windows SDK.
find_path(GLCOREARB_INCLUDE_DIR GL/glcorearb.h)
find_path(KHRPLATFORM_INCLUDE_DIR KHR/khrplatform.h)
if(TARGET glfw AND GLCOREARB_INCLUDE_DIR AND KHRPLATFORM_INCLUDE_DIR)
    set(_glfw_found ON)
endif()
option(CR_BUILD_WINDOW_GLFW "Build the GLFW window plugin" ${_glfw_found})
option(CR_BUILD_RENDER_GL "Build the OpenGL render plugin" ${_gl_found})
set(_vk_found OFF)
set(_glsl_found OFF)
if(TARGET glslang::glslang AND TARGET SPIRV-Tools-opt)
    set(_glsl_found ON)
endif()
if(TARGET Vulkan::Headers AND _glsl_found)
    set(_vk_found ON)
endif()

option(CR_BUILD_RENDER_VK "Build the Vulkan render plugin" ${_vk_found})
option(CR_BUILD_RENDER_VKPT "Build the Vulkan ray tracing path tracer render plugin" ${_vk_found})
include(CheckLanguage)
check_language(CUDA)   # nvcc: CUDA path tracer
set(_cuda_found OFF)
if(CMAKE_CUDA_COMPILER)
    set(_cuda_found ON)
endif()
option(CR_BUILD_RENDER_CUDAPT "Build the CUDA path tracer render plugin" ${_cuda_found})
if(CR_BUILD_RENDER_CUDAPT)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "GPU architectures for the CUDA plugin")
    endif()
    enable_language(CUDA)
    if(NOT CMAKE_CUDA_FLAGS_DEVELOPMENT)
        set(CMAKE_CUDA_FLAGS_DEVELOPMENT "${CMAKE_CUDA_FLAGS_RELWITHDEBINFO}")
    endif()
    find_package(CUDAToolkit REQUIRED)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

option(CR_BUILD_RENDER_SWPT "Build the software path tracer render plugin" ON)
set(_sw_found OFF)
if(_glsl_found AND SPIRV_HEADERS_INCLUDE_DIR)
    set(_sw_found ON)
endif()
option(CR_BUILD_RENDER_SW "Build the software rasterizer render plugin" ${_sw_found})

set(_d3d_found OFF)
if(WIN32 AND _glsl_found AND TARGET spirv-cross-hlsl)
    set(_d3d_found ON)
endif()
option(CR_BUILD_RENDER_DX11 "Build the Direct3D 11 render plugin" ${_d3d_found})
option(CR_BUILD_RENDER_DX12 "Build the Direct3D 12 render plugin" ${_d3d_found})

# DXR path tracer: needs DXC (header, import library and the two runtime DLLs), all part of the
# Windows SDK. The SDK folders are found through the MSVC environment (INCLUDE, LIB).
set(_dxc_found OFF)
if(WIN32)
    # NO_DEFAULT_PATH: the SDK copy, not a vcpkg one, so that header, library and DLLs agree.
    find_path(_dxc_include dxcapi.h PATHS ENV INCLUDE NO_DEFAULT_PATH)
    find_library(_dxc_lib dxcompiler PATHS ENV LIB NO_DEFAULT_PATH)
    if(_dxc_include AND _dxc_lib AND _dxc_lib MATCHES "^(.*)/Lib/([0-9.]+)/um/")
        set(CR_DXC_BIN_DIR "${CMAKE_MATCH_1}/bin/${CMAKE_MATCH_2}/x64")
        if(EXISTS "${CR_DXC_BIN_DIR}/dxcompiler.dll" AND EXISTS "${CR_DXC_BIN_DIR}/dxil.dll")
            set(_dxc_found ON)
        endif()
    endif()
endif()
option(CR_BUILD_RENDER_DX12PT "Build the Direct3D 12 ray tracing path tracer render plugin" ${_dxc_found})

set(_meshopt_found OFF)
if(TARGET meshoptimizer::meshoptimizer)
    set(_meshopt_found ON)
endif()
option(CR_MESHOPTIMIZER "Optimize meshes with meshoptimizer for the raster kernels" ${_meshopt_found})

# CMAKE_FOLDER groups targets in IDE project trees (Visual Studio Solution Explorer).
set(CMAKE_FOLDER External)
add_subdirectory(external)
enable_testing()
# glm and the STL are only named in the wrapper headers (core/include/cr/base).
add_test(NAME wrapper_containment
    COMMAND ${CMAKE_COMMAND} -DCR_ROOT=${PROJECT_SOURCE_DIR} -P ${PROJECT_SOURCE_DIR}/cmake/CheckWrappers.cmake)
set(CMAKE_FOLDER Core)
add_subdirectory(core)

set(CMAKE_FOLDER Common)
if(CR_BUILD_RENDER_VK OR CR_BUILD_RENDER_VKPT OR CR_BUILD_RENDER_SW OR CR_BUILD_RENDER_DX11 OR CR_BUILD_RENDER_DX12)
    add_subdirectory(plugins/common/glsl)
endif()
if(CR_BUILD_RENDER_DX11 OR CR_BUILD_RENDER_DX12)
    add_subdirectory(plugins/common/d3d)
endif()

set(CMAKE_FOLDER Window)
if(CR_BUILD_WINDOW_SDL3)
    add_subdirectory(plugins/window/sdl3)
endif()
if(CR_BUILD_WINDOW_GLFW)
    add_subdirectory(plugins/window/glfw)
endif()

set(CMAKE_FOLDER Render/Raster)
if(CR_BUILD_RENDER_GL)
    add_subdirectory(plugins/render/gl)
endif()
if(CR_BUILD_RENDER_VK)
    add_subdirectory(plugins/render/vk)
endif()
if(CR_BUILD_RENDER_SW)
    add_subdirectory(plugins/render/sw)
endif()
if(CR_BUILD_RENDER_DX11)
    add_subdirectory(plugins/render/dx11)
endif()
if(CR_BUILD_RENDER_DX12)
    add_subdirectory(plugins/render/dx12)
endif()

set(CMAKE_FOLDER Render/PathTracing)
if(CR_BUILD_RENDER_SWPT)
    add_subdirectory(plugins/render/swpt)
endif()
if(CR_BUILD_RENDER_VKPT)
    add_subdirectory(plugins/render/vkpt)
endif()
if(CR_BUILD_RENDER_CUDAPT)
    add_subdirectory(plugins/render/cudapt)
endif()
if(CR_BUILD_RENDER_DX12PT)
    add_subdirectory(plugins/render/dx12pt)
endif()

set(CMAKE_FOLDER Apps)
add_subdirectory(apps/viewer)
unset(CMAKE_FOLDER)
set_property(DIRECTORY PROPERTY VS_STARTUP_PROJECT cr_viewer)

message(STATUS "")
message(STATUS "clauderender configuration")
message(STATUS "  window plugin sdl3 : ${CR_BUILD_WINDOW_SDL3}")
message(STATUS "  window plugin glfw : ${CR_BUILD_WINDOW_GLFW}")
message(STATUS "  render plugin gl   : ${CR_BUILD_RENDER_GL}")
message(STATUS "  render plugin vk   : ${CR_BUILD_RENDER_VK}")
message(STATUS "  render plugin vkpt : ${CR_BUILD_RENDER_VKPT}")
message(STATUS "  render plugin swpt : ${CR_BUILD_RENDER_SWPT}")
message(STATUS "  render plugin cudapt : ${CR_BUILD_RENDER_CUDAPT}")
message(STATUS "  render plugin sw   : ${CR_BUILD_RENDER_SW}")
message(STATUS "  render plugin dx11 : ${CR_BUILD_RENDER_DX11}")
message(STATUS "  render plugin dx12 : ${CR_BUILD_RENDER_DX12}")
message(STATUS "  render plugin dx12pt : ${CR_BUILD_RENDER_DX12PT}")
message(STATUS "  meshoptimizer      : ${CR_MESHOPTIMIZER}")
message(STATUS "")
