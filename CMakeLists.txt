cmake_minimum_required(VERSION 3.24)
project(clauderender LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Debug CACHE STRING "" FORCE)
endif()

if(WIN32)
    # windows.h (pulled in by GL, volk, ...) must not define min/max macros.
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
if(MSVC)
    add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>")   # sources are UTF-8
endif()

# Everything lands in build/bin, plugins in build/bin/plugins. The empty generator expression
# stops multi-config generators (Visual Studio) from adding per-config subfolders.
set(CR_BIN_DIR ${CMAKE_BINARY_DIR}/bin$<0:>)
set(CR_PLUGIN_DIR ${CMAKE_BINARY_DIR}/bin/plugins$<0:>)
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
find_package(Threads REQUIRED)

find_package(SDL3 CONFIG QUIET)
find_package(glfw3 CONFIG QUIET)
find_package(OpenGL QUIET)
find_package(GLEW QUIET)
find_package(Vulkan QUIET)            # headers only: volk loads libvulkan at runtime
find_package(glslang CONFIG QUIET)    # GLSL -> SPIR-V at runtime
find_package(SPIRV-Tools-opt CONFIG QUIET)   # SPIR-V optimizer (inlining for the software rasterizer)
find_path(SPIRV_HEADERS_INCLUDE_DIR spirv/unified1/spirv.hpp)   # opcodes for the SPIR-V interpreter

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
include(CheckLanguage)
check_language(CUDA)   # nvcc: CUDA path tracer
set(_cuda_found OFF)
if(CMAKE_CUDA_COMPILER)
    set(_cuda_found ON)
endif()
option(CR_BUILD_RENDER_CUDA "Build the CUDA path tracer render plugin" ${_cuda_found})
if(CR_BUILD_RENDER_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "GPU architectures for the CUDA plugin")
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

option(CR_BUILD_RENDER_PT "Build the software path tracer render plugin" ON)
set(_sw_found OFF)
if(_glsl_found AND SPIRV_HEADERS_INCLUDE_DIR)
    set(_sw_found ON)
endif()
option(CR_BUILD_RENDER_SW "Build the software rasterizer render plugin" ${_sw_found})

add_subdirectory(external)
enable_testing()
add_subdirectory(core)

if(CR_BUILD_RENDER_VK OR CR_BUILD_RENDER_SW)
    add_subdirectory(plugins/common)
endif()
if(CR_BUILD_WINDOW_SDL3)
    add_subdirectory(plugins/window_sdl3)
endif()
if(CR_BUILD_WINDOW_GLFW)
    add_subdirectory(plugins/window_glfw)
endif()
if(CR_BUILD_RENDER_GL)
    add_subdirectory(plugins/render_gl)
endif()
if(CR_BUILD_RENDER_VK)
    add_subdirectory(plugins/render_vk)
endif()
if(CR_BUILD_RENDER_CUDA)
    add_subdirectory(plugins/render_cuda)
endif()
if(CR_BUILD_RENDER_PT)
    add_subdirectory(plugins/render_pathtracer)
endif()
if(CR_BUILD_RENDER_SW)
    add_subdirectory(plugins/render_sw)
endif()

add_subdirectory(apps/viewer)

message(STATUS "")
message(STATUS "clauderender configuration")
message(STATUS "  window plugin sdl3 : ${CR_BUILD_WINDOW_SDL3}")
message(STATUS "  window plugin glfw : ${CR_BUILD_WINDOW_GLFW}")
message(STATUS "  render plugin gl   : ${CR_BUILD_RENDER_GL}")
message(STATUS "  render plugin vk   : ${CR_BUILD_RENDER_VK}")
message(STATUS "  render plugin pt   : ${CR_BUILD_RENDER_PT}")
message(STATUS "  render plugin cuda : ${CR_BUILD_RENDER_CUDA}")
message(STATUS "  render plugin sw   : ${CR_BUILD_RENDER_SW}")
message(STATUS "")
