# Code shared by render plugins.

# GLSL -> SPIR-V (glslang), used by the Vulkan and software raster kernels.
add_library(cr_glsl STATIC GlslCompiler.cpp GlslCompiler.h)
target_include_directories(cr_glsl PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(cr_glsl
    PUBLIC crcore
    PRIVATE glslang::glslang glslang::SPIRV glslang::glslang-default-resource-limits SPIRV-Tools-opt)
set_target_properties(cr_glsl PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden)
cr_set_warnings(cr_glsl)
