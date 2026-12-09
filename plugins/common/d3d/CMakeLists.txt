# GLSL -> HLSL translation shared by the Direct3D render kernels (SPIRV-Cross).
add_library(cr_hlsl STATIC HlslTranslator.cpp HlslTranslator.h)
target_include_directories(cr_hlsl PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(cr_hlsl PUBLIC cr_glsl crcore PRIVATE spirv-cross-hlsl spirv-cross-core)
set_target_properties(cr_hlsl PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden)
cr_set_warnings(cr_hlsl)
# SPIRV-Cross reports errors by throwing; the rest of the project is built without exception unwinding.
target_compile_options(cr_hlsl PRIVATE /EHsc)

# Translates every raster shader in shaders/glsl and compiles the result with D3DCompile.
add_executable(cr_hlsl_test HlslTest.cpp)
target_link_libraries(cr_hlsl_test PRIVATE cr_hlsl d3dcompiler)
target_compile_definitions(cr_hlsl_test PRIVATE CR_SHADER_DIR="${PROJECT_SOURCE_DIR}/shaders")
set_target_properties(cr_hlsl_test PROPERTIES BUILD_RPATH "$ORIGIN" FOLDER Tests)
cr_set_warnings(cr_hlsl_test)
add_test(NAME hlsl_translation COMMAND cr_hlsl_test)
