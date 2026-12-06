# Interpreter + texture sampling, shared by the plugin and its self-test.
add_library(cr_sw_shading STATIC Spirv.cpp Spirv.h SwTexture.cpp SwTexture.h)
target_link_libraries(cr_sw_shading PUBLIC crcore cr_glsl)
target_include_directories(cr_sw_shading SYSTEM PRIVATE ${SPIRV_HEADERS_INCLUDE_DIR})
set_target_properties(cr_sw_shading PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden)
cr_set_warnings(cr_sw_shading)

cr_add_plugin(render_sw SOURCES SwDevice.cpp LIBS cr_sw_shading)

add_executable(cr_spirv_test SpirvTest.cpp)
target_link_libraries(cr_spirv_test PRIVATE cr_sw_shading)
set_target_properties(cr_spirv_test PROPERTIES BUILD_RPATH "$ORIGIN" FOLDER Tests)
cr_set_warnings(cr_spirv_test)
add_test(NAME spirv_interpreter COMMAND cr_spirv_test)
