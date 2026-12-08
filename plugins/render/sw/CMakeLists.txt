# The interpreter and texture sampling files are listed twice: in the plugin and in its self-test.
cr_add_plugin(render_sw SOURCES SwDevice.cpp Spirv.cpp Spirv.h SwTexture.cpp SwTexture.h LIBS cr_glsl)
target_include_directories(cr_render_sw SYSTEM PRIVATE ${SPIRV_HEADERS_INCLUDE_DIR})

add_executable(cr_spirv_test SpirvTest.cpp Spirv.cpp Spirv.h SwTexture.cpp SwTexture.h)
target_link_libraries(cr_spirv_test PRIVATE crcore cr_glsl)
target_include_directories(cr_spirv_test SYSTEM PRIVATE ${SPIRV_HEADERS_INCLUDE_DIR})
set_target_properties(cr_spirv_test PROPERTIES BUILD_RPATH "$ORIGIN" FOLDER Tests)
cr_set_warnings(cr_spirv_test)
add_test(NAME spirv_interpreter COMMAND cr_spirv_test)
