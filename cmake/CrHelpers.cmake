# Helpers shared by plugins and applications.

set_property(GLOBAL PROPERTY CR_PLUGIN_TARGETS "")

function(cr_set_warnings target)
    if(MSVC)
        # C4251/C4275: STL members of exported classes. Fine here, since everything is built
        # with the same compiler (see "Adding a plugin" in doc/extending.md).
        # nvcc needs the standard preprocessor and does not inherit /utf-8; 1394 is its form of C4251.
        target_compile_options(${target} PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:/W4;/wd4251;/wd4275>"
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/Zc:preprocessor;-diag-suppress=1394>")
    else()
        # Designated initializers leave fields at their defaults on purpose.
        # nvcc takes host-compiler warnings through -Xcompiler.
        target_compile_options(${target} PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wno-missing-field-initializers>"
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Wno-missing-field-initializers>")
    endif()
endfunction()

# cr_add_plugin(<kind>_<name> SOURCES ... LIBS ...)
# Produces bin/plugins/cr_<kind>_<name>.so (.dll on Windows), loadable at runtime.
function(cr_add_plugin name)
    cmake_parse_arguments(ARG "" "" "SOURCES;LIBS" ${ARGN})
    set(target cr_${name})
    add_library(${target} MODULE ${ARG_SOURCES})
    target_link_libraries(${target} PRIVATE crcore ${ARG_LIBS})
    set_target_properties(${target} PROPERTIES
        PREFIX ""
        LIBRARY_OUTPUT_DIRECTORY ${CR_PLUGIN_DIR}
        RUNTIME_OUTPUT_DIRECTORY ${CR_PLUGIN_DIR}
        CXX_VISIBILITY_PRESET hidden
        CUDA_VISIBILITY_PRESET hidden
        BUILD_RPATH "$ORIGIN/..")
    cr_set_warnings(${target})
    set_property(GLOBAL APPEND PROPERTY CR_PLUGIN_TARGETS ${target})
endfunction()

# cr_add_app(<name> SOURCES ...)
# Executable in bin/, linked to crcore. Building it also builds every plugin.
function(cr_add_app name)
    cmake_parse_arguments(ARG "" "" "SOURCES;LIBS" ${ARGN})
    add_executable(${name} ${ARG_SOURCES})
    target_link_libraries(${name} PRIVATE crcore ${ARG_LIBS})
    set_target_properties(${name} PROPERTIES BUILD_RPATH "$ORIGIN")
    cr_set_warnings(${name})
    if(WIN32)
        # UTF-8 code page: argv, fopen and std::filesystem::path::string() handle any file name.
        target_sources(${name} PRIVATE ${PROJECT_SOURCE_DIR}/cmake/utf8.manifest)
    endif()
    get_property(plugins GLOBAL PROPERTY CR_PLUGIN_TARGETS)
    if(plugins)
        add_dependencies(${name} ${plugins})
    endif()
endfunction()
