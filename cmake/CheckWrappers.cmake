# Fails when a source file names glm or the STL outside the wrapper headers (core/include/cr/base,
# cr/Types.h, cr/HostDevice.h), or Dear ImGui outside core/src/ui. Run as: cmake -DCR_ROOT=<source dir> -P CheckWrappers.cmake
cmake_minimum_required(VERSION 3.26)

# C and C++ standard library headers; platform and third-party headers are not listed.
set(headers algorithm array atomic bit cassert cctype cfloat charconv chrono climits cmath
    condition_variable cstddef cstdint cstdio cstdlib cstring exception filesystem format fstream
    functional initializer_list iostream iterator limits map memory mutex numeric optional queue set
    span sstream stdexcept stop_token string string_view system_error thread tuple type_traits
    unordered_map unordered_set utility variant vector assert.h math.h stdio.h stdlib.h string.h
    stdint.h)
list(JOIN headers "|" headers)
string(REPLACE "." "\\." headers "${headers}")

file(GLOB_RECURSE sources RELATIVE "${CR_ROOT}"
    "${CR_ROOT}/core/*.h" "${CR_ROOT}/core/*.cpp"
    "${CR_ROOT}/plugins/*.h" "${CR_ROOT}/plugins/*.cpp" "${CR_ROOT}/plugins/*.cu"
    "${CR_ROOT}/apps/*.h" "${CR_ROOT}/apps/*.cpp")

set(failures "")
foreach(source IN LISTS sources)
    if(source MATCHES "^core/include/cr/(base/|Types\\.h$|HostDevice\\.h$)")
        continue()
    endif()
    file(STRINGS "${CR_ROOT}/${source}" lines REGEX "std::|glm::|#[ \t]*include[ \t]*<(glm/|(${headers})>)")
    foreach(line IN LISTS lines)
        string(REGEX REPLACE "//.*$" "" code "${line}")
        if(code MATCHES "(^|[^A-Za-z0-9_])(std|glm)::|#[ \t]*include[ \t]*<(glm/|(${headers})>)")
            string(STRIP "${line}" line)
            string(APPEND failures "\n  ${source}: ${line}")
        endif()
    endforeach()
endforeach()

# Dear ImGui: apps use cr/Ui.h.
foreach(source IN LISTS sources)
    if(source MATCHES "^core/src/ui/")
        continue()
    endif()
    file(STRINGS "${CR_ROOT}/${source}" lines REGEX "ImGui::|#[ 	]*include[ 	]*[<\"]imgui")
    foreach(line IN LISTS lines)
        string(STRIP "${line}" line)
        string(APPEND failures "
  ${source}: ${line}")
    endforeach()
endforeach()

if(failures)
    message(FATAL_ERROR "Use the cr/base wrappers instead of glm and the STL, and cr/Ui.h instead of ImGui:${failures}")
endif()
