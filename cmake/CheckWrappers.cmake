# Fails when a source file names glm or the STL outside the wrapper headers (core/include/cr/base,
# cr/Types.h, cr/HostDevice.h), Dear ImGui outside core/src/ui, or a built-in number type instead of
# the names in cr/Types.h. Run as: cmake -DCR_ROOT=<source dir> -P CheckWrappers.cmake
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

# Numbers: u8..u64, i8..i64, f32, f64, usize, isize. Comments, literals and the signature of main() may
# say otherwise.
set(numbers "(^|[^A-Za-z0-9_])(float|double|int|unsigned|u?int(8|16|32|64)_t|size_t|ptrdiff_t)([^A-Za-z0-9_]|$)")
foreach(source IN LISTS sources)
    if(source STREQUAL "core/include/cr/Types.h")
        continue()
    endif()
    file(READ "${CR_ROOT}/${source}" text)
    string(REGEX REPLACE "[][;]" " " text "${text}") # they would upset the list below
    string(REPLACE "\\\n" "\n" text "${text}")        # so would a macro's line continuation
    string(REPLACE "\n" ";" lines "${text}")
    set(raw FALSE) # inside a R"( ... )" literal, such as embedded shader source
    set(number 0)
    foreach(line IN LISTS lines)
        math(EXPR number "${number} + 1")
        if(raw)
            string(FIND "${line}" ")\"" end)
            if(end EQUAL -1)
                continue()
            endif()
            math(EXPR end "${end} + 2")
            string(SUBSTRING "${line}" ${end} -1 line)
            set(raw FALSE)
        endif()
        string(FIND "${line}" "R\"(" begin)
        if(NOT begin EQUAL -1)
            string(SUBSTRING "${line}" ${begin} -1 rest)
            string(FIND "${rest}" ")\"" end)
            if(end EQUAL -1)
                set(raw TRUE)
                string(SUBSTRING "${line}" 0 ${begin} line)
            endif()
        endif()
        string(REGEX REPLACE "'\\\\?.'" " " code "${line}")                # character literals
        string(REGEX REPLACE "\"([^\"\\\\]|\\\\.)*\"" " " code "${code}")  # string literals
        string(REGEX REPLACE "//.*$" "" code "${code}")
        string(REGEX REPLACE "/\\*([^*]|\\*[^/])*\\*/" " " code "${code}")
        string(REGEX REPLACE "int main\\((int argc, char\\*\\* argv)?\\)" " " code "${code}")
        if(code MATCHES "${numbers}")
            string(STRIP "${line}" line)
            string(APPEND failures "\n  ${source}:${number}: ${line}")
        endif()
    endforeach()
endforeach()

if(failures)
    message(FATAL_ERROR "Use the cr/base wrappers instead of glm and the STL, cr/Ui.h instead of ImGui, and the number types of cr/Types.h:${failures}")
endif()
