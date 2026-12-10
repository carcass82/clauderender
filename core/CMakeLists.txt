set(CORE_HEADERS
    include/cr/base/Algorithm.h
    include/cr/base/Containers.h
    include/cr/base/FileSystem.h
    include/cr/base/Math.h
    include/cr/base/MathTransform.h
    include/cr/base/MathTypes.h
    include/cr/base/Memory.h
    include/cr/base/String.h
    include/cr/base/Process.h
    include/cr/base/Thread.h
    include/cr/base/Time.h
    include/cr/Application.h
    include/cr/Brdf.h
    include/cr/Bvh.h
    include/cr/BvhTraversal.h
    include/cr/Camera.h
    include/cr/CommandLine.h
    include/cr/CubeMap.h
    include/cr/DebugView.h
    include/cr/Environment.h
    include/cr/EnvironmentSampling.h
    include/cr/ForwardRenderer.h
    include/cr/GpuTypes.h
    include/cr/HandlePool.h
    include/cr/HostDevice.h
    include/cr/Image.h
    include/cr/Input.h
    include/cr/Log.h
    include/cr/Mesh.h
    include/cr/PathTracing.h
    include/cr/Platform.h
    include/cr/Plugin.h
    include/cr/Primitives.h
    include/cr/PtScene.h
    include/cr/Random.h
    include/cr/RenderDevice.h
    include/cr/Renderer.h
    include/cr/RendererOnlyDevice.h
    include/cr/Scene.h
    include/cr/ShaderLibrary.h
    include/cr/ThreadPool.h
    include/cr/ToneMap.h
    include/cr/ToneMapNames.h
    include/cr/Types.h
    include/cr/Ui.h
    include/cr/Window.h
    src/Ibl.h
    src/loaders/CompressedImage.h
    src/ui/UiDraw.h
    src/ui/UiLayer.h
)

set(CORE_SOURCES
    src/Log.cpp
    src/Process.cpp
    src/CommandLine.cpp
    src/Input.cpp
    src/Plugin.cpp
    src/Image.cpp
    src/Environment.cpp
    src/Ibl.cpp
    src/loaders/CompressedImage.cpp
    src/Mesh.cpp
    src/Primitives.cpp
    src/Camera.cpp
    src/SceneLoader.cpp
    src/ShaderLibrary.cpp
    src/ForwardRenderer.cpp
    src/Application.cpp
    src/DebugView.cpp
    src/ToneMap.cpp
    src/Renderer.cpp
    src/ThreadPool.cpp
    src/Bvh.cpp
    src/PtScene.cpp
    src/loaders/JsonSceneLoader.cpp
    src/loaders/ObjLoader.cpp
    src/loaders/GltfLoader.cpp
    src/ui/Ui.cpp
    src/ui/UiCpu.cpp
    src/ui/UiDraw.cpp
)

add_library(crcore SHARED ${CORE_SOURCES} ${CORE_HEADERS})
# Mirror the folder layout in IDE project trees (Visual Studio Solution Explorer).
source_group(TREE ${CMAKE_CURRENT_SOURCE_DIR} FILES ${CORE_SOURCES} ${CORE_HEADERS})
target_include_directories(crcore PUBLIC include PRIVATE src)
target_include_directories(crcore SYSTEM PRIVATE ${STB_INCLUDE_DIR})
target_link_libraries(crcore PUBLIC glm::glm Threads::Threads ${CMAKE_DL_LIBS} PRIVATE nlohmann_json::nlohmann_json tinyobjloader tinygltf bcdec imgui::imgui)
if(CR_MESHOPTIMIZER)
    target_link_libraries(crcore PRIVATE meshoptimizer::meshoptimizer)
    target_compile_definitions(crcore PRIVATE CR_HAVE_MESHOPTIMIZER)
endif()
target_compile_definitions(crcore
    PUBLIC
        CR_SHADER_DIR="${PROJECT_SOURCE_DIR}/shaders"
        CR_ASSET_DIR="${PROJECT_SOURCE_DIR}/assets"
    PRIVATE CR_BUILDING_CORE CR_BUILD_CONFIG="$<CONFIG>")
set_target_properties(crcore PROPERTIES CXX_VISIBILITY_PRESET hidden)
cr_set_warnings(crcore)
# Precompiled wrapper headers: the ones almost every file includes and that rarely change. Keep project
# headers that are edited often out of this list, or touching one of them rebuilds everything. Only
# crcore has enough files to pay for one.
option(CR_PCH "Precompile the wrapper headers (cr/base) in crcore" ON)
if(CR_PCH)
    foreach(header Types.h base/Containers.h base/FileSystem.h base/Math.h base/MathTypes.h base/String.h base/Time.h)
        target_precompile_headers(crcore PRIVATE "<cr/${header}$<ANGLE-R>")
    endforeach()
endif()

# DDS / KTX decoder self-test. The decoder is not exported by crcore, so it is compiled in.
add_executable(cr_image_test tests/ImageTest.cpp src/loaders/CompressedImage.cpp src/Ibl.cpp)
target_include_directories(cr_image_test PRIVATE src)
target_link_libraries(cr_image_test PRIVATE crcore bcdec)
set_target_properties(cr_image_test PROPERTIES BUILD_RPATH "$ORIGIN" FOLDER Tests)
cr_set_warnings(cr_image_test)
add_test(NAME image_decoder COMMAND cr_image_test)

# Material model self-test. The DFG table builder is not exported by crcore, so it is compiled in.
add_executable(cr_brdf_test tests/BrdfTest.cpp src/Ibl.cpp)
target_include_directories(cr_brdf_test PRIVATE src)
target_link_libraries(cr_brdf_test PRIVATE crcore)
set_target_properties(cr_brdf_test PROPERTIES BUILD_RPATH "$ORIGIN" FOLDER Tests)
cr_set_warnings(cr_brdf_test)
add_test(NAME brdf COMMAND cr_brdf_test)

# Tone mapping operators (cr/ToneMap.h).
add_executable(cr_tonemap_test tests/ToneMapTest.cpp)
target_link_libraries(cr_tonemap_test PRIVATE crcore)
set_target_properties(cr_tonemap_test PROPERTIES BUILD_RPATH "$ORIGIN" FOLDER Tests)
cr_set_warnings(cr_tonemap_test)
add_test(NAME tonemap COMMAND cr_tonemap_test)

# Scene loading self-test (fixtures in tests/data).
add_executable(cr_scene_test tests/SceneTest.cpp)
target_link_libraries(cr_scene_test PRIVATE crcore)
target_compile_definitions(cr_scene_test PRIVATE CR_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
set_target_properties(cr_scene_test PROPERTIES BUILD_RPATH "$ORIGIN" FOLDER Tests)
cr_set_warnings(cr_scene_test)
add_test(NAME scene_loader COMMAND cr_scene_test)
