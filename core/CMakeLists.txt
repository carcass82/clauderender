set(CORE_SOURCES
    src/Log.cpp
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
    src/Renderer.cpp
    src/ThreadPool.cpp
    src/Bvh.cpp
    src/PtScene.cpp
    src/loaders/JsonSceneLoader.cpp
    src/loaders/ObjLoader.cpp
    src/loaders/GltfLoader.cpp
)

add_library(crcore SHARED ${CORE_SOURCES})
target_include_directories(crcore PUBLIC include PRIVATE src)
target_include_directories(crcore SYSTEM PRIVATE ${STB_INCLUDE_DIR})
target_link_libraries(crcore PUBLIC glm::glm Threads::Threads ${CMAKE_DL_LIBS} PRIVATE nlohmann_json::nlohmann_json tinyobjloader tinygltf bcdec)
target_compile_definitions(crcore
    PUBLIC
        CR_SHADER_DIR="${PROJECT_SOURCE_DIR}/shaders"
        CR_ASSET_DIR="${PROJECT_SOURCE_DIR}/assets"
    PRIVATE CR_BUILDING_CORE CR_BUILD_CONFIG="$<CONFIG>")
set_target_properties(crcore PROPERTIES CXX_VISIBILITY_PRESET hidden)
cr_set_warnings(crcore)

# DDS / KTX decoder self-test. The decoder is not exported by crcore, so it is compiled in.
add_executable(cr_image_test tests/ImageTest.cpp src/loaders/CompressedImage.cpp src/Ibl.cpp)
target_include_directories(cr_image_test PRIVATE src)
target_link_libraries(cr_image_test PRIVATE crcore bcdec)
set_target_properties(cr_image_test PROPERTIES BUILD_RPATH "$ORIGIN")
cr_set_warnings(cr_image_test)
add_test(NAME image_decoder COMMAND cr_image_test)
