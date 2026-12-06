# Header-only libraries vendored in this folder (see README.md for versions).
# SYSTEM: their warnings do not show up in our builds.

add_library(tinyobjloader INTERFACE)
target_include_directories(tinyobjloader SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/tinyobjloader)

add_library(bcdec INTERFACE)
target_include_directories(bcdec SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/bcdec)

add_library(tinygltf INTERFACE)
target_include_directories(tinygltf SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/tinygltf)

# Vulkan helpers, only needed by the Vulkan render kernels.
if(CR_BUILD_RENDER_VK OR CR_BUILD_RENDER_VKPT)
    # VMA: header-only, the implementation is compiled in plugins/render/vk/VmaImplementation.cpp.
    add_library(vma INTERFACE)
    target_include_directories(vma SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/vma)
    target_compile_definitions(vma INTERFACE VMA_STATIC_VULKAN_FUNCTIONS=0 VMA_DYNAMIC_VULKAN_FUNCTIONS=0)

    # Volk: Vulkan meta-loader (loads libvulkan at runtime, so nothing links against it).
    add_library(volk STATIC ${CMAKE_CURRENT_SOURCE_DIR}/volk/volk.c)
    target_include_directories(volk SYSTEM PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/volk)
    target_compile_definitions(volk PUBLIC VK_NO_PROTOTYPES)
    target_link_libraries(volk PUBLIC Vulkan::Headers ${CMAKE_DL_LIBS})
    set_target_properties(volk PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
