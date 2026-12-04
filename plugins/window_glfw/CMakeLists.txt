cr_add_plugin(window_glfw
    SOURCES GlfwWindow.cpp
    LIBS glfw)
# Vulkan surfaces need the Vulkan headers (libvulkan itself is loaded by GLFW at runtime).
if(TARGET Vulkan::Headers)
    target_link_libraries(cr_window_glfw PRIVATE Vulkan::Headers)
    target_compile_definitions(cr_window_glfw PRIVATE CR_GLFW_VULKAN)
endif()
