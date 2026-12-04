cr_add_plugin(render_vk
    SOURCES
        VulkanDevice.cpp
        VulkanContext.cpp
        VulkanSwapchain.cpp
        VmaImplementation.cpp
    LIBS volk vma cr_glsl)
