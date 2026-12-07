cr_add_plugin(render_vk
    SOURCES
        VulkanDevice.cpp
        VulkanContext.cpp
        VulkanSwapchain.cpp
        VmaImplementation.cpp
        VulkanCommon.h
        VulkanContext.h
        VulkanFormats.h
        VulkanSwapchain.h
        VulkanTimer.h
    LIBS volk vma cr_glsl)
