cr_add_plugin(render_vkpt
    SOURCES VkPtDevice.cpp VkPathTracer.cpp VkPathTracer.h ../vk/VmaImplementation.cpp ../vk/VulkanTimer.h
    LIBS volk vma cr_glsl)
target_include_directories(cr_render_vkpt PRIVATE ../vk)   # VulkanCommon.h, VulkanTimer.h
