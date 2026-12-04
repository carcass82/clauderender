cr_add_plugin(render_vkpt
    SOURCES VkPtDevice.cpp VkPathTracer.cpp ../render_vk/VmaImplementation.cpp
    LIBS volk vma cr_glsl)
target_include_directories(cr_render_vkpt PRIVATE ../render_vk)   # VulkanCommon.h
