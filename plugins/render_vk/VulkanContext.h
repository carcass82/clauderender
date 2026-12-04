#pragma once

#include "VulkanCommon.h"

#include <cr/RenderDevice.h>

#include <string>

// Instance, surface, physical/logical device, queue and memory allocator.
struct VulkanContext {
    VkInstance instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties properties{};
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;   // graphics + compute + present
    uint32_t queueFamily = 0;
    VmaAllocator allocator = VK_NULL_HANDLE;
    bool anisotropy = false;
    VkFormat depthStencilFormat = VK_FORMAT_D32_SFLOAT_S8_UINT;   // what cr::Format::Depth24Stencil8 maps to

    bool Create(cr::IWindow& window, const cr::DeviceOptions& options);
    void Destroy();

    // Number of validation errors/warnings reported so far (with --debug).
    static int s_validationMessages;
};
