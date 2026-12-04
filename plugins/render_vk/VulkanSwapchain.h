#pragma once

#include "VulkanContext.h"

#include <vector>

// Window swapchain. Images are UNORM: shaders apply gamma themselves, as on the GL back buffer.
struct VulkanSwapchain {
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent2D extent{};
    std::vector<VkImage> images;
    std::vector<VkImageView> views;
    std::vector<VkSemaphore> renderFinished;   // one per image: signalled by the submit, waited by present

    bool Create(const VulkanContext& ctx, uint32_t width, uint32_t height, bool vsync);
    void Destroy(const VulkanContext& ctx);
};
