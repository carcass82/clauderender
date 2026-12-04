#include "VulkanSwapchain.h"

#include "cr/Log.h"

#include <algorithm>

bool VulkanSwapchain::Create(const VulkanContext& ctx, uint32_t width, uint32_t height, bool vsync)
{
    VkSurfaceCapabilitiesKHR caps;
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(ctx.physicalDevice, ctx.surface, &caps);

    uint32_t count = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(ctx.physicalDevice, ctx.surface, &count, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(count);
    vkGetPhysicalDeviceSurfaceFormatsKHR(ctx.physicalDevice, ctx.surface, &count, formats.data());
    if (formats.empty()) {
        cr::LogError("Vulkan: the surface reports no formats");
        return false;
    }
    VkSurfaceFormatKHR chosen{VK_FORMAT_UNDEFINED, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
    for (const VkSurfaceFormatKHR& f : formats)
        if ((f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM) &&
            f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            chosen = f;
            break;
        }
    if (chosen.format == VK_FORMAT_UNDEFINED) {
        // Shaders write gamma-encoded colors: an _SRGB or wider format shows them differently from GL.
        chosen = formats[0];
        cr::LogWarning("Vulkan: no 8-bit UNORM sRGB surface format, using format {}", int(chosen.format));
    }

    vkGetPhysicalDeviceSurfacePresentModesKHR(ctx.physicalDevice, ctx.surface, &count, nullptr);
    std::vector<VkPresentModeKHR> modes(count);
    vkGetPhysicalDeviceSurfacePresentModesKHR(ctx.physicalDevice, ctx.surface, &count, modes.data());
    auto has = [&](VkPresentModeKHR m) { return std::find(modes.begin(), modes.end(), m) != modes.end(); };
    VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR;   // always available, = vsync
    if (!vsync) mode = has(VK_PRESENT_MODE_MAILBOX_KHR)     ? VK_PRESENT_MODE_MAILBOX_KHR
                       : has(VK_PRESENT_MODE_IMMEDIATE_KHR) ? VK_PRESENT_MODE_IMMEDIATE_KHR
                                                            : VK_PRESENT_MODE_FIFO_KHR;

    // On Wayland the surface has no size of its own (0xFFFFFFFF): use the window's.
    extent = caps.currentExtent.width != UINT32_MAX ? caps.currentExtent : VkExtent2D{width, height};
    extent.width = std::clamp(extent.width, caps.minImageExtent.width, caps.maxImageExtent.width);
    extent.height = std::clamp(extent.height, caps.minImageExtent.height, caps.maxImageExtent.height);

    uint32_t imageCount = caps.minImageCount + 1;
    if (caps.maxImageCount > 0) imageCount = std::min(imageCount, caps.maxImageCount);

    VkSwapchainCreateInfoKHR info{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    info.surface = ctx.surface;
    info.minImageCount = imageCount;
    info.imageFormat = chosen.format;
    info.imageColorSpace = chosen.colorSpace;
    info.imageExtent = extent;
    info.imageArrayLayers = 1;
    // TRANSFER_SRC: ReadBackbuffer() copies from it.
    info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.preTransform = caps.currentTransform;
    info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    info.presentMode = mode;
    info.clipped = VK_TRUE;
    info.oldSwapchain = swapchain;   // the caller destroys the old one afterwards
    VkSwapchainKHR created = VK_NULL_HANDLE;
    if (!VK_CHECK(vkCreateSwapchainKHR(ctx.device, &info, nullptr, &created))) return false;
    Destroy(ctx);
    swapchain = created;
    format = chosen.format;

    vkGetSwapchainImagesKHR(ctx.device, swapchain, &count, nullptr);
    images.resize(count);
    vkGetSwapchainImagesKHR(ctx.device, swapchain, &count, images.data());
    for (VkImage image : images) {
        VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        view.image = image;
        view.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view.format = format;
        view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView v = VK_NULL_HANDLE;
        VK_CHECK(vkCreateImageView(ctx.device, &view, nullptr, &v));
        views.push_back(v);
        VkSemaphoreCreateInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkSemaphore s = VK_NULL_HANDLE;
        VK_CHECK(vkCreateSemaphore(ctx.device, &semaphore, nullptr, &s));
        renderFinished.push_back(s);
    }
    return true;
}

void VulkanSwapchain::Destroy(const VulkanContext& ctx)
{
    for (VkImageView v : views) vkDestroyImageView(ctx.device, v, nullptr);
    for (VkSemaphore s : renderFinished) vkDestroySemaphore(ctx.device, s, nullptr);
    if (swapchain) vkDestroySwapchainKHR(ctx.device, swapchain, nullptr);
    views.clear();
    renderFinished.clear();
    images.clear();
    swapchain = VK_NULL_HANDLE;
}
