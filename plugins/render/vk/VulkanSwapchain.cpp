#include "VulkanSwapchain.h"

#include "cr/Log.h"
#include "cr/Types.h"
#include "cr/base/Algorithm.h"
#include "cr/base/Containers.h"
#include "cr/base/Math.h"

bool VulkanSwapchain::Create(const VulkanContext& inCtx, u32 inWidth, u32 inHeight, bool inVsync)
{
	VkSurfaceCapabilitiesKHR caps;
	vkGetPhysicalDeviceSurfaceCapabilitiesKHR(inCtx.PhysicalDevice, inCtx.Surface, &caps);

	u32 count = 0;
	vkGetPhysicalDeviceSurfaceFormatsKHR(inCtx.PhysicalDevice, inCtx.Surface, &count, nullptr);
	cr::Array<VkSurfaceFormatKHR> formats(count);
	vkGetPhysicalDeviceSurfaceFormatsKHR(inCtx.PhysicalDevice, inCtx.Surface, &count, formats.data());
	if (formats.empty())
	{
		cr::LogError("Vulkan: the surface reports no formats");
		return false;
	}
	VkSurfaceFormatKHR chosen{VK_FORMAT_UNDEFINED, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
	for (const VkSurfaceFormatKHR& f : formats)
	{
		if ((f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM) && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)
		{
			chosen = f;
			break;
		}
	}
	if (chosen.format == VK_FORMAT_UNDEFINED)
	{
		// Shaders write gamma-encoded colors: an _SRGB or wider format shows them differently from GL.
		chosen = formats[0];
		cr::LogWarning("Vulkan: no 8-bit UNORM sRGB surface format, using format {}", int(chosen.format));
	}

	vkGetPhysicalDeviceSurfacePresentModesKHR(inCtx.PhysicalDevice, inCtx.Surface, &count, nullptr);
	cr::Array<VkPresentModeKHR> modes(count);
	vkGetPhysicalDeviceSurfacePresentModesKHR(inCtx.PhysicalDevice, inCtx.Surface, &count, modes.data());
	auto has = [&](VkPresentModeKHR inM) { return cr::Find(modes.begin(), modes.end(), inM) != modes.end(); };
	VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR; // always available, = vsync
	if (!inVsync)
	{
		mode = has(VK_PRESENT_MODE_MAILBOX_KHR)     ? VK_PRESENT_MODE_MAILBOX_KHR
		       : has(VK_PRESENT_MODE_IMMEDIATE_KHR) ? VK_PRESENT_MODE_IMMEDIATE_KHR
		                                            : VK_PRESENT_MODE_FIFO_KHR;
	}

	// On Wayland the surface has no size of its own (0xFFFFFFFF): use the window's.
	VkExtent2D extent = caps.currentExtent.width != UINT32_MAX ? caps.currentExtent : VkExtent2D{inWidth, inHeight};
	extent.width = cr::Clamp(extent.width, caps.minImageExtent.width, caps.maxImageExtent.width);
	extent.height = cr::Clamp(extent.height, caps.minImageExtent.height, caps.maxImageExtent.height);
	// A minimized window has a 0x0 surface, although the window may still report its old size
	// (SDL3 on Windows): no swapchain can be made until it is restored.
	if (extent.width == 0 || extent.height == 0)
	{
		return false;
	}

	u32 imageCount = caps.minImageCount + 1;
	if (caps.maxImageCount > 0)
	{
		imageCount = cr::Min(imageCount, caps.maxImageCount);
	}

	VkSwapchainCreateInfoKHR info{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
	info.surface = inCtx.Surface;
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
	info.oldSwapchain = Swapchain; // the caller destroys the old one afterwards
	VkSwapchainKHR created = VK_NULL_HANDLE;
	if (!VK_CHECK(vkCreateSwapchainKHR(inCtx.Device, &info, nullptr, &created)))
	{
		return false;
	}
	Destroy(inCtx);
	Swapchain = created;
	Format = chosen.format;
	Extent = extent;

	vkGetSwapchainImagesKHR(inCtx.Device, Swapchain, &count, nullptr);
	Images.resize(count);
	vkGetSwapchainImagesKHR(inCtx.Device, Swapchain, &count, Images.data());
	for (VkImage image : Images)
	{
		VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
		view.image = image;
		view.viewType = VK_IMAGE_VIEW_TYPE_2D;
		view.format = Format;
		view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
		VkImageView v = VK_NULL_HANDLE;
		VK_CHECK(vkCreateImageView(inCtx.Device, &view, nullptr, &v));
		Views.push_back(v);
		VkSemaphoreCreateInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
		VkSemaphore s = VK_NULL_HANDLE;
		VK_CHECK(vkCreateSemaphore(inCtx.Device, &semaphore, nullptr, &s));
		RenderFinished.push_back(s);
	}
	return true;
}

void VulkanSwapchain::Destroy(const VulkanContext& inCtx)
{
	for (VkImageView v : Views)
	{
		vkDestroyImageView(inCtx.Device, v, nullptr);
	}
	for (VkSemaphore s : RenderFinished)
	{
		vkDestroySemaphore(inCtx.Device, s, nullptr);
	}
	if (Swapchain)
	{
		vkDestroySwapchainKHR(inCtx.Device, Swapchain, nullptr);
	}
	Views.clear();
	RenderFinished.clear();
	Images.clear();
	Swapchain = VK_NULL_HANDLE;
}
