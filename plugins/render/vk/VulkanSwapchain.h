#pragma once

#include "VulkanContext.h"
#include <cr/Types.h>
#include <cr/base/Containers.h>

// Window swapchain. Images are UNORM: shaders apply gamma themselves, as on the GL back buffer.
struct VulkanSwapchain
{
	VkSwapchainKHR Swapchain = VK_NULL_HANDLE;
	VkFormat Format = VK_FORMAT_UNDEFINED;
	VkExtent2D Extent{};
	cr::Array<VkImage> Images;
	cr::Array<VkImageView> Views;
	cr::Array<VkSemaphore> RenderFinished; // one per image: signalled by the submit, waited by present

	bool Create(const VulkanContext& inCtx, u32 inWidth, u32 inHeight, bool inVsync);
	void Destroy(const VulkanContext& inCtx);
};
