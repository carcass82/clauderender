#pragma once

#include "VulkanCommon.h"

#include <cr/RenderDevice.h>
#include <cr/Types.h>

#include <string>

// Instance, surface, physical/logical device, queue and memory allocator.
struct VulkanContext
{
	VkInstance Instance = VK_NULL_HANDLE;
	VkDebugUtilsMessengerEXT Messenger = VK_NULL_HANDLE;
	VkSurfaceKHR Surface = VK_NULL_HANDLE;
	VkPhysicalDevice PhysicalDevice = VK_NULL_HANDLE;
	VkPhysicalDeviceProperties Properties{};
	VkDevice Device = VK_NULL_HANDLE;
	VkQueue Queue = VK_NULL_HANDLE; // graphics + compute + present
	u32 QueueFamily = 0;
	VmaAllocator Allocator = VK_NULL_HANDLE;
	bool Anisotropy = false;
	VkFormat DepthStencilFormat = VK_FORMAT_D32_SFLOAT_S8_UINT; // what cr::Format::Depth24Stencil8 maps to

	bool Create(cr::IWindow& inWindow, const cr::DeviceOptions& inOptions);
	void Destroy();

	// Number of validation errors/warnings reported so far (with --debug).
	static int SValidationMessages;
};
