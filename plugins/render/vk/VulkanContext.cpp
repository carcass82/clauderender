#include "VulkanContext.h"

#include <cr/Types.h>
#include <cr/Window.h>

#include <algorithm>
#include <cstring>
#include <vector>

int VulkanContext::SValidationMessages = 0;

namespace
{

constexpr const char* kVALIDATION_LAYER = "VK_LAYER_KHRONOS_validation";

const char* const kDEVICE_EXTENSIONS[] = {
	VK_KHR_SWAPCHAIN_EXTENSION_NAME,
	VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME,    // bind-by-slot without descriptor pools
	VK_EXT_DEPTH_CLIP_CONTROL_EXTENSION_NAME, // GL-style [-1, 1] clip-space depth
};

VKAPI_ATTR VkBool32 VKAPI_CALL DebugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT inSeverity,
                                             VkDebugUtilsMessageTypeFlagsEXT /*types*/,
                                             const VkDebugUtilsMessengerCallbackDataEXT* inData,
                                             void* /*user*/)
{
	if (inSeverity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
	{
		cr::LogError("Vulkan validation: {}", inData->pMessage);
		++VulkanContext::SValidationMessages;
	}
	else if (inSeverity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT)
	{
		cr::LogWarning("Vulkan validation: {}", inData->pMessage);
		++VulkanContext::SValidationMessages;
	}
	return VK_FALSE;
}

bool HasExtension(const std::vector<VkExtensionProperties>& inList, const char* inName)
{
	return std::any_of(inList.begin(),
	                   inList.end(),
	                   [&](const VkExtensionProperties& inE) { return std::strcmp(inE.extensionName, inName) == 0; });
}

// Returns the queue family usable for graphics + compute + present, or -1.
int FindQueueFamily(VkPhysicalDevice inGpu, VkSurfaceKHR inSurface)
{
	u32 count = 0;
	vkGetPhysicalDeviceQueueFamilyProperties(inGpu, &count, nullptr);
	std::vector<VkQueueFamilyProperties> families(count);
	vkGetPhysicalDeviceQueueFamilyProperties(inGpu, &count, families.data());
	for (u32 i = 0; i < count; ++i)
	{
		VkBool32 present = VK_FALSE;
		vkGetPhysicalDeviceSurfaceSupportKHR(inGpu, i, inSurface, &present);
		VkQueueFlags need = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
		if ((families[i].queueFlags & need) == need && present)
		{
			return int(i);
		}
	}
	return -1;
}

// Empty string if the GPU can run this kernel, otherwise the reason it cannot.
std::string CheckGpu(VkPhysicalDevice inGpu, VkSurfaceKHR inSurface)
{
	VkPhysicalDeviceProperties props;
	vkGetPhysicalDeviceProperties(inGpu, &props);
	if (props.apiVersion < VK_API_VERSION_1_3)
	{
		return "needs Vulkan 1.3";
	}
	u32 count = 0;
	vkEnumerateDeviceExtensionProperties(inGpu, nullptr, &count, nullptr);
	std::vector<VkExtensionProperties> extensions(count);
	vkEnumerateDeviceExtensionProperties(inGpu, nullptr, &count, extensions.data());
	for (const char* ext : kDEVICE_EXTENSIONS)
	{
		if (!HasExtension(extensions, ext))
		{
			return std::string("missing ") + ext;
		}
	}
	if (FindQueueFamily(inGpu, inSurface) < 0)
	{
		return "no graphics queue that can present to the window";
	}
	return {};
}

} // namespace

bool VulkanContext::Create(cr::IWindow& inWindow, const cr::DeviceOptions& inOptions)
{
	if (!VK_CHECK(volkInitialize()))
	{
		cr::LogError("Vulkan: loader (libvulkan) not found");
		return false;
	}

	// --- Instance ---
	std::vector<const char*> extensions = inWindow.GetVulkanInstanceExtensions();
	if (extensions.empty())
	{
		cr::LogError("Vulkan: the window plugin reports no Vulkan surface extensions");
		return false;
	}
	std::vector<const char*> layers;
	if (inOptions.Debug)
	{
		u32 count = 0;
		vkEnumerateInstanceLayerProperties(&count, nullptr);
		std::vector<VkLayerProperties> available(count);
		vkEnumerateInstanceLayerProperties(&count, available.data());
		bool found = std::any_of(available.begin(),
		                         available.end(),
		                         [](const VkLayerProperties& inL)
		                         { return std::strcmp(inL.layerName, kVALIDATION_LAYER) == 0; });
		if (found)
		{
			layers.push_back(kVALIDATION_LAYER);
			extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
		}
		else
		{
			cr::LogWarning("Vulkan: --debug requested but {} is not installed", kVALIDATION_LAYER);
		}
	}

	VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
	app.pApplicationName = "clauderender";
	app.pEngineName = "clauderender";
	app.apiVersion = VK_API_VERSION_1_3;
	VkInstanceCreateInfo instanceInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
	instanceInfo.pApplicationInfo = &app;
	instanceInfo.enabledLayerCount = u32(layers.size());
	instanceInfo.ppEnabledLayerNames = layers.data();
	instanceInfo.enabledExtensionCount = u32(extensions.size());
	instanceInfo.ppEnabledExtensionNames = extensions.data();
	if (!VK_CHECK(vkCreateInstance(&instanceInfo, nullptr, &Instance)))
	{
		return false;
	}
	volkLoadInstanceOnly(Instance);

	if (!layers.empty())
	{
		VkDebugUtilsMessengerCreateInfoEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
		info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT
		                       | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
		info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT
		                   | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
		info.pfnUserCallback = DebugCallback;
		VK_CHECK(vkCreateDebugUtilsMessengerEXT(Instance, &info, nullptr, &Messenger));
	}

	if (!inWindow.CreateVulkanSurface(Instance, &Surface))
	{
		cr::LogError("Vulkan: the window plugin could not create a surface");
		return false;
	}

	// --- Physical device: --gpu <n>, else the first suitable discrete GPU, else the first suitable one ---
	u32 gpuCount = 0;
	vkEnumeratePhysicalDevices(Instance, &gpuCount, nullptr);
	std::vector<VkPhysicalDevice> gpus(gpuCount);
	vkEnumeratePhysicalDevices(Instance, &gpuCount, gpus.data());
	int chosen = -1;
	for (u32 i = 0; i < gpuCount; ++i)
	{
		VkPhysicalDeviceProperties props;
		vkGetPhysicalDeviceProperties(gpus[i], &props);
		std::string problem = CheckGpu(gpus[i], Surface);
		cr::LogInfo("Vulkan GPU {}: {}{}", i, props.deviceName, problem.empty() ? "" : " (unusable: " + problem + ")");
		if (!problem.empty())
		{
			continue;
		}
		bool discrete = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
		if (chosen < 0 || (discrete && Properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU))
		{
			chosen = int(i);
			Properties = props;
		}
	}
	if (inOptions.GpuIndex >= 0)
	{
		if (inOptions.GpuIndex >= int(gpuCount) || !CheckGpu(gpus[inOptions.GpuIndex], Surface).empty())
		{
			cr::LogError("Vulkan: --gpu {} is not a usable GPU", inOptions.GpuIndex);
			return false;
		}
		chosen = inOptions.GpuIndex;
		vkGetPhysicalDeviceProperties(gpus[chosen], &Properties);
	}
	if (chosen < 0)
	{
		cr::LogError("Vulkan: no usable GPU found");
		return false;
	}
	PhysicalDevice = gpus[chosen];
	QueueFamily = u32(FindQueueFamily(PhysicalDevice, Surface));

	VkPhysicalDeviceFeatures supported;
	vkGetPhysicalDeviceFeatures(PhysicalDevice, &supported);
	Anisotropy = supported.samplerAnisotropy;

	VkFormatProperties d24;
	vkGetPhysicalDeviceFormatProperties(PhysicalDevice, VK_FORMAT_D24_UNORM_S8_UINT, &d24);
	if (d24.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)
	{
		DepthStencilFormat = VK_FORMAT_D24_UNORM_S8_UINT;
	}

	// --- Logical device ---
	float priority = 1.0f;
	VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
	queueInfo.queueFamilyIndex = QueueFamily;
	queueInfo.queueCount = 1;
	queueInfo.pQueuePriorities = &priority;

	VkPhysicalDeviceDepthClipControlFeaturesEXT clipControl{
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT};
	clipControl.depthClipControl = VK_TRUE;
	VkPhysicalDeviceVulkan13Features features13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
	features13.pNext = &clipControl;
	features13.dynamicRendering = VK_TRUE;
	features13.synchronization2 = VK_TRUE;
	features13.shaderDemoteToHelperInvocation = VK_TRUE; // SPIR-V 1.6 compiles `discard` to demote
	VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
	features.pNext = &features13;
	features.features.samplerAnisotropy = supported.samplerAnisotropy;
	features.features.fillModeNonSolid = supported.fillModeNonSolid;

	VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
	deviceInfo.pNext = &features;
	deviceInfo.queueCreateInfoCount = 1;
	deviceInfo.pQueueCreateInfos = &queueInfo;
	deviceInfo.enabledExtensionCount = u32(std::size(kDEVICE_EXTENSIONS));
	deviceInfo.ppEnabledExtensionNames = kDEVICE_EXTENSIONS;
	if (!VK_CHECK(vkCreateDevice(PhysicalDevice, &deviceInfo, nullptr, &Device)))
	{
		return false;
	}
	volkLoadDevice(Device);
	vkGetDeviceQueue(Device, QueueFamily, 0, &Queue);

	// --- Memory allocator (functions come from Volk) ---
	VmaAllocatorCreateInfo allocatorInfo{};
	allocatorInfo.physicalDevice = PhysicalDevice;
	allocatorInfo.device = Device;
	allocatorInfo.instance = Instance;
	allocatorInfo.vulkanApiVersion = VK_API_VERSION_1_3;
	VmaVulkanFunctions functions{};
	if (!VK_CHECK(vmaImportVulkanFunctionsFromVolk(&allocatorInfo, &functions)))
	{
		return false;
	}
	allocatorInfo.pVulkanFunctions = &functions;
	if (!VK_CHECK(vmaCreateAllocator(&allocatorInfo, &Allocator)))
	{
		return false;
	}

	cr::LogInfo("Vulkan: using GPU {} ({})", chosen, Properties.deviceName);
	return true;
}

void VulkanContext::Destroy()
{
	if (Allocator)
	{
		vmaDestroyAllocator(Allocator);
	}
	if (Device)
	{
		vkDestroyDevice(Device, nullptr);
	}
	if (Surface)
	{
		vkDestroySurfaceKHR(Instance, Surface, nullptr);
	}
	if (Messenger)
	{
		vkDestroyDebugUtilsMessengerEXT(Instance, Messenger, nullptr);
	}
	if (Instance)
	{
		vkDestroyInstance(Instance, nullptr);
	}
	*this = {};
}
