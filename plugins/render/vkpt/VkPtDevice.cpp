// Vulkan ray tracing path tracer render kernel. Like `pt` and `cuda` it does not rasterize: it provides
// its own IRenderer (VkPathTracer) and presents through IWindow::PresentPixels(), so it needs no
// surface or swapchain.

#include "VkPathTracer.h"

#include <cr/Plugin.h>
#include <cr/Types.h>

#include <algorithm>
#include <cstring>
#include <vector>

namespace
{

using namespace cr;

constexpr const char* kVALIDATION_LAYER = "VK_LAYER_KHRONOS_validation";

const char* const kDEVICE_EXTENSIONS[] = {
	VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
	VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
	VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME, // required by acceleration structures
};

VKAPI_ATTR VkBool32 VKAPI_CALL DebugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT inSeverity,
                                             VkDebugUtilsMessageTypeFlagsEXT /*types*/,
                                             const VkDebugUtilsMessengerCallbackDataEXT* inData,
                                             void* /*user*/)
{
	if (inSeverity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
	{
		LogError("Vulkan validation: {}", inData->pMessage);
	}
	else
	{
		LogWarning("Vulkan validation: {}", inData->pMessage);
	}
	return VK_FALSE;
}

int FindQueueFamily(VkPhysicalDevice inGpu)
{
	u32 count = 0;
	vkGetPhysicalDeviceQueueFamilyProperties(inGpu, &count, nullptr);
	std::vector<VkQueueFamilyProperties> families(count);
	vkGetPhysicalDeviceQueueFamilyProperties(inGpu, &count, families.data());
	for (u32 i = 0; i < count; ++i)
	{
		if (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT)
		{
			return int(i);
		}
	}
	return -1;
}

// Empty string if the GPU can run this kernel, otherwise the reason it cannot.
std::string CheckGpu(VkPhysicalDevice inGpu)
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
	for (const char* name : kDEVICE_EXTENSIONS)
	{
		if (std::none_of(extensions.begin(),
		                 extensions.end(),
		                 [&](const VkExtensionProperties& inE) { return std::strcmp(inE.extensionName, name) == 0; }))
		{
			return std::string("missing ") + name;
		}
	}
	VkPhysicalDeviceFeatures features;
	vkGetPhysicalDeviceFeatures(inGpu, &features);
	if (!features.shaderInt64)
	{
		return "missing shaderInt64";
	}
	if (FindQueueFamily(inGpu) < 0)
	{
		return "no compute queue";
	}
	return {};
}

class VkPtDevice final : public RendererOnlyDevice
{
public:
	~VkPtDevice() override { Shutdown(); }

	bool Init(IWindow& inWindow, const DeviceOptions& inOptions) override
	{
		if (!CreateInstance(inOptions.Debug) || !CreateDevice(inOptions.GpuIndex))
		{
			return false;
		}
		return RendererOnlyDevice::Init(inWindow, inOptions);
	}

	void Shutdown() override
	{
		if (Context.Allocator)
		{
			vmaDestroyAllocator(Context.Allocator);
		}
		if (Context.Device)
		{
			vkDestroyDevice(Context.Device, nullptr);
		}
		if (Messenger)
		{
			vkDestroyDebugUtilsMessengerEXT(Instance, Messenger, nullptr);
		}
		if (Instance)
		{
			vkDestroyInstance(Instance, nullptr);
		}
		Context = {};
		Messenger = VK_NULL_HANDLE;
		Instance = VK_NULL_HANDLE;
	}

	std::unique_ptr<IRenderer> CreateRenderer() override
	{
		return std::make_unique<VkPathTracer>(Context, *Window, Framebuffer());
	}

private:
	bool CreateInstance(bool inDebug)
	{
		if (!VK_CHECK(volkInitialize()))
		{
			LogError("Vulkan: loader (libvulkan) not found");
			return false;
		}
		std::vector<const char*> layers, extensions;
		if (inDebug)
		{
			u32 count = 0;
			vkEnumerateInstanceLayerProperties(&count, nullptr);
			std::vector<VkLayerProperties> available(count);
			vkEnumerateInstanceLayerProperties(&count, available.data());
			if (std::any_of(available.begin(),
			                available.end(),
			                [](const VkLayerProperties& inL)
			                { return std::strcmp(inL.layerName, kVALIDATION_LAYER) == 0; }))
			{
				layers.push_back(kVALIDATION_LAYER);
				extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
			}
			else
			{
				LogWarning("Vulkan: --debug requested but {} is not installed", kVALIDATION_LAYER);
			}
		}
		VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
		app.pApplicationName = app.pEngineName = "clauderender";
		app.apiVersion = VK_API_VERSION_1_3;
		VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
		info.pApplicationInfo = &app;
		info.enabledLayerCount = u32(layers.size());
		info.ppEnabledLayerNames = layers.data();
		info.enabledExtensionCount = u32(extensions.size());
		info.ppEnabledExtensionNames = extensions.data();
		if (!VK_CHECK(vkCreateInstance(&info, nullptr, &Instance)))
		{
			return false;
		}
		volkLoadInstanceOnly(Instance);

		if (!layers.empty())
		{
			VkDebugUtilsMessengerCreateInfoEXT messenger{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
			messenger.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT
			                            | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
			messenger.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT
			                        | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
			messenger.pfnUserCallback = DebugCallback;
			VK_CHECK(vkCreateDebugUtilsMessengerEXT(Instance, &messenger, nullptr, &Messenger));
		}
		return true;
	}

	// --gpu <n>, else the first suitable discrete GPU, else the first suitable one.
	bool CreateDevice(int inGpuIndex)
	{
		u32 count = 0;
		vkEnumeratePhysicalDevices(Instance, &count, nullptr);
		std::vector<VkPhysicalDevice> gpus(count);
		vkEnumeratePhysicalDevices(Instance, &count, gpus.data());
		int chosen = -1;
		bool chosenDiscrete = false;
		for (u32 i = 0; i < count; ++i)
		{
			VkPhysicalDeviceProperties props;
			vkGetPhysicalDeviceProperties(gpus[i], &props);
			const std::string problem = CheckGpu(gpus[i]);
			LogInfo("Vulkan GPU {}: {}{}", i, props.deviceName, problem.empty() ? "" : " (unusable: " + problem + ")");
			const bool discrete = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
			if (problem.empty() && (chosen < 0 || (discrete && !chosenDiscrete)))
			{
				chosen = int(i);
				chosenDiscrete = discrete;
			}
		}
		if (inGpuIndex >= 0)
		{
			if (inGpuIndex >= int(count) || !CheckGpu(gpus[inGpuIndex]).empty())
			{
				LogError("Vulkan: --gpu {} is not a usable GPU", inGpuIndex);
				return false;
			}
			chosen = inGpuIndex;
		}
		if (chosen < 0)
		{
			LogError("Vulkan: no GPU with KHR ray tracing found");
			return false;
		}
		Context.PhysicalDevice = gpus[chosen];
		Context.QueueFamily = u32(FindQueueFamily(Context.PhysicalDevice));

		const float priority = 1.0f;
		VkDeviceQueueCreateInfo queue{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
		queue.queueFamilyIndex = Context.QueueFamily;
		queue.queueCount = 1;
		queue.pQueuePriorities = &priority;

		VkPhysicalDeviceRayTracingPipelineFeaturesKHR rayTracing{
			VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
		rayTracing.rayTracingPipeline = VK_TRUE;
		VkPhysicalDeviceAccelerationStructureFeaturesKHR
			accel{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, &rayTracing};
		accel.accelerationStructure = VK_TRUE;
		VkPhysicalDeviceVulkan13Features features13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &accel};
		features13.synchronization2 = VK_TRUE;
		VkPhysicalDeviceVulkan12Features features12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &features13};
		features12.bufferDeviceAddress = VK_TRUE;
		features12.scalarBlockLayout = VK_TRUE;
		VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &features12};
		features.features.shaderInt64 = VK_TRUE;

		VkDeviceCreateInfo info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &features};
		info.queueCreateInfoCount = 1;
		info.pQueueCreateInfos = &queue;
		info.enabledExtensionCount = u32(std::size(kDEVICE_EXTENSIONS));
		info.ppEnabledExtensionNames = kDEVICE_EXTENSIONS;
		if (!VK_CHECK(vkCreateDevice(Context.PhysicalDevice, &info, nullptr, &Context.Device)))
		{
			return false;
		}
		volkLoadDevice(Context.Device);
		vkGetDeviceQueue(Context.Device, Context.QueueFamily, 0, &Context.Queue);

		VmaAllocatorCreateInfo allocator{};
		allocator.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
		allocator.physicalDevice = Context.PhysicalDevice;
		allocator.device = Context.Device;
		allocator.instance = Instance;
		allocator.vulkanApiVersion = VK_API_VERSION_1_3;
		VmaVulkanFunctions functions{};
		if (!VK_CHECK(vmaImportVulkanFunctionsFromVolk(&allocator, &functions)))
		{
			return false;
		}
		allocator.pVulkanFunctions = &functions;
		if (!VK_CHECK(vmaCreateAllocator(&allocator, &Context.Allocator)))
		{
			return false;
		}

		VkPhysicalDeviceProperties props;
		vkGetPhysicalDeviceProperties(Context.PhysicalDevice, &props);
		LogInfo("Vulkan: using GPU {} ({})", chosen, props.deviceName);
		CapsInfo.ApiName = "Vulkan ray tracing path tracer";
		CapsInfo.DeviceName = props.deviceName;
		return true;
	}

	VkInstance Instance = VK_NULL_HANDLE;
	VkDebugUtilsMessengerEXT Messenger = VK_NULL_HANDLE;
	VkPtContext Context;
};

} // namespace

CR_DECLARE_PLUGIN(eRENDER, "vkpt", VkPtDevice)
