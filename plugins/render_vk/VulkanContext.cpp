#include "VulkanContext.h"

#include <cr/Window.h>

#include <algorithm>
#include <cstring>
#include <vector>

int VulkanContext::s_validationMessages = 0;

namespace {

constexpr const char* kValidationLayer = "VK_LAYER_KHRONOS_validation";

const char* const kDeviceExtensions[] = {
    VK_KHR_SWAPCHAIN_EXTENSION_NAME,
    VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME,      // bind-by-slot without descriptor pools
    VK_EXT_DEPTH_CLIP_CONTROL_EXTENSION_NAME,   // GL-style [-1, 1] clip-space depth
};

VKAPI_ATTR VkBool32 VKAPI_CALL DebugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                             VkDebugUtilsMessageTypeFlagsEXT /*types*/,
                                             const VkDebugUtilsMessengerCallbackDataEXT* data, void* /*user*/)
{
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        cr::LogError("Vulkan validation: {}", data->pMessage);
        ++VulkanContext::s_validationMessages;
    } else if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        cr::LogWarning("Vulkan validation: {}", data->pMessage);
        ++VulkanContext::s_validationMessages;
    }
    return VK_FALSE;
}

bool HasExtension(const std::vector<VkExtensionProperties>& list, const char* name)
{
    return std::any_of(list.begin(), list.end(), [&](const VkExtensionProperties& e) {
        return std::strcmp(e.extensionName, name) == 0;
    });
}

// Returns the queue family usable for graphics + compute + present, or -1.
int FindQueueFamily(VkPhysicalDevice gpu, VkSurfaceKHR surface)
{
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, families.data());
    for (uint32_t i = 0; i < count; ++i) {
        VkBool32 present = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(gpu, i, surface, &present);
        VkQueueFlags need = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
        if ((families[i].queueFlags & need) == need && present) return int(i);
    }
    return -1;
}

// Empty string if the GPU can run this kernel, otherwise the reason it cannot.
std::string CheckGpu(VkPhysicalDevice gpu, VkSurfaceKHR surface)
{
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(gpu, &props);
    if (props.apiVersion < VK_API_VERSION_1_3) return "needs Vulkan 1.3";
    uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> extensions(count);
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, extensions.data());
    for (const char* ext : kDeviceExtensions)
        if (!HasExtension(extensions, ext)) return std::string("missing ") + ext;
    if (FindQueueFamily(gpu, surface) < 0) return "no graphics queue that can present to the window";
    return {};
}

} // namespace

bool VulkanContext::Create(cr::IWindow& window, const cr::DeviceOptions& options)
{
    if (!VK_CHECK(volkInitialize())) {
        cr::LogError("Vulkan: loader (libvulkan) not found");
        return false;
    }

    // --- Instance ---
    std::vector<const char*> extensions = window.GetVulkanInstanceExtensions();
    if (extensions.empty()) {
        cr::LogError("Vulkan: the window plugin reports no Vulkan surface extensions");
        return false;
    }
    std::vector<const char*> layers;
    if (options.debug) {
        uint32_t count = 0;
        vkEnumerateInstanceLayerProperties(&count, nullptr);
        std::vector<VkLayerProperties> available(count);
        vkEnumerateInstanceLayerProperties(&count, available.data());
        bool found = std::any_of(available.begin(), available.end(),
                                 [](const VkLayerProperties& l) { return std::strcmp(l.layerName, kValidationLayer) == 0; });
        if (found) {
            layers.push_back(kValidationLayer);
            extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        } else {
            cr::LogWarning("Vulkan: --debug requested but {} is not installed", kValidationLayer);
        }
    }

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "clauderender";
    app.pEngineName = "clauderender";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo instanceInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instanceInfo.pApplicationInfo = &app;
    instanceInfo.enabledLayerCount = uint32_t(layers.size());
    instanceInfo.ppEnabledLayerNames = layers.data();
    instanceInfo.enabledExtensionCount = uint32_t(extensions.size());
    instanceInfo.ppEnabledExtensionNames = extensions.data();
    if (!VK_CHECK(vkCreateInstance(&instanceInfo, nullptr, &instance))) return false;
    volkLoadInstanceOnly(instance);

    if (!layers.empty()) {
        VkDebugUtilsMessengerCreateInfoEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
        info.messageSeverity =
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        info.pfnUserCallback = DebugCallback;
        VK_CHECK(vkCreateDebugUtilsMessengerEXT(instance, &info, nullptr, &messenger));
    }

    if (!window.CreateVulkanSurface(instance, &surface)) {
        cr::LogError("Vulkan: the window plugin could not create a surface");
        return false;
    }

    // --- Physical device: --gpu <n>, else the first suitable discrete GPU, else the first suitable one ---
    uint32_t gpuCount = 0;
    vkEnumeratePhysicalDevices(instance, &gpuCount, nullptr);
    std::vector<VkPhysicalDevice> gpus(gpuCount);
    vkEnumeratePhysicalDevices(instance, &gpuCount, gpus.data());
    int chosen = -1;
    for (uint32_t i = 0; i < gpuCount; ++i) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(gpus[i], &props);
        std::string problem = CheckGpu(gpus[i], surface);
        cr::LogInfo("Vulkan GPU {}: {}{}", i, props.deviceName, problem.empty() ? "" : " (unusable: " + problem + ")");
        if (!problem.empty()) continue;
        bool discrete = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
        if (chosen < 0 || (discrete && properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)) {
            chosen = int(i);
            properties = props;
        }
    }
    if (options.gpuIndex >= 0) {
        if (options.gpuIndex >= int(gpuCount) || !CheckGpu(gpus[options.gpuIndex], surface).empty()) {
            cr::LogError("Vulkan: --gpu {} is not a usable GPU", options.gpuIndex);
            return false;
        }
        chosen = options.gpuIndex;
        vkGetPhysicalDeviceProperties(gpus[chosen], &properties);
    }
    if (chosen < 0) {
        cr::LogError("Vulkan: no usable GPU found");
        return false;
    }
    physicalDevice = gpus[chosen];
    queueFamily = uint32_t(FindQueueFamily(physicalDevice, surface));

    VkPhysicalDeviceFeatures supported;
    vkGetPhysicalDeviceFeatures(physicalDevice, &supported);
    anisotropy = supported.samplerAnisotropy;

    VkFormatProperties d24;
    vkGetPhysicalDeviceFormatProperties(physicalDevice, VK_FORMAT_D24_UNORM_S8_UINT, &d24);
    if (d24.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)
        depthStencilFormat = VK_FORMAT_D24_UNORM_S8_UINT;

    // --- Logical device ---
    float priority = 1.0f;
    VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queueInfo.queueFamilyIndex = queueFamily;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &priority;

    VkPhysicalDeviceDepthClipControlFeaturesEXT clipControl{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT};
    clipControl.depthClipControl = VK_TRUE;
    VkPhysicalDeviceVulkan13Features features13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    features13.pNext = &clipControl;
    features13.dynamicRendering = VK_TRUE;
    features13.synchronization2 = VK_TRUE;
    features13.shaderDemoteToHelperInvocation = VK_TRUE;   // SPIR-V 1.6 compiles `discard` to demote
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    features.pNext = &features13;
    features.features.samplerAnisotropy = supported.samplerAnisotropy;
    features.features.fillModeNonSolid = supported.fillModeNonSolid;

    VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    deviceInfo.pNext = &features;
    deviceInfo.queueCreateInfoCount = 1;
    deviceInfo.pQueueCreateInfos = &queueInfo;
    deviceInfo.enabledExtensionCount = uint32_t(std::size(kDeviceExtensions));
    deviceInfo.ppEnabledExtensionNames = kDeviceExtensions;
    if (!VK_CHECK(vkCreateDevice(physicalDevice, &deviceInfo, nullptr, &device))) return false;
    volkLoadDevice(device);
    vkGetDeviceQueue(device, queueFamily, 0, &queue);

    // --- Memory allocator (functions come from Volk) ---
    VmaAllocatorCreateInfo allocatorInfo{};
    allocatorInfo.physicalDevice = physicalDevice;
    allocatorInfo.device = device;
    allocatorInfo.instance = instance;
    allocatorInfo.vulkanApiVersion = VK_API_VERSION_1_3;
    VmaVulkanFunctions functions{};
    if (!VK_CHECK(vmaImportVulkanFunctionsFromVolk(&allocatorInfo, &functions))) return false;
    allocatorInfo.pVulkanFunctions = &functions;
    if (!VK_CHECK(vmaCreateAllocator(&allocatorInfo, &allocator))) return false;

    cr::LogInfo("Vulkan: using GPU {} ({})", chosen, properties.deviceName);
    return true;
}

void VulkanContext::Destroy()
{
    if (allocator) vmaDestroyAllocator(allocator);
    if (device) vkDestroyDevice(device, nullptr);
    if (surface) vkDestroySurfaceKHR(instance, surface, nullptr);
    if (messenger) vkDestroyDebugUtilsMessengerEXT(instance, messenger, nullptr);
    if (instance) vkDestroyInstance(instance, nullptr);
    *this = {};
}

const char* VkResultName(VkResult result)
{
    switch (result) {
    case VK_SUCCESS: return "VK_SUCCESS";
    case VK_NOT_READY: return "VK_NOT_READY";
    case VK_TIMEOUT: return "VK_TIMEOUT";
    case VK_SUBOPTIMAL_KHR: return "VK_SUBOPTIMAL_KHR";
    case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
    case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
    case VK_ERROR_LAYER_NOT_PRESENT: return "VK_ERROR_LAYER_NOT_PRESENT";
    case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
    case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
    case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
    case VK_ERROR_FORMAT_NOT_SUPPORTED: return "VK_ERROR_FORMAT_NOT_SUPPORTED";
    case VK_ERROR_SURFACE_LOST_KHR: return "VK_ERROR_SURFACE_LOST_KHR";
    case VK_ERROR_OUT_OF_DATE_KHR: return "VK_ERROR_OUT_OF_DATE_KHR";
    default: return "VkResult (see vulkan_core.h)";
    }
}
