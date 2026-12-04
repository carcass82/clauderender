// Vulkan ray tracing path tracer render kernel. Like `pt` and `cuda` it does not rasterize: it provides
// its own IRenderer (VkPathTracer) and presents through IWindow::PresentPixels(), so it needs no
// surface or swapchain.

#include "VkPathTracer.h"

#include <cr/Plugin.h>

#include <algorithm>
#include <cstring>
#include <vector>

namespace {

using namespace cr;

constexpr const char* kValidationLayer = "VK_LAYER_KHRONOS_validation";

const char* const kDeviceExtensions[] = {
    VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
    VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
    VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,   // required by acceleration structures
};

VKAPI_ATTR VkBool32 VKAPI_CALL DebugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                             VkDebugUtilsMessageTypeFlagsEXT /*types*/,
                                             const VkDebugUtilsMessengerCallbackDataEXT* data, void* /*user*/)
{
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
        LogError("Vulkan validation: {}", data->pMessage);
    else
        LogWarning("Vulkan validation: {}", data->pMessage);
    return VK_FALSE;
}

int FindQueueFamily(VkPhysicalDevice gpu)
{
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, families.data());
    for (uint32_t i = 0; i < count; ++i)
        if (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) return int(i);
    return -1;
}

// Empty string if the GPU can run this kernel, otherwise the reason it cannot.
std::string CheckGpu(VkPhysicalDevice gpu)
{
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(gpu, &props);
    if (props.apiVersion < VK_API_VERSION_1_3) return "needs Vulkan 1.3";
    uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> extensions(count);
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, extensions.data());
    for (const char* name : kDeviceExtensions)
        if (std::none_of(extensions.begin(), extensions.end(),
                         [&](const VkExtensionProperties& e) { return std::strcmp(e.extensionName, name) == 0; }))
            return std::string("missing ") + name;
    VkPhysicalDeviceFeatures features;
    vkGetPhysicalDeviceFeatures(gpu, &features);
    if (!features.shaderInt64) return "missing shaderInt64";
    if (FindQueueFamily(gpu) < 0) return "no compute queue";
    return {};
}

class VkPtDevice final : public RendererOnlyDevice {
public:
    ~VkPtDevice() override { Shutdown(); }

    bool Init(IWindow& window, const DeviceOptions& options) override
    {
        if (!CreateInstance(options.debug) || !CreateDevice(options.gpuIndex)) return false;
        return RendererOnlyDevice::Init(window, options);
    }

    void Shutdown() override
    {
        if (m_context.allocator) vmaDestroyAllocator(m_context.allocator);
        if (m_context.device) vkDestroyDevice(m_context.device, nullptr);
        if (m_messenger) vkDestroyDebugUtilsMessengerEXT(m_instance, m_messenger, nullptr);
        if (m_instance) vkDestroyInstance(m_instance, nullptr);
        m_context = {};
        m_messenger = VK_NULL_HANDLE;
        m_instance = VK_NULL_HANDLE;
    }

    std::unique_ptr<IRenderer> CreateRenderer() override
    {
        return std::make_unique<VkPathTracer>(m_context, *m_window, Framebuffer());
    }

private:
    bool CreateInstance(bool debug)
    {
        if (!VK_CHECK(volkInitialize())) {
            LogError("Vulkan: loader (libvulkan) not found");
            return false;
        }
        std::vector<const char*> layers, extensions;
        if (debug) {
            uint32_t count = 0;
            vkEnumerateInstanceLayerProperties(&count, nullptr);
            std::vector<VkLayerProperties> available(count);
            vkEnumerateInstanceLayerProperties(&count, available.data());
            if (std::any_of(available.begin(), available.end(), [](const VkLayerProperties& l) {
                    return std::strcmp(l.layerName, kValidationLayer) == 0;
                })) {
                layers.push_back(kValidationLayer);
                extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            } else {
                LogWarning("Vulkan: --debug requested but {} is not installed", kValidationLayer);
            }
        }
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = app.pEngineName = "clauderender";
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        info.pApplicationInfo = &app;
        info.enabledLayerCount = uint32_t(layers.size());
        info.ppEnabledLayerNames = layers.data();
        info.enabledExtensionCount = uint32_t(extensions.size());
        info.ppEnabledExtensionNames = extensions.data();
        if (!VK_CHECK(vkCreateInstance(&info, nullptr, &m_instance))) return false;
        volkLoadInstanceOnly(m_instance);

        if (!layers.empty()) {
            VkDebugUtilsMessengerCreateInfoEXT messenger{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
            messenger.messageSeverity =
                VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
            messenger.messageType =
                VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
            messenger.pfnUserCallback = DebugCallback;
            VK_CHECK(vkCreateDebugUtilsMessengerEXT(m_instance, &messenger, nullptr, &m_messenger));
        }
        return true;
    }

    // --gpu <n>, else the first suitable discrete GPU, else the first suitable one.
    bool CreateDevice(int gpuIndex)
    {
        uint32_t count = 0;
        vkEnumeratePhysicalDevices(m_instance, &count, nullptr);
        std::vector<VkPhysicalDevice> gpus(count);
        vkEnumeratePhysicalDevices(m_instance, &count, gpus.data());
        int chosen = -1;
        bool chosenDiscrete = false;
        for (uint32_t i = 0; i < count; ++i) {
            VkPhysicalDeviceProperties props;
            vkGetPhysicalDeviceProperties(gpus[i], &props);
            const std::string problem = CheckGpu(gpus[i]);
            LogInfo("Vulkan GPU {}: {}{}", i, props.deviceName, problem.empty() ? "" : " (unusable: " + problem + ")");
            const bool discrete = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
            if (problem.empty() && (chosen < 0 || (discrete && !chosenDiscrete))) {
                chosen = int(i);
                chosenDiscrete = discrete;
            }
        }
        if (gpuIndex >= 0) {
            if (gpuIndex >= int(count) || !CheckGpu(gpus[gpuIndex]).empty()) {
                LogError("Vulkan: --gpu {} is not a usable GPU", gpuIndex);
                return false;
            }
            chosen = gpuIndex;
        }
        if (chosen < 0) {
            LogError("Vulkan: no GPU with KHR ray tracing found");
            return false;
        }
        m_context.physicalDevice = gpus[chosen];
        m_context.queueFamily = uint32_t(FindQueueFamily(m_context.physicalDevice));

        const float priority = 1.0f;
        VkDeviceQueueCreateInfo queue{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queue.queueFamilyIndex = m_context.queueFamily;
        queue.queueCount = 1;
        queue.pQueuePriorities = &priority;

        VkPhysicalDeviceRayTracingPipelineFeaturesKHR rayTracing{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
        rayTracing.rayTracingPipeline = VK_TRUE;
        VkPhysicalDeviceAccelerationStructureFeaturesKHR accel{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, &rayTracing};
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
        info.enabledExtensionCount = uint32_t(std::size(kDeviceExtensions));
        info.ppEnabledExtensionNames = kDeviceExtensions;
        if (!VK_CHECK(vkCreateDevice(m_context.physicalDevice, &info, nullptr, &m_context.device))) return false;
        volkLoadDevice(m_context.device);
        vkGetDeviceQueue(m_context.device, m_context.queueFamily, 0, &m_context.queue);

        VmaAllocatorCreateInfo allocator{};
        allocator.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
        allocator.physicalDevice = m_context.physicalDevice;
        allocator.device = m_context.device;
        allocator.instance = m_instance;
        allocator.vulkanApiVersion = VK_API_VERSION_1_3;
        VmaVulkanFunctions functions{};
        if (!VK_CHECK(vmaImportVulkanFunctionsFromVolk(&allocator, &functions))) return false;
        allocator.pVulkanFunctions = &functions;
        if (!VK_CHECK(vmaCreateAllocator(&allocator, &m_context.allocator))) return false;

        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(m_context.physicalDevice, &props);
        LogInfo("Vulkan: using GPU {} ({})", chosen, props.deviceName);
        m_caps.apiName = "Vulkan ray tracing path tracer";
        m_caps.deviceName = props.deviceName;
        return true;
    }

    VkInstance m_instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT m_messenger = VK_NULL_HANDLE;
    VkPtContext m_context;
};

} // namespace

CR_DECLARE_PLUGIN(Render, "vkpt", VkPtDevice)
