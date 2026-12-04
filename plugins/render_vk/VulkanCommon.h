#pragma once

// Every Vulkan file of the plugin includes this: Volk provides the function pointers
// (VK_NO_PROTOTYPES is set by the build), VMA allocates memory.
#include <volk.h>
#include <vk_mem_alloc.h>

#include <cr/Log.h>

const char* VkResultName(VkResult result);

// Logs failing Vulkan calls with the expression text. Returns true on success.
#define VK_CHECK(expr) VkCheck((expr), #expr)
inline bool VkCheck(VkResult result, const char* expr)
{
    if (result >= VK_SUCCESS) return true;
    cr::LogError("Vulkan: {} failed: {}", expr, VkResultName(result));
    return false;
}
