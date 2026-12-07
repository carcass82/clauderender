#pragma once

// GPU timing with timestamp queries, in pairs (begin, end). Shared by the vk and vkpt kernels.

#include "VulkanCommon.h"

#include <cr/Types.h>
#include <cr/base/Containers.h>

struct VulkanTimer
{
	VkQueryPool Pool = VK_NULL_HANDLE; // stays null when the queue cannot write timestamps
	u64 Mask = 0;                      // the queue's valid timestamp bits
	double NsPerTick = 0.0;

	void Create(VkPhysicalDevice inGpu, VkDevice inDevice, u32 inQueueFamily, u32 inPairs)
	{
		u32 count = 0;
		vkGetPhysicalDeviceQueueFamilyProperties(inGpu, &count, nullptr);
		cr::Array<VkQueueFamilyProperties> families(count);
		vkGetPhysicalDeviceQueueFamilyProperties(inGpu, &count, families.data());
		const u32 bits = inQueueFamily < count ? families[inQueueFamily].timestampValidBits : 0;
		if (bits == 0)
		{
			return;
		}
		Mask = bits >= 64 ? ~u64(0) : (u64(1) << bits) - 1;
		VkPhysicalDeviceProperties properties;
		vkGetPhysicalDeviceProperties(inGpu, &properties);
		NsPerTick = properties.limits.timestampPeriod;
		VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
		info.queryType = VK_QUERY_TYPE_TIMESTAMP;
		info.queryCount = inPairs * 2;
		if (!VK_CHECK(vkCreateQueryPool(inDevice, &info, nullptr, &Pool)))
		{
			Pool = VK_NULL_HANDLE;
		}
	}

	void Destroy(VkDevice inDevice)
	{
		vkDestroyQueryPool(inDevice, Pool, nullptr);
		Pool = VK_NULL_HANDLE;
	}

	// Outside a render pass, before the pair is written again.
	void Reset(VkCommandBuffer inCommands, u32 inPair) const
	{
		if (Pool)
		{
			vkCmdResetQueryPool(inCommands, Pool, inPair * 2, 2);
		}
	}

	void Begin(VkCommandBuffer inCommands, u32 inPair) const { Write(inCommands, inPair * 2); }
	void End(VkCommandBuffer inCommands, u32 inPair) const { Write(inCommands, inPair * 2 + 1); }

	// Milliseconds of a pair whose commands have finished; negative when not available.
	float Read(VkDevice inDevice, u32 inPair) const
	{
		u64 ticks[2]{};
		if (!Pool || vkGetQueryPoolResults(inDevice, Pool, inPair * 2, 2, sizeof(ticks), ticks, sizeof(u64), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
		{
			return -1.0f;
		}
		return float(double((ticks[1] - ticks[0]) & Mask) * NsPerTick * 1e-6);
	}

private:
	void Write(VkCommandBuffer inCommands, u32 inQuery) const
	{
		if (Pool)
		{
			vkCmdWriteTimestamp2(inCommands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, Pool, inQuery);
		}
	}
};
