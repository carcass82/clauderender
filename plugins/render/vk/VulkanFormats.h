#pragma once

#include "VulkanCommon.h"

#include <cr/GpuTypes.h>
#include <cr/Types.h>

// cr enums -> Vulkan. Depth24Stencil8 is resolved per device (see VulkanContext::depthStencilFormat).
inline VkFormat ToVk(cr::Format inF, VkFormat inDepthStencil)
{
	switch (inF)
	{
	case cr::Format::eR8:
		return VK_FORMAT_R8_UNORM;
	case cr::Format::eR_G8:
		return VK_FORMAT_R8G8_UNORM;
	case cr::Format::eRGB_A8:
		return VK_FORMAT_R8G8B8A8_UNORM;
	case cr::Format::eRGB_A8_S_RGB:
		return VK_FORMAT_R8G8B8A8_SRGB;
	case cr::Format::eR16_F:
		return VK_FORMAT_R16_SFLOAT;
	case cr::Format::eR_G16_F:
		return VK_FORMAT_R16G16_SFLOAT;
	case cr::Format::eRGB_A16_F:
		return VK_FORMAT_R16G16B16A16_SFLOAT;
	case cr::Format::eR32_F:
		return VK_FORMAT_R32_SFLOAT;
	case cr::Format::eR_G32_F:
		return VK_FORMAT_R32G32_SFLOAT;
	case cr::Format::eRGB_A32_F:
		return VK_FORMAT_R32G32B32A32_SFLOAT;
	case cr::Format::eR32_UI:
		return VK_FORMAT_R32_UINT;
	case cr::Format::eDEPTH32_F:
		return VK_FORMAT_D32_SFLOAT;
	case cr::Format::eDEPTH24_STENCIL8:
		return inDepthStencil;
	default:
		return VK_FORMAT_R8G8B8A8_UNORM;
	}
}

// Bytes per texel of tightly packed upload data (0 = uploads not supported).
inline u32 TexelSize(cr::Format inF)
{
	switch (inF)
	{
	case cr::Format::eR8:
		return 1;
	case cr::Format::eR_G8:
	case cr::Format::eR16_F:
		return 2;
	case cr::Format::eRGB_A8:
	case cr::Format::eRGB_A8_S_RGB:
	case cr::Format::eR_G16_F:
	case cr::Format::eR32_F:
	case cr::Format::eR32_UI:
	case cr::Format::eDEPTH32_F:
		return 4;
	case cr::Format::eRGB_A16_F:
	case cr::Format::eR_G32_F:
		return 8;
	case cr::Format::eRGB_A32_F:
		return 16;
	default:
		return 0;
	}
}

inline bool HasStencil(VkFormat inF)
{
	return inF == VK_FORMAT_D24_UNORM_S8_UINT || inF == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

inline VkCompareOp ToVk(cr::CompareOp inOp)
{
	constexpr VkCompareOp kTABLE[] = {VK_COMPARE_OP_NEVER,
	                                  VK_COMPARE_OP_LESS,
	                                  VK_COMPARE_OP_LESS_OR_EQUAL,
	                                  VK_COMPARE_OP_EQUAL,
	                                  VK_COMPARE_OP_GREATER_OR_EQUAL,
	                                  VK_COMPARE_OP_GREATER,
	                                  VK_COMPARE_OP_NOT_EQUAL,
	                                  VK_COMPARE_OP_ALWAYS};
	return kTABLE[int(inOp)];
}

inline VkSamplerAddressMode ToVk(cr::AddressMode inM)
{
	constexpr VkSamplerAddressMode kTABLE[] = {VK_SAMPLER_ADDRESS_MODE_REPEAT,
	                                           VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
	                                           VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
	                                           VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT};
	return kTABLE[int(inM)];
}

inline VkPrimitiveTopology ToVk(cr::PrimitiveType inP)
{
	constexpr VkPrimitiveTopology kTABLE[] = {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	                                          VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
	                                          VK_PRIMITIVE_TOPOLOGY_POINT_LIST};
	return kTABLE[int(inP)];
}

inline VkCullModeFlags ToVk(cr::CullMode inC)
{
	return inC == cr::CullMode::eNONE   ? VK_CULL_MODE_NONE
	       : inC == cr::CullMode::eBACK ? VK_CULL_MODE_BACK_BIT
	                                    : VK_CULL_MODE_FRONT_BIT;
}

inline VkFormat ToVk(cr::VertexFormat inF)
{
	constexpr VkFormat kTABLE[] = {VK_FORMAT_R32_SFLOAT,
	                               VK_FORMAT_R32G32_SFLOAT,
	                               VK_FORMAT_R32G32B32_SFLOAT,
	                               VK_FORMAT_R32G32B32A32_SFLOAT};
	return kTABLE[int(inF)];
}
