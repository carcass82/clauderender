#pragma once

#include "VulkanCommon.h"

#include <cr/GpuTypes.h>

// cr enums -> Vulkan. Depth24Stencil8 is resolved per device (see VulkanContext::depthStencilFormat).
inline VkFormat ToVk(cr::Format f, VkFormat depthStencil)
{
	switch (f)
	{
	case cr::Format::R8:
		return VK_FORMAT_R8_UNORM;
	case cr::Format::RG8:
		return VK_FORMAT_R8G8_UNORM;
	case cr::Format::RGBA8:
		return VK_FORMAT_R8G8B8A8_UNORM;
	case cr::Format::RGBA8_sRGB:
		return VK_FORMAT_R8G8B8A8_SRGB;
	case cr::Format::R16F:
		return VK_FORMAT_R16_SFLOAT;
	case cr::Format::RG16F:
		return VK_FORMAT_R16G16_SFLOAT;
	case cr::Format::RGBA16F:
		return VK_FORMAT_R16G16B16A16_SFLOAT;
	case cr::Format::R32F:
		return VK_FORMAT_R32_SFLOAT;
	case cr::Format::RG32F:
		return VK_FORMAT_R32G32_SFLOAT;
	case cr::Format::RGBA32F:
		return VK_FORMAT_R32G32B32A32_SFLOAT;
	case cr::Format::R32UI:
		return VK_FORMAT_R32_UINT;
	case cr::Format::Depth32F:
		return VK_FORMAT_D32_SFLOAT;
	case cr::Format::Depth24Stencil8:
		return depthStencil;
	default:
		return VK_FORMAT_R8G8B8A8_UNORM;
	}
}

// Bytes per texel of tightly packed upload data (0 = uploads not supported).
inline uint32_t TexelSize(cr::Format f)
{
	switch (f)
	{
	case cr::Format::R8:
		return 1;
	case cr::Format::RG8:
	case cr::Format::R16F:
		return 2;
	case cr::Format::RGBA8:
	case cr::Format::RGBA8_sRGB:
	case cr::Format::RG16F:
	case cr::Format::R32F:
	case cr::Format::R32UI:
	case cr::Format::Depth32F:
		return 4;
	case cr::Format::RGBA16F:
	case cr::Format::RG32F:
		return 8;
	case cr::Format::RGBA32F:
		return 16;
	default:
		return 0;
	}
}

inline bool HasStencil(VkFormat f)
{
	return f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

inline VkCompareOp ToVk(cr::CompareOp op)
{
	constexpr VkCompareOp table[] = {VK_COMPARE_OP_NEVER,
	                                 VK_COMPARE_OP_LESS,
	                                 VK_COMPARE_OP_LESS_OR_EQUAL,
	                                 VK_COMPARE_OP_EQUAL,
	                                 VK_COMPARE_OP_GREATER_OR_EQUAL,
	                                 VK_COMPARE_OP_GREATER,
	                                 VK_COMPARE_OP_NOT_EQUAL,
	                                 VK_COMPARE_OP_ALWAYS};
	return table[int(op)];
}

inline VkSamplerAddressMode ToVk(cr::AddressMode m)
{
	constexpr VkSamplerAddressMode table[] = {VK_SAMPLER_ADDRESS_MODE_REPEAT,
	                                          VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
	                                          VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
	                                          VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT};
	return table[int(m)];
}

inline VkPrimitiveTopology ToVk(cr::PrimitiveType p)
{
	constexpr VkPrimitiveTopology table[] = {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	                                         VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
	                                         VK_PRIMITIVE_TOPOLOGY_POINT_LIST};
	return table[int(p)];
}

inline VkCullModeFlags ToVk(cr::CullMode c)
{
	return c == cr::CullMode::None   ? VK_CULL_MODE_NONE
	       : c == cr::CullMode::Back ? VK_CULL_MODE_BACK_BIT
	                                 : VK_CULL_MODE_FRONT_BIT;
}

inline VkFormat ToVk(cr::VertexFormat f)
{
	constexpr VkFormat table[] = {VK_FORMAT_R32_SFLOAT,
	                              VK_FORMAT_R32G32_SFLOAT,
	                              VK_FORMAT_R32G32B32_SFLOAT,
	                              VK_FORMAT_R32G32B32A32_SFLOAT};
	return table[int(f)];
}
