#include "HlslTranslator.h"

#include <cr/Log.h>
#include <cr/Types.h>

#include <spirv_cross/spirv_hlsl.hpp>

#include <exception>
#include <utility>
#include <vector>

namespace
{

// Moves the resources' bindings from the Vulkan-style ranges back to the GL slots.
void RemoveBindingRanges(spirv_cross::CompilerHLSL& inCompiler, const spirv_cross::ShaderResources& inRes)
{
	auto shift = [&](const spirv_cross::SmallVector<spirv_cross::Resource>& inList, u32 inBase)
	{
		for (const auto& r : inList)
		{
			const u32 binding = inCompiler.get_decoration(r.id, spv::DecorationBinding);
			inCompiler.set_decoration(r.id, spv::DecorationBinding, binding >= inBase ? binding - inBase : binding);
			inCompiler.unset_decoration(r.id, spv::DecorationDescriptorSet);
		}
	};
	shift(inRes.uniform_buffers, kUNIFORM_BINDING_BASE);
	shift(inRes.sampled_images, kTEXTURE_BINDING_BASE);
	shift(inRes.storage_buffers, kSTORAGE_BUFFER_BINDING_BASE);
	shift(inRes.storage_images, kIMAGE_BINDING_BASE);
}

} // namespace

bool TranslateGlslToHlsl(const std::string& inGlsl,
                         ShaderStage inStage,
                         const std::string& inName,
                         const HlslOptions& inOptions,
                         std::string& outHlsl)
{
	std::vector<u32> spirv = CompileGlsl(inGlsl, inStage, inName);
	if (spirv.empty())
	{
		return false;
	}
	try
	{
		spirv_cross::CompilerHLSL compiler(std::move(spirv));
		RemoveBindingRanges(compiler, compiler.get_shader_resources());

		spirv_cross::CompilerGLSL::Options common = compiler.get_common_options();
		common.vertex.fixup_clipspace = inStage == ShaderStage::eVERTEX;
		common.vertex.flip_vert_y = inStage == ShaderStage::eVERTEX && inOptions.FlipY;
		compiler.set_common_options(common);

		spirv_cross::CompilerHLSL::Options hlslOptions = compiler.get_hlsl_options();
		hlslOptions.shader_model = static_cast<u32>(inOptions.ShaderModel);
		compiler.set_hlsl_options(hlslOptions);

		outHlsl = compiler.compile();
		return true;
	}
	catch (const std::exception& e)
	{
		cr::LogError("HLSL translation of '{}' failed: {}", inName, e.what());
		return false;
	}
}
