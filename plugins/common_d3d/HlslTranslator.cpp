#include "HlslTranslator.h"

#include <cr/Log.h>

#include <spirv_cross/spirv_hlsl.hpp>

#include <exception>
#include <utility>
#include <vector>

namespace
{

// Moves the resources' bindings from the Vulkan-style ranges back to the GL slots.
void RemoveBindingRanges(spirv_cross::CompilerHLSL& compiler,
                         const spirv_cross::ShaderResources& res)
{
	auto shift = [&](const spirv_cross::SmallVector<spirv_cross::Resource>& list, uint32_t base)
	{
		for (const auto& r : list)
		{
			const uint32_t binding = compiler.get_decoration(r.id, spv::DecorationBinding);
			compiler.set_decoration(r.id,
			                        spv::DecorationBinding,
			                        binding >= base ? binding - base : binding);
			compiler.unset_decoration(r.id, spv::DecorationDescriptorSet);
		}
	};
	shift(res.uniform_buffers, kUniformBindingBase);
	shift(res.sampled_images, kTextureBindingBase);
	shift(res.storage_buffers, kStorageBufferBindingBase);
	shift(res.storage_images, kImageBindingBase);
}

} // namespace

bool TranslateGlslToHlsl(const std::string& glsl,
                         ShaderStage stage,
                         const std::string& name,
                         const HlslOptions& options,
                         std::string& hlsl)
{
	std::vector<uint32_t> spirv = CompileGlsl(glsl, stage, name);
	if (spirv.empty())
	{
		return false;
	}
	try
	{
		spirv_cross::CompilerHLSL compiler(std::move(spirv));
		RemoveBindingRanges(compiler, compiler.get_shader_resources());

		spirv_cross::CompilerGLSL::Options common = compiler.get_common_options();
		common.vertex.fixup_clipspace = stage == ShaderStage::Vertex;
		common.vertex.flip_vert_y = stage == ShaderStage::Vertex && options.flipY;
		compiler.set_common_options(common);

		spirv_cross::CompilerHLSL::Options hlslOptions = compiler.get_hlsl_options();
		hlslOptions.shader_model = static_cast<uint32_t>(options.shaderModel);
		compiler.set_hlsl_options(hlslOptions);

		hlsl = compiler.compile();
		return true;
	}
	catch (const std::exception& e)
	{
		cr::LogError("HLSL translation of '{}' failed: {}", name, e.what());
		return false;
	}
}
