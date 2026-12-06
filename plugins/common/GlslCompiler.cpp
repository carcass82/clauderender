#include "GlslCompiler.h"

#include <cr/Log.h>
#include <cr/Types.h>

#include <glslang/Public/ResourceLimits.h>
#include <glslang/Public/ShaderLang.h>
#include <glslang/SPIRV/GlslangToSpv.h>
#include <spirv-tools/optimizer.hpp>

#include <unordered_map>
#include <unordered_set>

namespace
{

// glslang needs one process-wide init; it is released when the plugin is unloaded.
struct GlslangProcess
{
	GlslangProcess() { glslang::InitializeProcess(); }
	~GlslangProcess() { glslang::FinalizeProcess(); }
};

// Moves every descriptor's `Binding` into the range of its kind (see GlslCompiler.h) and
// collects the locations of the stage inputs. glslang's own binding shifts do not apply to
// explicit GLSL bindings, so this is done on the SPIR-V words.
void ShiftBindings(std::vector<u32>& inoutSpirv, std::vector<u32>* inoutInputLocations)
{
	constexpr u32 kOP_TYPE_IMAGE = 25;
	constexpr u32 kOP_TYPE_SAMPLER = 26;
	constexpr u32 kOP_TYPE_SAMPLED_IMAGE = 27;
	constexpr u32 kOP_TYPE_ARRAY = 28;
	constexpr u32 kOP_TYPE_RUNTIME_ARRAY = 29;
	constexpr u32 kOP_TYPE_POINTER = 32;
	constexpr u32 kOP_VARIABLE = 59;
	constexpr u32 kOP_DECORATE = 71;
	constexpr u32 kDECORATION_BLOCK = 2;
	constexpr u32 kDECORATION_BUFFER_BLOCK = 3;
	constexpr u32 kDECORATION_BUILT_IN = 11;
	constexpr u32 kDECORATION_LOCATION = 30;
	constexpr u32 kDECORATION_BINDING = 33;
	constexpr u32 kSTORAGE_UNIFORM_CONSTANT = 0;
	constexpr u32 kSTORAGE_INPUT = 1;
	constexpr u32 kSTORAGE_UNIFORM = 2;
	constexpr u32 kSTORAGE_BUFFER = 12;
	std::unordered_map<u32, usize> bindingWord; // variable id -> index of its Binding literal
	std::unordered_map<u32, u32> location;      // variable id -> Location
	std::unordered_set<u32> builtIns, blocks, bufferBlocks;
	std::unordered_map<u32, u32> elementOf;                // array type -> element type
	std::unordered_map<u32, u32> imageSampled;             // image type -> Sampled operand (1 sampled, 2 storage)
	std::unordered_set<u32> samplerTypes;                  // sampler and sampled-image types
	std::unordered_map<u32, std::pair<u32, u32>> pointers; // pointer type -> (storage, pointee)
	std::vector<std::pair<u32, u32>> variables;            // (id, pointer type)

	for (usize i = 5; i < inoutSpirv.size();)
	{ // 5 header words
		const u32 op = inoutSpirv[i] & 0xFFFF, count = inoutSpirv[i] >> 16;
		if (count == 0)
		{
			break;
		}
		const u32* w = &inoutSpirv[i];
		switch (op)
		{
		case kOP_DECORATE:
			if (w[2] == kDECORATION_BINDING)
			{
				bindingWord[w[1]] = i + 3;
			}
			if (w[2] == kDECORATION_LOCATION)
			{
				location[w[1]] = w[3];
			}
			if (w[2] == kDECORATION_BUILT_IN)
			{
				builtIns.insert(w[1]);
			}
			if (w[2] == kDECORATION_BLOCK)
			{
				blocks.insert(w[1]);
			}
			if (w[2] == kDECORATION_BUFFER_BLOCK)
			{
				bufferBlocks.insert(w[1]);
			}
			break;
		case kOP_TYPE_IMAGE:
			imageSampled[w[1]] = w[7];
			break;
		case kOP_TYPE_SAMPLER:
		case kOP_TYPE_SAMPLED_IMAGE:
			samplerTypes.insert(w[1]);
			break;
		case kOP_TYPE_ARRAY:
		case kOP_TYPE_RUNTIME_ARRAY:
			elementOf[w[1]] = w[2];
			break;
		case kOP_TYPE_POINTER:
			pointers[w[1]] = {w[2], w[3]};
			break;
		case kOP_VARIABLE:
			variables.push_back({w[2], w[1]});
			break;
		default:
			break;
		}
		i += count;
	}

	for (auto [id, pointerType] : variables)
	{
		auto [storage, type] = pointers[pointerType];
		while (elementOf.count(type))
		{
			type = elementOf[type];
		}
		if (storage == kSTORAGE_INPUT && inoutInputLocations && location.count(id) && !builtIns.count(id))
		{
			inoutInputLocations->push_back(location[id]);
		}
		auto binding = bindingWord.find(id);
		if (binding == bindingWord.end())
		{
			continue;
		}
		u32 base = kUNIFORM_BINDING_BASE;
		if (storage == kSTORAGE_BUFFER || (storage == kSTORAGE_UNIFORM && bufferBlocks.count(type)))
		{
			base = kSTORAGE_BUFFER_BINDING_BASE;
		}
		else if (storage == kSTORAGE_UNIFORM_CONSTANT)
		{
			base = imageSampled.count(type) && imageSampled[type] == 2 ? kIMAGE_BINDING_BASE : kTEXTURE_BINDING_BASE;
		}
		inoutSpirv[binding->second] += base;
	}
}

const char* StageName(ShaderStage inS)
{
	switch (inS)
	{
	case ShaderStage::eVERTEX:
		return "vertex";
	case ShaderStage::eFRAGMENT:
		return "fragment";
	case ShaderStage::eCOMPUTE:
		return "compute";
	case ShaderStage::eRAY_GEN:
		return "ray generation";
	case ShaderStage::eCLOSEST_HIT:
		return "closest hit";
	case ShaderStage::eMISS:
		return "miss";
	}
	return "?";
}

// Inlining + SSA: no function calls, few loads/stores left. No "wrap OpKill" pass (it would add calls back).
bool Optimize(std::vector<u32>& inoutSpirv, const std::string& inName)
{
	spvtools::Optimizer opt(SPV_ENV_VULKAN_1_3);
	opt.SetMessageConsumer(
		[&](spv_message_level_t inLevel, const char*, const spv_position_t&, const char* inMessage)
		{
			if (inLevel <= SPV_MSG_ERROR)
			{
				cr::LogError("Shader '{}' optimizer: {}", inName, inMessage);
			}
		});
	opt.RegisterPass(spvtools::CreateMergeReturnPass())
		.RegisterPass(spvtools::CreateInlineExhaustivePass())
		.RegisterPass(spvtools::CreateEliminateDeadFunctionsPass())
		.RegisterPass(spvtools::CreatePrivateToLocalPass())
		.RegisterPass(spvtools::CreateScalarReplacementPass(0))
		.RegisterPass(spvtools::CreateLocalAccessChainConvertPass())
		.RegisterPass(spvtools::CreateLocalSingleBlockLoadStoreElimPass())
		.RegisterPass(spvtools::CreateLocalSingleStoreElimPass())
		.RegisterPass(spvtools::CreateSSARewritePass())
		.RegisterPass(spvtools::CreateCCPPass())
		.RegisterPass(spvtools::CreateSimplificationPass())
		.RegisterPass(spvtools::CreateDeadBranchElimPass())
		.RegisterPass(spvtools::CreateBlockMergePass())
		.RegisterPass(spvtools::CreateRedundancyEliminationPass())
		.RegisterPass(spvtools::CreateAggressiveDCEPass())
		.RegisterPass(spvtools::CreateCFGCleanupPass());
	std::vector<u32> out;
	if (!opt.Run(inoutSpirv.data(), inoutSpirv.size(), &out))
	{
		cr::LogError("Shader '{}': SPIR-V optimization failed", inName);
		return false;
	}
	inoutSpirv = std::move(out);
	return true;
}

} // namespace

std::vector<u32> CompileGlsl(const std::string& inSource,
                             ShaderStage inStage,
                             const std::string& inName,
                             std::vector<u32>* outInputLocations,
                             bool inOptimize)
{
	static GlslangProcess process;

	EShLanguage language = EShLangCompute;
	switch (inStage)
	{
	case ShaderStage::eVERTEX:
		language = EShLangVertex;
		break;
	case ShaderStage::eFRAGMENT:
		language = EShLangFragment;
		break;
	case ShaderStage::eCOMPUTE:
		break;
	case ShaderStage::eRAY_GEN:
		language = EShLangRayGen;
		break;
	case ShaderStage::eCLOSEST_HIT:
		language = EShLangClosestHit;
		break;
	case ShaderStage::eMISS:
		language = EShLangMiss;
		break;
	}
	const bool rayTracing = inStage == ShaderStage::eRAY_GEN || inStage == ShaderStage::eCLOSEST_HIT
	                        || inStage == ShaderStage::eMISS;
	glslang::TShader shader(language);
	const char* text = inSource.c_str();
	shader.setStrings(&text, 1);
	shader.setEnvInput(glslang::EShSourceGlsl, language, glslang::EShClientVulkan, 100);
	shader.setEnvClient(glslang::EShClientVulkan, glslang::EShTargetVulkan_1_3);
	shader.setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_6);

	const auto messages = EShMessages(EShMsgSpvRules | EShMsgVulkanRules);
	if (!shader.parse(GetDefaultResources(), 450, false, messages))
	{
		cr::LogError("Shader '{}' ({}) compile error:\n{}", inName, StageName(inStage), shader.getInfoLog());
		return {};
	}
	glslang::TProgram program;
	program.addShader(&shader);
	if (!program.link(messages))
	{
		cr::LogError("Shader '{}' ({}) link error:\n{}", inName, StageName(inStage), program.getInfoLog());
		return {};
	}
	std::vector<u32> spirv;
	glslang::GlslangToSpv(*program.getIntermediate(language), spirv);
	if (inOptimize && !Optimize(spirv, inName))
	{
		return {};
	}
	if (!rayTracing)
	{
		ShiftBindings(spirv, outInputLocations);
	}
	return spirv;
}
