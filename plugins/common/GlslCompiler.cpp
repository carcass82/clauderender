#include "GlslCompiler.h"

#include <cr/Log.h>

#include <glslang/Public/ResourceLimits.h>
#include <glslang/Public/ShaderLang.h>
#include <glslang/SPIRV/GlslangToSpv.h>
#include <spirv-tools/optimizer.hpp>

#include <unordered_map>
#include <unordered_set>

namespace {

// glslang needs one process-wide init; it is released when the plugin is unloaded.
struct GlslangProcess {
    GlslangProcess() { glslang::InitializeProcess(); }
    ~GlslangProcess() { glslang::FinalizeProcess(); }
};

// Moves every descriptor's `Binding` into the range of its kind (see GlslCompiler.h) and
// collects the locations of the stage inputs. glslang's own binding shifts do not apply to
// explicit GLSL bindings, so this is done on the SPIR-V words.
void ShiftBindings(std::vector<uint32_t>& spirv, std::vector<uint32_t>* inputLocations)
{
    enum : uint32_t {
        OpTypeImage = 25, OpTypeSampler = 26, OpTypeSampledImage = 27, OpTypeArray = 28, OpTypeRuntimeArray = 29,
        OpTypePointer = 32, OpVariable = 59, OpDecorate = 71,
        DecorationBlock = 2, DecorationBufferBlock = 3, DecorationBuiltIn = 11, DecorationLocation = 30,
        DecorationBinding = 33,
        StorageUniformConstant = 0, StorageInput = 1, StorageUniform = 2, StorageBuffer = 12,
    };
    std::unordered_map<uint32_t, size_t> bindingWord;     // variable id -> index of its Binding literal
    std::unordered_map<uint32_t, uint32_t> location;      // variable id -> Location
    std::unordered_set<uint32_t> builtIns, blocks, bufferBlocks;
    std::unordered_map<uint32_t, uint32_t> elementOf;     // array type -> element type
    std::unordered_map<uint32_t, uint32_t> imageSampled;  // image type -> Sampled operand (1 sampled, 2 storage)
    std::unordered_set<uint32_t> samplerTypes;            // sampler and sampled-image types
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> pointers;   // pointer type -> (storage, pointee)
    std::vector<std::pair<uint32_t, uint32_t>> variables;                    // (id, pointer type)

    for (size_t i = 5; i < spirv.size();) {   // 5 header words
        const uint32_t op = spirv[i] & 0xFFFF, count = spirv[i] >> 16;
        if (count == 0) break;
        const uint32_t* w = &spirv[i];
        switch (op) {
        case OpDecorate:
            if (w[2] == DecorationBinding) bindingWord[w[1]] = i + 3;
            if (w[2] == DecorationLocation) location[w[1]] = w[3];
            if (w[2] == DecorationBuiltIn) builtIns.insert(w[1]);
            if (w[2] == DecorationBlock) blocks.insert(w[1]);
            if (w[2] == DecorationBufferBlock) bufferBlocks.insert(w[1]);
            break;
        case OpTypeImage: imageSampled[w[1]] = w[7]; break;
        case OpTypeSampler:
        case OpTypeSampledImage: samplerTypes.insert(w[1]); break;
        case OpTypeArray:
        case OpTypeRuntimeArray: elementOf[w[1]] = w[2]; break;
        case OpTypePointer: pointers[w[1]] = {w[2], w[3]}; break;
        case OpVariable: variables.push_back({w[2], w[1]}); break;
        default: break;
        }
        i += count;
    }

    for (auto [id, pointerType] : variables) {
        auto [storage, type] = pointers[pointerType];
        while (elementOf.count(type)) type = elementOf[type];
        if (storage == StorageInput && inputLocations && location.count(id) && !builtIns.count(id))
            inputLocations->push_back(location[id]);
        auto binding = bindingWord.find(id);
        if (binding == bindingWord.end()) continue;
        uint32_t base = kUniformBindingBase;
        if (storage == StorageBuffer || (storage == StorageUniform && bufferBlocks.count(type)))
            base = kStorageBufferBindingBase;
        else if (storage == StorageUniformConstant)
            base = imageSampled.count(type) && imageSampled[type] == 2 ? kImageBindingBase : kTextureBindingBase;
        spirv[binding->second] += base;
    }
}

const char* StageName(ShaderStage s)
{
    switch (s) {
    case ShaderStage::Vertex: return "vertex";
    case ShaderStage::Fragment: return "fragment";
    case ShaderStage::Compute: return "compute";
    case ShaderStage::RayGen: return "ray generation";
    case ShaderStage::ClosestHit: return "closest hit";
    case ShaderStage::Miss: return "miss";
    }
    return "?";
}

// Inlining + SSA: no function calls, few loads/stores left. No "wrap OpKill" pass (it would add calls back).
bool Optimize(std::vector<uint32_t>& spirv, const std::string& name)
{
    spvtools::Optimizer opt(SPV_ENV_VULKAN_1_3);
    opt.SetMessageConsumer([&](spv_message_level_t level, const char*, const spv_position_t&, const char* message) {
        if (level <= SPV_MSG_ERROR) cr::LogError("Shader '{}' optimizer: {}", name, message);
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
    std::vector<uint32_t> out;
    if (!opt.Run(spirv.data(), spirv.size(), &out)) {
        cr::LogError("Shader '{}': SPIR-V optimization failed", name);
        return false;
    }
    spirv = std::move(out);
    return true;
}

} // namespace

std::vector<uint32_t> CompileGlsl(const std::string& source, ShaderStage stage, const std::string& name,
                                  std::vector<uint32_t>* inputLocations, bool optimize)
{
    static GlslangProcess process;

    EShLanguage language = EShLangCompute;
    switch (stage) {
    case ShaderStage::Vertex: language = EShLangVertex; break;
    case ShaderStage::Fragment: language = EShLangFragment; break;
    case ShaderStage::Compute: break;
    case ShaderStage::RayGen: language = EShLangRayGen; break;
    case ShaderStage::ClosestHit: language = EShLangClosestHit; break;
    case ShaderStage::Miss: language = EShLangMiss; break;
    }
    const bool rayTracing = stage == ShaderStage::RayGen || stage == ShaderStage::ClosestHit || stage == ShaderStage::Miss;
    glslang::TShader shader(language);
    const char* text = source.c_str();
    shader.setStrings(&text, 1);
    shader.setEnvInput(glslang::EShSourceGlsl, language, glslang::EShClientVulkan, 100);
    shader.setEnvClient(glslang::EShClientVulkan, glslang::EShTargetVulkan_1_3);
    shader.setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_6);

    const auto messages = EShMessages(EShMsgSpvRules | EShMsgVulkanRules);
    if (!shader.parse(GetDefaultResources(), 450, false, messages)) {
        cr::LogError("Shader '{}' ({}) compile error:\n{}", name, StageName(stage), shader.getInfoLog());
        return {};
    }
    glslang::TProgram program;
    program.addShader(&shader);
    if (!program.link(messages)) {
        cr::LogError("Shader '{}' ({}) link error:\n{}", name, StageName(stage), program.getInfoLog());
        return {};
    }
    std::vector<uint32_t> spirv;
    glslang::GlslangToSpv(*program.getIntermediate(language), spirv);
    if (optimize && !Optimize(spirv, name)) return {};
    if (!rayTracing) ShiftBindings(spirv, inputLocations);
    return spirv;
}
