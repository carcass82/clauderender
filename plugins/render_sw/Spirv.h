#pragma once

// SPIR-V interpreter for the software rasterizer.
//
// The shaders are the framework's GLSL, compiled by glslang and optimized (all functions inlined,
// locals turned into SSA values: see GlslCompiler.h). A Program is the decoded module; an Invocation
// runs it for 4 lanes at once: a 2x2 pixel quad (fragment) or 4 vertices (vertex).
// Lanes run in lock step while control flow is uniform; on divergence each lane follows its own
// path and they meet again at the merge blocks. Quads give derivatives (texture mip selection).

#include "SwTexture.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sw {

constexpr int kLanes = 4;
constexpr uint32_t kMaxBindings = 8;   // per resource kind, as in GlslCompiler.h

union Word {
    float f;
    int32_t i;
    uint32_t u;
};

// Resources the shader reads, by GLSL binding (before the Vulkan binding shift).
struct Resources {
    struct Buffer {
        const uint8_t* data = nullptr;
        size_t size = 0;
    };
    Buffer uniforms[kMaxBindings];
    Buffer storage[kMaxBindings];   // read only here
    const SwTexture* textures[kMaxBindings] = {};
    const SwSampler* samplers[kMaxBindings] = {};
};

// A stage input/output with a Location (or a builtin), stored in the invocation memory.
struct Interface {
    uint32_t location = 0;
    uint32_t memOffset = 0;     // first scalar in Invocation memory
    uint32_t scalars = 0;       // flattened scalar count (vec4 = 4)
    bool isInt = false;         // int/uint data (no conversion when interpolating)
    bool flat = false;
    bool noPerspective = false;
};

class Program {
public:
    enum class Stage { Vertex, Fragment };

    // Decodes the module. Returns null and fills `error` on unsupported SPIR-V.
    static std::shared_ptr<Program> Load(const std::vector<uint32_t>& spirv, std::string& error);

    Stage stage = Stage::Vertex;
    std::vector<Interface> inputs;    // by location
    std::vector<Interface> outputs;   // by location
    // Builtins: memory offset or UINT32_MAX when unused.
    uint32_t position = UINT32_MAX;     // gl_Position (vec4 out)
    uint32_t fragCoord = UINT32_MAX;    // gl_FragCoord (vec4 in)
    uint32_t frontFacing = UINT32_MAX;  // gl_FrontFacing (bool in)
    uint32_t vertexIndex = UINT32_MAX;  // gl_VertexIndex (int in)
    uint32_t instanceIndex = UINT32_MAX;
    uint32_t fragDepth = UINT32_MAX;    // gl_FragDepth (float out)
    bool canDiscard = false;            // has discard / demote
    bool isEmpty = false;               // no instruction but return: fragment work can be skipped

    struct Impl;
    std::shared_ptr<Impl> impl;
};

// Per-thread execution state of one Program. Reused across runs (constants stay loaded).
class Invocation {
public:
    explicit Invocation(std::shared_ptr<const Program> program);
    ~Invocation();
    Invocation(const Invocation&) = delete;
    Invocation& operator=(const Invocation&) = delete;

    const Program& GetProgram() const { return *m_program; }

    // Stage memory (inputs, outputs, builtins): scalar s of lane l is Memory()[s * kLanes + l].
    Word* Memory() { return m_memory.data(); }
    Word& At(uint32_t scalar, int lane) { return m_memory[size_t(scalar) * kLanes + lane]; }

    // Runs main() for the lanes in `laneMask` (bit per lane). Returns the mask of lanes that
    // discarded (demote/kill).
    uint32_t Run(const Resources& resources, uint32_t laneMask);

private:
    std::shared_ptr<const Program> m_program;
    std::vector<Word> m_regs;
    std::vector<Word> m_memory;
    std::vector<Word> m_phiTemp;
};

} // namespace sw
