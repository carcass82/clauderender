#pragma once

// SPIR-V interpreter for the software rasterizer.
//
// The shaders are the framework's GLSL, compiled by glslang and optimized (all functions inlined,
// locals turned into SSA values: see GlslCompiler.h). A Program is the decoded module; an Invocation
// runs it for 4 lanes at once: a 2x2 pixel quad (fragment) or 4 vertices (vertex).
// Lanes run in lock step while control flow is uniform; on divergence each lane follows its own
// path and they meet again at the merge blocks. Quads give derivatives (texture mip selection).

#include "SwTexture.h"
#include <cr/Types.h>
#include <cr/base/Containers.h>
#include <cr/base/Memory.h>
#include <cr/base/String.h>

namespace sw
{

constexpr int kLANES = 4;
constexpr u32 kMAX_BINDINGS = 8; // per resource kind, as in GlslCompiler.h

union Word
{
	float F;
	i32 I;
	u32 U;
};

// Resources the shader reads, by GLSL binding (before the Vulkan binding shift).
struct Resources
{
	struct Buffer
	{
		const u8* Data = nullptr;
		usize Size = 0;
	};
	Buffer Uniforms[kMAX_BINDINGS];
	Buffer Storage[kMAX_BINDINGS]; // read only here
	const SwTexture* Textures[kMAX_BINDINGS] = {};
	const SwSampler* Samplers[kMAX_BINDINGS] = {};
};

// A stage input/output with a Location (or a builtin), stored in the invocation memory.
struct Interface
{
	u32 Location = 0;
	u32 MemOffset = 0;  // first scalar in Invocation memory
	u32 Scalars = 0;    // flattened scalar count (vec4 = 4)
	bool IsInt = false; // int/uint data (no conversion when interpolating)
	bool Flat = false;
	bool NoPerspective = false;
};

class Program
{
public:
	enum class Stage
	{
		eVERTEX,
		eFRAGMENT
	};

	// Decodes the module. Returns null and fills `error` on unsupported SPIR-V.
	static cr::SharedPtr<Program> Load(const cr::Array<u32>& inSpirv, cr::String& outError);

	Stage Stage = Stage::eVERTEX;
	cr::Array<Interface> Inputs;  // by location
	cr::Array<Interface> Outputs; // by location
	// Builtins: memory offset or UINT32_MAX when unused.
	u32 Position = UINT32_MAX;    // gl_Position (vec4 out)
	u32 FragCoord = UINT32_MAX;   // gl_FragCoord (vec4 in)
	u32 FrontFacing = UINT32_MAX; // gl_FrontFacing (bool in)
	u32 VertexIndex = UINT32_MAX; // gl_VertexIndex (int in)
	u32 InstanceIndex = UINT32_MAX;
	u32 FragDepth = UINT32_MAX; // gl_FragDepth (float out)
	bool CanDiscard = false;    // has discard / demote
	bool IsEmpty = false;       // no instruction but return: fragment work can be skipped

	struct Impl;
	cr::SharedPtr<Impl> Data;
};

// Per-thread execution state of one Program. Reused across runs (constants stay loaded).
class Invocation
{
public:
	explicit Invocation(cr::SharedPtr<const Program> inProgram);
	~Invocation();
	Invocation(const Invocation&) = delete;
	Invocation& operator=(const Invocation&) = delete;

	const Program& GetProgram() const { return *Source; }

	// Stage memory (inputs, outputs, builtins): scalar s of lane l is Memory()[s * kLANES + l].
	Word* Memory() { return MemoryWords.data(); }
	Word& At(u32 inScalar, int inLane) { return MemoryWords[usize(inScalar) * kLANES + inLane]; }

	// Runs main() for the lanes in `laneMask` (bit per lane). Returns the mask of lanes that
	// discarded (demote/kill).
	u32 Run(const Resources& inResources, u32 inLaneMask);

private:
	cr::SharedPtr<const Program> Source;
	cr::Array<Word> Regs;
	cr::Array<Word> MemoryWords;
	cr::Array<Word> PhiTemp;
};

} // namespace sw
