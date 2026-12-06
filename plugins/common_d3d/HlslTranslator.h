#pragma once

#include "GlslCompiler.h"

#include <string>

// GLSL (the framework's shaders in shaders/glsl/) -> HLSL for the Direct3D render kernels.
// Path: CompileGlsl (SPIR-V) -> SPIRV-Cross. The HLSL follows the framework's GL conventions:
//  - clip depth -1..1 is remapped to Direct3D's 0..1 (z = (z + w) / 2);
//  - `flipY` negates clip y, for render targets that store rows bottom-up (offscreen targets; the back
//    buffer needs no flip because Direct3D's clip y already points up on screen);
//  - resource registers are the GL slots: uniform buffers b0.., textures t0.. and samplers s0.. (the
//    binding ranges of GlslCompiler.h are removed);
//  - vertex inputs and stage-to-stage varyings use the semantic TEXCOORD<location>.
struct HlslOptions
{
	int ShaderModel = 50; // 50 = 5.0 (FXC), 60 or more for DXC
	bool FlipY = false;   // vertex shaders only
};

// Returns false (logged with `name`) if a stage cannot be translated.
bool TranslateGlslToHlsl(const std::string& inGlsl,
                         ShaderStage inStage,
                         const std::string& inName,
                         const HlslOptions& inOptions,
                         std::string& outHlsl);
