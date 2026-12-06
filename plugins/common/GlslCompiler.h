#pragma once

#include <cr/Types.h>
#include <cstdint>
#include <string>
#include <vector>

enum class ShaderStage
{
	eVERTEX,
	eFRAGMENT,
	eCOMPUTE,
	eRAY_GEN,
	eCLOSEST_HIT,
	eMISS
};

// Binding offsets applied when compiling the framework's GLSL for Vulkan.
// GL has separate binding namespaces per resource kind; a Vulkan descriptor set has one,
// so `layout(binding = N)` of each kind is moved to its own range after compilation.
inline constexpr u32 kUNIFORM_BINDING_BASE = 0;
inline constexpr u32 kTEXTURE_BINDING_BASE = 16;
inline constexpr u32 kSTORAGE_BUFFER_BINDING_BASE = 32;
inline constexpr u32 kIMAGE_BINDING_BASE = 48;
inline constexpr u32 kSLOTS_PER_KIND = 8;

// GLSL (the same files the GL kernel uses) -> SPIR-V with glslang. glslang defines `VULKAN`.
// Ray tracing stages keep their bindings as written (no ranges).
// Returns an empty vector on error (logged with `name`). `inputLocations` receives the stage's input
// locations (used to drop vertex attributes the shader does not read, which GL ignores silently).
// `optimize` runs SPIRV-Tools passes that inline every function and turn local variables into SSA
// values (the software rasterizer's interpreter expects that); the Vulkan kernel leaves it to the driver.
std::vector<u32> CompileGlsl(const std::string& inSource,
                             ShaderStage inStage,
                             const std::string& inName,
                             std::vector<u32>* outInputLocations = nullptr,
                             bool inOptimize = false);
