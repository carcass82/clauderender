#pragma once

#include <cstdint>
#include <string>
#include <vector>

enum class ShaderStage
{
	Vertex,
	Fragment,
	Compute,
	RayGen,
	ClosestHit,
	Miss
};

// Binding offsets applied when compiling the framework's GLSL for Vulkan.
// GL has separate binding namespaces per resource kind; a Vulkan descriptor set has one,
// so `layout(binding = N)` of each kind is moved to its own range after compilation.
inline constexpr uint32_t kUniformBindingBase = 0;
inline constexpr uint32_t kTextureBindingBase = 16;
inline constexpr uint32_t kStorageBufferBindingBase = 32;
inline constexpr uint32_t kImageBindingBase = 48;
inline constexpr uint32_t kSlotsPerKind = 8;

// GLSL (the same files the GL kernel uses) -> SPIR-V with glslang. glslang defines `VULKAN`.
// Ray tracing stages keep their bindings as written (no ranges).
// Returns an empty vector on error (logged with `name`). `inputLocations` receives the stage's input
// locations (used to drop vertex attributes the shader does not read, which GL ignores silently).
// `optimize` runs SPIRV-Tools passes that inline every function and turn local variables into SSA
// values (the software rasterizer's interpreter expects that); the Vulkan kernel leaves it to the driver.
std::vector<uint32_t> CompileGlsl(const std::string& source,
                                  ShaderStage stage,
                                  const std::string& name,
                                  std::vector<uint32_t>* inputLocations = nullptr,
                                  bool optimize = false);
