#pragma once

#include "cr/Bvh.h"
#include "cr/PathTracing.h"
#include "cr/Platform.h"
#include "cr/Scene.h"
#include "cr/base/Containers.h"
#include "cr/base/MathTypes.h"

namespace cr
{

// A Scene prepared for path tracing (host memory): world-space triangles in a BVH, converted
// materials, texture views, the sRGB and DFG tables. GPU kernels copy these arrays to device memory.
struct CR_API PtScene
{
	const Scene* Source = nullptr; // lights are read from it every frame
	TriangleBvh Bvh;
	cr::Array<PtTriangle> Triangles;
	cr::Array<PtMaterial> Materials;
	cr::Array<PtTexture> Textures; // point into scene->images
	cr::Array<f32> SrgbToLinear;   // 256 entries
	cr::Array<f32> EnvironmentCdf; // empty without an environment to sample
	cr::Array<cr::Float2> Dfg;     // cr/Brdf.h
	cr::Float3 Background{0.0f};   // black unless the scene sets one
	f32 Epsilon = 1e-4f;
	bool HasTranslucent = false; // some material is blended or cut out (shadow rays look through it)

	void Build(const Scene& inScene);
	PtSceneView HostView() const; // pointers into the vectors above (CPU tracing)
};

} // namespace cr
