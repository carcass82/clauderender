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

// GPU time one frame of an automatic Scene::SamplesPerFrame aims for (ms), and the most samples it asks for.
constexpr f32 kPT_FRAME_BUDGET_MS = 10.0f;
constexpr u32 kPT_MAX_SAMPLES_PER_FRAME = 64;

// Samples per pixel for the next dispatch of a GPU path tracer. inSetting is Scene::SamplesPerFrame: > 0 is used as it is.
// Automatic (0): one sample on the first frame after a restart (camera move, resize: the view stays responsive while it changes),
// then as many as fit in the budget, from the GPU time of the last dispatch (inLastMs for inLastSamples samples).
inline u32 PtChooseSamples(i32 inSetting, bool inRestart, f32 inLastMs, u32 inLastSamples)
{
	if (inSetting > 0)
	{
		return u32(inSetting);
	}
	if (inRestart || inLastMs <= 0.0f || inLastSamples == 0)
	{
		return 1;
	}
	const f32 perSample = inLastMs / f32(inLastSamples);
	return cr::Clamp(u32(kPT_FRAME_BUDGET_MS / perSample), 1u, kPT_MAX_SAMPLES_PER_FRAME);
}

} // namespace cr
