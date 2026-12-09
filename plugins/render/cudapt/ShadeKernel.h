#pragma once

#include <cr/PathTracing.h>
#include <cr/Types.h>
#include <cr/base/MathTypes.h>

#include <cuda_runtime.h>

// Adds `inSamples` samples per pixel (numbered from inSampleIndex) to `accum` and writes the tone-mapped RGBA8 of the average to `pixels`
// (both device memory). With inSampleIndex 0 the old content of `accum` is ignored. `scene` must point to device memory.
// One thread per pixel, 16x16 blocks.
cudaError_t LaunchShadeKernel(
	const cr::PtSceneView& inScene, const cr::PtView& inView, u32 inSampleIndex, u32 inSamples, cr::Float3* inoutAccum, u32* outPixels);
