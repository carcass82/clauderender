#pragma once

#include <cr/PathTracing.h>
#include <cr/Types.h>
#include <cr/base/MathTypes.h>

#include <cuda_runtime.h>

// Adds one sample per pixel to `accum` and writes tone-mapped RGBA8 to `pixels` (both device memory).
// `scene` must point to device memory. One thread per pixel, 16x16 blocks.
cudaError_t LaunchShadeKernel(const cr::PtSceneView& inScene, const cr::PtView& inView, u32 inSampleIndex, cr::Float3* inoutAccum, u32* outPixels);
