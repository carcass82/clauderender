#pragma once

#include <cr/PathTracing.h>

#include <cuda_runtime.h>

// Adds one sample per pixel to `accum` and writes tone-mapped RGBA8 to `pixels` (both device memory).
// `scene` must point to device memory. One thread per pixel, 16x16 blocks.
cudaError_t LaunchShadeKernel(const cr::PtSceneView& scene,
                              const cr::PtView& view,
                              uint32_t sampleIndex,
                              glm::vec3* accum,
                              uint32_t* pixels);
