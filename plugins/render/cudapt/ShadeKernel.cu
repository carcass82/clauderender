// The only device code of the CUDA kernel: it runs the integrator shared with the CPU path
// tracer (cr::PtShadePixel), so both kernels compute the same thing for every pixel.
#include "ShadeKernel.h"
#include <cr/Types.h>
#include <cr/base/MathTypes.h>

namespace
{

constexpr i32 kBLOCK_SIZE = 16; // 16x16 outPixels per block, like the CPU tiles

__global__ void ShadeKernel(cr::PtSceneView inScene, cr::PtView inView, u32 inSampleIndex, u32 inSamples, cr::Float3* inoutAccum, u32* outPixels)
{
	const i32 x = i32(blockIdx.x * blockDim.x + threadIdx.x);
	const i32 y = i32(blockIdx.y * blockDim.y + threadIdx.y);
	if (x >= inView.Width || y >= inView.Height)
	{
		return;
	}
	const usize pixel = usize(y) * inView.Width + x;
	// inSamples samples numbered from inSampleIndex: the same streams and the same sums as one sample per launch. The first sample
	// starts from zero, so a restart needs no buffer clear.
	cr::Float3 accum = inSampleIndex == 0 ? cr::Float3(0.0f) : inoutAccum[pixel];
	u32 color = 0;
	for (u32 s = 0; s < inSamples; ++s)
	{
		color = cr::PtShadePixel(inScene, inView, x, y, inSampleIndex + s, accum);
	}
	inoutAccum[pixel] = accum;
	outPixels[pixel] = color;
}

} // namespace

cudaError_t LaunchShadeKernel(
	const cr::PtSceneView& inScene, const cr::PtView& inView, u32 inSampleIndex, u32 inSamples, cr::Float3* inoutAccum, u32* outPixels)
{
	const dim3 block(kBLOCK_SIZE, kBLOCK_SIZE);
	const dim3 grid((inView.Width + kBLOCK_SIZE - 1) / kBLOCK_SIZE, (inView.Height + kBLOCK_SIZE - 1) / kBLOCK_SIZE);
	ShadeKernel<<<grid, block>>>(inScene, inView, inSampleIndex, inSamples, inoutAccum, outPixels);
	return cudaGetLastError();
}
