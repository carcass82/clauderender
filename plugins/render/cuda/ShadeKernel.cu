// The only device code of the CUDA kernel: it runs the integrator shared with the CPU path
// tracer (cr::PtShadePixel), so both kernels compute the same thing for every pixel.
#include "ShadeKernel.h"
#include <cr/Types.h>
#include <cr/base/MathTypes.h>

namespace
{

constexpr int kBLOCK_SIZE = 16; // 16x16 outPixels per block, like the CPU tiles

__global__ void ShadeKernel(cr::PtSceneView inScene, cr::PtView inView, u32 inSampleIndex, cr::Float3* inoutAccum, u32* outPixels)
{
	const int x = int(blockIdx.x * blockDim.x + threadIdx.x);
	const int y = int(blockIdx.y * blockDim.y + threadIdx.y);
	if (x >= inView.Width || y >= inView.Height)
	{
		return;
	}
	const usize pixel = usize(y) * inView.Width + x;
	outPixels[pixel] = cr::PtShadePixel(inScene, inView, x, y, inSampleIndex, inoutAccum[pixel]);
}

} // namespace

cudaError_t LaunchShadeKernel(const cr::PtSceneView& inScene, const cr::PtView& inView, u32 inSampleIndex, cr::Float3* inoutAccum, u32* outPixels)
{
	const dim3 block(kBLOCK_SIZE, kBLOCK_SIZE);
	const dim3 grid((inView.Width + kBLOCK_SIZE - 1) / kBLOCK_SIZE, (inView.Height + kBLOCK_SIZE - 1) / kBLOCK_SIZE);
	ShadeKernel<<<grid, block>>>(inScene, inView, inSampleIndex, inoutAccum, outPixels);
	return cudaGetLastError();
}
