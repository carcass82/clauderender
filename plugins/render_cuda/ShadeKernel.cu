// The only device code of the CUDA kernel: it runs the integrator shared with the CPU path
// tracer (cr::PtShadePixel), so both kernels compute the same thing for every pixel.
#include "ShadeKernel.h"

namespace
{

constexpr int kBlockSize = 16; // 16x16 pixels per block, like the CPU tiles

__global__ void ShadeKernel(cr::PtSceneView scene,
                            cr::PtView view,
                            uint32_t sampleIndex,
                            glm::vec3* accum,
                            uint32_t* pixels)
{
	const int x = int(blockIdx.x * blockDim.x + threadIdx.x);
	const int y = int(blockIdx.y * blockDim.y + threadIdx.y);
	if (x >= view.width || y >= view.height)
	{
		return;
	}
	const size_t pixel = size_t(y) * view.width + x;
	pixels[pixel] = cr::PtShadePixel(scene, view, x, y, sampleIndex, accum[pixel]);
}

} // namespace

cudaError_t LaunchShadeKernel(const cr::PtSceneView& scene,
                              const cr::PtView& view,
                              uint32_t sampleIndex,
                              glm::vec3* accum,
                              uint32_t* pixels)
{
	const dim3 block(kBlockSize, kBlockSize);
	const dim3 grid((view.width + kBlockSize - 1) / kBlockSize,
	                (view.height + kBlockSize - 1) / kBlockSize);
	ShadeKernel<<<grid, block>>>(scene, view, sampleIndex, accum, pixels);
	return cudaGetLastError();
}
