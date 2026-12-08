// CUDA path tracer render kernel. Like `swpt` it does not rasterize: it provides its own IRenderer
// (CudaPathTracer, same integrator as `swpt`) and presents the image through IWindow::PresentPixels().

#include "CudaPathTracer.h"

#include <cr/Log.h>
#include <cr/Plugin.h>
#include <cr/base/Memory.h>

namespace
{

using namespace cr;

class CudaPtDevice final : public RendererOnlyDevice
{
public:
	bool Init(IWindow& inWindow, const DeviceOptions& inOptions) override
	{
		i32 count = 0;
		if (!CUDA_CHECK(cudaGetDeviceCount(&count)) || count == 0)
		{
			LogError("CUDA: no CUDA device available (driver missing or no NVIDIA GPU)");
			return false;
		}
		i32 device = 0;
		for (i32 i = 0; i < count; ++i)
		{
			cudaDeviceProp props{};
			cudaGetDeviceProperties(&props, i);
			LogInfo("CUDA GPU {}: {} (compute {}.{})", i, props.name, props.major, props.minor);
		}
		if (inOptions.GpuIndex >= 0)
		{
			if (inOptions.GpuIndex >= count)
			{
				LogError("CUDA: --gpu {} is not a CUDA device (found {})", inOptions.GpuIndex, count);
				return false;
			}
			device = inOptions.GpuIndex;
		}
		if (!CUDA_CHECK(cudaSetDevice(device)))
		{
			return false;
		}
		cudaDeviceProp props{};
		cudaGetDeviceProperties(&props, device);

		CapsInfo.ApiName = "CUDA path tracer";
		CapsInfo.DeviceName = props.name;
		return RendererOnlyDevice::Init(inWindow, inOptions);
	}

	cr::UniquePtr<IRenderer> CreateRenderer() override { return cr::MakeUnique<CudaPathTracer>(*Window, Framebuffer()); }
};

} // namespace

CR_DECLARE_PLUGIN(eRENDER, "cudapt", "CUDA PT", CudaPtDevice)
