// CUDA path tracer render kernel. Like `pt` it does not rasterize: it provides its own IRenderer
// (CudaPathTracer, same integrator as `pt`) and presents the image through IWindow::PresentPixels().

#include "CudaPathTracer.h"

#include <cr/Log.h>
#include <cr/Plugin.h>

namespace {

using namespace cr;

class CudaDevice final : public RendererOnlyDevice {
public:
    bool Init(IWindow& window, const DeviceOptions& options) override
    {
        int count = 0;
        if (!CUDA_CHECK(cudaGetDeviceCount(&count)) || count == 0) {
            LogError("CUDA: no CUDA device available (driver missing or no NVIDIA GPU)");
            return false;
        }
        int device = 0;
        for (int i = 0; i < count; ++i) {
            cudaDeviceProp props{};
            cudaGetDeviceProperties(&props, i);
            LogInfo("CUDA GPU {}: {} (compute {}.{})", i, props.name, props.major, props.minor);
        }
        if (options.gpuIndex >= 0) {
            if (options.gpuIndex >= count) {
                LogError("CUDA: --gpu {} is not a CUDA device (found {})", options.gpuIndex, count);
                return false;
            }
            device = options.gpuIndex;
        }
        if (!CUDA_CHECK(cudaSetDevice(device))) return false;
        cudaDeviceProp props{};
        cudaGetDeviceProperties(&props, device);

        m_caps.apiName = "CUDA path tracer";
        m_caps.deviceName = props.name;
        return RendererOnlyDevice::Init(window, options);
    }

    std::unique_ptr<IRenderer> CreateRenderer() override
    {
        return std::make_unique<CudaPathTracer>(*m_window, Framebuffer());
    }
};

} // namespace

CR_DECLARE_PLUGIN(Render, "cuda", CudaDevice)
