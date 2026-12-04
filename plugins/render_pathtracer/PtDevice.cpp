// Software path tracer render kernel. It does not rasterize: it provides its own
// IRenderer (PathTracer) and presents a CPU image through IWindow::PresentPixels().

#include "PathTracer.h"

#include <cr/Plugin.h>
#include <cr/RendererOnlyDevice.h>

namespace {

using namespace cr;

class PtDevice final : public RendererOnlyDevice {
public:
    bool Init(IWindow& window, const DeviceOptions& options) override
    {
        m_caps.apiName = "Software path tracer";
        m_caps.deviceName = "CPU";
        return RendererOnlyDevice::Init(window, options);
    }

    std::unique_ptr<IRenderer> CreateRenderer() override
    {
        return std::make_unique<PathTracer>(*m_window, Framebuffer());
    }
};

} // namespace

CR_DECLARE_PLUGIN(Render, "pt", PtDevice)
