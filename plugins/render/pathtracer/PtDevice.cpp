// Software path tracer render kernel. It does not rasterize: it provides its own
// IRenderer (PathTracer) and presents a CPU image through IWindow::PresentPixels().

#include "PathTracer.h"

#include <cr/Plugin.h>
#include <cr/RendererOnlyDevice.h>

namespace
{

using namespace cr;

class PtDevice final : public RendererOnlyDevice
{
public:
	bool Init(IWindow& inWindow, const DeviceOptions& inOptions) override
	{
		CapsInfo.ApiName = "Software path tracer";
		CapsInfo.DeviceName = "CPU";
		return RendererOnlyDevice::Init(inWindow, inOptions);
	}

	std::unique_ptr<IRenderer> CreateRenderer() override
	{
		return std::make_unique<PathTracer>(*Window, Framebuffer());
	}
};

} // namespace

CR_DECLARE_PLUGIN(eRENDER, "pt", PtDevice)
