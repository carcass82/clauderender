// Software path tracer render kernel. It does not rasterize: it provides its own
// IRenderer (PathTracer) and presents a CPU image through IWindow::PresentPixels().

#include "PathTracer.h"

#include <cr/Plugin.h>
#include <cr/RendererOnlyDevice.h>
#include <cr/base/Memory.h>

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

	cr::UniquePtr<IRenderer> CreateRenderer() override { return cr::MakeUnique<PathTracer>(*Window, Framebuffer()); }
};

} // namespace

CR_DECLARE_PLUGIN(eRENDER, "pt", "Software Path Tracer", PtDevice)
