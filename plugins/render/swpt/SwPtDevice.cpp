// Software path tracer render kernel. It does not rasterize: it provides its own
// IRenderer (SwPathTracer) and presents a CPU image through IWindow::PresentPixels().

#include "SwPathTracer.h"

#include <cr/Plugin.h>
#include <cr/RendererOnlyDevice.h>
#include <cr/base/Memory.h>

namespace
{

using namespace cr;

class SwPtDevice final : public RendererOnlyDevice
{
public:
	bool Init(IWindow& inWindow, const DeviceOptions& inOptions) override
	{
		CapsInfo.ApiName = "Software path tracer";
		CapsInfo.DeviceName = "CPU";
		return RendererOnlyDevice::Init(inWindow, inOptions);
	}

	cr::UniquePtr<IRenderer> CreateRenderer() override { return cr::MakeUnique<SwPathTracer>(*Window, Framebuffer()); }
};

} // namespace

CR_DECLARE_PLUGIN(eRENDER, "swpt", "Software PT", SwPtDevice)
