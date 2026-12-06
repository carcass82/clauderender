#include "cr/Renderer.h"
#include "cr/ForwardRenderer.h"

namespace cr
{

std::unique_ptr<IRenderer> CreateRenderer(IRenderDevice& inDevice)
{
	if (auto renderer = inDevice.CreateRenderer())
	{
		return renderer;
	}
	return std::make_unique<ForwardRenderer>(inDevice);
}

} // namespace cr
