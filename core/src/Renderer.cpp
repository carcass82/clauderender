#include "cr/Renderer.h"

#include "cr/ForwardRenderer.h"
#include "cr/base/Memory.h"

namespace cr
{

cr::UniquePtr<IRenderer> CreateRenderer(IRenderDevice& inDevice)
{
	if (auto renderer = inDevice.CreateRenderer())
	{
		return renderer;
	}
	return cr::MakeUnique<ForwardRenderer>(inDevice);
}

} // namespace cr
