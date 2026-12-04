#include "cr/Renderer.h"
#include "cr/ForwardRenderer.h"

namespace cr {

std::unique_ptr<IRenderer> CreateRenderer(IRenderDevice& device)
{
    if (auto renderer = device.CreateRenderer())
        return renderer;
    return std::make_unique<ForwardRenderer>(device);
}

} // namespace cr
