#pragma once

#include "cr/Camera.h"
#include "cr/Platform.h"
#include "cr/Scene.h"

#include <memory>
#include <string>

namespace cr {

class IRenderDevice;

// Scene-level renderer: takes a Scene and a Camera and produces an image.
// Raster kernels use the core ForwardRenderer; kernels with their own way of
// rendering (e.g. the software path tracer) provide one via IRenderDevice::CreateRenderer().
class IRenderer {
public:
    virtual ~IRenderer() = default;

    virtual bool Init() = 0;
    // The scene must outlive the renderer (lights and transforms are read every frame).
    virtual void SetScene(const Scene& scene) = 0;
    virtual void Render(const Camera& camera) = 0;
    // Extra text for the window title (e.g. sample count); empty for none.
    virtual std::string Status() const { return {}; }
};

// The kernel's own renderer if it has one, otherwise a ForwardRenderer.
CR_API std::unique_ptr<IRenderer> CreateRenderer(IRenderDevice& device);

} // namespace cr
