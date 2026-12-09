#pragma once

#include "cr/Camera.h"
#include "cr/Platform.h"
#include "cr/Scene.h"
#include "cr/Types.h"
#include "cr/base/Containers.h"
#include "cr/base/Memory.h"
#include "cr/base/String.h"

namespace cr
{

class IRenderDevice;

// Scene-level renderer: takes a Scene and a Camera and produces an image.
// Raster kernels use the core ForwardRenderer; kernels with their own way of
// rendering (e.g. the software path tracer) provide one via IRenderDevice::CreateRenderer().
class IRenderer
{
public:
	virtual ~IRenderer() = default;

	virtual bool Init() = 0;
	// The scene must outlive the renderer (lights and transforms are read every frame).
	virtual void SetScene(const Scene& inScene) = 0;
	virtual void Render(const Camera& inCamera) = 0;
	// Extra text for the window title (e.g. sample count); empty for none.
	virtual cr::String Status() const { return {}; }
	// Linear radiance of the last frame (average of the accumulated samples, before exposure, tone map and gamma): 3 floats per pixel,
	// top row first. False when the renderer has none (raster renderers, or a path tracer that does not support it yet).
	virtual bool ReadRadiance(cr::Array<f32>& /*outRgb*/, i32& /*outWidth*/, i32& /*outHeight*/) { return false; }
};

// The kernel's own renderer if it has one, otherwise a ForwardRenderer.
CR_API cr::UniquePtr<IRenderer> CreateRenderer(IRenderDevice& inDevice);

} // namespace cr
