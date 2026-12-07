#pragma once

// The UI's frame loop, driven by Application.

#include "cr/Input.h"
#include "cr/base/MathTypes.h"
#include "cr/base/Memory.h"

struct ImGuiContext;

namespace cr
{

class IRenderDevice;
class UiRhiDrawer;

class UiLayer
{
public:
	explicit UiLayer(IRenderDevice& inDevice);
	~UiLayer(); // before the device is shut down
	UiLayer(const UiLayer&) = delete;
	UiLayer& operator=(const UiLayer&) = delete;

	bool Init();
	// Feeds the input to the UI and starts its frame; widgets may be called until Render().
	void NewFrame(const InputState& inInput, cr::Int2 inWindowSize, cr::Int2 inFramebufferSize, float inDt);
	// `inInput` without what the UI is using: the mouse over a panel, the keyboard while typing.
	InputState AppInput(const InputState& inInput) const;
	// Draws the UI over the frame. Call between BeginFrame() and EndFrame(), outside any pass.
	void Render();

private:
	IRenderDevice& Device;
	ImGuiContext* Context = nullptr;
	cr::UniquePtr<UiRhiDrawer> RhiDrawer; // raster kernels only
};

} // namespace cr
