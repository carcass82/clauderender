#pragma once

#include "cr/Platform.h"
#include "cr/Types.h"
#include "cr/base/Containers.h"
#include "cr/base/MathTypes.h"
#include "cr/base/String.h"

namespace cr
{

enum class Key : u16
{
	eUNKNOWN = 0,
	eA,
	eB,
	eC,
	eD,
	eE,
	eF,
	eG,
	eH,
	eI,
	eJ,
	eK,
	eL,
	eM,
	eN,
	eO,
	eP,
	eQ,
	eR,
	eS,
	eT,
	eU,
	eV,
	eW,
	eX,
	eY,
	eZ,
	eNUM0,
	eNUM1,
	eNUM2,
	eNUM3,
	eNUM4,
	eNUM5,
	eNUM6,
	eNUM7,
	eNUM8,
	eNUM9,
	eF1,
	eF2,
	eF3,
	eF4,
	eF5,
	eF6,
	eF7,
	eF8,
	eF9,
	eF10,
	eF11,
	eF12,
	eESCAPE,
	eENTER,
	eSPACE,
	eTAB,
	eBACKSPACE,
	eLEFT,
	eRIGHT,
	eUP,
	eDOWN,
	eLEFT_SHIFT,
	eRIGHT_SHIFT,
	eLEFT_CTRL,
	eRIGHT_CTRL,
	eLEFT_ALT,
	eRIGHT_ALT,
	eDELETE,
	eHOME,
	eEND,
	eCOUNT
};

enum class MouseButton : u8
{
	eLEFT,
	eRIGHT,
	eMIDDLE,
	eCOUNT
};

// Snapshot of the input for the current frame. The window plugin fills it in PollEvents().
struct CR_API InputState
{
	cr::StaticArray<bool, usize(Key::eCOUNT)> KeyDown{};
	cr::StaticArray<bool, usize(Key::eCOUNT)> KeyPressed{}; // went down this frame
	cr::StaticArray<bool, usize(MouseButton::eCOUNT)> MouseDown{};
	cr::StaticArray<bool, usize(MouseButton::eCOUNT)> MousePressed{}; // went down this frame
	cr::Float2 MousePosition{0.0f};
	cr::Float2 MouseDelta{0.0f};
	float WheelDelta = 0.0f;
	cr::String TextInput; // characters typed this frame (UTF-8)
	bool QuitRequested = false;
	bool Resized = false;

	// Called by the window at the start of PollEvents().
	void BeginFrame();

	void SetKey(Key inKey, bool inDown);
	void SetMouseButton(MouseButton inButton, bool inDown);

	bool IsDown(Key inKey) const { return KeyDown[usize(inKey)]; }
	bool WasPressed(Key inKey) const { return KeyPressed[usize(inKey)]; }
	bool IsDown(MouseButton inButton) const { return MouseDown[usize(inButton)]; }
};

} // namespace cr
