#include "cr/Input.h"

#include "cr/Types.h"
#include "cr/base/MathTypes.h"

namespace cr
{

void InputState::BeginFrame()
{
	KeyPressed.fill(false);
	MousePressed.fill(false);
	TextInput.clear();
	MouseDelta = cr::Float2(0.0f);
	WheelDelta = 0.0f;
	Resized = false;
}

void InputState::SetKey(Key inKey, bool inDown)
{
	if (inKey == Key::eUNKNOWN)
	{
		return;
	}
	usize i = usize(inKey);
	if (inDown && !KeyDown[i])
	{
		KeyPressed[i] = true;
	}
	KeyDown[i] = inDown;
}

void InputState::SetMouseButton(MouseButton inButton, bool inDown)
{
	const usize i = usize(inButton);
	if (inDown && !MouseDown[i])
	{
		MousePressed[i] = true;
	}
	MouseDown[i] = inDown;
}

} // namespace cr
