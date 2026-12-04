#include "cr/Input.h"

namespace cr {

void InputState::BeginFrame()
{
    keyPressed.fill(false);
    mouseDelta = glm::vec2(0.0f);
    wheelDelta = 0.0f;
    resized = false;
}

void InputState::SetKey(Key key, bool down)
{
    if (key == Key::Unknown)
        return;
    size_t i = size_t(key);
    if (down && !keyDown[i])
        keyPressed[i] = true;
    keyDown[i] = down;
}

} // namespace cr
