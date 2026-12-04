#pragma once

#include "cr/Platform.h"

#include <glm/vec2.hpp>

#include <array>
#include <cstdint>

namespace cr {

enum class Key : uint16_t {
    Unknown = 0,
    A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y, Z,
    Num0, Num1, Num2, Num3, Num4, Num5, Num6, Num7, Num8, Num9,
    F1, F2, F3, F4, F5, F6, F7, F8, F9, F10, F11, F12,
    Escape, Enter, Space, Tab, Backspace,
    Left, Right, Up, Down,
    LeftShift, RightShift, LeftCtrl, RightCtrl, LeftAlt, RightAlt,
    Count
};

enum class MouseButton : uint8_t { Left, Right, Middle, Count };

// Snapshot of the input for the current frame. The window plugin fills it in PollEvents().
struct CR_API InputState {
    std::array<bool, size_t(Key::Count)> keyDown{};
    std::array<bool, size_t(Key::Count)> keyPressed{};   // went down this frame
    std::array<bool, size_t(MouseButton::Count)> mouseDown{};
    glm::vec2 mousePosition{0.0f};
    glm::vec2 mouseDelta{0.0f};
    float wheelDelta = 0.0f;
    bool quitRequested = false;
    bool resized = false;

    // Called by the window at the start of PollEvents().
    void BeginFrame();

    void SetKey(Key key, bool down);

    bool IsDown(Key key) const { return keyDown[size_t(key)]; }
    bool WasPressed(Key key) const { return keyPressed[size_t(key)]; }
    bool IsDown(MouseButton button) const { return mouseDown[size_t(button)]; }
};

} // namespace cr
