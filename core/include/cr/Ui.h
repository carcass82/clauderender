#pragma once

// Widgets for the on-screen UI. Call them from Application::OnUi().
// The only UI API apps use: the library behind it (Dear ImGui) stays in core/src/ui.

#include "cr/Platform.h"
#include "cr/Types.h"
#include "cr/base/Containers.h"
#include "cr/base/String.h"

namespace cr::ui
{

// A movable window that sizes itself to its widgets. Every BeginPanel() needs an EndPanel().
CR_API void BeginPanel(const char* inTitle);
CR_API void EndPanel();

CR_API void Text(cr::StringView inText);

// A titled, bordered group inside a panel. Every BeginGroupBox() needs an EndGroupBox().
CR_API void BeginGroupBox(const char* inTitle);
CR_API void EndGroupBox();

// A number field with -/+ buttons; values below `inMin` are raised to it. True when the value changed.
CR_API bool SpinBox(const char* inLabel, f32& inoutValue, f32 inStep, f32 inMin);

// A drop-down list. `inoutIndex` is the selected item (out of range: nothing shown); true when the user picked another one.
CR_API bool Combo(const char* inLabel, i32& inoutIndex, const cr::Array<cr::String>& inItems);

} // namespace cr::ui
