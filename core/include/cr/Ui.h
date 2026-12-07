#pragma once

// Widgets for the on-screen UI. Call them from Application::OnUi().
// The only UI API apps use: the library behind it (Dear ImGui) stays in core/src/ui.

#include "cr/Platform.h"
#include "cr/base/String.h"

namespace cr::ui
{

// A movable window that sizes itself to its widgets. Every BeginPanel() needs an EndPanel().
CR_API void BeginPanel(const char* inTitle);
CR_API void EndPanel();

CR_API void Text(cr::StringView inText);

// A number field with -/+ buttons; values below `inMin` are raised to it. True when the value changed.
CR_API bool SpinBox(const char* inLabel, float& inoutValue, float inStep, float inMin);

} // namespace cr::ui
