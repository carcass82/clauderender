// The UI context, its input, and the widgets of cr/Ui.h.

#include "cr/Ui.h"

#include "cr/RenderDevice.h"
#include "cr/base/Math.h"
#include "ui/UiDraw.h"
#include "ui/UiLayer.h"

#include <imgui.h>

namespace cr
{

namespace
{

ImGuiKey ToImGuiKey(Key inKey)
{
	if (inKey >= Key::eA && inKey <= Key::eZ)
	{
		return ImGuiKey(ImGuiKey_A + (i32(inKey) - i32(Key::eA)));
	}
	if (inKey >= Key::eNUM0 && inKey <= Key::eNUM9)
	{
		return ImGuiKey(ImGuiKey_0 + (i32(inKey) - i32(Key::eNUM0)));
	}
	if (inKey >= Key::eF1 && inKey <= Key::eF12)
	{
		return ImGuiKey(ImGuiKey_F1 + (i32(inKey) - i32(Key::eF1)));
	}
	switch (inKey)
	{
	case Key::eESCAPE:
		return ImGuiKey_Escape;
	case Key::eENTER:
		return ImGuiKey_Enter;
	case Key::eSPACE:
		return ImGuiKey_Space;
	case Key::eTAB:
		return ImGuiKey_Tab;
	case Key::eBACKSPACE:
		return ImGuiKey_Backspace;
	case Key::eDELETE:
		return ImGuiKey_Delete;
	case Key::eHOME:
		return ImGuiKey_Home;
	case Key::eEND:
		return ImGuiKey_End;
	case Key::eLEFT:
		return ImGuiKey_LeftArrow;
	case Key::eRIGHT:
		return ImGuiKey_RightArrow;
	case Key::eUP:
		return ImGuiKey_UpArrow;
	case Key::eDOWN:
		return ImGuiKey_DownArrow;
	case Key::eLEFT_SHIFT:
		return ImGuiKey_LeftShift;
	case Key::eRIGHT_SHIFT:
		return ImGuiKey_RightShift;
	case Key::eLEFT_CTRL:
		return ImGuiKey_LeftCtrl;
	case Key::eRIGHT_CTRL:
		return ImGuiKey_RightCtrl;
	case Key::eLEFT_ALT:
		return ImGuiKey_LeftAlt;
	case Key::eRIGHT_ALT:
		return ImGuiKey_RightAlt;
	default:
		return ImGuiKey_None;
	}
}

void FeedInput(ImGuiIO& inoutIo, const InputState& inInput)
{
	inoutIo.AddKeyEvent(ImGuiMod_Ctrl, inInput.IsDown(Key::eLEFT_CTRL) || inInput.IsDown(Key::eRIGHT_CTRL));
	inoutIo.AddKeyEvent(ImGuiMod_Shift, inInput.IsDown(Key::eLEFT_SHIFT) || inInput.IsDown(Key::eRIGHT_SHIFT));
	inoutIo.AddKeyEvent(ImGuiMod_Alt, inInput.IsDown(Key::eLEFT_ALT) || inInput.IsDown(Key::eRIGHT_ALT));

	inoutIo.AddMousePosEvent(inInput.MousePosition.x, inInput.MousePosition.y);
	if (inInput.WheelDelta != 0.0f)
	{
		inoutIo.AddMouseWheelEvent(0.0f, inInput.WheelDelta);
	}
	// A press and release within one (slow) frame leaves the button up: report the press first.
	for (i32 button = 0; button < i32(MouseButton::eCOUNT); ++button)
	{
		if (inInput.MousePressed[usize(button)])
		{
			inoutIo.AddMouseButtonEvent(button, true);
		}
		inoutIo.AddMouseButtonEvent(button, inInput.MouseDown[usize(button)]);
	}
	for (i32 key = 0; key < i32(Key::eCOUNT); ++key)
	{
		const ImGuiKey imKey = ToImGuiKey(Key(key));
		if (imKey == ImGuiKey_None)
		{
			continue;
		}
		if (inInput.KeyPressed[usize(key)])
		{
			inoutIo.AddKeyEvent(imKey, true);
		}
		inoutIo.AddKeyEvent(imKey, inInput.KeyDown[usize(key)]);
	}
	if (!inInput.TextInput.empty())
	{
		inoutIo.AddInputCharactersUTF8(inInput.TextInput.c_str());
	}
}

} // namespace

UiLayer::UiLayer(IRenderDevice& inDevice)
	: Device(inDevice)
{
}

UiLayer::~UiLayer()
{
	RhiDrawer.reset(); // destroys its textures while the context still lists them
	if (Context)
	{
		ImGui::DestroyContext(Context);
	}
}

bool UiLayer::Init()
{
	IMGUI_CHECKVERSION();
	Context = ImGui::CreateContext();
	ImGuiIO& io = ImGui::GetIO();
	io.IniFilename = nullptr; // no imgui.ini in the working directory
	io.LogFilename = nullptr;
	io.BackendRendererName = "crcore";
	io.BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset | ImGuiBackendFlags_RendererHasTextures;
	if (Device.Caps().Rasterization)
	{
		RhiDrawer = cr::MakeUnique<UiRhiDrawer>(Device);
		return RhiDrawer->Init();
	}
	return Device.CpuTarget() != nullptr;
}

void UiLayer::NewFrame(const InputState& inInput, cr::Int2 inWindowSize, cr::Int2 inFramebufferSize, f32 inDt)
{
	ImGuiIO& io = ImGui::GetIO();
	io.DisplaySize = ImVec2(f32(inWindowSize.x), f32(inWindowSize.y));
	if (inWindowSize.x > 0 && inWindowSize.y > 0)
	{
		io.DisplayFramebufferScale = ImVec2(f32(inFramebufferSize.x) / f32(inWindowSize.x), f32(inFramebufferSize.y) / f32(inWindowSize.y));
	}
	io.DeltaTime = cr::Max(inDt, 1e-5f);
	FeedInput(io, inInput);
	ImGui::NewFrame();
}

InputState UiLayer::AppInput(const InputState& inInput) const
{
	const ImGuiIO& io = ImGui::GetIO();
	InputState input = inInput;
	if (io.WantCaptureMouse)
	{
		input.MouseDown.fill(false);
		input.MousePressed.fill(false);
		input.MouseDelta = cr::Float2(0.0f);
		input.WheelDelta = 0.0f;
	}
	// A text field or an open popup (combo box) owns the keyboard: Esc closes the popup instead of quitting.
	if (io.WantTextInput || ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel))
	{
		input.KeyDown.fill(false);
		input.KeyPressed.fill(false);
		input.TextInput.clear();
	}
	return input;
}

void UiLayer::Render()
{
	ImGui::Render();
	ImDrawData* data = ImGui::GetDrawData();
	if (RhiDrawer)
	{
		RhiDrawer->Draw(*data);
	}
	else if (CpuFramebuffer* target = Device.CpuTarget())
	{
		DrawUiCpu(*data, *target);
	}
}

} // namespace cr

namespace cr::ui
{

void BeginPanel(const char* inTitle)
{
	ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_FirstUseEver);
	ImGui::Begin(inTitle, nullptr, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings);
}

void EndPanel()
{
	ImGui::End();
}

void BeginGroupBox(const char* inTitle)
{
	ImGui::BeginChild(inTitle, ImVec2(0.0f, 0.0f), ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeX | ImGuiChildFlags_AutoResizeY);
	ImGui::SeparatorText(inTitle);
}

void EndGroupBox()
{
	ImGui::EndChild();
}

void Text(cr::StringView inText)
{
	ImGui::TextUnformatted(inText.data(), inText.data() + inText.size());
}

bool SpinBox(const char* inLabel, f32& inoutValue, f32 inStep, f32 inMin)
{
	f32 value = inoutValue;
	ImGui::SetNextItemWidth(140.0f);
	if (!ImGui::InputFloat(inLabel, &value, inStep, inStep * 10.0f, "%.3f"))
	{
		return false;
	}
	inoutValue = cr::Max(inMin, value); // NaN: inMin
	return true;
}

bool Combo(const char* inLabel, i32& inoutIndex, const cr::Array<cr::String>& inItems)
{
	const i32 count = i32(inItems.size());
	const char* preview = inoutIndex >= 0 && inoutIndex < count ? inItems[usize(inoutIndex)].c_str() : "";
	bool changed = false;
	ImGui::SetNextItemWidth(220.0f);
	if (ImGui::BeginCombo(inLabel, preview))
	{
		for (i32 i = 0; i < count; ++i)
		{
			ImGui::PushID(i);
			const bool selected = i == inoutIndex;
			if (ImGui::Selectable(inItems[usize(i)].c_str(), selected) && !selected)
			{
				inoutIndex = i;
				changed = true;
			}
			if (selected)
			{
				ImGui::SetItemDefaultFocus();
			}
			ImGui::PopID();
		}
		ImGui::EndCombo();
	}
	return changed;
}

} // namespace cr::ui
