#pragma once

#include "cr/Input.h"
#include "cr/Types.h"

#include <glm/vec2.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace cr
{

// Which graphics API the window must prepare (context, surface, ...).
enum class GraphicsApi
{
	eNONE,
	eOPEN_GL,
	eVULKAN,
	eDIRECT3_D // Windows only: the kernel creates its own swap chain on the native window
};

struct WindowDesc
{
	std::string Title = "clauderender";
	int Width = 1280;
	int Height = 720;
	GraphicsApi Api = GraphicsApi::eNONE;
	bool Vsync = true;
	bool DebugContext = false;
};

// Implemented by window plugins (SDL3, GLFW, Win32, Xlib, Wayland, ...).
class IWindow
{
public:
	virtual ~IWindow() = default;

	virtual bool Create(const WindowDesc& inDesc) = 0;
	virtual void PollEvents(InputState& inoutInput) = 0;
	virtual glm::ivec2 GetFramebufferSize() const = 0;
	virtual void SetTitle(const std::string& inTitle) = 0;
	virtual void SetRelativeMouse(bool inEnabled) = 0;

	// --- OpenGL ---
	virtual void* GetGLProcAddress(const char* inName) = 0;
	virtual void SwapBuffers() = 0;

	// --- Vulkan (override in plugins that support it) ---
	virtual std::vector<const char*> GetVulkanInstanceExtensions() const { return {}; }
	// instance: VkInstance, surface: VkSurfaceKHR* (kept opaque to avoid a Vulkan dependency here).
	virtual bool CreateVulkanSurface(void* /*instance*/, void* /*surface*/) { return false; }

	// --- Direct3D: the native window handle (HWND on Windows), nullptr if unavailable ---
	virtual void* GetNativeWindowHandle() const { return nullptr; }

	// --- Software rendering: copy an RGBA8 image to the window ---
	virtual void PresentPixels(const u32* /*rgba*/, int /*width*/, int /*height*/) {}
};

} // namespace cr
