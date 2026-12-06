#pragma once

#include "cr/Input.h"

#include <glm/vec2.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace cr
{

// Which graphics API the window must prepare (context, surface, ...).
enum class GraphicsApi
{
	None,
	OpenGL,
	Vulkan,
	Direct3D // Windows only: the kernel creates its own swap chain on the native window
};

struct WindowDesc
{
	std::string title = "clauderender";
	int width = 1280;
	int height = 720;
	GraphicsApi api = GraphicsApi::None;
	bool vsync = true;
	bool debugContext = false;
};

// Implemented by window plugins (SDL3, GLFW, Win32, Xlib, Wayland, ...).
class IWindow
{
public:
	virtual ~IWindow() = default;

	virtual bool Create(const WindowDesc& desc) = 0;
	virtual void PollEvents(InputState& input) = 0;
	virtual glm::ivec2 GetFramebufferSize() const = 0;
	virtual void SetTitle(const std::string& title) = 0;
	virtual void SetRelativeMouse(bool enabled) = 0;

	// --- OpenGL ---
	virtual void* GetGLProcAddress(const char* name) = 0;
	virtual void SwapBuffers() = 0;

	// --- Vulkan (override in plugins that support it) ---
	virtual std::vector<const char*> GetVulkanInstanceExtensions() const { return {}; }
	// instance: VkInstance, surface: VkSurfaceKHR* (kept opaque to avoid a Vulkan dependency here).
	virtual bool CreateVulkanSurface(void* /*instance*/, void* /*surface*/) { return false; }

	// --- Direct3D: the native window handle (HWND on Windows), nullptr if unavailable ---
	virtual void* GetNativeWindowHandle() const { return nullptr; }

	// --- Software rendering: copy an RGBA8 image to the window ---
	virtual void PresentPixels(const uint32_t* /*rgba*/, int /*width*/, int /*height*/) {}
};

} // namespace cr
