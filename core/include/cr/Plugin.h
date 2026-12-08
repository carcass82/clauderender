#pragma once

#include "cr/Platform.h"
#include "cr/RenderDevice.h"
#include "cr/Types.h"
#include "cr/Window.h"
#include "cr/base/Containers.h"
#include "cr/base/Memory.h"
#include "cr/base/String.h"

namespace cr
{

// Bump when IWindow / IRenderDevice / PluginInfo change: old plugins are rejected.
inline constexpr u32 kPLUGIN_ABI_VERSION = 8;

enum class PluginKind : u32
{
	eWINDOW = 0,
	eRENDER = 1
};

// What every plugin exports through crGetPluginInfo().
struct PluginInfo
{
	u32 AbiVersion;
	PluginKind Kind;
	const char* Name;
	const char* DisplayName; // e.g. "Vulkan Raster"
	void* (*Create)();
	void (*Destroy)(void*);
};

// Maps a plugin kind to the interface its objects implement.
template<PluginKind K>
struct PluginInterface;
template<>
struct PluginInterface<PluginKind::eWINDOW>
{
	using Type = IWindow;
};
template<>
struct PluginInterface<PluginKind::eRENDER>
{
	using Type = IRenderDevice;
};

class SharedLibrary;

// What a loaded plugin is, for display.
struct PluginDescription
{
	cr::String FileName;    // e.g. "cr_render_vk.dll"
	cr::String DisplayName; // PluginInfo::DisplayName
};

// Owns an object created by a plugin, and keeps the plugin library loaded while it lives.
template<typename T>
class PluginObject
{
public:
	PluginObject() = default;
	PluginObject(T* inObject, void (*inDestroy)(void*), cr::SharedPtr<SharedLibrary> inLibrary, PluginDescription inDescription)
		: Object(inObject)
		, Destroy(inDestroy)
		, Library(cr::Move(inLibrary))
		, About(cr::Move(inDescription))
	{
	}
	PluginObject(PluginObject&& inOther) noexcept { *this = cr::Move(inOther); }
	PluginObject& operator=(PluginObject&& inOther) noexcept
	{
		Reset();
		Object = cr::Exchange(inOther.Object, nullptr);
		Destroy = inOther.Destroy;
		Library = cr::Move(inOther.Library);
		About = cr::Move(inOther.About);
		return *this;
	}
	PluginObject(const PluginObject&) = delete;
	PluginObject& operator=(const PluginObject&) = delete;
	~PluginObject() { Reset(); }

	void Reset()
	{
		if (Object)
		{
			Destroy(Object);
		}
		Object = nullptr;
		Library.reset(); // after destroy: the destructor code lives in the library
	}

	T* operator->() const { return Object; }
	T& operator*() const { return *Object; }
	explicit operator bool() const { return Object != nullptr; }
	const PluginDescription& Description() const { return About; }

private:
	T* Object = nullptr;
	void (*Destroy)(void*) = nullptr;
	cr::SharedPtr<SharedLibrary> Library;
	PluginDescription About;
};

class CR_API PluginLoader
{
public:
	// Plugins are searched in "<executable dir>/plugins".
	static cr::String PluginDirectory();
	static cr::Array<cr::String> List(PluginKind inKind);

	static PluginObject<IWindow> LoadWindow(const cr::String& inName);
	static PluginObject<IRenderDevice> LoadRenderDevice(const cr::String& inName);
};

} // namespace cr

// Put this once in a plugin .cpp file, e.g. CR_DECLARE_PLUGIN(eWINDOW, "sdl3", "SDL3", SdlWindow)
#define CR_DECLARE_PLUGIN(Kind, Name, DisplayName, Class) \
	extern "C" CR_PLUGIN_EXPORT const cr::PluginInfo* crGetPluginInfo() \
	{ \
		using Interface = cr::PluginInterface<cr::PluginKind::Kind>::Type; \
		static const cr::PluginInfo info{cr::kPLUGIN_ABI_VERSION, \
		                                 cr::PluginKind::Kind, \
		                                 Name, \
		                                 DisplayName, \
		                                 []() -> void* { return static_cast<Interface*>(new Class()); }, \
		                                 [](void* p) { delete static_cast<Interface*>(p); }}; \
		return &info; \
	}
