#pragma once

#include "cr/Platform.h"
#include "cr/RenderDevice.h"
#include "cr/Types.h"
#include "cr/Window.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cr
{

// Bump when IWindow / IRenderDevice / PluginInfo change: old plugins are rejected.
inline constexpr u32 kPLUGIN_ABI_VERSION = 4;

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

// Owns an object created by a plugin, and keeps the plugin library loaded while it lives.
template<typename T>
class PluginObject
{
public:
	PluginObject() = default;
	PluginObject(T* inObject, void (*inDestroy)(void*), std::shared_ptr<SharedLibrary> inLibrary)
		: Object(inObject)
		, Destroy(inDestroy)
		, Library(std::move(inLibrary))
	{
	}
	PluginObject(PluginObject&& inOther) noexcept { *this = std::move(inOther); }
	PluginObject& operator=(PluginObject&& inOther) noexcept
	{
		Reset();
		Object = std::exchange(inOther.Object, nullptr);
		Destroy = inOther.Destroy;
		Library = std::move(inOther.Library);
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

private:
	T* Object = nullptr;
	void (*Destroy)(void*) = nullptr;
	std::shared_ptr<SharedLibrary> Library;
};

class CR_API PluginLoader
{
public:
	// Plugins are searched in "<executable dir>/plugins".
	static std::string PluginDirectory();
	static std::vector<std::string> List(PluginKind inKind);

	static PluginObject<IWindow> LoadWindow(const std::string& inName);
	static PluginObject<IRenderDevice> LoadRenderDevice(const std::string& inName);
};

} // namespace cr

// Put this once in a plugin .cpp file, e.g. CR_DECLARE_PLUGIN(Window, "sdl3", SdlWindow)
#define CR_DECLARE_PLUGIN(Kind, Name, Class) \
	extern "C" CR_PLUGIN_EXPORT const cr::PluginInfo* crGetPluginInfo() \
	{ \
		using Interface = cr::PluginInterface<cr::PluginKind::Kind>::Type; \
		static const cr::PluginInfo info{cr::kPLUGIN_ABI_VERSION, \
		                                 cr::PluginKind::Kind, \
		                                 Name, \
		                                 []() -> void* { return static_cast<Interface*>(new Class()); }, \
		                                 [](void* p) { delete static_cast<Interface*>(p); }}; \
		return &info; \
	}
