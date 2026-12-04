#pragma once

#include "cr/Platform.h"
#include "cr/RenderDevice.h"
#include "cr/Window.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cr {

// Bump when IWindow / IRenderDevice / PluginInfo change: old plugins are rejected.
inline constexpr uint32_t kPluginAbiVersion = 3;

enum class PluginKind : uint32_t { Window = 0, Render = 1 };

// What every plugin exports through crGetPluginInfo().
struct PluginInfo {
    uint32_t abiVersion;
    PluginKind kind;
    const char* name;
    void* (*create)();
    void (*destroy)(void*);
};

// Maps a plugin kind to the interface its objects implement.
template <PluginKind K> struct PluginInterface;
template <> struct PluginInterface<PluginKind::Window> { using Type = IWindow; };
template <> struct PluginInterface<PluginKind::Render> { using Type = IRenderDevice; };

class SharedLibrary;

// Owns an object created by a plugin, and keeps the plugin library loaded while it lives.
template <typename T>
class PluginObject {
public:
    PluginObject() = default;
    PluginObject(T* object, void (*destroy)(void*), std::shared_ptr<SharedLibrary> library)
        : m_object(object), m_destroy(destroy), m_library(std::move(library)) {}
    PluginObject(PluginObject&& other) noexcept { *this = std::move(other); }
    PluginObject& operator=(PluginObject&& other) noexcept
    {
        Reset();
        m_object = std::exchange(other.m_object, nullptr);
        m_destroy = other.m_destroy;
        m_library = std::move(other.m_library);
        return *this;
    }
    PluginObject(const PluginObject&) = delete;
    PluginObject& operator=(const PluginObject&) = delete;
    ~PluginObject() { Reset(); }

    void Reset()
    {
        if (m_object) m_destroy(m_object);
        m_object = nullptr;
        m_library.reset();   // after destroy: the destructor code lives in the library
    }

    T* operator->() const { return m_object; }
    T& operator*() const { return *m_object; }
    explicit operator bool() const { return m_object != nullptr; }

private:
    T* m_object = nullptr;
    void (*m_destroy)(void*) = nullptr;
    std::shared_ptr<SharedLibrary> m_library;
};

class CR_API PluginLoader {
public:
    // Plugins are searched in "<executable dir>/plugins".
    static std::string PluginDirectory();
    static std::vector<std::string> List(PluginKind kind);

    static PluginObject<IWindow> LoadWindow(const std::string& name);
    static PluginObject<IRenderDevice> LoadRenderDevice(const std::string& name);
};

} // namespace cr

// Put this once in a plugin .cpp file, e.g. CR_DECLARE_PLUGIN(Window, "sdl3", SdlWindow)
#define CR_DECLARE_PLUGIN(Kind, Name, Class)                                              \
    extern "C" CR_PLUGIN_EXPORT const cr::PluginInfo* crGetPluginInfo()                  \
    {                                                                                     \
        using Interface = cr::PluginInterface<cr::PluginKind::Kind>::Type;                \
        static const cr::PluginInfo info{                                                 \
            cr::kPluginAbiVersion, cr::PluginKind::Kind, Name,                            \
            []() -> void* { return static_cast<Interface*>(new Class()); },               \
            [](void* p) { delete static_cast<Interface*>(p); }};                          \
        return &info;                                                                     \
    }
