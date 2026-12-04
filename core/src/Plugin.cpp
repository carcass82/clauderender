#include "cr/Plugin.h"
#include "cr/Log.h"

#include <algorithm>
#include <filesystem>

#if defined(_WIN32)
    #define WIN32_LEAN_AND_MEAN
    #include <windows.h>
#else
    #include <dlfcn.h>
    #include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace cr {

namespace {

#if defined(_WIN32)
constexpr const char* kPluginExtension = ".dll";
#else
constexpr const char* kPluginExtension = ".so";
#endif

const char* KindName(PluginKind kind)
{
    return kind == PluginKind::Window ? "window" : "render";
}

fs::path ExecutableDirectory()
{
#if defined(_WIN32)
    wchar_t buffer[MAX_PATH];
    GetModuleFileNameW(nullptr, buffer, MAX_PATH);
    return fs::path(buffer).parent_path();
#else
    return fs::read_symlink("/proc/self/exe").parent_path();
#endif
}

} // namespace

// Thin RAII wrapper around dlopen / LoadLibrary.
class SharedLibrary {
public:
    explicit SharedLibrary(const fs::path& path)
    {
#if defined(_WIN32)
        m_handle = LoadLibraryW(path.c_str());
#else
        m_handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
    }
    ~SharedLibrary()
    {
        if (!m_handle) return;
#if defined(_WIN32)
        FreeLibrary(static_cast<HMODULE>(m_handle));
#else
        dlclose(m_handle);
#endif
    }
    SharedLibrary(const SharedLibrary&) = delete;
    SharedLibrary& operator=(const SharedLibrary&) = delete;

    bool IsLoaded() const { return m_handle != nullptr; }

    void* Symbol(const char* name) const
    {
#if defined(_WIN32)
        return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(m_handle), name));
#else
        return dlsym(m_handle, name);
#endif
    }

    static std::string LastError()
    {
#if defined(_WIN32)
        return "LoadLibrary error " + std::to_string(GetLastError());
#else
        const char* err = dlerror();
        return err ? err : "unknown error";
#endif
    }

private:
    void* m_handle = nullptr;
};

std::string PluginLoader::PluginDirectory()
{
    return (ExecutableDirectory() / "plugins").string();
}

std::vector<std::string> PluginLoader::List(PluginKind kind)
{
    std::vector<std::string> names;
    std::string prefix = std::string("cr_") + KindName(kind) + "_";
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(PluginDirectory(), ec)) {
        std::string stem = entry.path().stem().string();
        if (entry.path().extension() == kPluginExtension && stem.starts_with(prefix))
            names.push_back(stem.substr(prefix.size()));
    }
    std::sort(names.begin(), names.end());
    return names;
}

namespace {

// Loads cr_<kind>_<name> and returns the created object, or an empty PluginObject.
template <PluginKind Kind>
PluginObject<typename PluginInterface<Kind>::Type> LoadPlugin(const std::string& name)
{
    using T = typename PluginInterface<Kind>::Type;
    fs::path path = fs::path(PluginLoader::PluginDirectory()) /
                    (std::string("cr_") + KindName(Kind) + "_" + name + kPluginExtension);

    auto reportMissing = [&](const std::string& reason) {
        std::string available;
        for (const auto& n : PluginLoader::List(Kind))
            available += (available.empty() ? "" : ", ") + n;
        LogError("Cannot load {} plugin '{}': {}", KindName(Kind), name, reason);
        LogError("Available {} plugins: {}", KindName(Kind), available.empty() ? "(none)" : available);
        return PluginObject<T>{};
    };

    if (!fs::exists(path))
        return reportMissing("file not found (" + path.string() + ")");

    auto library = std::make_shared<SharedLibrary>(path);
    if (!library->IsLoaded())
        return reportMissing(SharedLibrary::LastError());

    using GetInfoFn = const PluginInfo* (*)();
    auto getInfo = reinterpret_cast<GetInfoFn>(library->Symbol("crGetPluginInfo"));
    if (!getInfo)
        return reportMissing("crGetPluginInfo not exported");

    const PluginInfo* info = getInfo();
    if (info->abiVersion != kPluginAbiVersion)
        return reportMissing(std::format("ABI version {} (expected {})", info->abiVersion, kPluginAbiVersion));
    if (info->kind != Kind)
        return reportMissing("wrong plugin kind");

    auto* object = static_cast<T*>(info->create());
    if (!object)
        return reportMissing("create() failed");

    LogInfo("Loaded {} plugin '{}'", KindName(Kind), info->name);
    return PluginObject<T>(object, info->destroy, std::move(library));
}

} // namespace

PluginObject<IWindow> PluginLoader::LoadWindow(const std::string& name)
{
    return LoadPlugin<PluginKind::Window>(name);
}

PluginObject<IRenderDevice> PluginLoader::LoadRenderDevice(const std::string& name)
{
    return LoadPlugin<PluginKind::Render>(name);
}

} // namespace cr
