#include "cr/Plugin.h"
#include "cr/Log.h"

#include <algorithm>
#include <filesystem>
#include <system_error>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace cr
{

namespace
{

#if defined(_WIN32)
constexpr const char* kPLUGIN_EXTENSION = ".dll";
#else
constexpr const char* kPLUGIN_EXTENSION = ".so";
#endif

const char* KindName(PluginKind inKind)
{
	return inKind == PluginKind::eWINDOW ? "window" : "render";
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
class SharedLibrary
{
public:
	explicit SharedLibrary(const fs::path& inPath)
	{
#if defined(_WIN32)
		// The plugin's own folder is searched for its dependencies (SDL3.dll, glew32.dll, ...):
		// plain LoadLibrary only looks next to the executable. `path` must be absolute.
		Handle = LoadLibraryExW(inPath.c_str(),
		                        nullptr,
		                        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
#else
		Handle = dlopen(inPath.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
	}
	~SharedLibrary()
	{
		if (!Handle)
		{
			return;
		}
#if defined(_WIN32)
		FreeLibrary(static_cast<HMODULE>(Handle));
#else
		dlclose(Handle);
#endif
	}
	SharedLibrary(const SharedLibrary&) = delete;
	SharedLibrary& operator=(const SharedLibrary&) = delete;

	bool IsLoaded() const { return Handle != nullptr; }

	void* Symbol(const char* inName) const
	{
#if defined(_WIN32)
		return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(Handle), inName));
#else
		return dlsym(Handle, inName);
#endif
	}

	static std::string LastError()
	{
#if defined(_WIN32)
		const DWORD code = GetLastError();
		return "LoadLibrary error " + std::to_string(code) + ": " + std::system_category().message(int(code));
#else
		const char* err = dlerror();
		return err ? err : "unknown error";
#endif
	}

private:
	void* Handle = nullptr;
};

std::string PluginLoader::PluginDirectory()
{
	return (ExecutableDirectory() / "plugins").string();
}

std::vector<std::string> PluginLoader::List(PluginKind inKind)
{
	std::vector<std::string> names;
	std::string prefix = std::string("cr_") + KindName(inKind) + "_";
	std::error_code ec;
	for (const auto& entry : fs::directory_iterator(PluginDirectory(), ec))
	{
		std::string stem = entry.path().stem().string();
		if (entry.path().extension() == kPLUGIN_EXTENSION && stem.starts_with(prefix))
		{
			names.push_back(stem.substr(prefix.size()));
		}
	}
	std::sort(names.begin(), names.end());
	return names;
}

namespace
{

// Loads cr_<kind>_<name> and returns the created object, or an empty PluginObject.
template<PluginKind Kind>
PluginObject<typename PluginInterface<Kind>::Type> LoadPlugin(const std::string& inName)
{
	using T = typename PluginInterface<Kind>::Type;
	fs::path path = fs::path(PluginLoader::PluginDirectory())
	                / (std::string("cr_") + KindName(Kind) + "_" + inName + kPLUGIN_EXTENSION);

	auto reportMissing = [&](const std::string& inReason)
	{
		std::string available;
		for (const auto& n : PluginLoader::List(Kind))
		{
			available += (available.empty() ? "" : ", ") + n;
		}
		LogError("Cannot load {} plugin '{}': {}", KindName(Kind), inName, inReason);
		LogError("Available {} plugins: {}", KindName(Kind), available.empty() ? "(none)" : available);
		return PluginObject<T>{};
	};

	if (!fs::exists(path))
	{
		return reportMissing("file not found (" + path.string() + ")");
	}

	auto library = std::make_shared<SharedLibrary>(path);
	if (!library->IsLoaded())
	{
		return reportMissing(SharedLibrary::LastError());
	}

	using GetInfoFn = const PluginInfo* (*)();
	auto getInfo = reinterpret_cast<GetInfoFn>(library->Symbol("crGetPluginInfo"));
	if (!getInfo)
	{
		return reportMissing("crGetPluginInfo not exported");
	}

	const PluginInfo* info = getInfo();
	if (info->AbiVersion != kPLUGIN_ABI_VERSION)
	{
		return reportMissing(std::format("ABI version {} (expected {})", info->AbiVersion, kPLUGIN_ABI_VERSION));
	}
	if (info->Kind != Kind)
	{
		return reportMissing("wrong plugin kind");
	}

	auto* object = static_cast<T*>(info->Create());
	if (!object)
	{
		return reportMissing("create() failed");
	}

	LogInfo("Loaded {} plugin '{}'", KindName(Kind), info->Name);
	return PluginObject<T>(object, info->Destroy, std::move(library));
}

} // namespace

PluginObject<IWindow> PluginLoader::LoadWindow(const std::string& inName)
{
	return LoadPlugin<PluginKind::eWINDOW>(inName);
}

PluginObject<IRenderDevice> PluginLoader::LoadRenderDevice(const std::string& inName)
{
	return LoadPlugin<PluginKind::eRENDER>(inName);
}

} // namespace cr
