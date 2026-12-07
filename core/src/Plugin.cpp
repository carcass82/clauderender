#include "cr/Plugin.h"

#include "cr/Log.h"
#include "cr/base/Algorithm.h"
#include "cr/base/Containers.h"
#include "cr/base/FileSystem.h"
#include "cr/base/Memory.h"
#include "cr/base/String.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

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

cr::Path ExecutableDirectory()
{
#if defined(_WIN32)
	wchar_t buffer[MAX_PATH];
	GetModuleFileNameW(nullptr, buffer, MAX_PATH);
	return cr::Path(buffer).parent_path();
#else
	return cr::ReadSymlink("/proc/self/exe").parent_path();
#endif
}

} // namespace

// Thin RAII wrapper around dlopen / LoadLibrary.
class SharedLibrary
{
public:
	explicit SharedLibrary(const cr::Path& inPath)
	{
#if defined(_WIN32)
		// The plugin's own folder is searched for its dependencies (SDL3.dll, glew32.dll, ...):
		// plain LoadLibrary only looks next to the executable. `path` must be absolute.
		Handle = LoadLibraryExW(inPath.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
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

	static cr::String LastError()
	{
#if defined(_WIN32)
		const DWORD code = GetLastError();
		return "LoadLibrary error " + cr::ToString(code) + ": " + cr::SystemErrorMessage(i32(code));
#else
		const char* err = dlerror();
		return err ? err : "unknown error";
#endif
	}

private:
	void* Handle = nullptr;
};

cr::String PluginLoader::PluginDirectory()
{
	return (ExecutableDirectory() / "plugins").string();
}

cr::Array<cr::String> PluginLoader::List(PluginKind inKind)
{
	cr::Array<cr::String> names;
	cr::String prefix = cr::String("cr_") + KindName(inKind) + "_";
	for (const cr::Path& entry : cr::ListDirectory(PluginDirectory()))
	{
		cr::String stem = entry.stem().string();
		if (entry.extension() == kPLUGIN_EXTENSION && stem.starts_with(prefix))
		{
			names.push_back(stem.substr(prefix.size()));
		}
	}
	cr::Sort(names.begin(), names.end());
	return names;
}

namespace
{

// Loads cr_<kind>_<name> and returns the created object, or an empty PluginObject.
template<PluginKind Kind>
PluginObject<typename PluginInterface<Kind>::Type> LoadPlugin(const cr::String& inName)
{
	using T = typename PluginInterface<Kind>::Type;
	cr::Path path = cr::Path(PluginLoader::PluginDirectory()) / (cr::String("cr_") + KindName(Kind) + "_" + inName + kPLUGIN_EXTENSION);

	auto reportMissing = [&](const cr::String& inReason)
	{
		cr::String available;
		for (const auto& n : PluginLoader::List(Kind))
		{
			available += (available.empty() ? "" : ", ") + n;
		}
		LogError("Cannot load {} plugin '{}': {}", KindName(Kind), inName, inReason);
		LogError("Available {} plugins: {}", KindName(Kind), available.empty() ? "(none)" : available);
		return PluginObject<T>{};
	};

	if (!cr::FileExists(path))
	{
		return reportMissing("file not found (" + path.string() + ")");
	}

	auto library = cr::MakeShared<SharedLibrary>(path);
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
		return reportMissing(cr::FormatString("ABI version {} (expected {})", info->AbiVersion, kPLUGIN_ABI_VERSION));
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
	return PluginObject<T>(object, info->Destroy, cr::Move(library), {path.filename().string(), info->DisplayName});
}

} // namespace

PluginObject<IWindow> PluginLoader::LoadWindow(const cr::String& inName)
{
	return LoadPlugin<PluginKind::eWINDOW>(inName);
}

PluginObject<IRenderDevice> PluginLoader::LoadRenderDevice(const cr::String& inName)
{
	return LoadPlugin<PluginKind::eRENDER>(inName);
}

} // namespace cr
