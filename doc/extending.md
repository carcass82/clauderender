# Extending ClaudeRender

## Adding a technique

Create `apps/<technique>/`, add `add_subdirectory(apps/<technique>)` to the top-level `CMakeLists.txt`, and subclass what you need.

To replace only one stage of the classic renderer, subclass `ForwardRenderer`:

```cpp
// apps/vsm/main.cpp
#include <cr/Application.h>
#include <cr/ForwardRenderer.h>
#include <cr/Primitives.h>
#include <cr/ShaderLibrary.h>

class VsmRenderer : public cr::ForwardRenderer {
public:
    using ForwardRenderer::ForwardRenderer;
    bool Init() override
    {
        if (!ForwardRenderer::Init()) return false;
        // App-local shaders: apps/vsm/shaders/glsl/vsm_mark_pages.comp, ...
        MarkPages = cr::LoadShader(Device, "vsm_mark_pages", APP_SHADER_DIR);
        return bool(MarkPages);
    }
protected:
    void RenderShadowPass() override { /* virtual shadow map passes go here */ }
    cr::ShaderHandle MarkPages;
};

class VsmApp : public cr::Application {
public:
    VsmApp() : Application("vsm") {}
protected:
    bool OnInit() override
    {
        Renderer = cr::MakeUnique<VsmRenderer>(Device());
        if (!Renderer->Init()) return false;
        Renderer->SetScene(GetScene());   // from --scene, or the built-in demo
        return true;
    }
    void OnResize(i32 inWidth, i32 inHeight) override { Camera.Aspect = f32(inWidth) / f32(inHeight); }
    void OnUpdate(f32 inDt) override { Controller.Update(Camera, Input(), inDt); }
    void OnRender() override { Renderer->Render(Camera); }
    void OnShutdown() override { Renderer.reset(); }   // release GPU objects before the device goes
private:
    cr::Camera Camera;
    cr::FlyCameraController Controller;
    cr::UniquePtr<VsmRenderer> Renderer;
};

CR_APP_MAIN(VsmApp)
```

```cmake
# apps/vsm/CMakeLists.txt
cr_add_app(cr_vsm SOURCES main.cpp)
target_compile_definitions(cr_vsm PRIVATE APP_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders")
```

For something completely different, skip `ForwardRenderer` and use `Device()` directly from `OnRender()`, or implement `cr::IRenderer` yourself. CPU techniques can reuse `cr::ThreadPool`, `cr::Pcg32` and `cr::TriangleBvh` from core.

`cr::CreateRenderer(Device())` returns the kernel's own renderer if it has one (`IRenderDevice::CreateRenderer()`), otherwise a `ForwardRenderer`.

## Adding a plugin

1. Implement `cr::IWindow` or `cr::IRenderDevice` in `plugins/<kind>/<name>/`.
2. Add `CR_DECLARE_PLUGIN(eWINDOW, "name", "Friendly Name", MyWindow)` (or `eRENDER`) once in a `.cpp` file.
3. Add `cr_add_plugin(<kind>_<name> SOURCES ... LIBS ...)` and `add_subdirectory` it from the top-level CMake file.

A render kernel states which API it needs (`RequiredApi()`), and the window plugin prepares that API.
`IWindow` has hooks for Vulkan (`GetVulkanInstanceExtensions`, `CreateVulkanSurface`), used by `render_vk`, and `GetNativeWindowHandle` (the `HWND`), used by the Direct3D kernels (`GraphicsApi::Direct3D`). It also has `PresentPixels`, for kernels that use `GraphicsApi::None` and produce a CPU image (the path tracers and `sw` use it). `window_sdl3` implements it with an SDL surface blit; GLFW has no software surface, so `window_glfw` creates a small GL 3.3 context for such kernels and blits a texture with `glBlitFramebuffer`. Kernels that do not rasterize can derive from `cr::RendererOnlyDevice` (`cr/RendererOnlyDevice.h`): raster stubs, presentation and screenshots are already done there.
A kernel that doesn't rasterize sets `caps.rasterization = false` and returns its own renderer from `CreateRenderer()`. `ForwardRenderer::Init()` then refuses to run on it, with a clear error.

For the UI, a raster kernel implements `SetScissor`, a kernel that presents a CPU image returns it from `CpuTarget()`, and a window plugin fills the mouse, key and `TextInput` fields of `InputState` (overriding `GetWindowSize()` if mouse coordinates are not framebuffer pixels).
For the GPU time, a kernel implements `BeginGpuTimer`, `EndGpuTimer` and `GpuTimeMs` without ever waiting for the GPU; one that renders into a CPU image stores the time in `CpuFramebuffer::GpuMs` instead. Both are optional.

Plugins and apps must be built with the same compiler: the interfaces are C++ classes.
If you change `IWindow`, `IRenderDevice` or `PluginInfo`, bump `kPLUGIN_ABI_VERSION`.

## Conventions

- Uniform buffer and texture slots used by the forward renderer: the `ForwardRenderer::k*_SLOT` constants and `shaders/glsl/common.glsl`.
- Uniform buffer ranges bound with an offset use 256-byte aligned slots.
- Matrices use OpenGL clip space (depth -1..1), on every kernel.
- Code uses the `cr` wrappers in `core/include/cr/base/` instead of naming glm or the STL (`cr::Float3`, `cr::Array`, `cr::Min`), so either can be replaced there.
- Render targets store rows bottom-up (GL style) on every kernel: sample them with `uv = ndc * 0.5 + 0.5`.
- `gl_FragCoord.y` on the back buffer is not portable: it starts at the bottom in GL and at the top in Vulkan (offscreen targets agree).
