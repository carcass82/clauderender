# ClaudeRender

A small C++20 graphics framework for implementing and trying out rendering techniques. Builds and runs on Linux and Windows.
This project is based on [Tracy](https://github.com/carcass82/Tracy) and extends it with features and backends I wanted to add but never had the time to implement.

As the name *may suggest*, this project was also a great test bench for learning to work with AI coding assistants.

## Screenshots

|![teapot](doc/img/teapotscene.jpg)|
|:---:|
|a simple scene mixing built-in and [OBJ](https://en.wikipedia.org/wiki/Wavefront_.obj_file) meshes with dielectric, metal and emissive materials|

|![cornell](doc/img/cornell.jpg)|
|:--:|
|the [Cornell Box](https://en.wikipedia.org/wiki/Cornell_box) scene *with a twist*|

|![spheres](doc/img/spheres.jpg)|
|:---|
| - 1st row: metal spheres with roughness going from 0 to 1<br/> - 2nd row: smooth spheres with their metalness going from 1 to 0<br/> - 3rd row: a dielectric material with its roughness growing from 0 to 1<br/> - 4th row: glass spheres with a [*IOR*](https://en.wikipedia.org/wiki/List_of_refractive_indices) of 1.5 and roughness going from 0 to 1<br/> - 5th row: translucent spheres with IOR from ~1 to ~2 |

Finally *ClaudeRender* tries to achieve the same rendering results for both raytracing and raster render paths. Here's an example with DX12 backends, with a [glTF](https://en.wikipedia.org/wiki/GlTF) mesh and an HDR background used for [IBL](https://en.wikipedia.org/wiki/Image-based_lighting)
|*DX12 Raytracing with DXR*        | *DX12*                          |
|:--------------------------------:|:--------------------------------:
|![dx12dxr](doc/img/helmet-pt.jpg) | ![dx12](doc/img/helmet.jpg)     |

## Project Overview

- **core** (`libcrcore`): scene data (meshes, materials, images, lights), camera, scene loaders
  (JSON scene files, OBJ, glTF), a small render-device interface (RHI), the scene-level `IRenderer`
  interface, a classic forward renderer, the `Application` base class, and shared utilities:
  `ThreadPool`, `Pcg32` + sampling warps (`Random.h`), and a SAH `TriangleBvh`.
- **window plugins** (`bin/plugins/cr_window_<name>.so`, `.dll` on Windows): windowing, input, GL context / Vulkan surface.
- **render plugins** (`bin/plugins/cr_render_<name>.so` / `.dll`): render kernels implementing `cr::IRenderDevice`.
- **apps**: executables built on top of the above; choose the plugins on the command line.

## Build

System dependencies (nothing is downloaded at build time):

| Library | Needed for |
|---|---|
| glm, stb, nlohmann_json, Dear ImGui 1.92+ (with its CMake package) | core (required) |
| SDL3 | `window_sdl3` plugin |
| GLFW 3.4+ | `window_glfw` plugin (same features as `window_sdl3`) |
| OpenGL, GLEW | `render_gl` plugin |
| Vulkan headers, glslang, SPIRV-Tools | `render_vk` and `render_vkpt` plugins (libvulkan is loaded at runtime) |
| glslang, SPIRV-Tools, SPIRV-Cross; Windows SDK (d3d11, d3d12, d3dcompiler) | `render_dx11` and `render_dx12` plugins (Windows only) |
| Windows SDK (d3d12, DXC: `dxcapi.h`, `dxcompiler.lib`, `dxcompiler.dll`, `dxil.dll`) | `render_dx12pt` plugin (Windows only) |
| glslang, SPIRV-Tools, SPIRV-Headers | `render_sw` plugin |
| CUDA toolkit (nvcc) | `render_cudapt` plugin (GPU code is built for the local GPU: `CMAKE_CUDA_ARCHITECTURES=native`; on a machine without a GPU pass e.g. `-DCMAKE_CUDA_ARCHITECTURES=75` or `-DCR_BUILD_RENDER_CUDAPT=OFF`) |

The model loaders are vendored in `external/` and always built: tinyobjloader (`.obj` + `.mtl`) and tinygltf v2 (`.gltf` / `.glb`, embedded images and `KHR_lights_punctual` included). The Vulkan kernel's helpers, volk and VulkanMemoryAllocator, are vendored there too. Versions and update notes are in `external/README.md`.

### Linux

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug
cmake --build build
```

### Configurations

`Debug` (default), `Development` (optimized with debug info; replaces CMake's `RelWithDebInfo`) and `Release`. The window title shows which one is running.

**Build time.** Ninja compiles files in parallel by itself. With a Visual Studio generator pass `--parallel` to `cmake --build`, so that projects build side by side (the files within a project already do, through `/MP`). `crcore` uses a precompiled header of the wrapper headers (`cr/base`); `-DCR_PCH=OFF` turns it off.

With a single-config generator pick one with `-DCMAKE_BUILD_TYPE=Development`. Multi-config generators (Ninja Multi-Config, Visual Studio) pick it at build time and put the programs in `build/<dir>/bin/<config>/`:

```sh
cmake -S . -B build/multi -G "Ninja Multi-Config"
cmake --build build/multi --config Development
ctest --test-dir build/multi -C Development
./build/multi/bin/Development/cr_viewer
```

### Windows

You need:
- Visual Studio with the C++ workload (tested: Visual Studio 2026, MSVC 19.52), CMake and Ninja.
- [vcpkg](https://github.com/microsoft/vcpkg), with the `VCPKG_ROOT` environment variable pointing to it, and the libraries installed once:

  ```powershell
  & "$env:VCPKG_ROOT\vcpkg.exe" install --triplet x64-windows glm stb nlohmann-json imgui "sdl3[vulkan]" glfw3 glew opengl-registry egl-registry glslang spirv-tools spirv-headers spirv-cross
  ```
- The [Vulkan SDK](https://vulkan.lunarg.com/) for `render_vk` and `render_vkpt` (headers, and the validation layer used by `--debug`).
- The CUDA toolkit for `render_cudapt` (tested: 13.5).

Build from a shell with the 64-bit MSVC environment. In PowerShell (adjust the Visual Studio path to your version; the default "Developer PowerShell" targets 32-bit):

```powershell
& "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
```

Then:

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl `
      -DCMAKE_TOOLCHAIN_FILE="$env:VCPKG_ROOT\scripts\buildsystems\vcpkg.cmake" -DVCPKG_TARGET_TRIPLET=x64-windows
```

```powershell
cmake --build build
```

```powershell
ctest --test-dir build --output-on-failure
```

Use `-DCMAKE_BUILD_TYPE=Debug` for a debug build. The programs are in `build\bin\`; the DLLs they need from vcpkg are copied next to them and next to the plugins.

The configure step prints which plugins and loaders are enabled.

## Run

On Windows, replace `./build/bin/cr_viewer` with `.\build\bin\cr_viewer.exe`.

```sh
./build/bin/cr_viewer                               # defaults: --window sdl3 --render gl
./build/bin/cr_viewer --scene assets/scenes/cornell.json            # OpenGL
./build/bin/cr_viewer --scene assets/scenes/cornell.json --render vk  # Vulkan
./build/bin/cr_viewer --scene assets/scenes/cornell.json --render dx11 # Direct3D 11 (Windows)
./build/bin/cr_viewer --scene assets/scenes/cornell.json --render dx12 # Direct3D 12 (Windows)
./build/bin/cr_viewer --scene assets/scenes/cornell.json --render sw  # software rasterizer, same shaders
./build/bin/cr_viewer --scene assets/scenes/cornell.json --render swpt  # software path tracer
./build/bin/cr_viewer --scene assets/scenes/cornell.json --render cudapt  # same path tracer on an NVIDIA GPU
./build/bin/cr_viewer --scene assets/scenes/cornell.json --render vkpt  # same, with Vulkan ray tracing
./build/bin/cr_viewer --scene assets/scenes/cornell.json --render dx12pt  # same, with DXR (Windows)
./build/bin/cr_viewer --window glfw --render sw     # any window plugin with any render kernel
./build/bin/cr_viewer --scene assets/scenes/sky.json --render swpt # sky cube map
./build/bin/cr_viewer --help                        # list the options
./build/bin/cr_viewer --list-plugins
./build/bin/cr_viewer --debug                       # GL debug context / Vulkan validation layer
./build/bin/cr_viewer --frames 60 --screenshot out.png
./build/bin/cr_viewer --render swpt --noui --frames 512 --screenshot-hdr out.pfm  # linear radiance, path tracers
```

`--screenshot-hdr <file.pfm>` (with `--frames`) writes the average of the accumulated samples as float RGB, **before** exposure, tone map and gamma, so it can be compared with other renderers (see [Reference comparison](#reference-comparison)). It is a standard PFM (rows bottom-up). The four path tracers (`swpt`, `cudapt`, `vkpt`, `dx12pt`) support it; the raster kernels log an error and write nothing (`IRenderer::ReadRadiance()`, `cr/Renderer.h`). It is not available with a debug view.

Other options: `--width`, `--height`, `--novsync`, `--noui`, `--debug-view <name>` (see [Debug views](#debug-views)), `--gpu <n>` (Vulkan kernels and CUDA: GPU index as listed in the log; Vulkan defaults to the first discrete GPU, CUDA to device 0).
On Windows machines with two GPUs, the `gl` kernel runs on the one Windows assigns to the program (often the integrated one; change it in Settings > System > Display > Graphics). The log shows which.

Controls: WASD/QE move, hold right mouse button to look, Shift moves faster, F1 toggles shadows, Esc quits.

## On-screen UI

A panel shows a **Stats** box, a **Scene** drop-down, spinboxes for exposure and gamma, a **Tone Mapper** drop-down (Reinhard, Linear, Uncharted2, ACES) and a **Debug View** drop-down (below). It works on every kernel and window plugin, and it is part of `--screenshot` images; pass `--noui` for clean renders (e.g. to compare kernels). While the mouse is over the panel, a field is being typed into, or a drop-down is open, the camera does not react and Esc does not quit.

The **Scene** drop-down, just above the exposure and gamma controls, lists every `.json` file of `assets/scenes` (found once, at startup, sorted by name). Picking one unloads the current scene and loads the new one without restarting, on every kernel: raster kernels release and rebuild their meshes, textures, IBL and sky, path tracers rebuild their BVH and acceleration structures and restart accumulation, and the camera goes to the new scene's viewpoint. If the file does not load, the current scene stays. `--scene` decides the first scene (without it, the built-in demo). When `--scene` is a `.json` inside `assets/scenes`, its entry is selected; for any other scene (a `.json` elsewhere, an `.obj`, a `.gltf`) the drop-down shows an extra first entry, `(External Scene)` (`(Built-in Demo)` without `--scene`), and the listed scenes stay selectable; that extra entry disappears as soon as another scene is picked and loaded (it could not be reloaded). The drop-down is part of the UI, so it is absent with `--noui`. Apps add one with `cr::ui::Combo` plus `Application::SceneEntries()`, `SelectedSceneEntry()` and `RequestScene()`, and rebuild what depends on the scene in `OnSceneChanged()`; the switch happens at the start of the next frame, never while rendering.

The Stats box has the scene name, the window and render plugins (name and file), the triangle count (summed over instances) and these timings, averaged over the last half second:

| Line | Measures |
|---|---|
| FPS, Frame | the whole main loop, so with vsync it follows the display |
| Update | `OnUpdate`; CPU only, it submits no GPU work |
| Render (CPU) | CPU time spent in `OnRender` |
| Render (GPU) | GPU time of the work submitted by `OnRender`; `n/a` on `sw` and `swpt`, which use no GPU |

The UI itself is in neither Render line. With vsync on an idle GPU may lower its clock, so the GPU time can read higher than under load; use `--novsync` to measure.

Apps add widgets in `Application::OnUi()` with the functions of `cr/Ui.h`:

```cpp
void OnUi() override
{
    cr::ui::BeginPanel("Controls");
    cr::ui::BeginGroupBox("Stats");
    cr::ui::Text(cr::FormatString("FPS: {:.1f}", Stats().Fps));
    cr::ui::EndGroupBox();
    cr::ui::SpinBox("Exposure", GetScene().Exposure, 0.1f, 1e-4f);  // value, step, minimum
    cr::ui::EndPanel();
}
```

The UI is [Dear ImGui](https://github.com/ocornut/imgui), named only in `core/src/ui/`. Its stock backends are not used: input comes from `cr::InputState`, raster kernels draw it through `IRenderDevice` (`shaders/glsl/ui.vert/.frag`), and the path tracers blend it into their CPU image. Clicks or key presses repeated faster than the frame rate count once per frame, which can be noticed on the slow kernels.

Translucent objects in `ForwardRenderer` (`gl`, `vk`, `sw`) are drawn after the opaque ones, back to front, with depth writes off:
- **Blended** (`opacity` < 1): alpha blending in the main pass.
- **Glass:** screen-space refraction. The opaque objects go to an offscreen colour + depth target. `composite.vert/.frag` copies it to the back buffer, and the glass shader samples it.
  - Refraction is traced through the object's bounding sphere: in through the surface and out through the far side, so a glass ball inverts the image like a lens.
  - The opaque depth gives the distance to the background.
  - Reflections are looked up in the same image.
  - `roughness` blurs both lookups: the target has a mip chain (built after the opaque pass) and the shader reads level `roughness × maxLevel`, scaled down for IORs near 1, which bend little. Smooth glass reads level 0. The mips are a 2x2 box filter of the tone-mapped 8-bit image, so strong blur is blocky and highlights are not HDR. The lights' highlights widen with the roughness.
  - Limits: glass does not see other translucent objects or anything off screen. The refraction is exact only for spheres. A blurred lookup can pick up objects in front of the glass.
- Scenes without translucent materials run the same single pass as before.

Shaders are read from `shaders/<language>/` in the source tree at startup. You can edit them and restart without rebuilding.

## Render kernels

| `--render` | Kernel | Renderer |
|---|---|---|
| `gl` | OpenGL 4.5 | `ForwardRenderer` (PBR forward shading, one sun shadow map) |
| `vk` | Vulkan 1.3 (raster only) | `ForwardRenderer`, same shaders and output as `gl` |
| `dx11` | Direct3D 11 (Windows) | `ForwardRenderer`, same shaders and output as `gl` |
| `dx12` | Direct3D 12 (Windows) | `ForwardRenderer`, same shaders and output as `gl` |
| `sw` | CPU rasterizer, no GPU API | `ForwardRenderer`, same shaders and output as `gl` |
| `swpt` | CPU, no GPU API | Progressive unbiased path tracer |
| `cudapt` | CUDA | The same path tracer, one GPU thread per pixel |
| `vkpt` | Vulkan 1.3 + KHR ray tracing | The same path tracer, ported to GLSL, on hardware ray tracing |
| `dx12pt` | Direct3D 12 + DXR (Windows) | The same path tracer, ported to HLSL, on hardware ray tracing |

Apps call `cr::CreateRenderer(Device())`. It returns the kernel's own renderer if it has one (`IRenderDevice::CreateRenderer()`), otherwise a `ForwardRenderer`. Every kernel renders the same `cr::Scene` and `cr::Camera`, so screenshots of one scene can be compared directly. All kernels use the same tone mapping (Reinhard by default, selectable with `--tonemap`, then gamma, 2.2 by default).

**Material model.** Every kernel shades with the standard model of [Filament](https://google.github.io/filament/Filament.md.html), see "Materials" below for the parameters:
- Lambert diffuse and GGX specular with height-correlated Smith visibility and Schlick Fresnel, plus compensation for the energy single-scattering GGX loses (so a white metal stays white when rough).
- It is written three times, and **all three change together**: `core/include/cr/Brdf.h` (`swpt`, `cudapt`, prefiltering), `shaders/glsl/brdf.glsl` (raster kernels and `vkpt`) and `shaders/hlsl/pathtrace.hlsl` (`dx12pt`).
- The integral of the specular lobe (the "DFG" table) is computed on the CPU at load and used by all of them.
- As in Filament, the diffuse term does not give up the energy the specular one reflects, so a white non-metal returns a few percent more light than it receives. `reflectance: 0` removes the specular lobe.
- Lights are unitless. A light of intensity π makes a white surface facing it read 1 before exposure and tone mapping.

The path tracer. Its integrator is `core/include/cr/PathTracing.h`: header-only code that compiles for both CPU and GPU (`CR_HD`). Scene preparation is in `cr::PtScene`. `swpt` (`plugins/render/swpt`) and `cudapt` (`plugins/render/cudapt`) only drive it, so they trace the same paths with the same random numbers:
- **Progressive:** each frame adds samples per pixel and accumulation restarts when the camera moves or the window is resized. `swpt` adds 1 sample per frame. `cudapt`, `vkpt` and `dx12pt` add as many as fit in about 10 ms of GPU time (1 on the first frame after a restart, so the view stays responsive while the camera moves): they converge several times faster than one sample per frame, which mostly paid for the CPU readback and synchronisation. `--spp-per-frame <n>` fixes the number (`0` = automatic); it defaults to 1 with `--frames N`, so that N frames give N spp. The sums are the same whatever the split (20 frames x 8 spp = 160 frames x 1 spp). The window title shows fps (all kernels), plus spp and ms/spp for the path tracers.
- **Tiled:** `swpt` splits the image into 16x16 tiles, spread over `cr::ThreadPool`. `cudapt` uses 16x16 thread blocks.
- **Scene:** triangles go into a `cr::TriangleBvh` (binned SAH).
- **Light transport:**
  - Emissive surfaces are found by BSDF sampling.
  - Sun and point lights use next-event estimation with shadow rays.
  - The background acts as a constant environment light.
- **Materials:** the model above, sampled as a mixture of a cosine lobe and the GGX visible normals, weighted by what each reflects. Where smooth shading turns a normal away from the viewer (silhouettes), the face normal is used.
- **Maps:** base colour, metallic-roughness, emissive and normal textures, read as in the raster shader, but without mipmaps. Occlusion maps are ignored: the occlusion is traced. Where a mapped normal faces away from the viewer, the vertex normal is used instead, so the far side of a strong bump looks flatter than in the raster kernels.
- **Glass** (`transmission > 0`): a dielectric. Exact Fresnel picks reflection or refraction (total internal reflection included), and refraction is tinted by `baseColor`. With `roughness` at its minimum (0.045) it is a delta lobe; above it, a rough dielectric (Walter et al. 2007): a visible GGX normal is sampled (the sampler of the opaque BRDF) and the same Fresnel choice is made about it, with the masking of the new direction as weight (`PtSampleRoughDielectric`). Single scattering only, so a rough glass loses a little energy (a furnace sphere at roughness 0.3 is within 2/255 of the background). Glass blocks shadow rays and light reaches through it only as caustics found by BSDF sampling. These caustics are noisy, as in the Cornell box. In a furnace with glass spheres the mean stays at 186/255, but about 0.2% of the pixels, at the silhouettes, are darker (down to 175).
- **See-through surfaces:** a surface with `opacity` < 1 lets (1 - opacity × texture alpha) of the paths and shadow rays through. A cut-out one (not blended, opacity × texture alpha below 0.5) lets them all through. A shadow ray crossing more than 16 surfaces counts as blocked.
- **Path termination:** Russian roulette from bounce 3.
- **Unbiasedness check:** `assets/scenes/furnace.json` (white furnace test: a white Lambert sphere, a white metal one and a rough glass one) must render as a uniform image, value 186/255. At 1024 spp the mean is 186.000 and single pixels are within 2/255 (noise of the metal sphere).
- **`cudapt` vs `swpt`:** screenshots are identical except for a handful of pixels off by 1/255 (about 1 in 200,000). pow/sin/cos differ by an ulp between glibc and CUDA. The CUDA code is built with `--fmad=false`, and the CPU build has no FMA contraction, so all other float math matches exactly. On Windows (MSVC) the match is similar: at 640x360 and 256 spp, at most a dozen pixels per sample scene differ, by 1/255 (`maps.json`: up to 6/255). Keep it that way: no `/fp:fast` or `-ffast-math`/`-march=native` on the core, no `--use_fast_math` on the plugin.
- On an RTX 2060 (Windows), `cudapt` runs about 9x faster than `swpt` on 12 CPU threads at 640x360 (cornell, 1024 spp: 5 s vs 46 s, startup and window presentation included).

The Vulkan path tracer (`plugins/render/vkpt`, `--render vkpt`):
- **Needs** `VK_KHR_ray_tracing_pipeline`, `VK_KHR_acceleration_structure` and `shaderInt64`. It renders headless and presents like `cudapt`.
- **Integrator:** `shaders/glsl/pathtrace.rgen` is a GLSL port of `cr/PathTracing.h` and the samplers in `cr/Random.h`; it includes `brdf.glsl`. **Change both together.**
- **Tracing:** one BLAS over the world-space triangles of `cr::PtScene`. The closest-hit shader returns the triangle; `t`, `u`, `v` are recomputed as on the CPU. Recursion depth is 1.
- **`vkpt` vs `cudapt`** (RTX 2060, Windows, 640x360, 256 spp): demo, sky and furnace differ by at most 1/255 on a few pixels. Cornell differs on 29 pixels, at most 7/255; `maps.json` and `materials.json` on 500 to 1300 pixels, at most 31/255. Exact equality is not expected: Vulkan allows other float precision and picks hit triangles differently.
- **Speed:** cornell at 640x360 and 1024 spp took 4 s, against 5 s with `cudapt` (startup and presentation included).

The Direct3D 12 path tracer (`plugins/render/dx12pt`, `--render dx12pt`, Windows only):
- **Needs** a DXR adapter (ray tracing tier 1.0), shader model 6.3 and 64-bit shader integers. It renders headless and presents like `vkpt`. `--gpu <n>` picks the adapter as listed in the log; adapters without DXR are marked unusable.
- **Integrator:** `shaders/hlsl/pathtrace.hlsl` is an HLSL port of `shaders/glsl/pathtrace.rgen`, which ports `cr/PathTracing.h` and the samplers in `cr/Random.h`. **Change all three together.** SPIRV-Cross cannot translate ray tracing shaders, hence the second copy.
- **Compiler:** DXC (`dxcompiler.dll`, `dxil.dll`, from the Windows SDK; copied next to the plugin) compiles the file at startup as a `lib_6_3` library with strict IEEE arithmetic.
- **Tracing:** one BLAS over the world-space triangles of `cr::PtScene`, one instance in the TLAS. The closest-hit shader returns the primitive index; `t`, `u`, `v` are recomputed as on the CPU. Recursion depth is 1. Buffers are bound as root descriptors, there is no descriptor heap.
- **Output vs `vkpt`** (RTX 2060, 1280x720, 32 spp): the furnace is identical, `demo` and `sky` differ by at most 3/255, `cornell` on 16 pixels (at most 28/255), `materials.json` on about 1% of pixels (at most 28/255). Normal maps add scattered pixels that differ more (`maps.json`: up to 33/255 at 64 spp, 16/255 at 512 spp).

The Vulkan kernel (`plugins/render/vk`) runs the GLSL files in `shaders/glsl/` unchanged:
- **Shaders:** glslang compiles them to SPIR-V at startup. GL binding numbers are per resource kind, Vulkan's are shared, so bindings are moved into ranges (uniform buffers 0+, textures 16+, storage buffers 32+, images 48+; `plugins/common/glsl/GlslCompiler.h`).
- **Binding:** one push-descriptor set (`VK_KHR_push_descriptor`); slots work as in GL. The slot counts are in `cr/RenderDevice.h`: 8 uniform buffers and 16 textures on every raster kernel, and at most 4 storage buffers and 4 storage images where a kernel supports them (the Direct3D kernels support neither, `sw` no storage images). That is 32 in all, the number of push descriptors Vulkan guarantees.
- **Pipelines:** created at the first draw for each set of attachment formats (dynamic rendering).
- **GL conventions:** clip-space depth is -1..1 (`VK_EXT_depth_clip_control`). The back buffer viewport is flipped, offscreen targets are not, so render targets have GL's row order and shadow-map lookups stay the same.
- **Updates:** `UpdateBuffer` and texture uploads are ordered with the draws like in GL (the current pass is suspended for the copy).
- **Synchronization:** coarse full barriers; simple, not the fastest.
- Screenshots match the GL kernel: on the same GPU the difference is at most a few 1/255 steps; across GPUs, texture filtering differs slightly.

The Direct3D kernels (`plugins/render/dx11`, `plugins/render/dx12`, Windows only) run the same GLSL files too:
- **Shaders:** `plugins/common/d3d` (`cr_hlsl`) turns the SPIR-V of the Vulkan kernel's compiler into HLSL with SPIRV-Cross, and FXC compiles it (shader model 5.0 for `dx11`, 5.1 for `dx12`). Resources keep their GL slots: uniform buffers b0.., textures t0.. with samplers s0.., vertex inputs and varyings are `TEXCOORD<location>`. `cr_hlsl_test` (run by `ctest`) translates and compiles every raster shader.
- **GL conventions:** the vertex shader remaps clip depth -1..1 to 0..1. Offscreen targets keep GL's bottom-up rows through a second variant of the vertex shader with clip y negated (compiled on first use) and a flipped front face; the back buffer needs neither. The back buffer is a linear `R8G8B8A8_UNORM` flip-model swap chain.
- **`dx11`:** feature level 11.1 (constant buffers are bound with offset and size). Resources are released at once; the runtime defers the destruction.
- **`dx12`:** one command list per frame in flight (2). Buffer and texture updates are copies from an upload ring recorded in order with the draws, so `UpdateBuffer` followed by a draw behaves as in GL. Resource states are tracked per resource and transitions are recorded where a resource is used. One root signature: root CBVs b0-b7, one table of 16 SRVs and one of 16 samplers. SRVs are copied into a per-frame ring when the bound set changes; sampler sets are cached. Pipeline states are created at the first draw for each set of target formats. `GenerateMips` renders the mips with a small pass.
- **Options:** `--debug` enables the D3D debug layer and reports its error and warning count at exit. `--gpu <n>` picks the adapter as listed in the log. `--novsync` uses tearing when the display supports it.
- **Not supported:** compute shaders, storage buffers and images (the forward renderer uses none).
- **Output vs `gl`** on the same GPU (1280x720, `cornell`, `demo`, `sky`): at most 2/255.

The software rasterizer (`plugins/render/sw`) also runs `shaders/glsl/` unchanged, so one shader edit shows up in `gl`, `vk` and `sw`:
- **Shaders:** the Vulkan kernel's compiler (`plugins/common/glsl/GlslCompiler`) turns them into SPIR-V, then SPIRV-Tools inlines every function and turns local variables into SSA values. `Spirv.cpp` interprets the result.
- **Interpreter:** 4 lanes at a time: one 2x2 pixel quad (which gives the derivatives for mip selection), or 4 vertices. Lanes run together while control flow is uniform and meet again at merge blocks when it is not. `discard` makes a lane a helper: it keeps running so its neighbours' derivatives stay valid.
- **Unsupported SPIR-V** is reported when the shader is created, not rendered wrong. Not supported: compute shaders, storage images, separate samplers, cube maps, line and point primitives, 64/16-bit types.
- **Pipeline:**
  - Vertex shading runs in parallel over `cr::ThreadPool`.
  - Triangles are clipped (near/far exactly, x/y with a guard band) and snapped to 8 subpixel bits, then binned into 64x64 tiles.
  - At `EndPass` the tiles are rasterized in parallel. Each tile draws its triangles in submission order, so output is deterministic.
  - Depth is tested before shading, except when the shader writes `gl_FragDepth`.
- **GL conventions:** clip depth -1..1, y up, counter-clockwise front faces, texture row 0 at v = 0, polygon offset as in GL. Texture filtering follows the GL rules: trilinear, anisotropic as in the `EXT_texture_filter_anisotropic` reference, bilinear depth compare.
- **Output vs `gl`:** at 1280x720, mean difference ≤ 0.18/255 on the sample scenes. Furnace is identical. Cornell (glass sphere included) differs by at most 5/255. Larger differences are on single pixels at triangle edges and sharp texel edges, where filtering rounding differs from the GPU's.
- **Speed:** about 360 ms/frame (cornell) to 670 ms/frame (demo) at 1280x720 on 12 threads.
- `cr_spirv_test` (run by `ctest`) checks the interpreter on small shaders: divergent loops, `discard`, inlined functions with early returns, std140 uniform blocks, matrices, derivatives.

The GL, Vulkan and software raster kernels can't use emissive surfaces as lights and have no indirect light. Use point lights to approximate area lights there (see `cornell.json`).

## Scene files

**Sky / environment:** `"environment": "path"` gives an HDR cube map that replaces `background`, in every kernel:
- **Inputs:** a DDS or KTX cube map (RGBA8, half or float RGBA, BC1-BC7; 8-bit data is read as sRGB), or an equirectangular `.hdr` (or any stb image), converted to a cube at load.
- **Orientation:** +Z face ahead of a camera looking -Z, +X to the right, images not mirrored. Equirectangular: image centre looks -Z, top row is up. Rows are taken as stored unless `KTXorientation` says otherwise, so a file authored upside down shows upside down.
- **Lighting:** the path tracers light the scene from it and importance sample it (combined with BSDF sampling by MIS), so small bright suns converge. The raster kernels light it with split-sum image based lighting (computed on the CPU at load: the cube prefiltered per roughness, plus one level for diffuse light), which replaces `ambient`:
  - no occlusion except from occlusion textures: surfaces see the whole environment, so undersides and contact areas are brighter than in the path tracers;
  - objects do not reflect each other.
- Cube arrays and mip levels below the top one are ignored or rejected. Volume textures are not supported.

**Exposure:** `"exposure"` in a scene file or `--exposure <f>` (wins) multiplies radiance before the tone map. Default 1.

**Tone mapping:** `"tonemap"` in a scene file or `--tonemap <name>` (wins) selects the operator that maps exposed radiance to [0, 1] on every kernel; the UI has a drop-down for it. `Reinhard` (default, `c / (1 + c)`), `Linear` (clamp), `Uncharted2` (Hable filmic, exposure bias 2, white point 11.2) and `ACES` (Narkowicz fit). Per channel, applied to the final image only: path tracer accumulation and `--screenshot-hdr` are unaffected, debug views skip it. The white furnace value (186/255) and the reference comparison assume Reinhard. The operators live in `core/include/cr/ToneMap.h`, `shaders/glsl/tonemap.glsl` and `shaders/hlsl/pathtrace.hlsl`.

**Gamma:** `"gamma"` in a scene file or `--gamma <g>` (wins) is the exponent of the output encoding, applied after the tone map. Default 2.2, minimum 0.1. It does not change how textures are decoded.

**Textures:** anything stb reads (PNG, JPEG, TGA, BMP, ...), plus DDS, KTX1 and KTX2, recognised by content. DDS and KTX are decoded to RGBA8 at load time (`core/src/loaders/CompressedImage.cpp`), so every kernel supports them:
- **Formats:** BC1-BC7 and 8-bit uncompressed.
- **Only the top mip** of the first layer or cube face is read; the renderers build their own mips.
- **BC5** is treated as a normal map (Z is rebuilt into blue). **BC6H** is HDR and gets clamped to 0..1.
- **Not supported:** signed BC4/BC5, ETC/ASTC, volume textures, KTX2 supercompression and Basis Universal.
- **Orientation:** rows are taken as top first, unless a KTX file's `KTXorientation` says otherwise.
- **glTF:** plain image references work; the `MSFT_texture_dds` and `KHR_texture_basisu` extensions do not.

`--scene` takes a `.json` scene file, an `.obj`, or a `.gltf` / `.glb`. JSON scenes can also include models with `"model": "path"`, which keep their own materials (the `.mtl` of an OBJ, the materials of a glTF) unless the object has a `"material"`. Without `--scene`, a built-in demo scene is used. `Application` loads the scene before `OnInit()`; get it with `GetScene()`. The UI can replace it at runtime (see On-screen UI): `GetScene()` then returns the new scene and `OnSceneChanged()` is called, so anything built from the scene (renderer scene, camera) must be redone there.

```json
{
  "camera":     { "position": [0, 1, 3.9], "target": [0, 1, 0], "fov": 40 },
  "background": [0, 0, 0],
  "ambient":    [0.02, 0.02, 0.02],
  "materials": {
    "white": { "baseColor": [0.73, 0.73, 0.73] },
    "light": { "baseColor": [0.78, 0.78, 0.78], "emissive": [17, 12, 4] },
    "metal": { "metallic": 1, "roughness": 0.3, "baseColorTexture": "textures/brushed.png" }
  },
  "objects": [
    { "shape": "quad",   "size": [2, 2], "material": "white", "rotate": [-90, 0, 0] },
    { "shape": "sphere", "material": "metal", "translate": [0, 0.5, 0], "scale": 0.5 },
    { "model": "models/bunny.obj", "scale": 2 },
    { "model": "models/teapot.obj", "material": "metal", "translate": [1, 0, 0] }
  ],
  "lights": [
    { "type": "directional", "direction": [-0.5, -1, -0.3], "color": [1, 1, 1], "intensity": 3 },
    { "type": "point", "position": [0, 1.9, 0], "color": [1, 1, 1], "intensity": 9, "range": 6 }
  ]
}
```

- **Shapes:** `cube` (1 m), `sphere` (diameter 1), `plane` (`size`, `uvScale`) and `quad` (`size: [w, h]`, faces +Z).
- **Models:** `"material": "<name>"` on a `"model"` object replaces all the materials of the model with that scene material (a name from `"materials"`, or `default`); without it the model keeps its own. There is no per-part override.
- **Transforms:** `translate`, then `rotate` (degrees, applied X then Y then Z), then `scale` (a number or `[x, y, z]`).
- **Materials:** every field is optional. A material named `default` always exists. A texture is multiplied by its factor; when a texture is given without the factor, the factor is 1.

  | Field | Default | Texture |
  |---|---|---|
  | `baseColor` | `[0.8, 0.8, 0.8]` | `baseColorTexture` (sRGB, with alpha) |
  | `metallic` | 0 | `metallicRoughnessTexture`: blue channel (glTF layout) |
  | `roughness` | 0.5 (0 for glass), at least 0.045 in shading | `metallicRoughnessTexture`: green channel |
  | `reflectance` | 0.5: non-metals reflect 4% head on (`0.16 reflectance²`) | |
  | `ambientOcclusion` | 1; raster ambient and environment light only | `occlusionTexture` (red) |
  | `emissive` | black | `emissiveTexture` (sRGB) |
  | `opacity` | 1 | alpha of `baseColorTexture` |
  | `transmission`, `ior` | 0, 1.5 | |
  | | | `normalTexture` (tangent space) |

  The older Phong names (`diffuse`, `specular`, `shininess`, `diffuseTexture`, `specularTexture`) are rejected with an error naming the replacement. Without an environment, `ambient` lights every material as a uniform environment would.
- **Translucency:**
  - `opacity` < 1 makes the material see-through. Raster kernels alpha-blend it; path tracers let that fraction of rays through. With `opacity` 1, texture alpha below 0.5 is cut out. The holes let light through in shadows too. Blended surfaces are different: they cast solid shadows in the raster kernels.
  - `transmission` (0..1) makes it glass: refracting with index `ior` and tinted by `baseColor`. `roughness` frosts it (blurred refraction and reflection); a JSON glass material without `"roughness"` is clear, not 0.5. glTF and OBJ materials keep their own roughness.
- **glTF:** factors and textures map one to one, including `alphaMode`, `KHR_materials_transmission`, `KHR_materials_emissive_strength` and `KHR_materials_ior` (which also sets `reflectance`). Not read: texture transforms, occlusion strength, normal scale, clear coat, sheen, `KHR_materials_specular`.
- **OBJ:** `Kd` is the base colour, `Ke` emission, `d` opacity, `Ni` the index of refraction, with `map_Kd`, `map_Ke` and `norm`/`map_Bump`. Metallic and roughness come from `Pm`/`Pr` and `map_Pm`/`map_Pr` (two maps of the same size); without `Pr`, roughness is derived from `Ns`. `Ks` and `map_Ks` are ignored, with a warning.
- **Light fields:** `type`, `color`, `intensity`, `position`, `direction`, `range`, `castShadows`.
- **Background:** without it, the GL kernel clears to its default sky colour and the path tracer uses black.
- **Paths:** relative to the scene file. Keys named `//` are ignored, so you can use them as comments.

Sample scenes are in `assets/scenes/`: `cornell.json`, `demo.json`, `furnace.json`, `sky.json`, `maps.json` (normal and metallic-roughness maps) and `materials.json` (spheres over a grid of metallic and roughness values).
`assets/textures/uv_checker.png` (8x8 labelled cells, "A1" at the top left) is used on the demo spheres. Apply it to a model to check UV layout and texture filtering.

`cr_viewer` adds a default sun (intensity π) when a scene has no lights, no emissive materials and no background, which is typical for bare model files.

## Debug views

The **Debug View** drop-down (last widget of the panel, after the spinboxes) or `--debug-view <name>` (`None`, `BaseColor`, `Normal`, `Roughness`, `Metallic`, `AmbientOcclusion` or `AO`, `Emissive`, `Opacity`; case and `-`/`_` ignored; `--debug` is already the graphics debug context) replaces the image by one kind of surface data, unlit. `None` (default) is the normal rendering, unchanged. It is `Scene::DebugMode` (`cr/DebugView.h`), read every frame by every kernel like exposure and gamma, kept when another scene is picked, and changing it restarts the path tracers' accumulation. It works on all kernels (`gl`, `vk`, `sw`, `dx11`, `dx12`, `swpt`, `cudapt`, `vkpt`, `dx12pt`), so screenshots (use `--noui`) are comparable.

- No lights, shadows, environment, tone map, exposure or gamma: the **raw value** goes to the 8-bit back buffer, so a linear 0.8 reads as 204. The background (sky included) is **black**.
- Values are those the shading code uses, textures included: `BaseColor` = colour x texture (linear; glass: its tint); `Normal` = world-space shading normal after normal mapping, back faces flipped, mapped to 0..1 (`n * 0.5 + 0.5`); `Roughness` = roughness x texture G, at least `kMIN_ROUGHNESS`, grey; `Metallic` = metallic x texture B, grey; `AmbientOcclusion` = occlusion factor x occlusion texture R, grey; `Emissive` = emissive x texture; `Opacity` = opacity x base colour texture alpha, grey.
- The first visible surface shows its data. Cut-out surfaces (not blended, alpha below 0.5) and fully transparent blended ones are looked through; other blended surfaces and glass count as opaque and show their own values (no blending, no refraction).
- The path tracers shoot one primary ray through the pixel centre (no jitter, bounces or random numbers), so the result is noise free. Raster kernels draw everything in one opaque pass with the same `forward.frag`; the two families differ slightly at silhouettes and where textures are minified (raster kernels use mipmaps, the path tracers filter the top level only).
- Port rule: `forward.frag`, `PathTracing.h` (`PtDebugColor`), `pathtrace.rgen` and `pathtrace.hlsl` implement it; change them together.

## Reference comparison

`tools/reference/` renders the scenes of `assets/scenes/reference/` with a path tracer of ours and with [Mitsuba 3](https://www.mitsuba-renderer.org) and compares the **linear radiance**. It tells whether our path tracers agree with a public renderer, which the kernel-to-kernel screenshots cannot.

```sh
python -m venv tools/reference/.venv
tools/reference/.venv/Scripts/python -m pip install mitsuba numpy     # bin/ instead of Scripts/ on Linux and macOS
tools/reference/.venv/Scripts/python tools/reference/run.py [--kernel swpt|cudapt|vkpt|dx12pt] [--scene asym metals ...]
```

- **`run.py`** renders each scene at 480x270 (ours `--spp-ours`, 1024 by default; Mitsuba `--spp-ref`, 2048), compares, and writes the PFMs and `<scene>_diff.png` (ours, reference, relative error: red ours brighter, blue darker, saturated at 20%) to `tools/reference/out/` (ignored by git). Not part of `ctest`: it needs Mitsuba and takes minutes.
- **`cr2mitsuba.py`** converts a JSON scene (camera, `background` or `environment`, shapes, materials, emissive quads, directional lights, base colour and normal textures) and renders it with an **RGB** Mitsuba variant (`cuda_ad_rgb`, else `llvm_ad_rgb`, else `scalar_rgb`): the spectral variants would add an RGB uplift difference of their own. Not converted yet: metallic-roughness and occlusion textures, point lights, `"model"` objects, `opacity` < 1 (a warning names them). Use emissive quads instead of point lights.
- **`compare.py`** prints mean, bias, RMSE and relMSE for the image and for regions. Bias and noise come from the same 16x16 tiles: the spread of the per-tile difference gives a standard error, and a result is `ok` when |bias| < 3 standard errors (or below 0.5%), `DIFFERENT` otherwise. `--mask-edges` ignores silhouettes (our spheres are meshes, Mitsuba's analytic).
- **Material mapping** (our model has no exact twin): Lambert (`reflectance` 0) maps to `diffuse` (exact), `metallic` 1 to `roughconductor` with the same normal incidence reflectance, glass to `dielectric` / `roughdielectric`, a diffuse plus specular layer to `roughplastic` (only approximately the same model).

Results: the four path tracers give the same numbers as each other (`swpt`, `cudapt`, `vkpt` and `dx12pt` all print the same means to four digits); `ok` is within noise.

| Scene | What it checks | Result |
|---|---|---|
| `asym` | camera, transforms, shapes, constant sky, an area light, Lambert | bias 0.00%: identical layout |
| `cornell` | multiple bounces, emission, gold and glass spheres | bias about 1%, `ok` (noisy: ours finds an emissive quad only by BSDF sampling) |
| `glass` | clear and rough dielectric (roughness 0, 0.1, 0.3) | bias 0.04%, `ok` |
| `metals` | GGX conductor, roughness 0.05 to 0.2 | bias 0.1%, every sphere `ok` |
| `env` | equirectangular sky (a sun) as the light and the background; Lambert, gold and glass spheres | bias -0.15%, `ok`; only the horizon line differs (our map is converted to a cube) |
| `tex` | `uv_checker.png` on quads: orientation, sRGB, uv layout | bias 0.04%, `ok` |
| `normalmap` | tangent space normal map on the ground, `uvScale` 4 | bias +0.8% on the ground, `ok` |
| `metals_rough` | roughness 0.3 to 1 | **differs by design**: +1.7%, +9%, +63%, +171% at 0.3, 0.5, 0.8, 1 |
| `furnace` | white furnace: Lambert, rough metal, rough glass | Lambert 0.9998 vs 0.9995, glass 0.9797 vs 0.9795, metal 0.997 vs 0.931 |

Conversion notes learned on the way: Mitsuba's `v` runs the other way, so the converter flips textures vertically (inside each `uvScale` repeat) and inverts the green channel of normal maps; its `envmap` has `u = 0` at -Z, hence a half turn about Y. Sphere and cube UVs are laid out differently by the two renderers, so the texture scenes use quads and planes.

The metal difference is a model difference, not a bug: our `EnergyCompensation` (`cr/Brdf.h`, Filament's multiple scattering term) restores the energy a single scattering GGX loses, and our visibility term is the height correlated Smith one, whereas Mitsuba's `roughconductor` is single scattering with the separable Smith term. A white metal sphere in a uniform white environment must read 1 in ours (it does) and reads 0.99 (roughness 0.5) and 0.56 (0.8) in Mitsuba. Checking a metal rougher than about 0.2 needs a multiple scattering reference (for example Blender Cycles with Multiscatter GGX; not done yet).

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
