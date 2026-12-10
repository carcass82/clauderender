# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

This file covers what you need to get oriented. Details live in other files, read them when the task touches them:

| File | Read it for |
|---|---|
| `README.md` | build prerequisites (vcpkg packages, Windows shell), run options, kernel list |
| `doc/scenes.md` | scene JSON format, materials, textures, environment, tone mapping, debug views |
| `doc/reference-comparison.md` | Mitsuba comparison, linear radiance output, expected results per scene |
| `doc/extending.md` | adding a technique (app) or a plugin, conventions |
| `.claude/rules/path-tracers.md` | integrator behaviour, `vkpt`/`dx12pt` specifics, parity baselines |
| `.claude/rules/raster-kernels.md` | translucency, `vk`/`dx11`/`dx12`/`sw` internals, output baselines |
| `.claude/rules/app-and-ui.md` | UI, scene switching, Stats timings |

The rule files also load by themselves when you read files matching their `paths`. Keep `README.md` short and meant for people: put implementation notes and measurements in the rule files, user reference in `doc/`.

Documentation has one home per fact: when behaviour changes, update that file.

## Build, test, run

C++20, CMake >= 3.26, Ninja. On Windows, dependencies come from vcpkg (`VCPKG_ROOT` must be set) and the shell must be a 64-bit MSVC environment (Launch-VsDevShell.ps1 with `-Arch amd64`).

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release   # Windows: add the vcpkg flags, see README.md
cmake --build build
ctest --test-dir build --output-on-failure
```

- **Correctness check: every change must also compile with clang, on Windows too**, then pass `ctest`. Use a separate directory: `cmake -S . -B build/clang -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++` (Windows: `clang-cl` for both, plus the vcpkg flags). Add `-DCR_PCH=OFF` there: the precompiled header would hide a missing include. Clang does not replace GCC here: it accepts a member named like its type (`Viewport Viewport;`), which GCC rejects.
- Outputs go to `build/bin/` (executables) and `build/bin/plugins/` (plugins); multi-config generators use `build/bin/<config>/`. An existing `build/` dir may use such a generator (Ninja Multi-Config, VS solution): then pass `--config` to the build and `-C` to ctest.
- Configurations: `Debug`, `Development` (optimized + debug info, replaces `RelWithDebInfo`), `Release`.
- Single test: `ctest --test-dir build -R <name>`. Tests: `spirv_interpreter` (`cr_spirv_test`, in `plugins/render/sw`), the image, `brdf`, `tonemap` and `scene_loader` tests in `core/tests`, `hlsl_translation` (Windows) and `wrapper_containment` (`cmake/CheckWrappers.cmake`: wrappers and short number types).
- Pass `--noui` when comparing screenshots across kernels or commits: the UI panel is captured otherwise.
- `--screenshot-hdr out.pfm` (the four path tracers) writes linear radiance; `tools/reference/run.py` compares it with Mitsuba 3 (needs its own venv, see `doc/reference-comparison.md`). Run it after changing the BRDF, sampling or light code of the path tracers: `metals_rough` differs by design (energy compensation), the other scenes must stay `ok`.
- Run: `cr_viewer --scene assets/scenes/cornell.json --render <gl|vk|sw|dx11|dx12|swpt|cudapt|vkpt|dx12pt> [--window sdl3|glfw] [--frames N --screenshot out.png]`. `--list-plugins` and `--help` list options.
- Plugins are toggled with `CR_BUILD_*` CMake options (autodetected from installed libs); the configure step prints which are enabled. Use `-DCR_BUILD_RENDER_CUDAPT=OFF` without a CUDA toolkit.
- Style: see "Coding style" below. `.clang-format` (layout) and `.clang-tidy` (naming) are checked in; format new code with clang-format, and check naming with `clang-tidy -p <build dir> <file>` (the build writes `compile_commands.json`).
- Performance: `--stats` prints load time, frame times and peak memory; `tools/perf/bench.ps1` runs a kernel/scene matrix and compares two runs (speed, memory, byte-identical images). See its header.
- GLSL shaders are read from `shaders/glsl/` at runtime from the source tree, so shader edits need no rebuild.

## Architecture

- **`core/` (`crcore`)**: scene data, loaders (JSON/OBJ/glTF, DDS/KTX), `Camera`, the material model (`cr/Brdf.h`, Filament's standard model), the `IRenderDevice` RHI (immediate-mode: set state, bind, draw), the scene-level `IRenderer` interface, `ForwardRenderer`, `Application` base class, IBL (`core/src/Ibl.cpp`), the on-screen UI (`core/src/ui/`), utilities (`ThreadPool`, `Pcg32`, `TriangleBvh`).
- **Plugins** (`plugins/<kind>/<name>/`, loaded at runtime from `<exe dir>/plugins` by `PluginLoader`): `window_*` implement `IWindow`; `render_*` implement `IRenderDevice` ("render kernels"). Each plugin has one `CR_DECLARE_PLUGIN(...)`. Plugins and apps must use the same compiler (C++ class ABI). **Bump `kPLUGIN_ABI_VERSION` in `core/include/cr/Plugin.h` when changing `IWindow`, `IRenderDevice` or `PluginInfo`.**
- **UI**: Dear ImGui, wrapped. Apps use only `cr/Ui.h` (`cr::ui::...`) from `Application::OnUi()`; add a wrapper there for a new widget. ImGui is named only in `core/src/ui/` (checked by `wrapper_containment`). Raster kernels draw it through the RHI, path tracers on the CPU into their `CpuFramebuffer`.
- **Apps** (`apps/<name>/`): built with `cr_add_app`; `CR_APP_MAIN(Class)` on an `Application` subclass. The app asks `cr::CreateRenderer(Device())`, which returns the kernel's own renderer if it provides one, otherwise a `ForwardRenderer`.
- **Two renderer families**, all rendering the same `cr::Scene`/`cr::Camera` so screenshots are comparable across kernels:
  - Raster (`gl`, `vk`, `sw`, `dx11`, `dx12`): `ForwardRenderer` over the RHI, running the *same GLSL* in `shaders/glsl/`. `vk` compiles it to SPIR-V via `plugins/common/glsl/GlslCompiler` (binding ranges remapped); `sw` interprets that SPIR-V on the CPU (`plugins/render/sw/Spirv.cpp`); `dx11`/`dx12` (Windows) translate it to HLSL with SPIRV-Cross (`plugins/common/d3d/HlslTranslator`, tested by `cr_hlsl_test`) and flip clip y for offscreen targets to keep GL row order.
  - Path tracing (`swpt`, `cudapt`, `vkpt`, `dx12pt`): `render_swpt`, `render_cudapt`, `render_vkpt`, `render_dx12pt` derive from `RendererOnlyDevice` (no rasterization, `caps.rasterization = false`) and return their own renderer. The integrator is header-only, `core/include/cr/PathTracing.h` (`CR_HD`, compiled for CPU and CUDA); scene prep is `PtScene`.

## Coding style

Applies to all new and edited code. `.clang-tidy` enforces the naming rules (`readability-identifier-naming`, `cppcoreguidelines-use-enum-class`); `.clang-format` enforces layout. Existing code that still follows the old style (`m_` members, `kMaxBounces`, `Triangle`-style enum values) is converted as it is touched, or in a dedicated rename commit, never mixed into a functional change.

- **PascalCase** for types, functions, methods, member variables (no `m_` prefix), global variables, template parameters: `Camera`, `LoadScene`, `FrameCount`. Namespaces stay lowercase (`cr`). Macros stay `UPPER_SNAKE`.
- **Parameters** are PascalCase with a direction prefix: `in` for values and `const` references read by the function, `out` for parameters it only writes, `inout` for parameters it reads and writes: `void Resize(u32 inWidth, Image& outResult)`. This way a member `Width` never clashes with its parameter. `.clang-tidy` enforces `in`; `out`/`inout` (non-const reference or pointer parameters that are written through) are chosen by hand. A pointer or reference used only as a handle to call methods on (`IWindow& inWindow`) is `in`.
- **camelCase** for local variables only, so a local is recognisable at a glance: `i32 pixelCount = 0;`.
- **Constants**: `k` prefix and fully uppercase name, words separated by underscores: `constexpr i32 kMAX_BOUNCES = 64;`. Applies to `constexpr`, `static const`, global and class constants; a plain `const` local or parameter is not a named constant and stays camelCase/PascalCase.
- **Enums**: always `enum class`, never plain `enum`. Values have an `e` prefix and an uppercase name: `enum class LightType { eDIRECTIONAL, ePOINT };`. Bit flags are an `enum class` with `operator|` and a `Has...` helper (`TextureUsage`, `HasUsage`); plain index/slot numbers are `static constexpr u32 kFRAME_SLOT = 0;`.
- **Name clashes**: a data member never shares a name with a method, a nested type or a type it uses (`Present Present;`, `u32 Width` next to `Width()` do not compile). Rename the *data member* to a distinct noun (`PresentGl`, `BaseWidth`, `SceneRef`) and keep the public accessor name stable.
- **Short types**: every number uses `u8 u16 u32 u64`, `i8 i16 i32 i64`, `f32 f64`, `usize isize` (`core/include/cr/Types.h`), never `int`, `float`, `double`, `unsigned`, `uint32_t`, `size_t`, ... (checked by `wrapper_containment`). Exceptions: `int main(int argc, char** argv)`, shader source (files and embedded strings), and types an external API names itself (`GLint`, `UINT`, CUDA's `float3`). `bool` and `char` are used as they are.
- **No direct glm or STL**: use the wrappers in `core/include/cr/base/` (`cr::Float3`, `cr::Array`, `cr::String`, `cr::Min`, `cr::FormatString`, ...), always written `cr::X`. Only those headers (plus `cr/Types.h` and `cr/HostDevice.h`) may name `std::`/`glm::` or include their headers; the `wrapper_containment` test checks it. Add a wrapper when something is missing. They are aliases and forwards, so member names (`push_back`, `.x`) are those of the wrapped types. CUDA-compiled headers include only `MathTypes.h`, `Math.h` and `Containers.h` from there.
- **Layout**: tabs for indentation (width 4), spaces to align the continuation of a split statement:
  ```cpp
  	i32 ALongFunctionNameWithALotOfParameters(i32 inParam1,
  	                                          i32 inParam2)
  ```
- **Line length**: 150 columns is the hard limit in `.clang-format`; 80 is a guideline only. If a statement fits in the limit, do not split it just to stay near 80.
- Braces on their own line (Allman), always braced `if`/`for`/`while` bodies.

## Invariants to keep

- `shaders/glsl/pathtrace.rgen` and `shaders/hlsl/pathtrace.hlsl` are ports of `PathTracing.h` and `Random.h` samplers: **change all of them together**.
- CPU/CUDA parity depends on no fast-math: no `/fp:fast`, `-ffast-math`, `-march=native` in core, no `--use_fast_math` for CUDA (built with `--fmad=false`).
- The material model is written three times: `core/include/cr/Brdf.h`, `shaders/glsl/brdf.glsl` (raster kernels and `vkpt`) and `shaders/hlsl/pathtrace.hlsl`: **change them together**.
- Debug views (`cr::DebugView`, `core/include/cr/DebugView.h`) are written four times: the debug branch of `shaders/glsl/forward.frag`, `PtDebugColor` in `core/include/cr/PathTracing.h`, `shaders/glsl/pathtrace.rgen` and `shaders/hlsl/pathtrace.hlsl`: **change them together**; enum order = shader constants = `DebugViewNames()` order.
- Tone mapping operators (`cr::ToneMapper`) are written three times: `core/include/cr/ToneMap.h`, `shaders/glsl/tonemap.glsl` (forward.frag, sky.frag, pathtrace.rgen) and `shaders/hlsl/pathtrace.hlsl`: **change them together**; enum order = shader constants = `ToneMapperNames()` order. The furnace and reference checks assume the default, Reinhard.
- `assets/scenes/furnace.json` (white furnace: Lambert, white metal and rough glass spheres) must render uniform at 186/255 in the path tracers (judge at 1024 spp: the metal sphere is noisy).
- Conventions on every kernel: OpenGL clip space (depth -1..1), render targets stored bottom-up, 256-byte aligned uniform buffer offsets (slots: the `ForwardRenderer::k*_SLOT` constants and `shaders/glsl/common.glsl`). `gl_FragCoord.y` on the back buffer is not portable between GL and Vulkan.
- `external/` holds vendored deps (tinyobjloader, tinygltf, volk, VMA, bcdec); versions in `external/README.md`. `.hdr` files are marked binary in `.gitattributes`.
