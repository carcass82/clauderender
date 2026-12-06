# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

`README.md` is detailed and current (build prerequisites, run options, scene format, per-kernel behaviour). Read it for specifics; this file only covers what you need to get oriented.

## Build, test, run

C++20, CMake >= 3.26, Ninja. On Windows, dependencies come from vcpkg (`VCPKG_ROOT` must be set) and the shell must be a 64-bit MSVC environment (Launch-VsDevShell.ps1 with `-Arch amd64`).

```powershell
cmake --preset windows-release      # or windows-debug; linux-debug / linux-release on Linux
cmake --build --preset windows-release
ctest --preset windows-release
```

- Outputs go to `build/<preset>/bin/` (executables) and `bin/plugins/` (plugins). Note the checked-out `build/` dir may use a different generator (VS solution); prefer presets.
- Configurations: `Debug`, `Development` (optimized + debug info, replaces `RelWithDebInfo`), `Release`.
- Single test: `ctest --preset windows-release -R <name>`. Tests: `spirv_interpreter` (`cr_spirv_test`, in `plugins/render/sw`) and the image test in `core/tests`.
- Run: `cr_viewer --scene assets/scenes/cornell.json --render <gl|vk|sw|dx11|dx12|pt|cuda|vkpt|dx12pt> [--window sdl3|glfw] [--frames N --screenshot out.png]`. `--list-plugins` and `--help` list options.
- Plugins are toggled with `CR_BUILD_*` CMake options (autodetected from installed libs); the configure step prints which are enabled. Use `-DCR_BUILD_RENDER_CUDA=OFF` without a CUDA toolkit.
- Formatting: `.clang-format` is checked in (tabs, Allman braces); sources are formatted with it.
- GLSL shaders are read from `shaders/glsl/` at runtime from the source tree, so shader edits need no rebuild.

## Architecture

- **`core/` (`crcore`)**: scene data, loaders (JSON/OBJ/glTF, DDS/KTX), `Camera`, the `IRenderDevice` RHI (immediate-mode: set state, bind, draw), the scene-level `IRenderer` interface, `ForwardRenderer`, `Application` base class, IBL (`core/src/Ibl.cpp`), utilities (`ThreadPool`, `Pcg32`, `TriangleBvh`).
- **Plugins** (`plugins/<kind>/<name>/`, loaded at runtime from `<exe dir>/plugins` by `PluginLoader`): `window_*` implement `IWindow`; `render_*` implement `IRenderDevice` ("render kernels"). Each plugin has one `CR_DECLARE_PLUGIN(...)`. Plugins and apps must use the same compiler (C++ class ABI). **Bump `kPluginAbiVersion` in `core/include/cr/Plugin.h` when changing `IWindow`, `IRenderDevice` or `PluginInfo`.**
- **Apps** (`apps/<name>/`): built with `cr_add_app`; `CR_APP_MAIN(Class)` on an `Application` subclass. The app asks `cr::CreateRenderer(Device())`, which returns the kernel's own renderer if it provides one, otherwise a `ForwardRenderer`.
- **Two renderer families**, all rendering the same `cr::Scene`/`cr::Camera` so screenshots are comparable across kernels:
  - Raster (`gl`, `vk`, `sw`, `dx11`, `dx12`): `ForwardRenderer` over the RHI, running the *same GLSL* in `shaders/glsl/`. `vk` compiles it to SPIR-V via `plugins/common/GlslCompiler` (binding ranges remapped); `sw` interprets that SPIR-V on the CPU (`plugins/render/sw/Spirv.cpp`); `dx11`/`dx12` (Windows) translate it to HLSL with SPIRV-Cross (`plugins/common_d3d/HlslTranslator`, tested by `cr_hlsl_test`) and flip clip y for offscreen targets to keep GL row order.
  - Path tracing (`pt`, `cuda`, `vkpt`, `dx12pt`): `render_pathtracer`, `render_cuda`, `render_vkpt`, `render_dx12pt` derive from `RendererOnlyDevice` (no rasterization, `caps.rasterization = false`) and return their own renderer. The integrator is header-only, `core/include/cr/PathTracing.h` (`CR_HD`, compiled for CPU and CUDA); scene prep is `PtScene`.

## Invariants to keep

- `shaders/glsl/pathtrace.rgen` and `shaders/hlsl/pathtrace.hlsl` are ports of `PathTracing.h` and `Random.h` samplers: **change all of them together**.
- CPU/CUDA parity depends on no fast-math: no `/fp:fast`, `-ffast-math`, `-march=native` in core, no `--use_fast_math` for CUDA (built with `--fmad=false`).
- `assets/scenes/furnace.json` (white furnace) must render uniform at 186/255 in the path tracers.
- Conventions on every kernel: OpenGL clip space (depth -1..1), render targets stored bottom-up, 256-byte aligned uniform buffer offsets. `gl_FragCoord.y` on the back buffer is not portable between GL and Vulkan.
- `external/` holds vendored deps (tinyobjloader, tinygltf, volk, VMA, bcdec); versions in `external/README.md`. `.hdr` files are marked binary in `.gitattributes`.
- `.claude/worktrees/` contains stale git worktree copies of the repo; ignore them when searching.
