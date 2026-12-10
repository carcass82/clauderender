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

|![sponza](doc/img/sponza.jpg)|
|:---:|
|and how could a renderer not have the rendering of the Sponza model|

*\*DamagedHelmet and Sponza models are not included in repository for licensing reasons, they can be downloaded with the `tools/assets/fetch_assets.py` script, i.e.:*
`tools/assets/fetch_assets.py Sponza`
`tools/assets/fetch_assets.py DamagedHelmet`
*they will be downloaded from glTF-Sample-Models repository (KhronosGroupArchives)*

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

The raster kernels run the same GLSL shaders (a PBR forward renderer), the path tracers the same integrator. All of them render the same scene and camera with the same material model and tone mapping, so their screenshots can be compared directly.

## Window plugins

| `--window` | Library | Notes |
|---|---|---|
| `sdl3` | SDL3 | default |
| `glfw` | GLFW 3.4+ | same features as `sdl3` |

A window plugin provides the window, input and the surface the render kernel draws to. Either one works with every render kernel.

## Project layout

- **core** (`libcrcore`): scene data and loaders (JSON, OBJ, glTF), camera, the render-device interface, the forward renderer, the `Application` base class and shared utilities.
- **plugins**: window plugins (SDL3, GLFW) and render kernels, loaded at runtime and chosen on the command line.
- **apps**: executables built on top of the above.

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
- Optional: [meshoptimizer](https://github.com/zeux/meshoptimizer) (vcpkg `meshoptimizer`) reorders meshes for the raster kernels.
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

Other options: `--width`, `--height`, `--novsync`, `--noui` (no panel, for clean screenshots), `--exposure`, `--gamma`, `--tonemap <name>`, `--debug-view <name>`, `--gpu <n>` (Vulkan, Direct3D 12 and CUDA kernels: GPU index as listed in the log), `--spp-per-frame <n>` (GPU path tracers; `--frames N` gives N samples per pixel unless you set it).

On Windows machines with two GPUs, the `gl` kernel runs on the one Windows assigns to the program (often the integrated one; change it in Settings > System > Display > Graphics). The log shows which.

Controls: WASD/QE move, hold right mouse button to look, Shift moves faster, F1 toggles shadows, Esc quits.

## On-screen UI

A panel shows frame statistics and controls for the scene (every `.json` of `assets/scenes`, switched without restarting), exposure, gamma, tone mapper and debug view. While the mouse is over it, a field is being typed into or a drop-down is open, the camera does not react and Esc does not quit. Pass `--noui` to hide it.

Shaders are read from `shaders/` in the source tree at startup: edit them and restart, no rebuild needed.

## More

- [Scene files](doc/scenes.md): the JSON format, materials, textures, environment maps, tone mapping and debug views.
- [Reference comparison](doc/reference-comparison.md): how the path tracers compare with Mitsuba 3.
- [Extending ClaudeRender](doc/extending.md): adding a rendering technique or a plugin.
