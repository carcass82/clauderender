---
paths:
  - "core/include/cr/Path*.h"
  - "core/include/cr/Pt*.h"
  - "core/include/cr/Brdf.h"
  - "core/include/cr/Random.h"
  - "core/include/cr/Bvh*.h"
  - "core/src/PtScene.cpp"
  - "core/src/Bvh.cpp"
  - "plugins/render/*pt/**"
  - "shaders/glsl/pathtrace.*"
  - "shaders/hlsl/**"
---

# Path tracers (`swpt`, `cudapt`, `vkpt`, `dx12pt`)

Behaviour and measured baselines. The "change together" rules are in `CLAUDE.md` (Invariants).

## Material model

- The integral of the specular lobe (the "DFG" table) is computed on the CPU at load and used by all of them.

## Integrator

The integrator is `core/include/cr/PathTracing.h`: header-only code that compiles for both CPU and GPU (`CR_HD`). Scene preparation is in `cr::PtScene`. `swpt` (`plugins/render/swpt`) and `cudapt` (`plugins/render/cudapt`) run this very code, so they trace the same paths with the same random numbers; `vkpt` and `dx12pt` run ports of it (see below).
- **Progressive:** each frame adds samples per pixel and accumulation restarts when the camera moves or the window is resized. `swpt` adds 1 sample per frame. `cudapt`, `vkpt` and `dx12pt` add as many as fit in about 10 ms of GPU time (1 on the first frame after a restart, so the view stays responsive while the camera moves): they converge several times faster than one sample per frame, which mostly paid for the CPU readback and synchronisation. `--spp-per-frame <n>` fixes the number (`0` = automatic); it defaults to 1 with `--frames N`, so that N frames give N spp. The sums are the same whatever the split (20 frames x 8 spp = 160 frames x 1 spp). The window title shows fps (all kernels), plus spp and ms/spp for the path tracers.
- **Tiled:** `swpt` splits the image into 16x16 tiles, spread over `cr::ThreadPool`. `cudapt` uses 16x16 thread blocks.
- **Scene:** triangles go into a `cr::TriangleBvh` (binned SAH).
- **Light transport:**
  - Emissive surfaces are found by BSDF sampling.
  - Sun and point lights use next-event estimation with shadow rays.
  - The background acts as a constant environment light.
- **Materials:** the model of `doc/scenes.md` ("Material model"), sampled as a mixture of a cosine lobe and the GGX visible normals, weighted by what each reflects. Where smooth shading turns a normal away from the viewer (silhouettes), the face normal is used.
- **Maps:** base colour, metallic-roughness, emissive and normal textures, read as in the raster shader, but without mipmaps. Occlusion maps are ignored: the occlusion is traced. Where a mapped normal faces away from the viewer, the vertex normal is used instead, so the far side of a strong bump looks flatter than in the raster kernels.
- **Glass** (`transmission > 0`): a dielectric. Exact Fresnel picks reflection or refraction (total internal reflection included), and refraction is tinted by `baseColor`. With `roughness` at its minimum (0.045) it is a delta lobe; above it, a rough dielectric (Walter et al. 2007): a visible GGX normal is sampled (the sampler of the opaque BRDF) and the same Fresnel choice is made about it, with the masking of the new direction as weight (`PtSampleRoughDielectric`). Single scattering only, so a rough glass loses a little energy (a furnace sphere at roughness 0.3 is within 2/255 of the background). Glass blocks shadow rays and light reaches through it only as caustics found by BSDF sampling. These caustics are noisy, as in the Cornell box. In a furnace with glass spheres the mean stays at 186/255, but about 0.2% of the pixels, at the silhouettes, are darker (down to 175).
- **See-through surfaces:** a surface with `opacity` < 1 lets (1 - opacity × texture alpha) of the paths and shadow rays through. A cut-out one (not blended, opacity × texture alpha below 0.5) lets them all through. A shadow ray crossing more than 16 surfaces counts as blocked.
- **Path termination:** Russian roulette from bounce 3.

## `swpt` and `cudapt` baselines

- **White furnace** (`assets/scenes/furnace.json`): At 1024 spp the mean is 186.000 and single pixels are within 2/255 (noise of the metal sphere).
- **`cudapt` vs `swpt`:** screenshots are identical except for a handful of pixels off by 1/255 (about 1 in 200,000). pow/sin/cos differ by an ulp between glibc and CUDA. The CUDA code is built with `--fmad=false`, and the CPU build has no FMA contraction, so all other float math matches exactly. On Windows (MSVC) the match is similar: at 640x360 and 256 spp, at most a dozen pixels per sample scene differ, by 1/255 (`maps.json`: up to 6/255). Keep it that way: no `/fp:fast` or `-ffast-math`/`-march=native` on the core, no `--use_fast_math` on the plugin.
- On an RTX 2060 (Windows), `cudapt` runs about 9x faster than `swpt` on 12 CPU threads at 640x360 (cornell, 1024 spp: 5 s vs 46 s, startup and window presentation included).

## `vkpt`

The Vulkan path tracer (`plugins/render/vkpt`, `--render vkpt`):
- **Needs** `VK_KHR_ray_tracing_pipeline`, `VK_KHR_acceleration_structure` and `shaderInt64`. It renders headless and presents like `cudapt`.
- **Integrator:** `shaders/glsl/pathtrace.rgen` is a GLSL port of `cr/PathTracing.h` and the samplers in `cr/Random.h`; it includes `brdf.glsl`. **Change both together.**
- **Tracing:** one BLAS over the world-space triangles of `cr::PtScene`. The closest-hit shader returns the triangle; `t`, `u`, `v` are recomputed as on the CPU. Recursion depth is 1.
- **`vkpt` vs `cudapt`** (RTX 2060, Windows, 640x360, 256 spp): demo, sky and furnace differ by at most 1/255 on a few pixels. Cornell differs on 29 pixels, at most 7/255; `maps.json` and `materials.json` on 500 to 1300 pixels, at most 31/255. Exact equality is not expected: Vulkan allows other float precision and picks hit triangles differently.
- **Speed:** cornell at 640x360 and 1024 spp took 4 s, against 5 s with `cudapt` (startup and presentation included).

## `dx12pt`

The Direct3D 12 path tracer (`plugins/render/dx12pt`, `--render dx12pt`, Windows only):
- **Needs** a DXR adapter (ray tracing tier 1.0), shader model 6.3 and 64-bit shader integers. It renders headless and presents like `vkpt`. `--gpu <n>` picks the adapter as listed in the log; adapters without DXR are marked unusable.
- **Integrator:** `shaders/hlsl/pathtrace.hlsl` is an HLSL port of `shaders/glsl/pathtrace.rgen`, which ports `cr/PathTracing.h` and the samplers in `cr/Random.h`. **Change all three together.** SPIRV-Cross cannot translate ray tracing shaders, hence the second copy.
- **Compiler:** DXC (`dxcompiler.dll`, `dxil.dll`, from the Windows SDK; copied next to the plugin) compiles the file at startup as a `lib_6_3` library with strict IEEE arithmetic.
- **Tracing:** one BLAS over the world-space triangles of `cr::PtScene`, one instance in the TLAS. The closest-hit shader returns the primitive index; `t`, `u`, `v` are recomputed as on the CPU. Recursion depth is 1. Buffers are bound as root descriptors, there is no descriptor heap.
- **Output vs `vkpt`** (RTX 2060, 1280x720, 32 spp): the furnace is identical, `demo` and `sky` differ by at most 3/255, `cornell` on 16 pixels (at most 28/255), `materials.json` on about 1% of pixels (at most 28/255). Normal maps add scattered pixels that differ more (`maps.json`: up to 33/255 at 64 spp, 16/255 at 512 spp).
