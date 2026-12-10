---
paths:
  - "plugins/render/gl/**"
  - "plugins/render/vk/**"
  - "plugins/render/sw/**"
  - "plugins/render/dx11/**"
  - "plugins/render/dx12/**"
  - "plugins/common/**"
  - "core/src/ForwardRenderer.cpp"
  - "core/include/cr/ForwardRenderer.h"
  - "core/include/cr/RenderDevice.h"
  - "shaders/glsl/*.vert"
  - "shaders/glsl/*.frag"
---

# Raster kernels (`gl`, `vk`, `dx11`, `dx12`, `sw`)

## Translucency

Translucent objects in `ForwardRenderer` (every raster kernel) are drawn after the opaque ones, back to front, with depth writes off:
- **Blended** (`opacity` < 1): alpha blending in the main pass.
- **Glass:** screen-space refraction. The opaque objects go to an offscreen colour + depth target. `composite.vert/.frag` copies it to the back buffer, and the glass shader samples it.
  - Refraction is traced through the object's bounding sphere: in through the surface and out through the far side, so a glass ball inverts the image like a lens.
  - The opaque depth gives the distance to the background.
  - Reflections are looked up in the same image.
  - `roughness` blurs both lookups: the target has a mip chain (built after the opaque pass) and the shader reads level `roughness × maxLevel`, scaled down for IORs near 1, which bend little. Smooth glass reads level 0. The mips are a 2x2 box filter of the tone-mapped 8-bit image, so strong blur is blocky and highlights are not HDR. The lights' highlights widen with the roughness.
  - Limits: glass does not see other translucent objects or anything off screen. The refraction is exact only for spheres. A blurred lookup can pick up objects in front of the glass.
- Scenes without translucent materials run the same single pass as before.

## Mesh optimization

With meshoptimizer installed (`CR_MESHOPTIMIZER`, on when found), `ForwardRenderer::SetScene` reorders its GPU copy of each mesh: vertex cache and overdraw per opaque submesh, then vertex fetch order. Translucent submeshes keep their triangle order. The `Scene` is untouched, so the path tracers don't change.
- No measurable frame time gain on `sponza` and `helmet` at 1280x720: both models are already well ordered and the frame is pixel bound. Not measured on a badly ordered model.
- Images differ from a build without it on a few pixels (at most 3), most likely where the draw order decides between triangles of equal depth.

## `vk`

The Vulkan kernel (`plugins/render/vk`) runs the GLSL files in `shaders/glsl/` unchanged:
- **Shaders:** glslang compiles them to SPIR-V at startup. GL binding numbers are per resource kind, Vulkan's are shared, so bindings are moved into ranges (uniform buffers 0+, textures 16+, storage buffers 32+, images 48+; `plugins/common/glsl/GlslCompiler.h`).
- **Binding:** one push-descriptor set (`VK_KHR_push_descriptor`); slots work as in GL. The slot counts are in `cr/RenderDevice.h`: 8 uniform buffers and 16 textures on every raster kernel, and at most 4 storage buffers and 4 storage images where a kernel supports them (the Direct3D kernels support neither, `sw` no storage images). That is 32 in all, the number of push descriptors Vulkan guarantees.
- **Pipelines:** created at the first draw for each set of attachment formats (dynamic rendering).
- **GL conventions:** clip-space depth is -1..1 (`VK_EXT_depth_clip_control`). The back buffer viewport is flipped, offscreen targets are not, so render targets have GL's row order and shadow-map lookups stay the same.
- **Updates:** `UpdateBuffer` and texture uploads are ordered with the draws like in GL (the current pass is suspended for the copy).
- **Synchronization:** coarse full barriers; simple, not the fastest.
- Screenshots match the GL kernel: on the same GPU the difference is at most a few 1/255 steps; across GPUs, texture filtering differs slightly.

## `dx11` / `dx12`

The Direct3D kernels (`plugins/render/dx11`, `plugins/render/dx12`, Windows only) run the same GLSL files too:
- **Shaders:** `plugins/common/d3d` (`cr_hlsl`) turns the SPIR-V of the Vulkan kernel's compiler into HLSL with SPIRV-Cross, and FXC compiles it (shader model 5.0 for `dx11`, 5.1 for `dx12`). Resources keep their GL slots: uniform buffers b0.., textures t0.. with samplers s0.., vertex inputs and varyings are `TEXCOORD<location>`. `cr_hlsl_test` (run by `ctest`) translates and compiles every raster shader.
- **GL conventions:** the vertex shader remaps clip depth -1..1 to 0..1. Offscreen targets keep GL's bottom-up rows through a second variant of the vertex shader with clip y negated (compiled on first use) and a flipped front face; the back buffer needs neither. The back buffer is a linear `R8G8B8A8_UNORM` flip-model swap chain.
- **`dx11`:** feature level 11.1 (constant buffers are bound with offset and size). Resources are released at once; the runtime defers the destruction.
- **`dx12`:** one command list per frame in flight (2). Buffer and texture updates are copies from an upload ring recorded in order with the draws, so `UpdateBuffer` followed by a draw behaves as in GL. Resource states are tracked per resource and transitions are recorded where a resource is used. One root signature: root CBVs b0-b7, one table of 16 SRVs and one of 16 samplers. SRVs are copied into a per-frame ring when the bound set changes; sampler sets are cached. Pipeline states are created at the first draw for each set of target formats. `GenerateMips` renders the mips with a small pass.
- **Options:** `--debug` enables the D3D debug layer and reports its error and warning count at exit. `--gpu <n>` picks the adapter as listed in the log. `--novsync` uses tearing when the display supports it.
- **Not supported:** compute shaders, storage buffers and images (the forward renderer uses none).
- **Output vs `gl`** on the same GPU (1280x720, `cornell`, `demo`, `sky`): at most 2/255.

## `sw`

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
