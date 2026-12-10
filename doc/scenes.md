# Scene files

`--scene` takes a `.json` scene file, an `.obj`, or a `.gltf` / `.glb`. JSON scenes can also include models with `"model": "path"`, which keep their own materials (the `.mtl` of an OBJ, the materials of a glTF) unless the object has a `"material"`. Without `--scene`, a built-in demo scene is used.

## JSON format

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
Two scenes need a model that isn't in git, because its licence doesn't allow free redistribution. Fetch it with `python tools/assets/fetch_assets.py <model>`: `Sponza` for `sponza.json` (262k triangles, cut-out foliage and chains; Cryengine licence) and `DamagedHelmet` for `helmet.json` (CC BY-NC; also used by `tools/perf/bench.ps1`).
`assets/textures/uv_checker.png` (8x8 labelled cells, "A1" at the top left) is used on the demo spheres. Apply it to a model to check UV layout and texture filtering.

`cr_viewer` adds a default sun (intensity π) when a scene has no lights, no emissive materials and no background, which is typical for bare model files.

## Material model

Every kernel shades with the standard model of [Filament](https://google.github.io/filament/Filament.md.html): Lambert diffuse and GGX specular with height-correlated Smith visibility and Schlick Fresnel, plus compensation for the energy single-scattering GGX loses (so a white metal stays white when rough).

- As in Filament, the diffuse term does not give up the energy the specular one reflects, so a white non-metal returns a few percent more light than it receives. `reflectance: 0` removes the specular lobe.
- Lights are unitless. A light of intensity π makes a white surface facing it read 1 before exposure and tone mapping.

The raster kernels can't use emissive surfaces as lights and have no indirect light. Use point lights to approximate area lights there (see `cornell.json`).

## Environment, exposure, tone mapping and gamma

**Sky / environment:** `"environment": "path"` gives an HDR cube map that replaces `background`, in every kernel:
- **Inputs:** a DDS or KTX cube map (RGBA8, half or float RGBA, BC1-BC7; 8-bit data is read as sRGB), or an equirectangular `.hdr` (or any stb image), converted to a cube at load.
- **Orientation:** +Z face ahead of a camera looking -Z, +X to the right, images not mirrored. Equirectangular: image centre looks -Z, top row is up. Rows are taken as stored unless `KTXorientation` says otherwise, so a file authored upside down shows upside down.
- **Lighting:** the path tracers light the scene from it and importance sample it (combined with BSDF sampling by MIS), so small bright suns converge. The raster kernels light it with split-sum image based lighting (computed on the CPU at load: the cube prefiltered per roughness, plus one level for diffuse light), which replaces `ambient`:
  - no occlusion except from occlusion textures: surfaces see the whole environment, so undersides and contact areas are brighter than in the path tracers;
  - objects do not reflect each other.
- Cube arrays and mip levels below the top one are ignored or rejected. Volume textures are not supported.

**Exposure:** `"exposure"` in a scene file or `--exposure <f>` (wins) multiplies radiance before the tone map. Default 1.

**Tone mapping:** `"tonemap"` in a scene file or `--tonemap <name>` (wins) selects the operator that maps exposed radiance to [0, 1] on every kernel; the UI has a drop-down for it. `Reinhard` (default, `c / (1 + c)`), `Linear` (clamp), `Uncharted2` (Hable filmic, exposure bias 2, white point 11.2) and `ACES` (Narkowicz fit). Per channel, applied to the final image only: path tracer accumulation and `--screenshot-hdr` are unaffected, debug views skip it. The white furnace value (186/255) and the reference comparison assume Reinhard.

**Gamma:** `"gamma"` in a scene file or `--gamma <g>` (wins) is the exponent of the output encoding, applied after the tone map. Default 2.2, minimum 0.1. It does not change how textures are decoded.

## Textures

Anything stb reads (PNG, JPEG, TGA, BMP, ...), plus DDS, KTX1 and KTX2, recognised by content. DDS and KTX are decoded to RGBA8 at load time, so every kernel supports them:
- **Formats:** BC1-BC7 and 8-bit uncompressed.
- **Only the top mip** of the first layer or cube face is read; the renderers build their own mips.
- **BC5** is treated as a normal map (Z is rebuilt into blue). **BC6H** is HDR and gets clamped to 0..1.
- **Not supported:** signed BC4/BC5, ETC/ASTC, volume textures, KTX2 supercompression and Basis Universal.
- **Orientation:** rows are taken as top first, unless a KTX file's `KTXorientation` says otherwise.
- **glTF:** plain image references work; the `MSFT_texture_dds` and `KHR_texture_basisu` extensions do not.

## Debug views

The **Debug View** drop-down of the panel or `--debug-view <name>` (`None`, `BaseColor`, `Normal`, `Roughness`, `Metallic`, `AmbientOcclusion` or `AO`, `Emissive`, `Opacity`; case and `-`/`_` ignored; `--debug` is already the graphics debug context) replaces the image by one kind of surface data, unlit. `None` (default) is the normal rendering, unchanged. It is kept when another scene is picked, and changing it restarts the path tracers' accumulation. It works on all kernels (`gl`, `vk`, `sw`, `dx11`, `dx12`, `swpt`, `cudapt`, `vkpt`, `dx12pt`), so screenshots (use `--noui`) are comparable.

- No lights, shadows, environment, tone map, exposure or gamma: the **raw value** goes to the 8-bit back buffer, so a linear 0.8 reads as 204. The background (sky included) is **black**.
- Values are those the shading code uses, textures included: `BaseColor` = colour x texture (linear; glass: its tint); `Normal` = world-space shading normal after normal mapping, back faces flipped, mapped to 0..1 (`n * 0.5 + 0.5`); `Roughness` = roughness x texture G, at least 0.045, grey; `Metallic` = metallic x texture B, grey; `AmbientOcclusion` = occlusion factor x occlusion texture R, grey; `Emissive` = emissive x texture; `Opacity` = opacity x base colour texture alpha, grey.
- The first visible surface shows its data. Cut-out surfaces (not blended, alpha below 0.5) and fully transparent blended ones are looked through; other blended surfaces and glass count as opaque and show their own values (no blending, no refraction).
- The path tracers shoot one primary ray through the pixel centre (no jitter, bounces or random numbers), so the result is noise free. Raster kernels draw everything in one opaque pass with the same shader; the two families differ slightly at silhouettes and where textures are minified (raster kernels use mipmaps, the path tracers filter the top level only).
