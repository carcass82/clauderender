# Reference comparison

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

## Linear radiance output

`--screenshot-hdr <file.pfm>` (with `--frames`) writes the average of the accumulated samples as float RGB, **before** exposure, tone map and gamma, so it can be compared with other renderers. It is a standard PFM (rows bottom-up). The four path tracers (`swpt`, `cudapt`, `vkpt`, `dx12pt`) support it; the raster kernels log an error and write nothing (`IRenderer::ReadRadiance()`, `cr/Renderer.h`). It is not available with a debug view.
