---
paths:
  - "core/src/Application.cpp"
  - "core/include/cr/Application.h"
  - "core/include/cr/Ui.h"
  - "core/src/ui/**"
  - "apps/**"
  - "shaders/glsl/ui.*"
---

# Application and on-screen UI

## Panel and scene switching

A panel shows a **Stats** box, a **Scene** drop-down, spinboxes for exposure and gamma, a **Tone Mapper** drop-down (Reinhard, Linear, Uncharted2, ACES) and a **Debug View** drop-down (`doc/scenes.md`, "Debug views"). It works on every kernel and window plugin, and it is part of `--screenshot` images; pass `--noui` for clean renders (e.g. to compare kernels). While the mouse is over the panel, a field is being typed into, or a drop-down is open, the camera does not react and Esc does not quit.

The **Scene** drop-down, just above the exposure and gamma controls, lists every `.json` file of `assets/scenes` (found once, at startup, sorted by name). Picking one unloads the current scene and loads the new one without restarting, on every kernel: raster kernels release and rebuild their meshes, textures, IBL and sky, path tracers rebuild their BVH and acceleration structures and restart accumulation, and the camera goes to the new scene's viewpoint. If the file does not load, the current scene stays. `--scene` decides the first scene (without it, the built-in demo). When `--scene` is a `.json` inside `assets/scenes`, its entry is selected; for any other scene (a `.json` elsewhere, an `.obj`, a `.gltf`) the drop-down shows an extra first entry, `(External Scene)` (`(Built-in Demo)` without `--scene`), and the listed scenes stay selectable; that extra entry disappears as soon as another scene is picked and loaded (it could not be reloaded). The drop-down is part of the UI, so it is absent with `--noui`. Apps add such a drop-down with `cr::ui::Combo` plus `Application::SceneEntries()`, `SelectedSceneEntry()` and `RequestScene()`, and rebuild what depends on the scene in `OnSceneChanged()`; the switch happens at the start of the next frame, never while rendering.

`Application` loads the scene before `OnInit()`; get it with `GetScene()`. The UI can replace it at runtime (see "Panel and scene switching"): `GetScene()` then returns the new scene and `OnSceneChanged()` is called, so anything built from the scene (renderer scene, camera) must be redone there.

## Stats box

The Stats box has the scene name, the window and render plugins (name and file), the triangle count (summed over instances) and these timings, averaged over the last half second:

| Line | Measures |
|---|---|
| FPS, Frame | the whole main loop, so with vsync it follows the display |
| Update | `OnUpdate`; CPU only, it submits no GPU work |
| Render (CPU) | CPU time spent in `OnRender` |
| Render (GPU) | GPU time of the work submitted by `OnRender`; `n/a` on `sw` and `swpt`, which use no GPU |

The UI itself is in neither Render line. With vsync on an idle GPU may lower its clock, so the GPU time can read higher than under load; use `--novsync` to measure.

## UI from an app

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

The UI is [Dear ImGui](https://github.com/ocornut/imgui), named only in `core/src/ui/`. Its stock backends are not used: input comes from `cr::InputState`, raster kernels draw it through `IRenderDevice` (`shaders/glsl/ui.vert`, `ui.frag`), and the path tracers blend it into their CPU image. Clicks or key presses repeated faster than the frame rate count once per frame, which can be noticed on the slow kernels.
