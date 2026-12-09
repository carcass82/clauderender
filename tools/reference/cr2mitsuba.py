#!/usr/bin/env python3
"""Render a clauderender JSON scene with Mitsuba 3 and write linear radiance as PFM.

    cr2mitsuba.py scene.json out.pfm [--width 320] [--height 180] [--spp 1024] [--variant cuda_ad_rgb]

Conventions (verified by the scenes in assets/scenes/reference/):
- transform = T * Rx * Ry * Rz * S (as JsonSceneLoader), right handed, y up, camera fov is vertical;
- shapes: cube 1 m, sphere diameter 1, quad size [w, h] facing +Z, plane size facing +Y;
- an RGB variant is used on purpose: the spectral ones uplift RGB albedos and would add a difference of their own;
- the pixel filter is a box, like our uniform jitter inside the pixel.

Material mapping (our Filament-style model has no exact Mitsuba twin, so each class is mapped to the closest one):
- metallic 0, reflectance 0, no transmission  -> diffuse (Lambert, exact)
- metallic 1                                  -> roughconductor, F0 = baseColor (eta = 1, k chosen for that normal incidence reflectance)
- transmission 1                              -> roughdielectric / dielectric (tint = baseColor)
- anything else (diffuse + specular layer)    -> roughplastic: only approximately the same model, treat as informative
Not converted yet (warning): metallic-roughness and occlusion textures, point lights, models (obj/gltf), opacity < 1, ambient (the path tracers ignore it too).
"""
import argparse
import json
import math
import os
import sys

import numpy as np

from pfm import write_pfm


def rot(axis, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    m = np.eye(4)
    if axis == 0:
        m[1, 1], m[1, 2], m[2, 1], m[2, 2] = c, -s, s, c
    elif axis == 1:
        m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    else:
        m[0, 0], m[0, 1], m[1, 0], m[1, 1] = c, -s, s, c
    return m


def vec3(obj, key, default):
    v = obj.get(key, default)
    if isinstance(v, (int, float)):
        return [float(v)] * 3
    return [float(x) for x in v]


def object_matrix(obj):
    t = np.eye(4)
    t[:3, 3] = vec3(obj, "translate", 0.0)
    r = vec3(obj, "rotate", 0.0)
    s = np.diag(vec3(obj, "scale", 1.0) + [1.0])
    return t @ rot(0, r[0]) @ rot(1, r[1]) @ rot(2, r[2]) @ s


def scale4(x, y, z):
    return np.diag([x, y, z, 1.0])


def warn(msg):
    print(f"warning: {msg}", file=sys.stderr)


def uv_transform(scale):
    import mitsuba as mi

    # Mitsuba's v runs the other way (a bitmap's top row is v = 1 there, v = 0 in ours): flip it inside each repeat
    return mi.ScalarTransform3f().translate([0.0, scale]).scale([scale, -scale])


def tex_path(scene_dir, m, key):
    return os.path.normpath(os.path.join(scene_dir, m[key]))


def green_flipped(path):
    """A copy of a normal map with the green channel inverted (cached in out/cache).

    Our tangent frame has its bitangent along increasing v of OUR uv layout, which for quads and planes points the opposite way to
    the dpdv Mitsuba builds its frame from (the base colour lookup is flipped to compensate, see uv_transform), so a normal map needs
    its green channel inverted to tilt the same way.
    """
    import mitsuba as mi

    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "cache")
    os.makedirs(cache, exist_ok=True)
    out = os.path.join(cache, os.path.splitext(os.path.basename(path))[0] + "_flipg.png")
    if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(path):
        a = np.array(mi.Bitmap(path))
        a[..., 1] = (255 - a[..., 1]) if a.dtype == np.uint8 else 1.0 - a[..., 1]
        mi.Bitmap(a).write(out)
    return out


def wrap_normal(bsdf, m, scene_dir, uv_scale=1.0):
    """Tangent space normal map (linear texture) around a BSDF."""
    if "normalTexture" not in m:
        return bsdf
    return {
        "type": "normalmap",
        "normalmap": {"type": "bitmap", "filename": green_flipped(tex_path(scene_dir, m, "normalTexture")), "raw": True, "to_uv": uv_transform(uv_scale)},
        "bsdf": bsdf,
    }


def bsdf_for(m, name, scene_dir, uv_scale=1.0):
    base = vec3(m, "baseColor", 0.8)
    metallic = float(m.get("metallic", 0.0))
    transmission = float(m.get("transmission", 0.0))
    roughness = float(m.get("roughness", 0.0 if transmission > 0 else 0.5))
    reflectance = float(m.get("reflectance", 0.5))
    ior = max(float(m.get("ior", 1.5)), 1.0)
    for key in ("metallicRoughnessTexture", "occlusionTexture"):
        if key in m:
            warn(f"material '{name}': {key} not converted")
    # A base colour texture replaces the colour in the diffuse and plastic models (a factor next to it is not applied).
    if "baseColorTexture" in m:
        if "baseColor" in m:
            warn(f"material '{name}': baseColor next to baseColorTexture is ignored")
        diffuse_colour = {"type": "bitmap", "filename": tex_path(scene_dir, m, "baseColorTexture"), "raw": False, "to_uv": uv_transform(uv_scale)}
    else:
        diffuse_colour = {"type": "rgb", "value": base}
    if float(m.get("opacity", 1.0)) < 1.0:
        warn(f"material '{name}': opacity < 1 not converted")
    alpha = max(roughness, 0.045) ** 2

    if transmission > 0.0:
        if transmission < 1.0:
            warn(f"material '{name}': transmission {transmission} treated as 1")
        if roughness <= 0.045:
            return {"type": "dielectric", "int_ior": ior, "ext_ior": 1.0, "specular_transmittance": {"type": "rgb", "value": base}}
        return {
            "type": "roughdielectric",
            "distribution": "ggx",
            "alpha": alpha,
            "int_ior": ior,
            "ext_ior": 1.0,
            "specular_transmittance": {"type": "rgb", "value": base},
        }

    f0_dielectric = 0.16 * reflectance * reflectance
    if metallic >= 0.999:
        # eta = 1: F0 = k^2 / (4 + k^2)  ->  k = 2 sqrt(F0 / (1 - F0))
        k = [2.0 * math.sqrt(min(max(c, 1e-4), 0.999) / (1.0 - min(max(c, 1e-4), 0.999))) for c in base]
        return {
            "type": "twosided",
            "bsdf": {
                "type": "roughconductor",
                "distribution": "ggx",
                "alpha": alpha,
                "eta": {"type": "rgb", "value": [1.0, 1.0, 1.0]},
                "k": {"type": "rgb", "value": k},
            },
        }
    if metallic <= 0.001 and f0_dielectric <= 1e-4:
        return wrap_normal({"type": "twosided", "bsdf": {"type": "diffuse", "reflectance": diffuse_colour}}, m, scene_dir, uv_scale)

    if metallic > 0.001:
        warn(f"material '{name}': metallic {metallic} mixed with a dielectric base, using the dielectric part only")
    sqrt_f0 = math.sqrt(f0_dielectric)
    plastic_ior = (1.0 + sqrt_f0) / (1.0 - sqrt_f0)  # F0 = ((n - 1) / (n + 1))^2
    return {
        "type": "twosided",
        "bsdf": {
            "type": "roughplastic",
            "distribution": "ggx",
            "alpha": alpha,
            "int_ior": plastic_ior,
            "ext_ior": 1.0,
            "diffuse_reflectance": diffuse_colour,
            "nonlinear": False,
        },
    }


def build_scene(root, scene_dir, width, height, spp):
    import mitsuba as mi

    T = mi.ScalarTransform4f
    scene = {"type": "scene"}
    scene["integrator"] = {"type": "path", "max_depth": 64, "rr_depth": 5}

    cam = root.get("camera", {"position": [0, 0, 5], "target": [0, 0, 0], "fov": 45})
    scene["sensor"] = {
        "type": "perspective",
        "fov": float(cam.get("fov", 45.0)),
        "fov_axis": "y",
        "near_clip": 0.01,
        "far_clip": 1000.0,
        "to_world": T().look_at(origin=vec3(cam, "position", [0, 0, 5]), target=vec3(cam, "target", [0, 0, 0]), up=[0, 1, 0]),
        "sampler": {"type": "independent", "sample_count": spp},
        "film": {
            "type": "hdrfilm",
            "width": width,
            "height": height,
            "pixel_format": "rgb",
            "component_format": "float32",
            "rfilter": {"type": "box"},
        },
    }

    if "environment" in root:
        # Ours: the centre of the equirectangular image looks -Z, top row up, +X to the right. Mitsuba's envmap has u = 0 at -Z,
        # so a half turn about Y lines them up.
        scene["sky"] = {
            "type": "envmap",
            "filename": os.path.normpath(os.path.join(scene_dir, root["environment"])),
            "to_world": T().rotate([0, 1, 0], 180.0),
        }
    elif "background" in root:
        bg = vec3(root, "background", 0.0)
        if any(c > 0 for c in bg):
            scene["sky"] = {"type": "constant", "radiance": {"type": "rgb", "value": bg}}

    materials = dict(root.get("materials", {}))
    materials.setdefault("default", {})
    for i, obj in enumerate(root.get("objects", [])):
        if "model" in obj:
            warn(f"object {i}: models are not converted yet, skipped")
            continue
        mname = obj.get("material", "default")
        m = materials[mname]
        shape_type = obj["shape"]
        mat = object_matrix(obj)
        if shape_type == "sphere":
            shape = {"type": "sphere", "radius": 0.5, "to_world": T(mat)}
        elif shape_type == "cube":
            shape = {"type": "cube", "to_world": T(mat @ scale4(0.5, 0.5, 0.5))}
        elif shape_type == "quad":
            w, h = obj.get("size", [1, 1])
            shape = {"type": "rectangle", "to_world": T(mat @ scale4(w / 2, h / 2, 1))}
        elif shape_type == "plane":
            size = float(obj.get("size", 10.0))
            shape = {"type": "rectangle", "to_world": T(mat @ rot(0, -90) @ scale4(size / 2, size / 2, 1))}
        else:
            warn(f"object {i}: unknown shape '{shape_type}'")
            continue
        shape["bsdf"] = bsdf_for(m, mname, scene_dir, float(obj.get("uvScale", 1.0)))
        emissive = vec3(m, "emissive", 0.0)
        if any(c > 0 for c in emissive):
            shape["emitter"] = {"type": "area", "radiance": {"type": "rgb", "value": emissive}}
        scene[f"obj{i}"] = shape

    for i, light in enumerate(root.get("lights", [])):
        kind = light.get("type", "point")
        if kind == "directional":
            # Intensity is the irradiance on a surface facing the light (a white Lambert surface reads intensity / pi).
            color = vec3(light, "color", 1.0)
            irradiance = [c * float(light.get("intensity", 1.0)) for c in color]
            d = vec3(light, "direction", [0, -1, 0])
            scene[f"light{i}"] = {"type": "directional", "direction": d, "irradiance": {"type": "rgb", "value": irradiance}}
        else:
            warn(f"light {i}: '{kind}' lights are not converted (use emissive quads)")
    return scene


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scene")
    p.add_argument("out")
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--height", type=int, default=180)
    p.add_argument("--spp", type=int, default=1024)
    p.add_argument("--variant", default=None, help="Mitsuba variant (default: first available of cuda_ad_rgb, llvm_ad_rgb, scalar_rgb)")
    p.add_argument("--dump-xml", help="also write the scene as a Python dict repr, for debugging")
    args = p.parse_args()

    import mitsuba as mi

    variants = [args.variant] if args.variant else ["cuda_ad_rgb", "llvm_ad_rgb", "scalar_rgb"]
    for v in variants:
        try:
            mi.set_variant(v)
            break
        except Exception as e:  # variant not available on this machine
            warn(f"variant {v} unavailable: {e}")
    else:
        sys.exit("no Mitsuba RGB variant available")
    print(f"Mitsuba {mi.__version__}, variant {mi.variant()}")

    with open(args.scene, "r", encoding="utf-8") as f:
        text = f.read()
    root = json.loads(text)
    d = build_scene(root, os.path.dirname(os.path.abspath(args.scene)), args.width, args.height, args.spp)
    if args.dump_xml:
        with open(args.dump_xml, "w") as f:
            f.write(repr(d))
    scene = mi.load_dict(d)
    img = mi.render(scene, spp=args.spp)
    arr = np.array(img)
    print(f"image {arr.shape}, mean {arr.mean(axis=(0, 1))}")
    write_pfm(args.out, arr)


if __name__ == "__main__":
    main()
