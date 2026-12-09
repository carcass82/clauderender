#!/usr/bin/env python3
"""Render the reference scenes with a path tracer of ours and with Mitsuba, then compare them.

    run.py [--kernel cudapt] [--viewer build/bin/Development/cr_viewer.exe] [--scene asym metals ...] [--spp-ours 512] [--spp-ref 2048]

Needs the venv of tools/reference (mitsuba, numpy). Writes PFMs and diff PNGs to tools/reference/out/.
Scenes marked "informative" are modelling differences (see README, "Reference comparison"), not pass/fail.
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

W, H = 480, 270
# name -> (informative, rois [x0 y0 x1 y1]) : rois are pixel boxes at 480x270.
SCENES = {
    "asym": (False, []),
    "cornell": (False, []),
    "metals": (False, [[88, 115, 128, 155], [175, 115, 215, 155], [265, 115, 305, 155], [352, 115, 392, 155]]),
    "metals_rough": (True, [[88, 115, 128, 155], [175, 115, 215, 155], [265, 115, 305, 155], [352, 115, 392, 155]]),
    "glass": (False, []),
    "env": (False, []),
    "tex": (False, []),
    "normalmap": (False, [[0, 175, 480, 270]]),
}


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout, r.stderr, sep="\n")
        sys.exit(f"command failed: {' '.join(cmd)}")
    return r.stdout


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kernel", default="cudapt")
    p.add_argument("--viewer", default=os.path.join(ROOT, "build", "bin", "Development", "cr_viewer.exe"))
    p.add_argument("--scene", nargs="*", default=list(SCENES))
    p.add_argument("--spp-ours", type=int, default=1024)
    p.add_argument("--spp-ref", type=int, default=2048)
    args = p.parse_args()

    out = os.path.join(HERE, "out")
    os.makedirs(out, exist_ok=True)
    failed = []
    for name in args.scene:
        informative, rois = SCENES[name]
        scene = os.path.join(ROOT, "assets", "scenes", "reference", name + ".json")
        ours = os.path.join(out, f"{name}_{args.kernel}.pfm")
        ref = os.path.join(out, f"{name}_mitsuba.pfm")
        print(f"\n== {name}{' (informative)' if informative else ''}")
        run([args.viewer, "--scene", scene, "--render", args.kernel, "--noui", "--width", str(W), "--height", str(H),
             "--frames", str(args.spp_ours), "--screenshot-hdr", ours])
        run([sys.executable, os.path.join(HERE, "cr2mitsuba.py"), scene, ref, "--width", str(W), "--height", str(H), "--spp", str(args.spp_ref)])
        cmd = [sys.executable, os.path.join(HERE, "compare.py"), ours, ref, "--mask-edges", "--diff", os.path.join(out, f"{name}_diff.png")]
        for r in rois:
            cmd += ["--roi", *map(str, r)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        print(res.stdout.strip())
        if "DIFFERENT" in res.stdout and not informative:
            failed.append(name)
    print("\nscenes outside noise:", ", ".join(failed) if failed else "none")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
