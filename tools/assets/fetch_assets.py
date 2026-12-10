"""Downloads test models from the Khronos glTF sample models into assets/ (all gitignored).

    python tools/assets/fetch_assets.py Sponza           (assets/scenes/sponza.json)
    python tools/assets/fetch_assets.py DamagedHelmet    (assets/scenes/helmet.json)

The models have their own licences, which don't allow free redistribution: keep them out of git.
    Sponza         Cryengine Limited License Agreement, https://www.cryengine.com/ce-terms
    DamagedHelmet  Creative Commons Attribution-NonCommercial, by theblueturtle_
Standard library only.
"""

import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path

REPOSITORY = "KhronosGroupArchives/glTF-Sample-Models"
COMMIT = "d7a3cc8e51d7c573771ae77a57f16b0662a905c6"
ASSETS = Path(__file__).resolve().parents[2] / "assets"


def fetch(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "fetch-script"})) as response:
        return response.read()


def listing(folder):
    url = f"https://api.github.com/repos/{REPOSITORY}/contents/2.0/{folder}?ref={COMMIT}"
    return [entry for entry in json.loads(fetch(url)) if entry["type"] == "file"]


def download(entry, directory):
    # basename only: a name from the server must not choose where we write.
    target = directory / Path(entry["name"]).name
    if target.exists() and target.stat().st_size == entry["size"]:
        return
    print(f"downloading {target.name} ({entry['size']} bytes)")
    data = fetch(entry["download_url"])
    if len(data) != entry["size"]:
        raise RuntimeError(f"{target.name}: got {len(data)} bytes, expected {entry['size']}")
    directory.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def fetch_helmet():
    # One .gltf with everything embedded.
    for entry in listing("DamagedHelmet/glTF-Embedded"):
        download(entry, ASSETS / "meshes")


def fetch_sponza():
    meshes = ASSETS / "meshes" / "sponza"
    textures = ASSETS / "textures" / "sponza"
    gltf_entry = None
    for entry in listing("Sponza/glTF"):
        if entry["name"].endswith(".gltf"):
            gltf_entry = entry
        else:
            download(entry, meshes if entry["name"].endswith(".bin") else textures)

    gltf = json.loads(fetch(gltf_entry["download_url"]))
    for image in gltf["images"]:
        name = Path(urllib.parse.unquote(image["uri"])).name
        image["uri"] = "../../textures/sponza/" + urllib.parse.quote(name)
    (meshes / "Sponza.gltf").write_text(json.dumps(gltf), encoding="utf-8")

    (textures / "CREDITS.md").write_text(
        "# Sponza\n\n"
        f"From https://github.com/{REPOSITORY}/tree/{COMMIT}/2.0/Sponza (see its README for the authors).\n"
        "Cryengine Limited License Agreement (https://www.cryengine.com/ce-terms): local use only, do not redistribute.\n"
        "Change by tools/assets/fetch_assets.py: image paths rewritten.\n",
        encoding="utf-8",
    )


MODELS = {"Sponza": fetch_sponza, "DamagedHelmet": fetch_helmet}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download a test model into assets/.")
    parser.add_argument("model", choices=MODELS)
    MODELS[parser.parse_args().model]()
    print("done")
