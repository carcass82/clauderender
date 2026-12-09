"""PFM (portable float map) reading and writing. In memory: (height, width, 3) float, top row first. Files are bottom-up."""
import numpy as np


def read_pfm(path):
    with open(path, "rb") as f:
        kind = f.readline().strip()
        if kind not in (b"PF", b"Pf"):
            raise ValueError(f"{path}: not a PFM")
        channels = 3 if kind == b"PF" else 1
        w, h = (int(v) for v in f.readline().split())
        scale = float(f.readline())
        data = np.frombuffer(f.read(), dtype="<f4" if scale < 0 else ">f4")
    img = data.reshape(h, w, channels).astype(np.float64)[::-1]
    return img if channels == 3 else np.repeat(img, 3, axis=2)


def write_pfm(path, img):
    img = np.ascontiguousarray(np.asarray(img, dtype="<f4")[::-1, :, :3])
    h, w, _ = img.shape
    with open(path, "wb") as f:
        f.write(f"PF\n{w} {h}\n-1.0\n".encode("ascii"))
        f.write(img.tobytes())
