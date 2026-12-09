#!/usr/bin/env python3
"""Compare two linear radiance images (PFM) and say whether they agree within noise.

    compare.py ours.pfm reference.pfm [--roi X0 Y0 X1 Y1]... [--tile 16] [--diff out.png] [--mask-edges]

Images are top row first after loading (PFM files are stored bottom-up and flipped here).
Statistics are over the whole image and over each --roi (pixel box, X1/Y1 exclusive).
Noise estimate: the images are cut into tiles; the spread of the per-tile mean difference
(both images are noisy Monte Carlo estimates) gives the standard error of the bias, so
"within noise" means |bias| < 3 standard errors, not "looks similar".
Exit status is 0 when the whole image is within noise, 1 otherwise.
"""
import argparse
import struct
import sys
import zlib

import numpy as np

from pfm import read_pfm


def write_png(path, rgb8):
    h, w, _ = rgb8.shape
    raw = b"".join(b"\x00" + rgb8[y].tobytes() for y in range(h))

    def chunk(tag, body):
        c = struct.pack(">I", len(body)) + tag + body
        return c + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def tile_means(img, tile):
    h, w, _ = img.shape
    h2, w2 = h // tile * tile, w // tile * tile
    t = img[:h2, :w2].reshape(h2 // tile, tile, w2 // tile, tile, 3)
    return t.mean(axis=(1, 3)).reshape(-1, 3)


def stats(name, a, b, mask, tile, tol):
    """a = ours, b = reference; mask: bool (h, w) of pixels to use."""
    m = mask[..., None]
    n = int(mask.sum())
    if n == 0:
        print(f"{name:>10}: no pixels")
        return True
    am = a[mask].mean(axis=0)
    bm = b[mask].mean(axis=0)
    lum = lambda x: 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
    la, lb = lum(a)[mask], lum(b)[mask]
    rmse = float(np.sqrt(np.mean((la - lb) ** 2)))
    relmse = float(np.mean((la - lb) ** 2 / (lb**2 + 1e-2)))
    # Bias and noise from the same tiles (those fully inside the mask), so both describe the same pixels.
    d = np.where(m, a - b, 0.0)
    cover = tile_means(np.repeat(m, 3, axis=2).astype(np.float64), tile)[:, 0]
    keep = cover > 0.99
    if keep.sum() < 8:
        keep = cover > 0.5  # small region: accept partly covered tiles
    within = True
    se = float("nan")
    bias = (la.mean() - lb.mean()) / max(lb.mean(), 1e-12)
    ref_mean = max(lb.mean(), 1e-12)
    if keep.sum() >= 4:
        dl = lum(tile_means(d, tile)[keep]) / cover[keep]
        bias = dl.mean() / max(lum(tile_means(np.where(m, b, 0.0), tile)[keep] / cover[keep, None]).mean(), 1e-12)
        se = dl.std(ddof=1) / np.sqrt(keep.sum())
        within = abs(dl.mean()) < 3.0 * max(se, 1e-9) or abs(bias) <= tol
        ref_mean = max(lum(tile_means(np.where(m, b, 0.0), tile)[keep] / cover[keep, None]).mean(), 1e-12)
    print(
        f"{name:>10}: n={n:7d}  ours={am.round(4).tolist()}  ref={bm.round(4).tolist()}  "
        f"bias={bias*100:+6.2f}%  rmse={rmse:.4f}  relMSE={relmse:.5f}  "
        f"3se={3*se*100/ref_mean:.2f}%  {'ok' if within else 'DIFFERENT'}"
    )
    return within


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ours")
    p.add_argument("reference")
    p.add_argument("--roi", nargs=4, type=int, action="append", metavar=("X0", "Y0", "X1", "Y1"))
    p.add_argument("--tile", type=int, default=16)
    p.add_argument("--tol", type=float, default=0.005, help="relative bias accepted even when it is statistically significant (default 0.5%%)")
    p.add_argument("--diff", help="write a PNG: ours | reference | signed relative error")
    p.add_argument("--mask-edges", action="store_true", help="ignore pixels next to a strong gradient of the reference (silhouettes)")
    args = p.parse_args()

    a, b = read_pfm(args.ours), read_pfm(args.reference)
    if a.shape != b.shape:
        sys.exit(f"size mismatch: {a.shape} vs {b.shape}")
    h, w, _ = a.shape
    ok_pix = np.isfinite(a).all(axis=2) & np.isfinite(b).all(axis=2)
    if not ok_pix.all():
        print(f"warning: {int((~ok_pix).sum())} non finite pixels ignored")
    mask = ok_pix.copy()
    if args.mask_edges:
        lb = b.mean(axis=2)
        gx = np.abs(np.diff(lb, axis=1, prepend=lb[:, :1]))
        gy = np.abs(np.diff(lb, axis=0, prepend=lb[:1, :]))
        edge = (gx + gy) > 0.25 * max(lb.mean(), 1e-6)
        grown = edge.copy()
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                grown |= np.roll(np.roll(edge, dy, 0), dx, 1)
        mask &= ~grown

    a = np.where(ok_pix[..., None], a, 0.0)
    b = np.where(ok_pix[..., None], b, 0.0)
    result = stats("image", a, b, mask, args.tile, args.tol)
    for i, (x0, y0, x1, y1) in enumerate(args.roi or []):
        roi = np.zeros((h, w), bool)
        roi[y0:y1, x0:x1] = True
        stats(f"roi{i}", a, b, roi & mask, max(4, args.tile // 2), args.tol)

    if args.diff:
        enc = lambda x: (np.clip(x, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)
        rel = (a.mean(axis=2) - b.mean(axis=2)) / np.maximum(b.mean(axis=2), 1e-2)
        err = np.zeros((h, w, 3))
        err[..., 0] = np.clip(rel * 5, 0, 1)   # ours brighter: red
        err[..., 2] = np.clip(-rel * 5, 0, 1)  # ours darker: blue (20% = saturated)
        err[~mask] *= 0.3
        write_png(args.diff, np.concatenate([enc(a), enc(b), (err * 255).astype(np.uint8)], axis=1))
        print(f"diff image: {args.diff}")
    sys.exit(0 if result else 1)


if __name__ == "__main__":
    main()
