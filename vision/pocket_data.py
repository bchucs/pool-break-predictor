"""YOLO-pose dataset for the table finder, from synthetic photos.

One object per image (class 'table'), box around the six pocket keypoints,
keypoints in K0..K5 order (see pockets.py). Labels come from pushing the exact
table coordinates through the camera homography.

  uv run python pocket_data.py --n 300 --out out/pockets_smoke
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from geometry import ROOT
from pockets import TABLE_CORNERS, TABLE_SIDES, order_keypoints
from synth import balls_from_row, camera, render_table
from yolo_data import _render_px


def make_sample(row, rng):
    photo, M = camera(render_table(balls_from_row(row), rng), rng)
    proj = lambda pts: cv2.perspectiveTransform(np.float32([[_render_px(*p) for p in pts]]), M)[0]
    kp = order_keypoints(proj(TABLE_CORNERS), proj(TABLE_SIDES))
    h, w = photo.shape[:2]
    vis = ((kp[:, 0] >= 0) & (kp[:, 0] < w) & (kp[:, 1] >= 0) & (kp[:, 1] < h)).astype(int) * 2
    pad = 0.03 * max(w, h)
    x0, y0 = np.clip(kp.min(0) - pad, 0, [w, h])
    x1, y1 = np.clip(kp.max(0) + pad, 0, [w, h])
    box = ((x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h)
    kps = " ".join(f"{x / w:.6f} {y / h:.6f} {v}" for (x, y), v in zip(kp, vis))
    return photo, f"0 {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f} {kps}\n", kp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--out", default="out/pockets_smoke")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    shards = sorted(glob.glob(str(ROOT / "data/breaks_100k/*.parquet")))
    df = pd.read_parquet(shards[-1]).sample(args.n, random_state=args.seed + 1)
    out = Path(args.out).resolve()
    for i, (_, row) in enumerate(df.iterrows()):
        split = "val" if i < args.n * args.val_frac else "train"
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        photo, label, _ = make_sample(row, rng)
        cv2.imwrite(str(out / "images" / split / f"{i:06d}.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 90])
        (out / "labels" / split / f"{i:06d}.txt").write_text(label)
    (out / "data.yaml").write_text(
        f"path: {out}\ntrain: images/train\nval: images/val\nkpt_shape: [6, 3]\nnames:\n  0: 'table'\n")
    print(f"wrote {args.n} samples to {out}")


if __name__ == "__main__":
    main()
