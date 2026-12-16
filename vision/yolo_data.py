"""Build a YOLO dataset from synthetic photos.

Each sample: render a break layout (synth.py), shoot it with a random camera,
warp it back to the playing surface exactly as pipeline.py does at inference
(true cushion corners plus a few px of jitter, so the detector learns to cope
with an imperfect warp), and label every ball by pushing its true table
position through the same homographies. 4 classes: cue, eight, solid, stripe.

  uv run python yolo_data.py --n 300 --out out/yolo_smoke
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from geometry import BALL_IDS, BALL_R_PX, ROOT, TABLE_L, TABLE_W, WARP_H, WARP_W
from pipeline import warp_table
from synth import CUSHION, RAIL, RPPM, balls_from_row, camera, render_table

CLASSES = ["cue", "eight", "solid", "stripe"]  # index = class id


def ball_class(bid: str) -> int:
    if bid == "cue":
        return 0
    if bid == "8":
        return 1
    return 2 if int(bid) < 8 else 3


def _render_px(x, y):
    m = CUSHION + RAIL
    return (x + m) * RPPM, (TABLE_L - y + m) * RPPM


def make_sample(row, rng):
    balls = balls_from_row(row)
    photo, M = camera(render_table(balls, rng), rng)
    outer = np.float32([_render_px(x, y) for x, y in
                        [(-CUSHION, TABLE_L + CUSHION), (TABLE_W + CUSHION, TABLE_L + CUSHION),
                         (TABLE_W + CUSHION, -CUSHION), (-CUSHION, -CUSHION)]])
    corners = cv2.perspectiveTransform(outer[None], M)[0] + rng.normal(0, 2.0, (4, 2))
    warp, Mw = warp_table(photo, corners, flip=bool(rng.integers(0, 2)))
    H = Mw @ M
    labels = []
    for bid, (x, y) in balls.items():
        u, v = cv2.perspectiveTransform(np.float32([[_render_px(x, y)]]), H)[0, 0]
        r = BALL_R_PX
        if -r < u < WARP_W + r and -r < v < WARP_H + r:
            labels.append((ball_class(bid), u / WARP_W, v / WARP_H, 2 * r / WARP_W, 2 * r / WARP_H))
    return warp, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--out", default="out/yolo_smoke")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    shards = sorted(glob.glob(str(ROOT / "data/breaks_100k/*.parquet")))
    df = pd.read_parquet(shards[-1]).sample(args.n, random_state=args.seed)  # last shard; eval uses the first
    out = Path(args.out).resolve()
    for i, (_, row) in enumerate(df.iterrows()):
        split = "val" if i < args.n * args.val_frac else "train"
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        img, labels = make_sample(row, rng)
        cv2.imwrite(str(out / "images" / split / f"{i:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (out / "labels" / split / f"{i:06d}.txt").write_text(
            "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in labels))
    names = "\n".join(f"  {i}: '{n}'" for i, n in enumerate(CLASSES))
    (out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n{names}\n")
    print(f"wrote {args.n} samples to {out}")


if __name__ == "__main__":
    main()
