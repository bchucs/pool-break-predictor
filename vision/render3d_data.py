"""Training data for both YOLO models from pooltool 3D renders.

Each render of a break layout gives two samples with exact labels from the
render camera:
  pockets/  raw photo, one 'table' box + 6 pocket keypoints (K0..K5, see pockets.py)
  dots/     the same raw photo, one small 'dot' box per rail diamond (18 of them)
  balls/    the photo flattened with the true pocket points (as pipeline.py
            will do with predicted ones), boxes for cue / eight / solid / stripe

Runs in the ROOT env (pooltool), with OpenCV added:
  cd .. && uv run --with opencv-python-headless python vision/render3d_data.py --n 3000 --out vision/out/data3d
  # then: --pockets-only / --balls-only are not needed; train on out/data3d/pockets and out/data3d/balls
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pooltool as pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geometry import BALL_R, BALL_R_PX, WARP_H, WARP_W  # noqa: E402
from pockets import TABLE_CORNERS, TABLE_SIDES, homography_from_keypoints, order_keypoints  # noqa: E402
from render3d import IDS, FrameStepper, phone_camera, project, render, system_from_row  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BALL_CLASSES = ["cue", "eight", "solid", "stripe"]


# The table model's 18 rail diamonds, read from its mesh: discs 15 mm across on
# top of the rail. (The mesh has 4 more at the corners, buried in the castings.)
DOT_R, DOT_Z, DOT_OUT = 0.0076, 0.0415, 0.0735
DOTS = [(x, y) for y in (-DOT_OUT, 1.9812 + DOT_OUT) for x in (0.2107, 0.4952, 0.7798)] + \
       [(x, y) for x in (-DOT_OUT, 0.9906 + DOT_OUT) for y in (0.1927, 0.4587, 0.7246, 1.2565, 1.5224, 1.7883)]


def dot_labels(size):
    """YOLO boxes around the diamonds that are fully in frame."""
    w, h = size
    ring = [(np.cos(t) * DOT_R, np.sin(t) * DOT_R) for t in np.linspace(0, 2 * np.pi, 12, endpoint=False)]
    out = []
    for x, y in DOTS:
        p = project([(x + dx, y + dy, DOT_Z) for dx, dy in ring], size)
        (x0, y0), (x1, y1) = p.min(0) - 1, p.max(0) + 1  # 1 px of rail around it
        if x0 >= 0 and y0 >= 0 and x1 < w and y1 < h:
            out.append(f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}\n")
    return "".join(out)


def ball_class(bid):
    return 0 if bid == "cue" else 1 if bid == "8" else (2 if int(bid) < 8 else 3)


def make(row, stepper, table, rng):
    shot = system_from_row(row, table)
    camera = phone_camera(rng)
    size = camera.size
    photo = render(shot, stepper, camera, rng)
    corners = project([(x, y, 0.0) for x, y in TABLE_CORNERS], size)
    sides = project([(x, y, 0.0) for x, y in TABLE_SIDES], size)
    kp = order_keypoints(corners, sides)
    on = [b for b in IDS if row[f"b{b}_status"] == 0]
    centers = project([(row[f"b{b}_x"], row[f"b{b}_y"], BALL_R) for b in on], size) if on else np.zeros((0, 2))

    dots = dot_labels(size)

    # pocket sample
    w, h = size
    vis = ((kp[:, 0] >= 0) & (kp[:, 0] < w) & (kp[:, 1] >= 0) & (kp[:, 1] < h)).astype(int) * 2
    pad = 0.03 * w
    x0, y0 = np.clip(kp.min(0) - pad, 0, [w, h])
    x1, y1 = np.clip(kp.max(0) + pad, 0, [w, h])
    kps = " ".join(f"{x / w:.6f} {y / h:.6f} {v}" for (x, y), v in zip(kp, vis))
    pocket_label = f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f} {kps}\n"

    # ball sample: flatten with slightly jittered true pockets, like an imperfect pocket finder
    H = homography_from_keypoints(kp + rng.normal(0, rng.uniform(1, 6), kp.shape), flip=bool(rng.integers(0, 2)))
    warp = cv2.warpPerspective(photo, H, (WARP_W, WARP_H), flags=cv2.INTER_LINEAR)
    lines = []
    if len(on):
        uv = cv2.perspectiveTransform(centers[None].astype(np.float32), H)[0]
        bw, bh = 2 * BALL_R_PX / WARP_W, 2 * BALL_R_PX / WARP_H
        for b, (u, v) in zip(on, uv):
            if 0 <= u < WARP_W and 0 <= v < WARP_H:
                lines.append(f"{ball_class(b)} {u / WARP_W:.6f} {v / WARP_H:.6f} {bw:.6f} {bh:.6f}\n")
    return photo, pocket_label, dots, warp, "".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--out", default="vision/out/data3d")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=int, default=0, help="index to start at (to extend a set)")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed + args.start)
    shards = sorted(glob.glob(str(ROOT / "data/breaks_100k/*.parquet")))
    df = pd.concat(pd.read_parquet(s) for s in shards[1:3]).sample(frac=1, random_state=args.seed)  # shard 0 kept for eval
    df = df.iloc[args.start: args.start + args.n]
    out = Path(args.out).resolve()
    for kind in ("pockets", "dots", "balls"):
        for split in ("train", "val"):
            (out / kind / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / kind / "labels" / split).mkdir(parents=True, exist_ok=True)
    (out / "pockets" / "data.yaml").write_text(
        f"path: {out / 'pockets'}\ntrain: images/train\nval: images/val\nkpt_shape: [6, 3]\nnames:\n  0: 'table'\n")
    (out / "dots" / "data.yaml").write_text(f"path: {out / 'dots'}\ntrain: images/train\nval: images/val\nnames:\n  0: 'dot'\n")
    names = "\n".join(f"  {i}: '{n}'" for i, n in enumerate(BALL_CLASSES))
    (out / "balls" / "data.yaml").write_text(f"path: {out / 'balls'}\ntrain: images/train\nval: images/val\nnames:\n{names}\n")
    table = pt.Table.from_game_type(pt.GameType.EIGHTBALL)
    stepper = FrameStepper()
    t0 = time.time()
    for k, (_, row) in enumerate(df.iterrows()):
        i = args.start + k
        split = "val" if (i % round(1 / args.val_frac)) == 0 else "train"
        photo, pl, dl, warp, bl = make(row, stepper, table, rng)
        name = f"{i:06d}"
        cv2.imwrite(str(out / "pockets/images" / split / f"{name}.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 90])
        (out / "pockets/labels" / split / f"{name}.txt").write_text(pl)
        link = out / "dots/images" / split / f"{name}.jpg"  # same photo, no second copy on disk
        link.unlink(missing_ok=True)
        os.link(out / "pockets/images" / split / f"{name}.jpg", link)
        (out / "dots/labels" / split / f"{name}.txt").write_text(dl)
        cv2.imwrite(str(out / "balls/images" / split / f"{name}.jpg"), warp, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (out / "balls/labels" / split / f"{name}.txt").write_text(bl)
        if (k + 1) % 100 == 0:
            el = time.time() - t0
            print(f"{k + 1}/{len(df)}  {el / (k + 1):.2f} s/render  eta {(len(df) - k - 1) * el / (k + 1) / 60:.1f} min", flush=True)
    print(f"done: {len(df)} renders in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
