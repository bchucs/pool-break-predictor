"""Synthetic top-down photos rendered from break dataset rows.

Used as a test bed now (ground-truth positions for free) and later as
training data for a learned detector. Each render draws the table (wood rail,
cushions, pockets, cloth), the balls with shading, stripes and number spots,
then pushes it through a random camera homography with lighting, blur and
noise. This is a 2D painter, not a ray tracer: good enough to test geometry
and classification logic, not a substitute for real photos.

  uv run python synth.py --n 20 --out out/synth
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from balls_ref import BALL_RGB
from geometry import BALL_IDS, BALL_R, ROOT, TABLE_L, TABLE_W

CUSHION = 0.05  # m of cloth-covered cushion top outside the playing surface
RAIL = 0.10     # m of wood rail outside the cushion
RPPM = 800.0    # render resolution before the camera warp (px per meter)


def _bgr(rgb):
    return (int(rgb[2]), int(rgb[1]), int(rgb[0]))


def draw_ball(img, cx, cy, r, bid, rng):
    color = _bgr(BALL_RGB[bid])
    white = (235, 240, 245)
    n = int(bid) if bid != "cue" else 0
    if bid == "cue" or n <= 8:
        cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
    else:
        # stripe: white ball with a colored band through it, random direction
        cv2.circle(img, (cx, cy), r, white, -1, cv2.LINE_AA)
        mask = np.zeros(img.shape[:2], np.uint8)
        ang = rng.uniform(0, np.pi)
        tilt = rng.uniform(-0.5, 0.5) * r  # band shifted by how the ball sits
        d = np.array([np.cos(ang), np.sin(ang)])
        nrm = np.array([-d[1], d[0]])
        half = 0.55 * r
        pts = [np.array([cx, cy]) + nrm * (tilt + s * half) + d * t * r * 1.2 for s, t in [(-1, -1), (-1, 1), (1, 1), (1, -1)]]
        cv2.fillConvexPoly(mask, np.int32(pts), 255, cv2.LINE_AA)
        disk = np.zeros_like(mask)
        cv2.circle(disk, (cx, cy), r, 255, -1, cv2.LINE_AA)
        band = cv2.bitwise_and(mask, disk) > 0
        img[band] = color
    if bid != "cue":
        # number spot, offset where the ball happens to be rotated
        off = rng.uniform(0, 0.6) * r
        a = rng.uniform(0, 2 * np.pi)
        sx, sy = int(cx + off * np.cos(a)), int(cy + off * np.sin(a))
        cv2.circle(img, (sx, sy), max(2, int(0.33 * r * (1 - 0.4 * off / r))), white, -1, cv2.LINE_AA)
    # shading: darken the rim, add a specular highlight
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    rr = np.sqrt(xx ** 2 + yy ** 2) / r
    y0, x0 = cy - r, cx - r
    sl = img[y0:y0 + 2 * r + 1, x0:x0 + 2 * r + 1]
    if sl.shape[:2] == rr.shape:
        shade = np.clip(1.0 - 0.45 * rr ** 3, 0.5, 1.0)[..., None]
        inside = (rr <= 1.0)[..., None]
        sl[:] = np.where(inside, (sl * shade).astype(np.uint8), sl)
    cv2.circle(img, (int(cx - 0.3 * r), int(cy - 0.3 * r)), max(1, int(0.15 * r)), (255, 255, 255), -1, cv2.LINE_AA)


def render_table(balls: dict, rng, cloth_rgb=None) -> np.ndarray:
    """Flat top-down render, foot rail at the top. Returns BGR image."""
    m = CUSHION + RAIL
    W = int((TABLE_W + 2 * m) * RPPM)
    H = int((TABLE_L + 2 * m) * RPPM)
    wood = _bgr(rng.integers([60, 30, 10], [130, 80, 40]))
    img = np.full((H, W, 3), wood, np.uint8)
    if cloth_rgb is None:
        cloth_rgb = [(20, 110, 60), (25, 80, 150), (30, 120, 140), (110, 30, 40)][rng.integers(0, 4)]
        cloth_rgb = np.clip(np.array(cloth_rgb) + rng.integers(-15, 16, 3), 0, 255)
    cloth = _bgr(cloth_rgb)
    cushion = _bgr(np.clip(np.array(cloth_rgb) * 0.85, 0, 255))
    p = lambda x, y: (int((x + m) * RPPM), int((TABLE_L - y + m) * RPPM))
    cv2.rectangle(img, p(-CUSHION, TABLE_L + CUSHION), p(TABLE_W + CUSHION, -CUSHION), cushion, -1)
    cv2.rectangle(img, p(0, TABLE_L), p(TABLE_W, 0), cloth, -1)
    for px, py in [(0, 0), (TABLE_W, 0), (0, TABLE_L / 2), (TABLE_W, TABLE_L / 2), (0, TABLE_L), (TABLE_W, TABLE_L)]:
        cv2.circle(img, p(px, py), int(0.06 * RPPM), (10, 10, 10), -1, cv2.LINE_AA)
    # cloth texture / uneven light
    noise = rng.normal(0, 4, img.shape[:2]).astype(np.float32)
    img = np.clip(img + noise[..., None], 0, 255).astype(np.uint8)
    r = int(round(BALL_R * RPPM))
    for bid, (x, y) in balls.items():
        cx, cy = p(x, y)
        draw_ball(img, cx, cy, r, bid, rng)
    return img


def camera(img, rng, out_size=(1600, 1200)):
    """Random near-top-down view of the flat render: rotation (incl. landscape),
    mild perspective, scale, lighting gradient, blur, noise. Returns the photo and
    the 3x3 homography from render pixels to photo pixels."""
    H, W = img.shape[:2]
    ow, oh = out_size
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    rot = rng.choice([0, 90, 180, 270]) + rng.uniform(-8, 8)
    scale = rng.uniform(0.75, 0.92) * min(ow, oh) / (H if rot % 180 < 45 or rot % 180 > 135 else W) if False else None
    # fit rotated table into frame
    c = np.array([W / 2, H / 2])
    th = np.deg2rad(rot)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    pts = (src - c) @ R.T
    span = pts.max(0) - pts.min(0)
    s = rng.uniform(0.75, 0.92) * min(ow / span[0], oh / span[1])
    pts = pts * s + np.array([ow / 2, oh / 2]) + rng.uniform(-0.04, 0.04, 2) * [ow, oh]
    pts += rng.normal(0, 0.02 * min(ow, oh), pts.shape)  # perspective jitter
    M = cv2.getPerspectiveTransform(src, np.float32(pts))
    bg = np.full((oh, ow, 3), rng.integers(40, 200, 3), np.uint8)
    photo = cv2.warpPerspective(img, M, (ow, oh), dst=bg, borderMode=cv2.BORDER_TRANSPARENT, flags=cv2.INTER_AREA)
    # lighting gradient + exposure + blur + noise
    gx, gy = np.meshgrid(np.linspace(-1, 1, ow), np.linspace(-1, 1, oh))
    light = 1 + rng.uniform(-0.15, 0.15) * gx + rng.uniform(-0.15, 0.15) * gy - rng.uniform(0, 0.2) * (gx ** 2 + gy ** 2)
    light *= rng.uniform(0.85, 1.1)
    photo = np.clip(photo * light[..., None], 0, 255).astype(np.uint8)
    k = int(rng.choice([1, 3, 5]))
    if k > 1:
        photo = cv2.GaussianBlur(photo, (k, k), 0)
    photo = np.clip(photo + rng.normal(0, 3, photo.shape), 0, 255).astype(np.uint8)
    return photo, M


def balls_from_row(row) -> dict:
    out = {}
    for bid in BALL_IDS:
        if row[f"b{bid}_status"] == 0:
            out[bid] = (float(row[f"b{bid}_x"]), float(row[f"b{bid}_y"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default="out/synth")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    shard = sorted(glob.glob(str(ROOT / "data/breaks_100k/*.parquet")))[0]
    df = pd.read_parquet(shard).sample(args.n, random_state=args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, (_, row) in enumerate(df.iterrows()):
        balls = balls_from_row(row)
        photo, _ = camera(render_table(balls, rng), rng)
        cv2.imwrite(str(out / f"{i:04d}.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 90])
        (out / f"{i:04d}.json").write_text(json.dumps({"seed": int(row["seed"]), "balls": balls}))
    print(f"wrote {args.n} renders to {out}")


if __name__ == "__main__":
    main()
