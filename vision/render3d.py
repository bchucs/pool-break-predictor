"""Test renders of break layouts with pooltool's 3D renderer (Panda3D).

Runs in the ROOT project env (which has pooltool), with OpenCV added on the fly:

  cd .. && uv run --with opencv-python-headless python vision/render3d.py --n 5 --out vision/out/render3d

Uses pooltool's 7-foot table model and its numbered ball set, tinted like
boris's table, an overhead camera with a little random tilt, and the
end-of-break layouts from data/breaks_100k. pooltool's room and rug are hidden
and replaced with a random background per image (chroma key), so the pocket
finder can't learn the background.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pooltool as pt
from pooltool.ani.camera import CameraState, camera_states
from pooltool.ani.animate import FrameStepper
from pooltool.ani.camera import cam
from pooltool.ani.globals import Global
from pooltool.ani.hud import hud
from pooltool.ani.image import get_graphics_texture, image_array_from_texture
from pooltool.objects import BallSet

ROOT = Path(__file__).resolve().parent.parent
IDS = ["cue"] + [str(i) for i in range(1, 16)]


def system_from_row(row, table):
    bs = BallSet("pooltool_pocket")
    balls = {}
    for bid in IDS:
        if row[f"b{bid}_status"] == 0:
            balls[bid] = pt.Ball.create(bid, xy=(row[f"b{bid}_x"], row[f"b{bid}_y"]), ballset=bs)
    if "cue" not in balls:  # scratched: park the cue ball off to the side, out of view
        balls["cue"] = pt.Ball.create("cue", xy=(-5.0, -5.0), ballset=bs)
    system = pt.System(table=table, balls=balls, cue=pt.Cue.from_game_type(pt.GameType.EIGHTBALL))
    system.strike(V0=0.0, phi=0.0)
    return pt.simulate(system)


def overhead_camera(rng):
    """Phone held roughly over the middle of the table, landscape, a little tilted."""
    base = camera_states["7_foot_overhead"]
    fx, fy, fz = base.fixation_pos
    return CameraState(
        cam_hpr=base.cam_hpr,
        cam_pos=(rng.uniform(3.4, 3.9), 0.0, 0.0),
        fixation_hpr=(rng.choice([0.0, 180.0]) + rng.uniform(-5, 5), 0.0, -90 + rng.uniform(-8, 8)),
        fixation_pos=(fx + rng.uniform(-0.05, 0.05), fy + rng.uniform(-0.1, 0.1), fz),
    )


# boris's table: blue cloth, warm wood, white diamonds, black pocket liners.
# The model's cloth is teal and its wood pale; tint them (texture kept).
CLOTH = ("slate", "cushion_long", "cushion_short", "cushion_short.001", "cushion_long_shadow")
WOOD = ("frame", "bevel_1", "bevel_2", "bevel_3", "legs")


def style_table(rng):
    table = Global.render.find("scene/table")
    blue = (rng.uniform(1.0, 1.3), rng.uniform(0.7, 0.9), rng.uniform(1.4, 1.7), 1)
    wood = (rng.uniform(0.7, 0.85), rng.uniform(0.42, 0.52), rng.uniform(0.25, 0.32), 1)
    for name in CLOTH:
        n = table.find(name)
        if not n.isEmpty():
            n.setColorScale(*blue)
    for name in WOOD:
        n = table.find(name)
        if not n.isEmpty():
            n.setColorScale(*wood, priority=10)
            for g in n.findAllMatches("**"):
                g.setColorScale(*wood, priority=10)
    for name in ("pocket_corner_holder", "pocket_side_holder"):
        n = table.find(name)
        if not n.isEmpty():
            n.setColorScale(0.15, 0.15, 0.15, 1)


KEY = (255, 0, 255)  # BGR magenta, not a color any table part or ball uses


def random_background(h, w, rng):
    """A random floor/room stand-in, so the pocket finder learns that whatever
    surrounds the table means nothing. BGR uint8."""
    kind = rng.integers(0, 5)
    c1, c2 = rng.integers(0, 256, 3), rng.integers(0, 256, 3)
    if kind == 0:  # flat color
        bg = np.broadcast_to(c1, (h, w, 3)).astype(np.float32)
    elif kind == 1:  # linear gradient
        t = np.linspace(0, 1, w)[None, :, None] if rng.random() < 0.5 else np.linspace(0, 1, h)[:, None, None]
        bg = c1 * (1 - t) + c2 * t + np.zeros((h, w, 1))
    elif kind == 2:  # smooth blotchy noise
        k = int(rng.integers(4, 40))
        n = cv2.resize(rng.random((max(2, h // k), max(2, w // k)), dtype=np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        bg = c1 * n[..., None] + c2 * (1 - n[..., None])
    elif kind == 3:  # carpet tiles: checker of slightly different shades plus fine grain
        tile = int(rng.integers(60, 220))
        yy, xx = np.mgrid[:h, :w]
        chk = ((yy // tile + xx // tile) % 2)[..., None]
        bg = c1 * (1 - chk) + (c1 * rng.uniform(0.75, 0.95)) * chk
        bg = bg + rng.normal(0, rng.uniform(5, 25), (h, w, 1))
    else:  # planks / stripes (wood floor, curtains)
        width = int(rng.integers(30, 150))
        axis = np.arange(w)[None, :] if rng.random() < 0.5 else np.arange(h)[:, None]
        band = ((axis // width) % 3)[..., None] / 2.0
        bg = (c1 * (1 - band) + c2 * band) + np.zeros((h, w, 1))
        bg = bg + cv2.GaussianBlur(rng.normal(0, 12, (h, w)).astype(np.float32), (0, 0), 3)[..., None]
    bg = bg * (1 + rng.normal(0, 0.03, (h, w, 1)))  # sensor-ish noise
    return np.clip(bg, 0, 255).astype(np.uint8)


def replace_key(img, rng):
    """Soft chroma key: alpha from distance to the key color, so anti-aliased
    table edges blend into the new background instead of keeping a magenta fringe."""
    # the renderer doesn't output the clear color exactly (tone/gamma), so take
    # the key from the image border, which is always background
    border = np.concatenate([img[:4].reshape(-1, 3), img[-4:].reshape(-1, 3), img[:, :4].reshape(-1, 3), img[:, -4:].reshape(-1, 3)])
    key = np.median(border, axis=0).astype(np.float32)
    d = np.linalg.norm(img.astype(np.float32) - key, axis=2)
    alpha = np.clip((d - 40) / 120, 0, 1)[..., None]
    bg = random_background(*img.shape[:2], rng)
    return (img * alpha + bg * (1 - alpha)).astype(np.uint8)


def project(points_xyz, size):
    """Table-frame 3D points (m) -> pixel coords in the rendered image, using the
    camera that just rendered. Works for points outside the frame too; NaN for
    points behind the camera."""
    from panda3d.core import Point3
    base = Global.base
    mat = base.cam.node().getLens().getProjectionMat()
    w, h = size
    out = []
    for x, y, z in points_xyz:
        pc = base.cam.getRelativePoint(Global.render, Point3(float(x), float(y), float(z)))
        fp = mat.xform((pc.x, pc.y, pc.z, 1.0))
        out.append(((fp[0] / fp[3] + 1) / 2 * w, (1 - fp[1] / fp[3]) / 2 * h) if fp[3] > 0 else (np.nan, np.nan))
    return np.array(out, float)


def render(shot, stepper, camera_state, rng, size=(1600, 1000), random_bg=True):
    iterator, _ = stepper.iterator(shot, size, 1.0)
    style_table(rng)
    if random_bg:
        for name in ("scene/room", "scene/floor"):
            n = Global.render.find(name)
            if not n.isEmpty():
                n.hide()
        Global.base.win.setClearColor((KEY[2] / 255, KEY[1] / 255, KEY[0] / 255, 1))
    Global.base.setFrameRateMeter(False)
    tex = get_graphics_texture()
    hud.destroy()
    cam.load_state(camera_state)
    next(iterator)
    # Panda3D's RAM image is BGRA, bottom row first
    a = np.frombuffer(tex.getRamImage(), dtype=np.uint8).reshape(tex.getYSize(), tex.getXSize(), -1)
    img = np.ascontiguousarray(a[::-1, :, :3])  # BGR for OpenCV
    return replace_key(img, rng) if random_bg else img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--out", default="vision/out/render3d")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    shard = sorted(glob.glob(str(ROOT / "data/breaks_100k/*.parquet")))[0]
    rows = pd.read_parquet(shard).sample(args.n, random_state=args.seed)
    table = pt.Table.from_game_type(pt.GameType.EIGHTBALL)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stepper = FrameStepper()
    for i, (_, row) in enumerate(rows.iterrows()):
        shot = system_from_row(row, table)
        img = render(shot, stepper, overhead_camera(rng), rng)
        cv2.imwrite(str(out / f"{i:02d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"wrote {args.n} renders to {out}")


if __name__ == "__main__":
    main()
