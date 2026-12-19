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
from dataclasses import dataclass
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


@dataclass
class PhoneShot:
    """A free camera: where the phone is, what it points at, and its lens."""
    pos: tuple       # camera position, table frame (m)
    target: tuple    # point on the table it looks at (m)
    roll: float      # degrees about the view axis; +-90 = portrait held sideways
    hfov: float      # horizontal field of view (deg)
    size: tuple      # (w, h) px


def _axes(shot: PhoneShot):
    """Camera right / forward / up unit vectors in the table frame."""
    f = np.array(shot.target, float) - np.array(shot.pos, float)
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])  # before roll, image 'up' points away from the photographer
    r /= np.linalg.norm(r)  # (phone_camera never looks exactly straight down)
    u = np.cross(r, f)
    t = np.radians(shot.roll)
    return np.cos(t) * r + np.sin(t) * u, f, np.cos(t) * u - np.sin(t) * r


def look(shot: PhoneShot):
    """Point the camera. Must run after the scene exists."""
    from panda3d.core import Mat4
    r, f, u = _axes(shot)
    Global.base.camera.setMat(Global.render, Mat4(*r, 0, *f, 0, *u, 0, *shot.pos, 1))  # Panda: x right, y forward, z up
    w, h = shot.size
    vfov = 2 * np.degrees(np.arctan(np.tan(np.radians(shot.hfov) / 2) * h / w))
    Global.base.camLens.setFov(shot.hfov, vfov)


def _in_frame(shot: PhoneShot, pts):
    """Fractional image coords (N, 2) and depths of table points, from plain
    pinhole math, so bad shots can be rejected before rendering anything."""
    r, f, u = _axes(shot)
    v = np.asarray(pts, float) - np.array(shot.pos, float)
    z = v @ f
    k = 1 / np.tan(np.radians(shot.hfov) / 2)
    w, h = shot.size
    return np.column_stack([0.5 + 0.5 * k * (v @ r) / z, 0.5 - 0.5 * k * (v @ u) / z * w / h]), z


def phone_camera(rng):
    """A phone shot like boris's. The 11 real photos from 2026-12-18 solve to:
    28-55 deg tilt, 1.1-1.7 m above the cloth, 0.8-1.3 m to one side of the
    table's centre (always a long side), 60-83 deg field of view, landscape and
    portrait. Sampled wider than that, down to straight overhead. Shots that
    don't have all six pockets in frame are thrown away."""
    W, L = 0.9906, 1.9812
    six = [(0, 0, 0), (W, 0, 0), (W, L, 0), (0, L, 0), (0, L / 2, 0), (W, L / 2, 0)]
    while True:
        long_px, short_px = 1600, 1200
        portrait = rng.random() < 0.4
        fov_long = rng.uniform(58, 90)
        size = (short_px, long_px) if portrait else (long_px, short_px)
        hfov = fov_long if not portrait else 2 * np.degrees(np.arctan(np.tan(np.radians(fov_long) / 2) * short_px / long_px))
        out = rng.uniform(0.05, 1.5) * rng.choice([-1, 1])
        pos = (W / 2 + out, L / 2 + rng.uniform(-0.45, 0.45), rng.uniform(1.0, 2.4))
        target = (W / 2 + rng.uniform(-0.3, 0.3) + 0.25 * np.sign(out) * rng.random(), L / 2 + rng.uniform(-0.2, 0.2), 0.0)
        view = np.array(target) - np.array(pos)
        tilt = np.degrees(np.arctan2(np.linalg.norm(view[:2]), -view[2]))
        if tilt > 58 or tilt < 0.5:
            continue
        # portrait: phone turned so the table's long side runs along the photo's long side
        roll = (rng.choice([-90, 90]) if portrait else rng.choice([0, 180], p=[0.65, 0.35])) + rng.normal(0, 7)
        shot = PhoneShot(pos, target, float(roll), float(hfov), size)
        uv, z = _in_frame(shot, six)
        span = np.ptp(uv, axis=0)
        # pocket K0 is the corner nearest the top-left (smallest x + y); skip tables
        # turned ~45 deg, where two corners tie and the label would be a coin flip
        order = np.sort((uv[:4] * np.array(size)).sum(1))
        if order[1] - order[0] < 120:
            continue
        if (z > 0).all() and (uv > 0.01).all() and (uv < 0.99).all() and span.max() > 0.6:
            return shot


# boris's table: saturated blue cloth, warm wood, white diamonds, black pocket liners.
# The model's cloth is teal and its wood pale; tint them (texture kept).
CLOTH = ("slate", "cushion_long", "cushion_short", "cushion_short.001", "cushion_long_shadow")
WOOD = ("frame", "bevel_1", "bevel_2", "bevel_3", "legs")


def style_table(rng):
    table = Global.render.find("scene/table")
    blue = (rng.uniform(0.9, 2.0), rng.uniform(0.4, 0.75), rng.uniform(1.9, 3.0), 1)
    wood = (rng.uniform(0.75, 1.0), rng.uniform(0.38, 0.55), rng.uniform(0.15, 0.32), 1)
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


# boris's balls, read off the real photos (sRGB). pooltool's set has a pink 4/12,
# brown 7/15 and a spotted practice cue ball; his are purple, maroon and plain.
BALL_RGB = {1: (245, 190, 10), 2: (25, 45, 165), 3: (225, 25, 30), 4: (60, 30, 120),
            5: (245, 90, 35), 6: (10, 95, 45), 7: (130, 20, 30), 8: (14, 14, 16)}
BALL_WHITE = (240, 237, 222)
_recolored: dict = {}


def style_balls(rng):
    """Repaint the ball textures (once per process; the loader shares them
    between scenes) and jitter each ball's tint a little per render."""
    from panda3d.core import PTAUchar, CPTA_uchar
    for bid in IDS:
        pos = Global.render.find(f"**/ball_{bid}_position")
        if pos.isEmpty():
            continue
        tex = pos.findAllTextures()[0]
        if _recolored.get(bid) is None or _recolored[bid] != tex:
            a = np.frombuffer(tex.getRamImage(), np.uint8).reshape(tex.getYSize(), tex.getXSize(), 4).copy()
            px = a[..., :3].astype(np.float32)  # BGR
            if bid == "cue":
                px[:] = BALL_WHITE[::-1]
            else:
                n = int(bid)
                # the paint colour = the most common colour that isn't the cream white
                q = (a[::4, ::4, :3] // 8).reshape(-1, 3)
                sat = q.max(1).astype(int) - q.min(1)
                q = q[(sat > 6)] if n != 8 else q[q.max(1) < 6]
                vals, cnt = np.unique(q, axis=0, return_counts=True)
                base = vals[cnt.argmax()].astype(np.float32) * 8 + 4
                w = np.clip(1.4 - np.linalg.norm(px - base, axis=2) / 60, 0, 1)[..., None]
                px = px * (1 - w) + np.float32(BALL_RGB[n if n <= 8 else n - 8][::-1]) * w
            a[..., :3] = np.clip(px, 0, 255)
            tex.setRamImage(CPTA_uchar(PTAUchar(a.tobytes())))
            _recolored[bid] = tex
        g = rng.uniform(0.85, 1.25)
        pos.setColorScale(*(g * rng.uniform(0.93, 1.07, 3)), 1)


def add_glare(img, centers, rng, r=0.028575):
    """Reflections of ceiling lights on the balls (the real photos show 1-4 bright
    streaks per ball). Lights are rectangles at random ceiling spots, the same
    for every ball in a photo; each reflects where the sphere's normal halves
    the angle between camera and light."""
    cam_pos = np.array(Global.base.camera.getPos(Global.render))
    long_way = rng.random() < 0.5
    lw, ll = rng.uniform(0.1, 0.35), rng.uniform(0.5, 1.6)
    half = np.array([lw, ll, 0]) if long_way else np.array([ll, lw, 0])
    lights = [np.array([rng.uniform(-2, 3), rng.uniform(-1.5, 3.5), rng.uniform(1.6, 2.6) + 0.6]) for _ in range(rng.integers(1, 5))]
    strength = rng.uniform(0.35, 1.0)
    layer = np.zeros(img.shape[:2], np.float32)
    h, w = img.shape[:2]
    for c in centers:
        c = np.array([c[0], c[1], r])
        v = cam_pos - c
        v /= np.linalg.norm(v)
        for lt in lights:
            quad = []
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                d = lt + half * (sx, sy, 0) - c
                n = v + d / np.linalg.norm(d)
                n /= np.linalg.norm(n)
                quad.append(c + r * n)
            p = project(quad, (w, h))
            if np.isfinite(p).all() and (p > -50).all() and (p < max(w, h) + 50).all():
                cv2.fillConvexPoly(layer, np.round(p * 16).astype(np.int32), 1.0, cv2.LINE_AA, 4)
    layer = cv2.GaussianBlur(layer, (0, 0), 0.8)[..., None] * strength
    return (img * (1 - layer) + 255 * layer).astype(np.uint8)


def phone_look(img, rng):
    """Exposure, white balance, contrast, blur and noise of a phone photo."""
    x = img.astype(np.float32) / 255
    x = x ** rng.uniform(0.75, 1.2) * rng.uniform(0.9, 1.25) * rng.uniform(0.94, 1.06, 3)
    h, w = x.shape[:2]
    gx, gy = rng.uniform(-0.12, 0.12, 2)  # uneven room light
    x = x * (1 + gx * np.linspace(-1, 1, w, dtype=np.float32)[None, :, None] + gy * np.linspace(-1, 1, h, dtype=np.float32)[:, None, None])
    if rng.random() < 0.5:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.4, 1.6))
    x = x + rng.normal(0, rng.uniform(0.002, 0.015), (h, w, 1)).astype(np.float32)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


KEY = (255, 0, 255)  # BGR magenta, not a color any table part or ball uses


def random_background(h, w, rng):
    """A random floor/room stand-in, so the pocket finder learns that whatever
    surrounds the table means nothing. BGR uint8."""
    kind = 5 if rng.random() < 0.4 else rng.integers(0, 5)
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
    elif kind == 5:  # patchwork carpet in muted browns/greys, like the real room
        base = np.array([rng.uniform(40, 110)] * 3) * rng.uniform(0.75, 1.3, 3)
        tile = int(rng.integers(50, 260))
        cells = rng.uniform(0.75, 1.2, (h // tile + 2, w // (2 * tile) + 2)).astype(np.float32)
        bg = base * cv2.resize(cells, (cells.shape[1] * 2 * tile, cells.shape[0] * tile), interpolation=cv2.INTER_NEAREST)[:h, :w, None]
        bg = bg + rng.normal(0, rng.uniform(4, 16), (h, w, 1))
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


def render(shot, stepper, camera, rng, size=(1600, 1000), random_bg=True):
    """`camera` is a PhoneShot (which sets its own image size and gets the
    phone-photo look) or a pooltool CameraState."""
    phone = isinstance(camera, PhoneShot)
    size = camera.size if phone else size
    iterator, _ = stepper.iterator(shot, size, 1.0)
    style_table(rng)
    style_balls(rng)
    if random_bg:
        for name in ("scene/room", "scene/floor"):
            n = Global.render.find(name)
            if not n.isEmpty():
                n.hide()
        Global.base.win.setClearColor((KEY[2] / 255, KEY[1] / 255, KEY[0] / 255, 1))
    Global.base.setFrameRateMeter(False)
    tex = get_graphics_texture()
    hud.destroy()
    if phone:
        look(camera)
    else:
        cam.load_state(camera)
    next(iterator)
    # Panda3D's RAM image is BGRA, bottom row first
    a = np.frombuffer(tex.getRamImage(), dtype=np.uint8).reshape(tex.getYSize(), tex.getXSize(), -1)
    img = np.ascontiguousarray(a[::-1, :, :3])  # BGR for OpenCV
    if random_bg:
        img = replace_key(img, rng)
    if phone:
        centers = [b.state.rvw[0][:2] for b in shot.balls.values() if b.state.rvw[0][0] > -1]
        img = phone_look(add_glare(img, centers, rng), rng)
    return img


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
        img = render(shot, stepper, phone_camera(rng), rng)
        cv2.imwrite(str(out / f"{i:02d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"wrote {args.n} renders to {out}")


if __name__ == "__main__":
    main()
