"""Test renders of break layouts with pooltool's 3D renderer (Panda3D).

Runs in the ROOT project env (which has pooltool), with OpenCV added on the fly:

  cd .. && uv run --with opencv-python-headless python vision/render3d.py --n 5 --out vision/out/render3d

Uses pooltool's 7-foot table model and its numbered ball set, with random cloth,
rail, pocket and ball colors, phone-like camera angles, and the end-of-break
layouts from data/breaks_100k. pooltool's room and rug are hidden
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


# ---------- random tables ----------
# The goal is any 7 ft table with a solids/stripes set, so every render gets its
# own cloth, rail, corner, pocket and ball colors. Textures are reduced to their
# grain (gray, mean 1) and tinted, so any color is reachable. All sRGB.

CLOTH = ("slate", "cushion_long", "cushion_short")
WOOD = ("frame", "legs")
CORNERS = ("bevel_2", "bevel_3")  # castings; bevel_1 too, but its material is 1% gray so it needs a big gain
POCKETS = ("pocket_corner_holder", "pocket_side_holder")

# (weight, color): common cloth colors, jittered per render
CLOTHS = [(5, (30, 115, 228)), (4, (20, 120, 70)), (3, (40, 140, 165)), (2, (0, 90, 60)), (2, (25, 50, 120)),
          (2, (165, 25, 35)), (2, (105, 20, 40)), (2, (110, 115, 120)), (1.5, (35, 35, 40)), (1, (85, 45, 120)),
          (1, (175, 145, 100)), (1, (95, 145, 60)), (0.7, (215, 100, 30))]
RAILS = [(5, (170, 95, 45)), (3, (110, 60, 30)), (3, (75, 35, 22)), (2, (205, 160, 105)), (2, (135, 40, 25)),
         (2.5, (28, 26, 26)), (1, (120, 115, 110)), (1, (215, 212, 205))]
CASTINGS = [(4, (25, 25, 27)), (2, (165, 168, 172)), (1.5, (185, 150, 80)), (0, None)]  # or the rail's own color


def _pick(options, rng):
    w = np.array([o[0] for o in options], float)
    return options[rng.choice(len(options), p=w / w.sum())][1]


def _jitter(rgb, rng, light=0.25, hue=12):
    c = np.array(rgb, float) * rng.uniform(1 - light, 1 + light) + rng.normal(0, hue, 3)
    return np.clip(c, 4, 250)


def _linear(rgb):
    """sRGB 0-255 -> linear 0-1, the space color scales multiply in."""
    c = np.asarray(rgb, float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


_grain: dict = {}


def _tint(node, rgb, gain=1.0):
    """Swap a part's texture for its gray grain and tint it."""
    from panda3d.core import CPTA_uchar, PTAUchar, Texture
    stage = node.findTextureStage("*")
    if stage is not None:
        old = node.findTexture(stage)
        key = old.getName()
        if key not in _grain:
            a = np.frombuffer(old.getRamImageAs("RGB"), np.uint8).reshape(old.getYSize(), old.getXSize(), 3).astype(np.float32)
            g = a.mean(2)
            # the pocket map is an atlas of dark plastic, not a grain: make it flat
            g = np.full_like(g, 200) if key.startswith("pocket") else np.clip(200 * g / g.mean(), 0, 255)
            t = Texture(key + "_grain")
            t.setup2dTexture(old.getXSize(), old.getYSize(), Texture.TUnsignedByte, Texture.FSrgb)
            t.setRamImage(CPTA_uchar(PTAUchar(np.repeat(g.astype(np.uint8)[..., None], 3, 2).tobytes())))
            t.setWrapU(old.getWrapU())
            t.setWrapV(old.getWrapV())
            t.setMinfilter(Texture.FTLinearMipmapLinear)
            _grain[key] = t
        for g in node.findAllMatches("**/+GeomNode"):
            g.setTexture(stage, _grain[key], 20)
    k = _linear(rgb) / (_linear([200] * 3) if stage is not None else 1.0) * gain
    node.clearColorScale()
    for g in node.findAllMatches("**/+GeomNode"):
        g.setColorScale(*k, 1, 20)


def style_table(rng):
    table = Global.render.find("scene/table")
    cloth = _jitter(_pick(CLOTHS, rng), rng)
    rail = _jitter(_pick(RAILS, rng), rng, hue=6)
    casting = rail if rng.random() < 0.35 else _jitter(_pick(CASTINGS, rng), rng, hue=3)
    pocket = _jitter((18, 17, 17), rng, 0.6, 3) if rng.random() < 0.85 else _jitter((95, 60, 40), rng, hue=6)  # black or leather
    table.find("diamonds").hide()  # drawn by draw_table_marks instead, in varied shapes
    for names, rgb, gain in ((CLOTH, cloth, 1.2), (WOOD, rail, 1.3), (CORNERS, casting, 1.3),
                              (("bevel_1",), casting, 100.0), (POCKETS, pocket, 1.0)):
        for name in names:
            n = table.find(name)
            if not n.isEmpty():
                _tint(n, rgb, gain)


# Ball sets: {color number: sRGB}, colors 1-8 (9-15 reuse 1-7 as stripes).
_STD = {1: (245, 190, 10), 2: (25, 45, 165), 3: (225, 25, 30), 4: (60, 30, 120),
        5: (245, 90, 35), 6: (10, 95, 45), 7: (130, 20, 30), 8: (14, 14, 16)}  # read off boris's set
BALL_SETS = [
    (5, _STD),
    (3, {**_STD, 2: (20, 90, 200), 4: (95, 45, 150), 5: (250, 120, 20), 6: (0, 125, 65), 7: (150, 35, 30)}),  # brighter
    (2, {**_STD, 4: (235, 100, 150), 7: (185, 120, 70)}),  # TV set: pink 4/12, tan 7/15
    (1, {**_STD, 2: (15, 110, 200), 4: (235, 90, 140), 5: (130, 60, 160), 6: (60, 175, 70), 7: (125, 75, 45)}),  # modern TV set
    (1.5, {1: (200, 160, 45), 2: (40, 50, 105), 3: (165, 45, 40), 4: (65, 45, 85), 5: (195, 95, 50), 6: (35, 80, 55), 7: (95, 35, 35), 8: (28, 27, 27)}),  # old, faded
]
CUES = ("plain", "spotted", "dot")
_orig: dict = {}
_painted: dict = {}


def _ball_pixels(bid, tex):
    """(texture as float BGR, alpha, how much each pixel is paint), cached."""
    if bid not in _orig:
        a = np.frombuffer(tex.getRamImage(), np.uint8).reshape(tex.getYSize(), tex.getXSize(), 4)[::2, ::2].copy()
        px = a[..., :3].astype(np.float32)
        w = None
        if bid != "cue":
            # paint = the most common color that isn't the cream white
            q = (a[::2, ::2, :3] // 8).reshape(-1, 3)
            q = q[q.max(1).astype(int) - q.min(1) > 6] if bid != "8" else q[q.max(1) < 6]
            vals, cnt = np.unique(q, axis=0, return_counts=True)
            base = vals[cnt.argmax()].astype(np.float32) * 8 + 4
            w = np.clip(1.4 - np.linalg.norm(px - base, axis=2) / 60, 0, 1)[..., None]
        _orig[bid] = (px, a[..., 3:], w)
    return _orig[bid]


def _ball_texture(bid, variant, tex):
    from panda3d.core import CPTA_uchar, PTAUchar, Texture
    if (bid, variant) not in _painted:
        px, alpha, w = _ball_pixels(bid, tex)
        if bid != "cue":
            n = int(bid)
            px = px * (1 - w) + np.float32(BALL_SETS[variant][1][n if n <= 8 else n - 8][::-1]) * w
        elif variant != "spotted":  # pooltool's own cue ball is a spotted practice ball
            px = np.full_like(px, 0) + np.float32((222, 237, 240))
            if variant == "dot":
                h, wd = px.shape[:2]
                yy, xx = np.mgrid[:h, :wd]
                px[np.hypot(yy - h / 2, xx - wd / 2) < h * 0.045] = (40, 30, 200)
        h, wd = px.shape[:2]
        t = Texture(f"ball_{bid}_{variant}")
        t.setup2dTexture(wd, h, Texture.TUnsignedByte, Texture.FSrgbAlpha)
        t.setRamImage(CPTA_uchar(PTAUchar(np.concatenate([np.clip(px, 0, 255).astype(np.uint8), alpha], 2).tobytes())))
        t.setMinfilter(Texture.FTLinear)
        _painted[bid, variant] = t
    return _painted[bid, variant]


def style_balls(rng):
    """One ball set per photo, plus a small brightness/tint jitter per ball."""
    w = np.array([s[0] for s in BALL_SETS], float)
    ballset = int(rng.choice(len(BALL_SETS), p=w / w.sum()))
    cue = CUES[rng.choice(3, p=[0.7, 0.15, 0.15])]
    for bid in IDS:
        pos = Global.render.find(f"**/ball_{bid}_position")
        if pos.isEmpty():
            continue
        stage = pos.findTextureStage("*")
        tex = _ball_texture(bid, cue if bid == "cue" else ballset, pos.findTexture(stage))
        for g in pos.findAllMatches("**/+GeomNode"):
            g.setTexture(stage, tex, 20)
        pos.setColorScale(*(rng.uniform(0.85, 1.25) * rng.uniform(0.93, 1.07, 3)), 1)


# ---------- things drawn on the rail and cloth ----------
# Drawn onto the finished render in the right perspective, because pooltool's
# table is spotless and has only round markers. Modelled on close-ups of real rails.

RAIL_Z = 0.0415   # height of the rail top (m)
RAIL_IN, RAIL_OUT = 0.047, 0.135  # the wood, measured outward from the cushion nose


@dataclass
class RailMarks:
    """The 18 sights on the rail. shape: 'round', 'diamond' or None (table has none)."""
    shape: str | None
    half_len: float  # half size across the rail (m)
    half_wid: float  # half size along the rail (m)
    out: float       # how far outside the cushion nose they sit (m)
    color: np.ndarray  # sRGB
    centers: list    # (x, y, on_long_rail)

    def outline(self, i):
        x, y, long_rail = self.centers[i]
        if self.shape == "diamond":
            pts = [(self.half_len, 0), (0, self.half_wid), (-self.half_len, 0), (0, -self.half_wid)]
        else:
            t = np.linspace(0, 2 * np.pi, 16, endpoint=False)
            pts = list(zip(self.half_len * np.cos(t), self.half_wid * np.sin(t)))
        return [(x + a, y + b, RAIL_Z) if long_rail else (x + b, y + a, RAIL_Z) for a, b in pts]


def rail_marks(rng):
    W, L = 0.9906, 1.9812
    shape = [None, "round", "diamond"][rng.choice(3, p=[0.08, 0.4, 0.52])]
    if shape == "diamond":
        half_len = rng.uniform(0.010, 0.018)
        half_wid = half_len * rng.uniform(0.35, 0.65)
    else:
        half_len = half_wid = rng.uniform(0.005, 0.009)
    out = rng.uniform(0.068, 0.095)
    # spacing differs a little between table makers; always even about the table's middle
    sx, sy = rng.uniform(W / 4, 0.288), rng.uniform(L / 8, 0.270)
    centers = [(W / 2 + i * sx, y, False) for y in (-out, L + out) for i in (-1, 0, 1)] + \
              [(x, L / 2 + i * sy, True) for x in (-out, W + out) for i in (-3, -2, -1, 1, 2, 3)]
    color = _jitter(_pick([(6, (235, 230, 215)), (1, (30, 30, 30)), (1, (190, 155, 85))], rng), rng, 0.1, 4)
    return RailMarks(shape, half_len, half_wid, out, color, centers)


def _blend(img, layer, bgr):
    a = np.clip(layer, 0, 1)[..., None]
    return (img * (1 - a) + np.asarray(bgr, np.float32) * a).astype(np.uint8)


def _fill(layer, pts, value=1.0):
    if np.isfinite(pts).all() and (np.abs(pts) < 5000).all():
        cv2.fillConvexPoly(layer, np.round(pts * 16).astype(np.int32), 255.0 * value, cv2.LINE_AA, 4)


PLANE_PX = 800  # px/m of the flat canvases below
PLANE_PAD = 0.15


def _canvas():
    return np.zeros((round((1.9812 + 2 * PLANE_PAD) * PLANE_PX), round((0.9906 + 2 * PLANE_PAD) * PLANE_PX)), np.uint8)  # 8-bit: OpenCV only anti-aliases those


def _to_canvas(xy):
    return (np.asarray(xy, float) + PLANE_PAD) * PLANE_PX


def _onto_photo(canvas, z, size):
    """Warp a flat 0-255 canvas lying at height z into the photo, as 0-1."""
    h, w = canvas.shape
    src = np.float32([(0, 0), (w, 0), (w, h), (0, h)])
    world = src / PLANE_PX - PLANE_PAD
    dst = project([(x, y, z) for x, y in world], size)
    if not np.isfinite(dst).all():  # a far corner is behind the camera
        return np.zeros(size[::-1], np.float32)
    return cv2.warpPerspective(canvas, cv2.getPerspectiveTransform(src, np.float32(dst)), size, flags=cv2.INTER_LINEAR).astype(np.float32) / 255


def _rail_mask():
    """1 on the wood, 0 on cloth, outside and in the pocket holes."""
    W, L = 0.9906, 1.9812
    m = _canvas().astype(np.float32)
    for o, v in ((RAIL_OUT, 1.0), (RAIL_IN, 0.0)):
        a, b = _to_canvas((-o, -o)), _to_canvas((W + o, L + o))
        cv2.rectangle(m, tuple(int(q) for q in a), tuple(int(q) for q in b), v, -1)
    for x, y in ((-.02, -.02), (W + .02, -.02), (-.02, L + .02), (W + .02, L + .02), (-.04, L / 2), (W + .04, L / 2)):
        cv2.circle(m, tuple(int(q) for q in _to_canvas((x, y))), int(0.062 * PLANE_PX), 0.0, -1)
    return m


def _specks(canvas, xy, radii, values):
    for p, r, v in zip(_to_canvas(xy), np.asarray(radii) * PLANE_PX, values):
        cv2.circle(canvas, tuple(int(q) for q in np.round(p * 16)), max(int(r * 16), 8), 255.0 * float(v), -1, cv2.LINE_AA, 4)


def draw_table_marks(img, centers, marks, lights, rng):
    """Chalk flecks and spots on the cloth, then chips, sights and lamp
    reflections on the rail. `centers` are the balls, which hide cloth marks."""
    W, L = 0.9906, 1.9812
    size = img.shape[1::-1]
    cam_pos = np.array(Global.base.camera.getPos(Global.render))

    # cloth: kept 8 cm off the cushions, which would hide part of it
    flecks, spots = _canvas(), _canvas()
    if rng.random() < 0.7:
        n = int(rng.integers(3, 70))
        xy = np.column_stack([rng.uniform(0.08, W - 0.08, n), rng.uniform(0.08, L - 0.08, n)])
        _specks(flecks, xy, rng.uniform(0.0008, 0.0035, n), rng.uniform(0.2, 0.9, n))
        for _ in range(rng.integers(0, 5)):  # faint scuffs
            a = rng.uniform((0.1, 0.1), (W - 0.1, L - 0.1))
            b = a + rng.normal(0, 0.04, 2)
            cv2.line(flecks, tuple(int(q) for q in _to_canvas(a)), tuple(int(q) for q in _to_canvas(b)), 255 * rng.uniform(0.08, 0.3), 1, cv2.LINE_AA)
    if rng.random() < 0.65:  # foot and head spots
        r = rng.uniform(0.004, 0.011)
        ends = [(W / 2, L / 4), (W / 2, 3 * L / 4)][:1 if rng.random() < 0.3 else 2]
        _specks(spots, ends, [r] * len(ends), [rng.uniform(0.6, 1)] * len(ends))
    hide = np.ones(size[::-1], np.float32)
    f = size[0] / 2 / np.tan(np.radians(Global.base.camLens.getFov()[0]) / 2)
    if len(centers):
        for (u, v), c in zip(project([(x, y, 0.028575) for x, y in centers], size), centers):
            if np.isfinite((u, v)).all() and abs(u) < 5000 and abs(v) < 5000:
                d = np.linalg.norm(cam_pos - (c[0], c[1], 0.028575))
                cv2.circle(hide, (round(u), round(v)), int(np.ceil(1.15 * f * 0.028575 / d)) + 1, 0.0, -1)
    img = _blend(img, _onto_photo(flecks, 0.0, size) * hide, (225, 225, 220))
    img = _blend(img, _onto_photo(spots, 0.0, size) * hide, (235, 238, 238) if rng.random() < 0.6 else (25, 25, 25))

    # rail: light chips and scratches, more along the outer edge
    wood = _rail_mask()
    if rng.random() < 0.6:
        chips = _canvas()
        n = int(rng.integers(5, 120))
        along = rng.uniform(0, 2 * (W + L), n)
        o = np.where(rng.random(n) < 0.4, RAIL_OUT - 0.003, rng.uniform(RAIL_IN, RAIL_OUT, n))
        xy = np.array([(a, -q) if a < W else (W + q, a - W) if a < W + L else (a - W - L, L + q) if a < 2 * W + L else (-q, a - 2 * W - L)
                       for a, q in zip(along, o)])
        _specks(chips, xy, rng.uniform(0.0006, 0.003, n), rng.uniform(0.25, 0.9, n))
        img = _blend(img, _onto_photo(chips * wood, RAIL_Z, size), rng.uniform((130, 170, 190), (200, 225, 240)))

    if marks.shape:
        layer = np.zeros(size[::-1], np.uint8)
        for i in range(len(marks.centers)):
            _fill(layer, project(marks.outline(i), size))
        color = np.clip(marks.color[::-1] * rng.uniform(0.8, 1.1), 0, 255)
        under = np.median(img[layer > 128], axis=0) if (layer > 128).any() else color
        if np.linalg.norm(color - under) < 70:  # would be invisible on this rail
            color = max(np.array([[210, 225, 230], [30, 30, 30]], float), key=lambda c: np.linalg.norm(c - under))
        img = _blend(img, layer.astype(np.float32) / 255, color)

    # lamps mirrored in the rail's varnish: soft streaks with bright flecks in them
    if rng.random() < 0.8:
        half, spots_3d, strength = lights
        sheen = _canvas()
        for lt in spots_3d:
            quad = np.array([lt + half * (sx, sy, 0) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            t = (cam_pos[2] - RAIL_Z) / (cam_pos[2] - RAIL_Z + quad[:, 2] - RAIL_Z)
            hit = cam_pos[:2] + (quad[:, :2] - cam_pos[:2]) * t[:, None]
            _fill(sheen, _to_canvas(hit))
        for _ in range(rng.integers(0, 4)):  # lamps further away, or windows: a band straight across one rail
            q, ln, o = rng.uniform(0.015, 0.06), rng.uniform(0.05, 0.95), (RAIL_IN + RAIL_OUT) / 2
            if rng.random() < 0.7:
                c = (rng.choice([-o, W + o]), ln * L)
                box = [(c[0] - .06, c[1] - q), (c[0] + .06, c[1] - q), (c[0] + .06, c[1] + q), (c[0] - .06, c[1] + q)]
            else:
                c = (ln * W, rng.choice([-o, L + o]))
                box = [(c[0] - q, c[1] - .06), (c[0] + q, c[1] - .06), (c[0] + q, c[1] + .06), (c[0] - q, c[1] + .06)]
            _fill(sheen, _to_canvas(box))
        sheen = sheen.astype(np.float32) / 255
        rough = rng.uniform(0.01, 0.035) * PLANE_PX
        small = cv2.resize(sheen, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        soft = cv2.resize(cv2.GaussianBlur(small, (0, 0), rough / 4), sheen.shape[::-1])
        noise = cv2.GaussianBlur(rng.standard_normal(sheen.shape, np.float32), (0, 0), rng.uniform(0.9, 2.2))
        flecked = np.clip((noise / noise.std() - rng.uniform(0.8, 1.8)) * 1.5, 0, 1)
        sheen = soft * rng.uniform(0.15, 0.7) * strength + np.sqrt(soft) * flecked * rng.uniform(0.3, 1.2)
        img = _blend(img, _onto_photo(np.clip(sheen, 0, 1) * wood * 255, RAIL_Z, size), rng.uniform((200, 235, 245), (255, 255, 255)))
    return img


def room_lights(rng):
    """Rectangular ceiling lights at random spots: (half size, centres, strength)."""
    long_way = rng.random() < 0.5
    lw, ll = rng.uniform(0.1, 0.35), rng.uniform(0.5, 1.6)
    half = np.array([lw, ll, 0]) if long_way else np.array([ll, lw, 0])
    lights = [np.array([rng.uniform(-2, 3), rng.uniform(-1.5, 3.5), rng.uniform(1.6, 2.6) + 0.6]) for _ in range(rng.integers(1, 5))]
    return half, lights, rng.uniform(0.35, 1.0)


def add_glare(img, centers, room, r=0.028575):
    """Reflections of ceiling lights on the balls (the real photos show 1-4 bright
    streaks per ball). The lights (room_lights) are the same for every ball and
    the rail in a photo; each reflects where the sphere's normal halves
    the angle between camera and light."""
    cam_pos = np.array(Global.base.camera.getPos(Global.render))
    half, lights, strength = room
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
    table edges blend into the new background instead of keeping a magenta fringe.
    Everything inside the rail is kept as is, or purple cloth and pink balls
    would count as partly background and turn see-through."""
    # the renderer doesn't output the clear color exactly (tone/gamma), so take
    # the key from the image border, which is always background
    border = np.concatenate([img[:4].reshape(-1, 3), img[-4:].reshape(-1, 3), img[:, :4].reshape(-1, 3), img[:, -4:].reshape(-1, 3)])
    key = np.median(border, axis=0).astype(np.float32)
    d = np.linalg.norm(img.astype(np.float32) - key, axis=2)
    alpha = np.clip((d - 40) / 120, 0, 1).astype(np.float32)
    o, z = 0.07, 0.04  # the rail's top, 7 cm outside the playing surface
    rail = project([(-o, -o, z), (0.9906 + o, -o, z), (0.9906 + o, 1.9812 + o, z), (-o, 1.9812 + o, z)], img.shape[1::-1])
    if np.isfinite(rail).all():
        cv2.fillConvexPoly(alpha, np.round(rail).astype(np.int32), 1.0)
    alpha = alpha[..., None]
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


def render(shot, stepper, camera, rng, size=(1600, 1000), random_bg=True, marks=None):
    """`camera` is a PhoneShot (which sets its own image size and gets the
    phone-photo look) or a pooltool CameraState. `marks` are the rail sights;
    pass them in to know where they are, otherwise they're random."""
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
    centers = [b.state.rvw[0][:2] for b in shot.balls.values() if b.state.rvw[0][0] > -1]
    room = room_lights(rng)
    img = draw_table_marks(img, centers, marks or rail_marks(rng), room, rng)
    if phone:
        img = phone_look(add_glare(img, centers, room), rng)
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
