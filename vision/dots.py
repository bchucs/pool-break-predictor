"""Line the table up from pockets plus the rail's sights (the dots or diamonds).

Six pockets alone leave the table a centimeter or so off when the pocket finder
is a few pixels out. The 18 sights are small, sharp and evenly spaced, so
fitting them too pins the table down much better. They can't replace the
pockets: which sight is which, and how far from the cushion they sit, is only
known once the pockets have placed the table roughly.

We solve for the camera (lens, position, direction) and, because it differs
between tables, the sights' own layout: distance outside the cushion nose,
height, and spacing. Assumes the lens center is the photo's center, so uncropped
photos work best.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment

from geometry import TABLE_L, TABLE_W, px_to_table, table_to_px
from pockets import TABLE_CORNERS, TABLE_SIDES, homography_from_keypoints

SIX = np.array(TABLE_CORNERS + TABLE_SIDES, float)
SIX3 = np.column_stack([SIX, np.zeros(6)])

# sight layout: outside the nose, height, spacing on the short and long rails (m).
# Spacing is normally a quarter of the width and an eighth of the length.
LAYOUT = np.array([0.085, 0.035, TABLE_W / 4, TABLE_L / 8])
LAYOUT_SD = np.array([0.02, 0.01, 0.03, 0.015])

# Pixel sizes below are for a photo 1600 px on its long side, and scale with it.
POCKET_SD, DOT_SD = 6.0, 1.5
MIN_DOTS = 8        # fewer matched sights than this: use the pockets alone
MAX_MISS = 3.0      # median miss of the matched sights (px)
MAX_SHIFT = 40.0    # how far the fit may pull the pockets on average (px)


def sight_points(layout):
    out, z, sx, sy = layout
    short = [(TABLE_W / 2 + i * sx, y, z) for y in (-out, TABLE_L + out) for i in (-1, 0, 1)]
    long = [(x, TABLE_L / 2 + i * sy, z) for x in (-out, TABLE_W + out) for i in (-3, -2, -1, 1, 2, 3)]
    return np.array(short + long)


def _project(cam, pts, size):
    """cam: log(focal / long side), rotation vector, translation."""
    p = pts @ cv2.Rodrigues(cam[1:4])[0].T + cam[4:7]
    return np.exp(cam[0]) * max(size) * p[:, :2] / p[:, 2:] + np.array(size) / 2


def _first_guess(six_px, size):
    best = None
    for k in np.linspace(0.4, 1.4, 21):
        f = k * max(size)
        K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]])
        ok, r, t = cv2.solvePnP(SIX3, six_px, K, None, flags=cv2.SOLVEPNP_IPPE)
        if ok:
            cam = np.r_[np.log(k), r[:, 0], t[:, 0]]
            e = np.linalg.norm(_project(cam, SIX3, size) - six_px, axis=1).mean()
            if np.isfinite(e) and (best is None or e < best[0]):
                best = (e, cam)
    return None if best is None else best[1]


def fit(six_px, dots, size):
    """Pocket pixels (in SIX order) and sight pixels -> (camera, layout, which
    sights matched, which detections they matched), or None if it can't be trusted."""
    s = max(size) / 1600
    dots = np.asarray(dots, float).reshape(-1, 2)
    cam = _first_guess(six_px, size)
    if cam is None or len(dots) < MIN_DOTS:
        return None

    def pockets(c):  # plus a typical phone lens as a weak prior
        return np.r_[((_project(c, SIX3, size) - six_px) / (POCKET_SD * s)).ravel(), (c[0] - np.log(0.65)) / 0.25]

    cam, layout = least_squares(pockets, cam, x_scale="jac").x, LAYOUT.copy()
    for gate in (45, 25, 12, 8):  # match, refit, match more strictly
        d = np.linalg.norm(_project(cam, sight_points(layout), size)[:, None] - dots[None], axis=2)
        i, j = linear_sum_assignment(np.minimum(d, 2 * gate * s))
        ok = d[i, j] < gate * s
        i, j = i[ok], j[ok]
        if len(i) < MIN_DOTS:
            return None

        def both(v):
            r = (_project(v[:7], sight_points(v[7:])[i], size) - dots[j]) / (DOT_SD * s)
            n = np.linalg.norm(r, axis=1, keepdims=True) + 1e-9
            r = r * np.where(n > 2, np.sqrt(np.maximum(4 * n - 4, 0)) / n, 1)  # Huber: one wrong sight can't drag the fit
            return np.r_[pockets(v[:7]), r.ravel(), (v[7:] - LAYOUT) / LAYOUT_SD]

        v = least_squares(both, np.r_[cam, layout], x_scale="jac").x
        cam, layout = v[:7], v[7:]
    miss = np.linalg.norm(_project(cam, sight_points(layout)[i], size) - dots[j], axis=1)
    shift = np.linalg.norm(_project(cam, SIX3, size) - six_px, axis=1)
    if np.median(miss) > MAX_MISS * s or shift.mean() > MAX_SHIFT * s:
        return None
    return cam, layout, i, j


def align(kp, dots, size, flip=False):
    """K0..K5 pocket keypoints and sight centers in photo pixels, photo (w, h) ->
    (photo-to-flattened-table homography, camera (x, y, z) in table meters or
    None, sights used). Falls back to the pockets alone, with 0 sights used."""
    kp = np.asarray(kp, float)
    H = homography_from_keypoints(kp, flip)
    # which table point each keypoint is, as homography_from_keypoints decided
    at = np.array([px_to_table(u, v) for u, v in cv2.perspectiveTransform(kp[None], H)[0]])
    i, j = linear_sum_assignment(np.linalg.norm(SIX[:, None] - at[None], axis=2))
    res = fit(kp[j[np.argsort(i)]], dots, size)
    if res is None:
        return H, None, 0
    cam = res[0]
    H, _ = cv2.findHomography(_project(cam, SIX3, size), np.array([table_to_px(*p) for p in SIX]), 0)
    return H, -cv2.Rodrigues(cam[1:4])[0].T @ cam[4:7], len(res[2])
