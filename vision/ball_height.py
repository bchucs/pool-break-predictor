"""Correct ball positions for the ball's height above the cloth.

The flattened table is exact only for points on the cloth. A ball's center is
one radius (2.9 cm) above it, so from an angle it lands too far from the camera:
about 1.9 cm at boris's usual angles. To undo that we need to know where the
camera was. The photo-to-table warp gives it, once we assume the lens center is
the photo's center (so uncropped photos work best).
"""

from __future__ import annotations

import numpy as np

from geometry import BALL_R, BORDER, PX_PER_M, TABLE_L

# table meters -> flattened-table pixels (same as geometry.table_to_px)
_TABLE_TO_WARP = np.array([[PX_PER_M, 0, BORDER * PX_PER_M], [0, -PX_PER_M, (TABLE_L + BORDER) * PX_PER_M], [0, 0, 1.0]])


def camera_position(H, size):
    """Camera (x, y, z) in table meters, from the photo -> flattened-table
    homography `H` and the photo's (w, h).

    The focal length comes from the perspective itself: the right one makes the
    table's two axes come out perpendicular and equally long. Straight overhead
    there is no perspective to read it from, so a typical phone lens (about 71
    deg along the long side) is the prior and fills in."""
    w, h = size
    G = np.linalg.inv(H) @ _TABLE_TO_WARP  # table meters -> photo pixels
    G = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1.0]]) @ G
    G = G / np.linalg.norm(G)
    best = None
    for k in np.geomspace(0.35, 1.6, 200):  # focal length / long side: 110 to 35 deg
        f = k * max(w, h)
        B = G / np.array([[f], [f], [1.0]])
        a, b, c = B[:, 0] @ B[:, 0], B[:, 1] @ B[:, 1], B[:, 0] @ B[:, 1]
        miss = ((a - b) ** 2 + (2 * c) ** 2) / (a + b) ** 2
        cost = miss / 0.01 ** 2 + (np.log(k / 0.70) / 0.2) ** 2
        if best is None or cost < best[0]:
            best = (cost, B)
    B = best[1]
    B = B * 2 / (np.linalg.norm(B[:, 0]) + np.linalg.norm(B[:, 1]))
    if B[2, 2] < 0:  # the table is in front of the camera
        B = -B
    # nearest true rotation to the two measured axes
    U, _, Vt = np.linalg.svd(np.column_stack([B[:, 0], B[:, 1], np.cross(B[:, 0], B[:, 1])]))
    return -(U @ Vt).T @ B[:, 2]


def correct_height(xy, cam):
    """Table meters read off the flattened photo -> where the balls really are.

    Each reading is where the line from the camera through the ball's center
    meets the cloth; step back along that line to one ball radius up."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    if not cam[2] > 0.3:  # nonsense camera (bad pockets): leave the readings alone
        return xy
    return xy + (cam[:2] - xy) * BALL_R / cam[2]
