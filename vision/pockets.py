"""Six pocket keypoints <-> table homography.

Keypoints are the playing-surface corners at each corner pocket (where the two
cushion-nose lines would meet) and the middle of each side pocket's gap on the
cushion-nose line. Those are exact table coordinates, so the warp needs no
cushion-width guess.

The table looks the same rotated 180°, so keypoints are named by where they
sit in the image, never by which end of the table they're at:
  K0..K3  corners, clockwise in the image, starting at the one nearest the
          image's top-left (smallest x + y)
  K4, K5  side pockets, K4 the one with the smaller x + y
"""

from __future__ import annotations

import cv2
import numpy as np

from geometry import TABLE_L, TABLE_W, WARP_H, WARP_W, table_to_px

# table coordinates (m) of the six keypoints, in no particular order
TABLE_CORNERS = [(0.0, 0.0), (TABLE_W, 0.0), (TABLE_W, TABLE_L), (0.0, TABLE_L)]
TABLE_SIDES = [(0.0, TABLE_L / 2), (TABLE_W, TABLE_L / 2)]


def _clockwise_from_top_left(pts):
    pts = np.asarray(pts, float)
    c = pts.mean(0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])  # image coords: increasing = clockwise
    pts = pts[np.argsort(ang)]
    return np.roll(pts, -int(np.argmin(pts.sum(1))), axis=0)


def order_keypoints(corners_img, sides_img):
    """Image-space corners (4) and side pockets (2), any order -> (6, 2) in K0..K5 order."""
    k = _clockwise_from_top_left(corners_img)
    s = np.asarray(sides_img, float)
    s = s[np.argsort(s.sum(1))]
    return np.vstack([k, s])


def homography_from_keypoints(kp, flip=False):
    """K0..K5 in photo pixels -> 3x3 homography from photo to the warped table image
    (WARP_W x WARP_H, foot rail at the top).

    Works out which corner is which from the side pockets: the two edges with a
    side pocket on them are the long sides. That leaves the 180° ambiguity,
    which `flip` picks (it doesn't matter downstream, see project notes)."""
    kp = np.asarray(kp, float)
    corners, sides = kp[:4], kp[4:]
    # long edge = the edge whose midpoint is closest to a side pocket
    mids = np.array([(corners[i] + corners[(i + 1) % 4]) / 2 for i in range(4)])
    d = np.array([np.linalg.norm(sides - m, axis=1).min() for m in mids])
    i = int(np.argmin(d[:2]))  # edge 0 or 1; edge i+2 is the other long edge
    if flip:
        i += 2
    c = [corners[(i + j) % 4] for j in range(4)]
    # warp image, clockwise from top-right: (W,L) (W,0) (0,0) (0,L); edge 0 is the right long side
    dst_tab = [(TABLE_W, TABLE_L), (TABLE_W, 0.0), (0.0, 0.0), (0.0, TABLE_L)]
    e0_mid = (c[0] + c[1]) / 2
    s_right = sides[np.argmin(np.linalg.norm(sides - e0_mid, axis=1))]
    s_left = sides[np.argmax(np.linalg.norm(sides - e0_mid, axis=1))]
    src = np.float32(c + [s_right, s_left])
    dst = np.float32([table_to_px(*p) for p in dst_tab + [(TABLE_W, TABLE_L / 2), (0.0, TABLE_L / 2)]])
    H, _ = cv2.findHomography(src, dst, 0)
    return H


def warp_with_keypoints(img, kp, flip=False):
    H = homography_from_keypoints(kp, flip)
    return cv2.warpPerspective(img, H, (WARP_W, WARP_H), flags=cv2.INTER_LINEAR), H
