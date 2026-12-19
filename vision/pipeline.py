"""Top-down pool table photo -> ball positions in the break dataset's format.

Classical-CV baseline (no training needed), three stages:
  1. find_table: segment the cloth, fit the 4 outer cushion corners, and warp
     to a portrait image of the playing surface (cushion width cropped off).
  2. detect_balls: circles of the known ball radius that are not cloth.
  3. classify: cue / 8 / solid / stripe from white and black pixel fractions,
     then the number from the ball's color (Hungarian assignment per group).

Every stage can later be swapped for a learned model (see README.md) without
changing the output format.

  uv run python pipeline.py photo.jpg [--corners x1,y1,...] [--flip] [--debug out.jpg]
"""

from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from ball_height import camera_position, correct_height
from balls_ref import BALL_RGB
from dots import align
from geometry import (BALL_R, BALL_R_PX, SOLIDS, STRIPES, TABLE_L, TABLE_W, WARP_H, WARP_W,
                      px_to_table, table_to_px, to_row)

CUSHION = 0.05  # m, cloth-covered cushion top between the felt edge we see and the playing surface


# ---------- 1. table ----------

def cloth_mask(img, ref_hsv=None):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if ref_hsv is None:
        h, w = img.shape[:2]
        c = hsv[h // 3: 2 * h // 3, w // 3: 2 * w // 3].reshape(-1, 3)
        ref_hsv = np.median(c, axis=0)
    dh = np.abs(hsv[..., 0].astype(int) - int(ref_hsv[0]))
    dh = np.minimum(dh, 180 - dh)
    m = (dh < 12) & (hsv[..., 1] > max(40, ref_hsv[1] * 0.45)) & (hsv[..., 2] > ref_hsv[2] * 0.35)
    return m.astype(np.uint8) * 255, ref_hsv


def order_corners(pts):
    """-> [tl, tr, br, bl] in image order."""
    pts = np.asarray(pts, np.float32)
    c = pts.mean(0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]  # clockwise in image coords, starting near -pi (left)
    i = np.argmin(pts.sum(1))
    return np.roll(pts, -i, axis=0)


def find_corners(img):
    mask, ref = cloth_mask(img)
    k = np.ones((15, 15), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        raise RuntimeError("no cloth found")
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea)).reshape(-1, 2).astype(float)
    peri = cv2.arcLength(hull.astype(np.float32).reshape(-1, 1, 2), True)
    rough = None
    for eps in np.linspace(0.005, 0.08, 40):
        approx = cv2.approxPolyDP(hull.astype(np.float32).reshape(-1, 1, 2), eps * peri, True)
        if len(approx) == 4:
            rough = order_corners(approx.reshape(4, 2))
            break
    if rough is None:
        rough = order_corners(cv2.boxPoints(cv2.minAreaRect(hull.astype(np.float32))))
    return refine_corners(hull, rough), ref


def _dense(poly, step=2.0):
    pts = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        n = max(1, int(np.linalg.norm(b - a) / step))
        pts.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    return np.vstack(pts)


def refine_corners(hull, rough):
    """Corner pockets chamfer the cloth's corners, so a 4-point polygon fit
    lands inside the true corners. Fit a line to the middle stretch of each
    side instead and intersect neighbours."""
    pts = _dense(hull)
    lines = []
    for a, b in zip(rough, np.roll(rough, -1, axis=0)):
        d = b - a
        L = np.linalg.norm(d)
        u = d / L
        nrm = np.array([-u[1], u[0]])
        t = (pts - a) @ u / L
        off = np.abs((pts - a) @ nrm)
        sel = pts[(t > 0.15) & (t < 0.85) & (off < 0.03 * L)]
        if len(sel) < 10:
            lines.append((a, u))
            continue
        vx, vy, x0, y0 = cv2.fitLine(sel.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
    corners = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        A = np.array([d1, -d2]).T
        s = np.linalg.solve(A, p2 - p1)
        corners.append(p1 + s[0] * d1)
    return np.float32(corners)


def warp_table(img, corners, flip=False, cushion=CUSHION):
    """Warp to the WARP_W x WARP_H table image (see geometry.py), long axis vertical.
    `corners` are the outer cushion (cloth) edge, any order."""
    tl, tr, br, bl = order_corners(corners)
    top, left = np.linalg.norm(tr - tl), np.linalg.norm(bl - tl)
    src = np.float32([tl, tr, br, bl])
    if top > left:  # landscape in the photo: rotate so long side is vertical
        src = np.float32([tr, br, bl, tl])
    if flip:
        src = np.roll(src, 2, axis=0)
    c = cushion
    dst = np.float32([table_to_px(*p) for p in [(-c, TABLE_L + c), (TABLE_W + c, TABLE_L + c), (TABLE_W + c, -c), (-c, -c)]])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (WARP_W, WARP_H), flags=cv2.INTER_LINEAR), M


# ---------- 2. balls ----------

def detect_balls(warp, ref_hsv):
    mask, _ = cloth_mask(warp, ref_hsv)
    notcloth = cv2.GaussianBlur(255 - mask, (5, 5), 0)
    r = BALL_R_PX
    circles = cv2.HoughCircles(notcloth, cv2.HOUGH_GRADIENT, dp=1, minDist=1.5 * r,
                               param1=100, param2=10, minRadius=int(0.8 * r), maxRadius=int(1.2 * r))
    out = []
    if circles is None:
        return out
    yy, xx = np.mgrid[:warp.shape[0], :warp.shape[1]]
    for x, y, _ in circles[0]:
        tx, ty = px_to_table(x, y)
        if not (0.6 * BALL_R < tx < TABLE_W - 0.6 * BALL_R and 0.6 * BALL_R < ty < TABLE_L - 0.6 * BALL_R):  # on the border
            continue
        disk = (xx - x) ** 2 + (yy - y) ** 2 <= (0.8 * r) ** 2
        frac = (mask[disk] == 0).mean()
        if frac > 0.55:
            out.append((float(x), float(y), float(frac)))
    # non-max suppression by notcloth fraction
    out.sort(key=lambda t: -t[2])
    keep = []
    for c in out:
        if all((c[0] - k[0]) ** 2 + (c[1] - k[1]) ** 2 > (1.6 * r) ** 2 for k in keep):
            keep.append(c)
    return keep[:16 + 4]


# ---------- 3. classify ----------

def ball_stats(warp, x, y):
    r = BALL_R_PX * 0.8
    x0, y0 = int(x - r), int(y - r)
    patch = warp[max(0, y0): int(y + r) + 1, max(0, x0): int(x + r) + 1]
    yy, xx = np.mgrid[:patch.shape[0], :patch.shape[1]]
    disk = (xx + max(0, x0) - x) ** 2 + (yy + max(0, y0) - y) ** 2 <= r * r
    px = patch[disk]
    hsv = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    white = (hsv[:, 1] < 70) & (hsv[:, 2] > 150)
    black = hsv[:, 2] < 55
    colored = ~white & ~black
    lab = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    col = np.median(lab[colored], 0) if colored.sum() > 5 else np.median(lab, 0)
    return {"white": white.mean(), "black": black.mean(), "lab": col}


_REF_LAB = {k: cv2.cvtColor(np.uint8([[v[::-1]]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float) for k, v in BALL_RGB.items()}


def classify(stats):
    """stats: list of ball_stats -> list of ball ids (None = unassigned)."""
    n = len(stats)
    ids = [None] * n
    white = np.array([s["white"] for s in stats])
    black = np.array([s["black"] for s in stats])
    taken = set()
    if n:
        i = int(np.argmax(white))
        if white[i] > 0.6:
            ids[i] = "cue"
            taken.add(i)
        b = np.where(np.isin(np.arange(n), list(taken)), -1, black)
        j = int(np.argmax(b))
        if b[j] > 0.35:
            ids[j] = "8"
            taken.add(j)
    rest = [i for i in range(n) if i not in taken]
    stripes = [i for i in rest if white[i] > 0.22]
    solids = [i for i in rest if white[i] <= 0.22]
    for group, members in [(SOLIDS, solids), (STRIPES, stripes)]:
        if not members:
            continue
        cost = np.array([[np.linalg.norm(stats[i]["lab"] - _REF_LAB[g]) for g in group] for i in members])
        rows, cols = linear_sum_assignment(cost)
        for r_, c_ in zip(rows, cols):
            ids[members[r_]] = group[c_]
        # members beyond 7 stay None
    return ids


# ---------- driver ----------

_YOLO = {}


def drop_doubles(xy, conf, min_dist=1.2 * BALL_R_PX):
    """Indices to keep, most confident first, when one ball was detected twice
    (as a solid and a stripe, say). Two real balls can't be closer than two
    radii, so anything within 1.2 of a surer detection is the same ball."""
    keep = []
    for i in np.argsort(-np.asarray(conf)):
        if all(np.hypot(*(xy[i] - xy[k])) > min_dist for k in keep):
            keep.append(int(i))
    return keep


def detect_yolo(warp, weights, conf=0.25, imgsz=640):
    """YOLO detections (classes cue / eight / solid / stripe) -> (dets, ids).

    The detector doesn't name numbers, so solids get ids 1..7 and stripes
    9..15 in confidence order; which solid is "the 3" is arbitrary. Boxes past
    the group's size (two cue balls, an 8th solid) stay unassigned. One ball
    detected twice keeps only its most confident box."""
    from ultralytics import YOLO  # only needed with --weights
    if weights not in _YOLO:
        _YOLO[weights] = YOLO(weights)
    model = _YOLO[weights]
    r = model.predict(warp, imgsz=imgsz, conf=conf, verbose=False)[0]
    boxes = r.boxes
    xywh = boxes.xywh.cpu().numpy()
    order = drop_doubles(xywh[:, :2], boxes.conf.cpu().numpy())
    cls = boxes.cls.cpu().numpy().astype(int)
    cf = boxes.conf.cpu().numpy()
    free = {"cue": ["cue"], "eight": ["8"], "solid": list(SOLIDS), "stripe": list(STRIPES)}
    dets, ids = [], []
    for i in order:
        slots = free[model.names[cls[i]]]
        dets.append((float(xywh[i, 0]), float(xywh[i, 1]), float(cf[i])))
        ids.append(slots.pop(0) if slots else None)
    return dets, ids


def find_pockets_yolo(img, weights, imgsz=640):
    """6 pocket keypoints (K0..K5, see pockets.py) from the YOLO-pose table finder."""
    from ultralytics import YOLO
    if weights not in _YOLO:
        _YOLO[weights] = YOLO(weights)
    r = _YOLO[weights].predict(img, imgsz=imgsz, verbose=False)[0]
    if r.keypoints is None or len(r.boxes) == 0:
        raise RuntimeError("table finder found no table")
    best = int(r.boxes.conf.argmax())
    return r.keypoints.xy[best].cpu().numpy()


def find_dots_yolo(img, weights, conf=0.25, imgsz=1280):
    """Centers of the rail sights in the photo, (n, 2) px. They're only a few
    pixels wide, hence the larger imgsz."""
    from ultralytics import YOLO
    if weights not in _YOLO:
        _YOLO[weights] = YOLO(weights)
    r = _YOLO[weights].predict(img, imgsz=imgsz, conf=conf, verbose=False)[0]
    return r.boxes.xywh.cpu().numpy()[:, :2].astype(float)


def run(img, corners=None, flip=False, weights=None, pocket_weights=None, dot_weights=None):
    size = (img.shape[1], img.shape[0])
    cam, dots_used = None, 0
    if pocket_weights:
        kp = find_pockets_yolo(img, pocket_weights)
        dots = find_dots_yolo(img, dot_weights) if dot_weights else []
        M, cam, dots_used = align(kp, dots, size, flip)  # pockets alone if there are too few dots
        warp = cv2.warpPerspective(img, M, (WARP_W, WARP_H), flags=cv2.INTER_LINEAR)
        corners = kp
    else:
        if corners is None:
            corners, _ = find_corners(img)
        warp, M = warp_table(img, corners, flip)
    if weights:
        dets, ids = detect_yolo(warp, weights)
    else:
        _, ref = cloth_mask(warp)  # re-estimate cloth color on the warped surface
        dets = detect_balls(warp, ref)
        ids = classify([ball_stats(warp, x, y) for x, y, _ in dets])
    if cam is None:
        cam = camera_position(M, size)
    spots = correct_height([px_to_table(x, y) for x, y, _ in dets], cam)
    balls, extra = {}, []
    for xy, bid in zip(map(tuple, spots.tolist()), ids):
        if bid is None:
            extra.append(xy)
        else:
            balls[bid] = xy
    return {"balls": balls, "unassigned": extra, "corners": np.asarray(corners).tolist(),
            "row": to_row(balls), "dots_used": dots_used, "warp": warp, "dets": list(zip(dets, ids))}


def draw_debug(res):
    img = res["warp"].copy()
    r = int(BALL_R_PX)
    for (x, y, _), bid in res["dets"]:
        cv2.circle(img, (int(x), int(y)), r, (0, 255, 255), 1)
        cv2.putText(img, bid or "?", (int(x) - 8, int(y) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
        cv2.putText(img, bid or "?", (int(x) - 8, int(y) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--corners", help="8 comma-separated numbers: outer cushion corners in the photo")
    ap.add_argument("--flip", action="store_true", help="rotate 180 deg (if head/foot came out swapped)")
    ap.add_argument("--debug", help="write the warped table with labels here")
    ap.add_argument("--weights", help="YOLO ball detector weights; default is the classical detector")
    ap.add_argument("--pocket-weights", help="YOLO-pose table finder weights; default is cloth segmentation")
    ap.add_argument("--dot-weights", help="YOLO rail sight detector weights; sharpens the --pocket-weights alignment")
    args = ap.parse_args()
    if args.dot_weights and not args.pocket_weights:
        ap.error("--dot-weights needs --pocket-weights")
    img = cv2.imread(args.image)
    corners = None if not args.corners else np.array([float(v) for v in args.corners.split(",")]).reshape(4, 2)
    res = run(img, corners, args.flip, args.weights, args.pocket_weights, args.dot_weights)
    if args.debug:
        cv2.imwrite(args.debug, draw_debug(res))
    print(json.dumps({"balls": res["balls"], "unassigned": res["unassigned"], "dots_used": res["dots_used"], "row": res["row"]}, indent=1))


if __name__ == "__main__":
    main()
