"""Test the trained YOLO models on fresh pooltool renders of held-out layouts.

Two steps, because pooltool lives in the root env and ultralytics in this one:

  # 1. render a test set from shard 0 (never used for training data), root env
  cd .. && uv run --with opencv-python-headless python vision/eval3d.py render --n 300 --out vision/out/test3d

  # 2. score the models, vision env
  uv run python eval3d.py score out/test3d --pockets out/runs/pockets/weights/best.pt \
      [--balls out/runs/balls/weights/best.pt] [--debug out/test3d_debug]

What it reports:
  pockets  keypoint error in photo px, and what that does to the flattened
           table: error in mm of table-plane points mapped with the predicted
           warp (pocket error alone, no ball detector involved)
  balls    matched against the true layout in table meters, both with the
           predicted pockets (the real pipeline) and with the true pockets
           (detector alone): recall, extra detections, group accuracy
           (cue / 8 / solid / stripe), position error in mm, and the share of
           photos where every ball is found with the right group.

The table looks the same turned 180°, and the pipeline doesn't know the break
end, so each photo is scored in whichever of the two orientations fits better.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geometry import BALL_R, TABLE_L, TABLE_W  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GROUP = {"cue": "cue", "8": "eight", **{str(i): "solid" for i in range(1, 8)}, **{str(i): "stripe" for i in range(9, 16)}}
GRID = [(x, y) for x in np.linspace(0, TABLE_W, 5) for y in np.linspace(0, TABLE_L, 9)]


# ---------- step 1: render (root env) ----------

def cmd_render(a):
    import glob

    import cv2
    import pandas as pd
    import pooltool as pt

    from pockets import TABLE_CORNERS, TABLE_SIDES, order_keypoints
    from render3d import IDS, FrameStepper, overhead_camera, project, render, system_from_row

    shards = sorted(glob.glob(str(ROOT / "data/breaks_100k/*.parquet")))
    df = pd.read_parquet(shards[0]).sample(n=a.n, random_state=a.seed)  # shard 0: held out of training
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1000 + a.seed)  # not the training seeds
    table = pt.Table.from_game_type(pt.GameType.EIGHTBALL)
    stepper = FrameStepper()
    truth = []
    for k, (_, row) in enumerate(df.iterrows()):
        photo = render(system_from_row(row, table), stepper, overhead_camera(rng), rng, (1600, 1000))
        kp = order_keypoints(project([(x, y, 0.0) for x, y in TABLE_CORNERS], (1600, 1000)),
                             project([(x, y, 0.0) for x, y in TABLE_SIDES], (1600, 1000)))
        on = [b for b in IDS if row[f"b{b}_status"] == 0]
        name = f"{k:05d}.jpg"
        cv2.imwrite(str(out / "images" / name), photo, [cv2.IMWRITE_JPEG_QUALITY, 90])
        truth.append({
            "image": name,
            "kp": kp.tolist(),
            "grid_px": project([(x, y, 0.0) for x, y in GRID], (1600, 1000)).tolist(),
            "balls": {b: [float(row[f"b{b}_x"]), float(row[f"b{b}_y"])] for b in on},
        })
        if (k + 1) % 50 == 0:
            print(f"{k + 1}/{a.n}", flush=True)
    (out / "truth.json").write_text(json.dumps({"grid": GRID, "items": truth}))
    print(f"done -> {out}")


# ---------- step 2: score (vision env) ----------

def rot(xy):
    xy = np.asarray(xy, float).reshape(-1, 2)
    return np.column_stack([TABLE_W - xy[:, 0], TABLE_L - xy[:, 1]])


def warp_points(H, px):
    import cv2
    from geometry import px_to_table
    uv = cv2.perspectiveTransform(np.asarray(px, np.float32)[None], H)[0]
    return np.array([px_to_table(u, v) for u, v in uv])


def match(pred_xy, pred_grp, true_ids, true_xy, max_d):
    """Hungarian match by distance (m). Returns list of (pred_i, true_i, dist)."""
    from scipy.optimize import linear_sum_assignment
    if len(pred_xy) == 0 or len(true_xy) == 0:
        return []
    d = np.linalg.norm(pred_xy[:, None] - true_xy[None], axis=2)
    r, c = linear_sum_assignment(d)
    return [(i, j, d[i, j]) for i, j in zip(r, c) if d[i, j] <= max_d]


def score_balls(pred, true_ids, true_xy, max_d):
    """pred: list of (x, y, group). Picks the better 180° orientation."""
    pxy = np.array([[p[0], p[1]] for p in pred]).reshape(-1, 2)
    best = None
    for flip in (False, True):
        q = rot(pxy) if flip else pxy
        m = match(q, None, true_ids, true_xy, max_d)
        key = (len(m), -sum(x[2] for x in m))
        if best is None or key > best[0]:
            best = (key, m)
    m = best[1]
    correct_grp = sum(pred[i][2] == GROUP[true_ids[j]] for i, j, _ in m)
    return {"n_true": len(true_ids), "n_pred": len(pred), "matched": len(m), "grp_ok": correct_grp,
            "err_mm": [d * 1000 for _, _, d in m],
            "perfect": len(m) == len(true_ids) == len(pred) and correct_grp == len(m)}


def cmd_score(a):
    import cv2

    from ball_height import camera_position, correct_height
    from dots import align
    from pipeline import find_dots_yolo, find_pockets_yolo
    from pockets import homography_from_keypoints
    from geometry import WARP_H, WARP_W, px_to_table

    d = Path(a.test)
    meta = json.loads((d / "truth.json").read_text())
    items = meta["items"][: a.limit] if a.limit else meta["items"]
    grid = np.array(meta["grid"])
    if a.debug:
        Path(a.debug).mkdir(parents=True, exist_ok=True)

    kp_err, warp_err, dots_used, fails = [], [], [], 0
    res = {"pred": [], "true": []}
    for it in items:
        img = cv2.imread(str(d / "images" / it["image"]))
        tkp = np.array(it["kp"])
        try:
            pkp = find_pockets_yolo(img, a.pockets)
        except RuntimeError:
            fails += 1
            continue
        kp_err.append(np.linalg.norm(pkp - tkp, axis=1))
        size = img.shape[1::-1]
        Hp, cam, used = align(pkp, find_dots_yolo(img, a.dots) if a.dots else [], size)
        dots_used.append(used)
        g = warp_points(Hp, it["grid_px"])
        e = min(np.linalg.norm(g - grid, axis=1).max(), np.linalg.norm(rot(g) - grid, axis=1).max())
        warp_err.append(e * 1000)

        if a.balls:
            ids = list(it["balls"])
            txy = np.array([it["balls"][b] for b in ids]).reshape(-1, 2)
            for key, H in (("pred", Hp), ("true", homography_from_keypoints(tkp))):
                warp = cv2.warpPerspective(img, H, (WARP_W, WARP_H), flags=cv2.INTER_LINEAR)
                dets, _ = detect_yolo_groups(warp, a.balls, a.conf)
                spots = np.array([px_to_table(x, y) for x, y, _ in dets]).reshape(-1, 2)
                if not a.no_height:
                    known = key == "pred" and cam is not None
                    spots = correct_height(spots, cam if known else camera_position(H, size))
                pred = [(*xy, grp) for xy, (_, _, grp) in zip(spots, dets)]
                s = score_balls(pred, ids, txy, a.max_mm / 1000)
                s["image"] = it["image"]
                res[key].append(s)
                if a.debug and key == "pred" and not s["perfect"]:
                    dbg = warp.copy()
                    for x, y, grp in dets:
                        cv2.circle(dbg, (int(x), int(y)), 14, (0, 0, 255), 2)
                        cv2.putText(dbg, grp[:2], (int(x) - 8, int(y) - 18), 0, 0.5, (0, 0, 255), 1)
                    cv2.imwrite(str(Path(a.debug) / it["image"]), dbg)

    kp_err = np.array(kp_err)
    warp_err = np.array(warp_err)
    print(f"\n== pocket finder ({len(items)} test photos, {fails} with no table found) ==")
    print(f"keypoint error px      median {np.median(kp_err):.2f}  p90 {np.percentile(kp_err, 90):.2f}  max {kp_err.max():.2f}")
    print(f"warp error mm (worst table point per photo)  median {np.median(warp_err):.1f}  "
          f"p90 {np.percentile(warp_err, 90):.1f}  max {warp_err.max():.1f}")
    if a.dots:
        print(f"photos where the rail dots were used: {sum(u > 0 for u in dots_used)}/{len(dots_used)}")
    print(f"photos with warp error > 10 mm: {(warp_err > 10).sum()}")

    for key, label in (("pred", "predicted pockets (full pipeline)"), ("true", "true pockets (detector alone)")):
        r = res[key]
        if not r:
            continue
        nt = sum(x["n_true"] for x in r)
        npd = sum(x["n_pred"] for x in r)
        nm = sum(x["matched"] for x in r)
        ng = sum(x["grp_ok"] for x in r)
        err = np.concatenate([x["err_mm"] for x in r if x["err_mm"]])
        print(f"\n== balls, {label} ==")
        print(f"recall {nm / nt:.4f}  ({nt - nm} of {nt} balls missed)   extra detections {npd - nm}")
        print(f"group correct among matched {ng / nm:.4f}  ({nm - ng} wrong)")
        print(f"position error mm vs true layout  median {np.median(err):.1f}  p90 {np.percentile(err, 90):.1f}  max {err.max():.1f}")
        print(f"photos fully right (every ball found, right group, no extras) {sum(x['perfect'] for x in r)}/{len(r)}")
    if a.json:
        Path(a.json).write_text(json.dumps({"kp_err": kp_err.tolist(), "warp_err": warp_err.tolist(), **res}))


def detect_yolo_groups(warp, weights, conf):
    from pipeline import _YOLO, drop_doubles
    from ultralytics import YOLO
    if weights not in _YOLO:
        _YOLO[weights] = YOLO(weights)
    m = _YOLO[weights]
    r = m.predict(warp, imgsz=640, conf=conf, verbose=False)[0]
    xywh = r.boxes.xywh.cpu().numpy()
    cls = r.boxes.cls.cpu().numpy().astype(int)
    keep = drop_doubles(xywh[:, :2], r.boxes.conf.cpu().numpy())
    return [(float(xywh[i, 0]), float(xywh[i, 1]), m.names[cls[i]]) for i in keep], None


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render")
    r.add_argument("--n", type=int, default=300)
    r.add_argument("--out", default="vision/out/test3d")
    r.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("test")
    s.add_argument("--pockets", required=True)
    s.add_argument("--balls")
    s.add_argument("--dots", help="rail sight detector weights: align with pockets plus sights")
    s.add_argument("--conf", type=float, default=0.25)
    s.add_argument("--max-mm", type=float, default=BALL_R * 1000, help="farther than this = not a match")
    s.add_argument("--limit", type=int)
    s.add_argument("--debug", help="folder for flattened tables of photos that weren't fully right")
    s.add_argument("--no-height", action="store_true", help="skip the ball-height correction, to compare")
    s.add_argument("--json")
    a = ap.parse_args()
    cmd_render(a) if a.cmd == "render" else cmd_score(a)


if __name__ == "__main__":
    main()
