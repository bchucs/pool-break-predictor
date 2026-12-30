"""Real training photos from the pix2pockets dataset (CC BY 4.0).

Schiøtt, Petersen and Papadopoulos, "pix2pockets: Shot Suggestions in 8-Ball
Pool from a Single Image in the Wild", SCIA 2025, https://arxiv.org/abs/2504.12045.
Data: 8-Ball-Pool-3.zip from https://github.com/viktorseba/pix2pockets
(Roboflow project bachelorthesis/8-ball-pool-l530o, version 3). Mostly
tournament broadcast frames, 247 labelled images.

They label balls (Black, Cue, Solid, Striped) and the rail sights (Dot), but
not the pockets. The sights sit at known places (a quarter of the width and an
eighth of the length apart), so we fit the camera to them and project the six
pocket keypoints from that fit. Every fit is then checked by eye on a contact
sheet; `--fix` takes hand-read pockets for the ones that are off.

  # 1. fit pockets and draw contact sheets for checking
  uv run python pix2pockets_data.py fit out/pix2pockets/raw/8-Ball-Pool-3 --out out/pix2pockets
  # 2. after checking: write YOLO sets (pockets/, dots/, balls/) in our format
  uv run python pix2pockets_data.py build out/pix2pockets --out out/pix2pockets/data

Tables in the dataset are 7 and 9 ft. Everything here is in table proportions,
so the size doesn't matter for pockets or sights. On the flattened table a
9 ft table's balls come out smaller (about 22 instead of 28 px); the boxes are
sized from each photo's own labels, not the 7 ft ball size.

Validation is whole events, not random photos (VAL_EVENTS below): frames from one
event share the table, camera and room, so they are near twins even across matches.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dots import LAYOUT, LAYOUT_SD, SIX3, _project, sight_points  # noqa: E402
from geometry import TABLE_L, TABLE_W, WARP_H, WARP_W  # noqa: E402
from pockets import homography_from_keypoints, order_keypoints  # noqa: E402

SD = np.array([LAYOUT_SD[0], LAYOUT_SD[1], 0.002, 0.002])

# their class ids -> ours
THEIR = {0: "eight", 1: "cue", 2: "dot", 3: "solid", 4: "stripe"}
# Photo numbers held out for validation, sorted by eye from scoreboards, tables and rooms.
# The rest is the Predator World 8-Ball Championship and one APA event in a carpeted ballroom.
VAL_EVENTS = {
    "APA, Triple Threat v Regulators": [3, 4, 5, 6, 7, 87],
    "APA, green table from above on a plain floor": [59, 60, 62, 63, 64, 65, 66, 67, 68, 70, 71],
    "APA 8-Ball Classic, Cockrum v Burgess": [189, 190, 191, 192, 193, 194],
    "US Open 2023": [72, 73, 76, 77, 79, 80, 81, 82, 83, 84],
    "Kozoom, Szewczyk v Filler": [100, 101, 102, 103],
}
VAL = {str(i) for ids in VAL_EVENTS.values() for i in ids}
BALL_CLASSES = ["cue", "eight", "solid", "stripe"]  # same order as render3d_data.py


def read_labels(path):
    out = []
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if len(p) == 5:  # one line in the set is a polygon; skip it
            out.append((THEIR[int(p[0])], *map(float, p[1:])))
    return out


# ---------- pockets from the sights ----------

def _lines(pts, tol, n=4, rng=None):
    """Up to n lines through the points, most points first (sequential RANSAC)."""
    rng = rng or np.random.default_rng(0)
    left, lines = np.arange(len(pts)), []
    for _ in range(n):
        if len(left) < 2:
            break
        best = None
        for _ in range(400):
            i, j = rng.choice(left, 2, replace=False)
            d = pts[j] - pts[i]
            nrm = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
            inl = left[np.abs((pts[left] - pts[i]) @ nrm) < tol]
            if best is None or len(inl) > len(best):
                best = inl
        if len(best) < 2:
            break
        c = pts[best].mean(0)
        _, _, vt = np.linalg.svd(pts[best] - c)
        lines.append((c, vt[0], best))
        left = np.setdiff1d(left, best)
    return lines


def _meet(a, b):
    (p, u, _), (q, v, _) = a, b
    m = np.array([u, -v]).T
    if abs(np.linalg.det(m)) < 1e-6:
        return None
    s = np.linalg.solve(m, q - p)
    return p + s[0] * u


def _first_quads(dots, size):
    """Candidate quadrilaterals of the sight rectangle, from four fitted lines."""
    lines = _lines(dots, tol=0.006 * max(size))
    if len(lines) < 4:
        return []
    c = dots.mean(0)
    out = []
    for a, b, cc, d in ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)):  # (a, b) and (cc, d) opposite
        corners = [_meet(lines[a], lines[cc]), _meet(lines[cc], lines[b]), _meet(lines[b], lines[d]), _meet(lines[d], lines[a])]
        if any(k is None for k in corners):
            continue
        q = np.array(corners)
        if cv2.pointPolygonTest(q.astype(np.float32), tuple(map(float, c)), False) > 0 and np.ptp(q, 0).max() < 4 * max(size):
            out.append(q)
    return out


def fit_table(dots, size):
    """Sight centers (n, 2) px, photo (w, h) -> dict with camera, layout,
    the six pocket points in SIX order, and how well the sights fit; or None."""
    dots = np.asarray(dots, float).reshape(-1, 2)
    if len(dots) < 8:
        return None
    s = max(size) / 1600
    best = None
    for quad in _first_quads(dots, size):
        for turn in range(8):  # which corner is which, either way round; half of these put the camera under the cloth
            o = LAYOUT[0]
            rect = np.array([(-o, -o), (TABLE_W + o, -o), (TABLE_W + o, TABLE_L + o), (-o, TABLE_L + o)])
            H, _ = cv2.findHomography(np.roll(quad if turn < 4 else quad[::-1], turn, 0), rect, 0)
            if H is None:
                continue
            flat = cv2.perspectiveTransform(dots[None], H)[0]
            sp = sight_points(LAYOUT)[:, :2]
            d = np.linalg.norm(flat[:, None] - sp[None], axis=2)
            i, j = linear_sum_assignment(d)
            ok = d[i, j] < 0.06
            if ok.sum() < 8:
                continue
            res = _refine(dots[i[ok]], j[ok], dots, size, s)
            if res is not None and res["cam_z"] > 0 and (best is None or (res["matched"], -res["miss_px"]) > (best["matched"], -best["miss_px"])):
                best = res
    return best


def _refine(det, slot, all_dots, size, s):
    """Camera and sight layout from matched sights, then rematch all sights."""
    pts3 = sight_points(LAYOUT)[slot]
    cam = None
    for k in np.linspace(0.4, 2.5, 25):  # broadcast lenses can be long
        f = k * max(size)
        K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]])
        ok, r, t = cv2.solvePnP(pts3, det, K, None, flags=cv2.SOLVEPNP_SQPNP)
        if ok:
            c = np.r_[np.log(k), r[:, 0], t[:, 0]]
            e = np.linalg.norm(_project(c, pts3, size) - det, axis=1).mean()
            if np.isfinite(e) and (cam is None or e < cam[0]):
                cam = (e, c)
    if cam is None:
        return None
    v = np.r_[cam[1], LAYOUT]
    for gate in (30, 15, 8):
        sp = _project(v[:7], sight_points(v[7:]), size)
        d = np.linalg.norm(sp[:, None] - all_dots[None], axis=2)
        i, j = linear_sum_assignment(np.minimum(d, 2 * gate * s))
        ok = d[i, j] < gate * s
        i, j = i[ok], j[ok]
        if len(i) < 8:
            return None

        def r(x):
            e = (_project(x[:7], sight_points(x[7:])[i], size) - all_dots[j]) / s
            n = np.linalg.norm(e, axis=1, keepdims=True) + 1e-9
            e = e * np.where(n > 2, np.sqrt(np.maximum(4 * n - 4, 0)) / n, 1)  # Huber
            # Seen straight down, sights alone can't tell a far camera with a long lens
            # from one just above the cloth with a very wide lens, which magnifies
            # the 3.5 cm sight height and shrinks the table. A weak prior on the
            # camera's height settles that flat direction; tilted views don't feel it.
            height = -(cv2.Rodrigues(x[1:4])[0].T @ x[4:7])[2]
            return np.r_[e.ravel(), (x[7:] - LAYOUT) / SD, np.log(max(abs(height), 1e-3) / 2.5) / 0.7]

        v = least_squares(r, v, x_scale="jac").x
    miss = np.linalg.norm(_project(v[:7], sight_points(v[7:])[i], size) - all_dots[j], axis=1)
    six = _project(v[:7], SIX3, size)
    cam_z = float(-(cv2.Rodrigues(v[1:4])[0].T @ v[4:7])[2])
    return {"cam_z": cam_z, "cam": v[:7].tolist(), "layout": v[7:].tolist(), "six": six.tolist(),
            "matched": int(len(i)), "dots": int(len(all_dots)), "miss_px": float(np.median(miss) / s)}


# ---------- step 1: fit and draw ----------

def draw(img, six, dots=()):
    """Pocket keypoints and the cushion lines between them, for checking by eye."""
    out = img.copy()
    t = max(2, max(img.shape[:2]) // 700)
    six = np.asarray(six, float)
    for a, b in ((0, 4), (4, 3), (3, 2), (2, 5), (5, 1), (1, 0)):  # SIX order: corners 0..3, sides 4 (x=0), 5 (x=W)
        cv2.line(out, tuple(np.round(six[a]).astype(int)), tuple(np.round(six[b]).astype(int)), (0, 255, 255), t, cv2.LINE_AA)
    for p in six:
        cv2.circle(out, tuple(np.round(p).astype(int)), 4 * t, (0, 0, 255), t, cv2.LINE_AA)
    for p in dots:
        cv2.circle(out, tuple(np.round(p).astype(int)), 2 * t, (0, 255, 0), -1)
    return out


def cmd_fit(a):
    src, out = Path(a.src), Path(a.out)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    fits, tiles = {}, []
    names = sorted(p.name for p in (src / "train/images").glob("*.jpg"))
    for k, name in enumerate(names):
        img = cv2.imread(str(src / "train/images" / name))
        h, w = img.shape[:2]
        lab = read_labels((src / "train/labels" / name).with_suffix(".txt"))
        dots = np.array([(x * w, y * h) for c, x, y, _, _ in lab if c == "dot"]).reshape(-1, 2)
        res = fit_table(dots, (w, h))
        fits[name] = res
        tile = draw(img, res["six"], dots) if res else img.copy()
        tile = cv2.resize(tile, (960, int(960 * h / w)))
        tag = f"{k} " + (f"{res['matched']}/{res['dots']} sights, {res['miss_px']:.1f}px" if res else "NO FIT")
        cv2.putText(tile, tag, (10, 40), 0, 1.1, (0, 0, 0), 6)
        cv2.putText(tile, tag, (10, 40), 0, 1.1, (255, 255, 255), 2)
        tiles.append(cv2.copyMakeBorder(cv2.resize(tile, (960, 540)), 3, 3, 3, 3, 0))
    for i in range(0, len(tiles), 9):
        t = tiles[i:i + 9] + [np.zeros_like(tiles[0])] * (9 - len(tiles[i:i + 9]))
        cv2.imwrite(str(out / "sheets" / f"sheet_{i // 9:02d}.jpg"), np.vstack([np.hstack(t[r:r + 3]) for r in (0, 3, 6)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    (out / "fits.json").write_text(json.dumps({"names": names, "fits": fits}, indent=0))
    ok = [f for f in fits.values() if f]
    print(f"{len(ok)}/{len(names)} fitted; median sight miss {np.median([f['miss_px'] for f in ok]):.2f} px (per 1600 px)")


# ---------- step 2: write YOLO sets ----------

def cmd_build(a):
    """Uses fits.json, overridden by fixes.json ({name: six points or null to drop})."""
    root, out = Path(a.root), Path(a.out)
    src = root / "raw/8-Ball-Pool-3"
    meta = json.loads((root / "fits.json").read_text())
    fixes = json.loads((root / "fixes.json").read_text()) if (root / "fixes.json").exists() else {}
    for kind in ("pockets", "dots", "balls"):
        for d in ("images", "labels"):
            for split in ("train", "val"):
                (out / kind / d / split).mkdir(parents=True, exist_ok=True)
                for old in (out / kind / d / split).glob("p2p_*"):  # so no photo stays behind in the other split
                    old.unlink()
    kept, dropped = {"train": 0, "val": 0}, 0
    sizes = []
    for name in meta["names"]:
        six = fixes[name] if name in fixes else (meta["fits"][name] or {}).get("six")
        if six is None:
            dropped += 1
            continue
        img = cv2.imread(str(src / "train/images" / name))
        h, w = img.shape[:2]
        lab = read_labels((src / "train/labels" / name).with_suffix(".txt"))
        six = np.asarray(six, float)
        kp = order_keypoints(six[:4], six[4:])
        stem = Path(name).stem.split("_png")[0]
        split = "val" if stem in VAL else "train"
        # pockets: same format as render3d_data.py
        vis = ((kp[:, 0] >= 0) & (kp[:, 0] < w) & (kp[:, 1] >= 0) & (kp[:, 1] < h)).astype(int) * 2
        pad = 0.03 * w
        x0, y0 = np.clip(kp.min(0) - pad, 0, [w, h])
        x1, y1 = np.clip(kp.max(0) + pad, 0, [w, h])
        kps = " ".join(f"{x / w:.6f} {y / h:.6f} {v}" for (x, y), v in zip(kp, vis))
        cv2.imwrite(str(out / f"pockets/images/{split}" / f"p2p_{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (out / f"pockets/labels/{split}" / f"p2p_{stem}.txt").write_text(
            f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f} {kps}\n")
        # dots: their boxes, class 0
        (out / f"dots/images/{split}" / f"p2p_{stem}.jpg").unlink(missing_ok=True)
        (out / f"dots/images/{split}" / f"p2p_{stem}.jpg").hardlink_to(out / f"pockets/images/{split}" / f"p2p_{stem}.jpg")
        (out / f"dots/labels/{split}" / f"p2p_{stem}.txt").write_text(
            "".join(f"0 {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}\n" for c, x, y, bw, bh in lab if c == "dot"))
        # balls: flatten like the pipeline, move each box center with it, size boxes from their own boxes
        H = homography_from_keypoints(kp)
        warp = cv2.warpPerspective(img, H, (WARP_W, WARP_H), flags=cv2.INTER_LINEAR)
        lines = []
        for c, x, y, bw, bh in lab:
            if c == "dot":
                continue
            px = np.array([[x * w, y * h], [(x - bw / 2) * w, y * h], [(x + bw / 2) * w, y * h]], np.float32)
            u = cv2.perspectiveTransform(px[None], H)[0]
            r = max(np.linalg.norm(u[2] - u[1]) / 2, 4.0)  # their box width, flattened, as the ball's size
            sizes.append(r)
            if 0 <= u[0, 0] < WARP_W and 0 <= u[0, 1] < WARP_H:
                lines.append(f"{BALL_CLASSES.index(c)} {u[0, 0] / WARP_W:.6f} {u[0, 1] / WARP_H:.6f} {2 * r / WARP_W:.6f} {2 * r / WARP_H:.6f}\n")
        cv2.imwrite(str(out / f"balls/images/{split}" / f"p2p_{stem}.jpg"), warp, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (out / f"balls/labels/{split}" / f"p2p_{stem}.txt").write_text("".join(lines))
        kept[split] += 1
    names = "\n".join(f"  {i}: '{n}'" for i, n in enumerate(BALL_CLASSES))
    (out / "pockets/data.yaml").write_text(f"path: {out.resolve() / 'pockets'}\ntrain: images/train\nval: images/val\nkpt_shape: [6, 3]\nnames:\n  0: 'table'\n")
    (out / "dots/data.yaml").write_text(f"path: {out.resolve() / 'dots'}\ntrain: images/train\nval: images/val\nnames:\n  0: 'dot'\n")
    (out / "balls/data.yaml").write_text(f"path: {out.resolve() / 'balls'}\ntrain: images/train\nval: images/val\nnames:\n{names}\n")
    (out / "CREDITS.md").write_text(__doc__.split("\n\n")[1] + "\n\nLicensed CC BY 4.0. Pocket keypoints and the flattened ball images were made by us from their labels.\n")
    print(f"{kept['train']} train and {kept['val']} val photos written, {dropped} dropped; flattened ball radius median {np.median(sizes):.1f} px "
          f"(a 7 ft table's balls are {0.028575 * 500:.1f})")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("src")
    f.add_argument("--out", default="out/pix2pockets")
    b = sub.add_parser("build")
    b.add_argument("root")
    b.add_argument("--out", default="out/pix2pockets/data")
    a = ap.parse_args()
    cmd_fit(a) if a.cmd == "fit" else cmd_build(a)


if __name__ == "__main__":
    main()
