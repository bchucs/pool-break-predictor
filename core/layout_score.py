"""Hand-made geometric score of a post-break layout, per group (solids / stripes).

Step 2a of the plan: a baseline that says which group looks easier to run out,
built from plain geometry. The same pieces (shot probability, clear paths,
clusters, ...) are meant to be reused by the shot-picking bot and as model
features.

Core idea: an estimated make probability for any (cue position, object ball,
pocket) shot,

    p = erf(tol / (sqrt(2) * sigma_aim))
    tol = 2R * cos(cut) * h(pocket, approach angle) / (d_cue_to_ghost * d_ball_to_pocket)

where tol is how far (radians) the cue ball's direction may be off and still
pocket the ball, h is the usable half-width of the pocket for that approach
angle, and sigma_aim is the shooter's aim error. A shot is only possible if the
ball's path to the pocket and the cue ball's path to the ghost ball are clear,
the cut is under MAX_CUT_DEG and the ghost ball fits on the table.

Per ball we then measure, over a grid of cue ball positions covering the table:
  max_p   best make probability from anywhere (roughly what ball in hand gives)
  area    fraction of the table from which the ball is makeable at p > 0.5
and flag clusters, balls frozen to a rail, balls with no open pocket, and balls
hanging in a pocket. Those roll up to a per-group "runout proxy" (a product of
per-ball "get through this ball" chances, times the 8-ball), plus the best shot
available right now from where the cue ball actually stopped.

Rules: APA 8-ball, table open after the break. Racks where the 8 went down on
the break are skipped (scores are NaN). After a scratch on the break the next
shooter has ball in hand, so "shot now" uses the best ball-in-hand shot.

Usage:
  uv run python core/layout_score.py data/breaks_100k/breaks_0_0000.parquet --n 2000 --out data/scores_sample.parquet
"""

from __future__ import annotations

import argparse
import time

import numpy as np

# ---------------------------------------------------------------- table ----
# Values match pooltool's 7 ft 8-ball table (see data/*/_meta.json).
W, L = 0.9906, 1.9812
R = 0.028575
SOLIDS = [str(i) for i in range(1, 8)]
STRIPES = [str(i) for i in range(9, 16)]
OBJECT_BALLS = SOLIDS + ["8"] + STRIPES

# Pocket mouths (where the rails' noses meet), the direction pointing from the
# mouth into the table, and the usable half-width for a straight-in ball.
POCKET_IDS = ["lb", "rb", "lc", "rc", "lt", "rt"]
MOUTH = np.array([[0, 0], [W, 0], [0, L / 2], [W, L / 2], [0, L], [W, L]], float)
_s = 1 / np.sqrt(2)
INWARD = np.array([[_s, _s], [-_s, _s], [1, 0], [-1, 0], [_s, -_s], [-_s, -_s]])
IS_CORNER = np.array([1, 1, 0, 0, 1, 1], bool)
# Half-width the ball centre may be off and still drop: corners are more
# forgiving than sides. Width shrinks with the approach angle and is zero past
# MAX_APPROACH (sides reject shallow angles much more than corners).
H0 = np.where(IS_CORNER, 0.030, 0.024)
MAX_APPROACH_DEG = np.where(IS_CORNER, 60.0, 62.0)

MAX_CUT_DEG = 80.0
PATH_TOL = 0.001  # a path may pass this close (m) to a ball and still count as clear
CLUSTER_GAP = 0.005  # balls closer than this (gap, m) count as touching
RAIL_GAP = 0.005  # ball within this of a cushion counts as frozen to the rail
HANGER_DIST = 0.09  # ball centre within this of a mouth = hanging in the pocket
DEFAULT_SIGMA = 0.0015  # aim sd, radians (~0.09 deg): makes a 1 m + 1 m straight-in ~75%


def _grid(nx=9, ny=18):
    xs = np.linspace(R + 0.03, W - R - 0.03, nx)
    ys = np.linspace(R + 0.03, L - R - 0.03, ny)
    return np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)


GRID = _grid()


def erf(x):
    """Vectorized erf (Abramowitz & Stegun 7.1.26, |error| < 1.5e-7)."""
    s = np.sign(x)
    x = np.abs(x)
    t = 1 / (1 + 0.3275911 * x)
    y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-x * x)
    return s * y


def seg_dist(q, a, b):
    """Distance from points q to segments a->b (all broadcastable, last dim 2)."""
    ab = b - a
    t = np.clip(((q - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0, 1)
    return np.linalg.norm(a + t[..., None] * ab - q, axis=-1)


# ------------------------------------------------------ shot geometry ----
def pot_geometry(target_xy, obstacles_xy):
    """Everything about potting one ball that does not depend on the cue ball.

    target_xy: (2,), obstacles_xy: (n,2) all other object balls.
    Returns dict with per-pocket arrays (K=6): ok, h, d2, uhat, ghost.
    """
    u = MOUTH - target_xy
    d2 = np.maximum(np.linalg.norm(u, axis=1), 0.02)
    uhat = u / d2[:, None]
    ghost = target_xy - 2 * R * uhat
    cos_app = (-uhat * INWARD).sum(1)
    cmax = np.cos(np.radians(MAX_APPROACH_DEG))
    h = H0 * np.clip((cos_app - cmax) / (1 - cmax), 0, 1)
    ok = h > 0
    # ghost ball must fit on the table (allow it slightly into the jaws)
    ok &= (ghost[:, 0] > R - 0.01) & (ghost[:, 0] < W - R + 0.01)
    ok &= (ghost[:, 1] > R - 0.01) & (ghost[:, 1] < L - R + 0.01)
    if len(obstacles_xy):
        o = obstacles_xy[None, :, :]  # (1,n,2)
        # object ball's path to the pocket
        dpath = seg_dist(o, target_xy[None, None, :], MOUTH[:, None, :])  # (K,n)
        ok &= (dpath >= 2 * R - PATH_TOL).all(1)
        # ghost ball overlapping another ball
        dgh = np.linalg.norm(ghost[:, None, :] - o, axis=-1)
        ok &= (dgh >= 2 * R - PATH_TOL).all(1)
    return {"ok": ok, "h": h, "d2": d2, "uhat": uhat, "ghost": ghost}


def shot_probs(cue_xy, geo, obstacles_xy, sigma=DEFAULT_SIGMA):
    """Make probability for each cue position (C,2) and pocket (K) -> (C,K)."""
    cue_xy = np.atleast_2d(cue_xy)
    v = geo["ghost"][None] - cue_xy[:, None, :]  # (C,K,2)
    d1 = np.maximum(np.linalg.norm(v, axis=-1), 0.05)
    vhat = v / d1[..., None]
    cos_cut = (vhat * geo["uhat"][None]).sum(-1)
    ok = geo["ok"][None] & (cos_cut > np.cos(np.radians(MAX_CUT_DEG)))
    if len(obstacles_xy):
        o = obstacles_xy[None, None, :, :]
        dcue = seg_dist(o, cue_xy[:, None, None, :], geo["ghost"][None, :, None, :])
        ok &= (dcue >= 2 * R - PATH_TOL).all(-1)
    tol = 2 * R * np.clip(cos_cut, 0, 1) * geo["h"][None] / (d1 * geo["d2"][None])
    return np.where(ok, erf(tol / (np.sqrt(2) * sigma)), 0.0)


# ------------------------------------------------------------- layout ----
def layout_from_row(row):
    """Object balls on the table {id: xy} and the cue ball xy (None if scratched)."""
    balls = {}
    for bid in OBJECT_BALLS:
        if row[f"b{bid}_status"] == 0:
            balls[bid] = np.array([row[f"b{bid}_x"], row[f"b{bid}_y"]], float)
    cue = None
    if row["bcue_status"] == 0:
        cue = np.array([row["bcue_x"], row["bcue_y"]], float)
    return balls, cue


def ball_features(bid, balls, cue, sigma=DEFAULT_SIGMA):
    xy = balls[bid]
    others = np.array([v for k, v in balls.items() if k != bid]).reshape(-1, 2)
    geo = pot_geometry(xy, others)
    # cue positions on the grid that are not inside another ball
    if len(others):
        free = (np.linalg.norm(GRID[:, None] - others[None], axis=-1) > 2 * R).all(1)
        free &= np.linalg.norm(GRID - xy, axis=1) > 2 * R
    else:
        free = np.ones(len(GRID), bool)
    pg = shot_probs(GRID[free], geo, others, sigma).max(1)
    gaps = np.linalg.norm(others - xy, axis=1) - 2 * R if len(others) else np.array([1.0])
    touching = [k for k, v in balls.items() if k != bid and np.linalg.norm(v - xy) - 2 * R < CLUSTER_GAP]
    rail_gap = min(xy[0], W - xy[0], xy[1], L - xy[1]) - R
    mouth_d = np.linalg.norm(MOUTH - xy, axis=1).min()
    f = {
        "n_pockets_open": int(geo["ok"].sum()),
        "max_p": float(pg.max()) if len(pg) else 0.0,
        "area": float((pg > 0.5).mean()) if len(pg) else 0.0,
        "touching": touching,
        "clustered": bool(touching),
        "min_gap": float(gaps.min()),
        "on_rail": bool(rail_gap < RAIL_GAP and mouth_d > 0.2),
        "hanger": bool(mouth_d < HANGER_DIST and geo["ok"].any()),
    }
    if cue is not None:
        f["p_now"] = float(shot_probs(cue, geo, others, sigma).max())
    else:  # ball in hand
        f["p_now"] = f["max_p"]
    # chance of getting through this ball in a run: how well it can be made,
    # and how easy it is to get position on it (area). Clusters need a
    # breakout; a ball with no pocket at all needs a breakout/bank/safety.
    q = f["max_p"] * (0.6 + 0.4 * min(1.0, f["area"] / 0.4))
    if f["clustered"]:
        q *= 0.75
    f["q"] = float(max(q, 0.25))
    return f


def group_score(group, balls, cue, eight_f, sigma=DEFAULT_SIGMA):
    own = [b for b in group if b in balls]
    opp_group = STRIPES if group is SOLIDS else SOLIDS
    feats = {b: ball_features(b, balls, cue, sigma) for b in own}
    qs = [feats[b]["q"] for b in own]
    # 8-ball: shared, but a cluster with one of our balls is our problem, and
    # we want a key ball (one we can make) near it to get position on the 8.
    q8 = eight_f["q"] if eight_f else 1.0
    key = False
    if "8" in balls:
        for b in own:
            if np.linalg.norm(balls[b] - balls["8"]) < 0.6 and feats[b]["q"] > 0.7:
                key = True
        if not key and own:
            q8 *= 0.9
    runout = float(np.prod(qs) * q8) if own else q8
    p_now = max((feats[b]["p_now"] for b in own), default=eight_f["p_now"] if eight_f else 0.0)
    out = {
        "n_left": len(own),
        "runout": runout,
        "p_now": p_now,
        "score": runout * (0.6 + 0.4 * p_now),
        "mean_area": float(np.mean([feats[b]["area"] for b in own])) if own else 1.0,
        "n_problem": sum(feats[b]["q"] < 0.5 for b in own),
        "n_dead": sum(feats[b]["n_pockets_open"] == 0 for b in own),
        "n_clustered": sum(feats[b]["clustered"] for b in own),
        "n_on_rail": sum(feats[b]["on_rail"] for b in own),
        "n_hangers": sum(feats[b]["hanger"] for b in own),
        "n_opp_hangers": sum(1 for b in opp_group if b in balls and np.linalg.norm(MOUTH - balls[b], axis=1).min() < HANGER_DIST),
        "eight_touching": sum(b in own for b in (eight_f["touching"] if eight_f else [])),
        "key_ball": key,
    }
    return out, feats


def score_row(row, sigma=DEFAULT_SIGMA, with_balls=False):
    """Scores for one break row. Keys prefixed sol_ / str_; pick = 'solids'/'stripes'."""
    out = {"seed": int(row["seed"])}
    if row["eight_pocketed"] or row["b8_status"] != 0:
        out["skip"] = True
        return out
    balls, cue = layout_from_row(row)
    eight_f = ball_features("8", balls, cue, sigma) if "8" in balls else None
    sol, sol_b = group_score(SOLIDS, balls, cue, eight_f, sigma)
    stp, stp_b = group_score(STRIPES, balls, cue, eight_f, sigma)
    out["skip"] = False
    out["eight_q"] = eight_f["q"] if eight_f else np.nan
    out.update({f"sol_{k}": v for k, v in sol.items()})
    out.update({f"str_{k}": v for k, v in stp.items()})
    out["diff"] = sol["score"] - stp["score"]
    out["pick"] = "solids" if out["diff"] > 0 else "stripes"
    if with_balls:
        out["balls"] = {**sol_b, **stp_b}
        if eight_f:
            out["balls"]["8"] = eight_f
    return out


def main():
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("path", help="parquet file or directory of break shards")
    ap.add_argument("--n", type=int, default=0, help="score only the first n rows (0 = all)")
    ap.add_argument("--sigma", type=float, default=DEFAULT_SIGMA, help="aim sd, radians")
    ap.add_argument("--out", default="")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    df = pd.read_parquet(args.path)
    if "error" in df:
        df = df[df["error"].fillna("") == ""]  # breaks that failed to simulate
    if args.n:
        df = df.head(args.n)
    t0 = time.time()
    recs = df.to_dict("records")
    if args.workers > 1:
        from functools import partial
        from multiprocessing import Pool

        with Pool(args.workers) as pool:
            rows = pool.map(partial(score_row, sigma=args.sigma), recs, chunksize=200)
    else:
        rows = [score_row(r, args.sigma) for r in recs]
    res = pd.DataFrame(rows)
    print(f"scored {len(res)} breaks in {time.time() - t0:.1f}s, skipped {int(res.skip.sum())} (8 on the break)")
    ok = res[~res.skip]
    print(ok["pick"].value_counts(normalize=True).round(3).to_string())
    print(ok[["sol_score", "str_score", "diff"]].describe().round(3).to_string())
    if args.out:
        res.to_parquet(args.out, index=False)
        print("->", args.out)


if __name__ == "__main__":
    main()
