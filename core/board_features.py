"""Order-free and relational features of a post-break layout, per group.

Two problems with the raw inputs the GBM gets today (cue + balls 1-15 at x, y):
  1. Ball numbers are arbitrary within a group: "ball 3 is at (x, y)" means the same
     as "ball 5 is at (x, y)", so trees have to learn each pattern seven times.
  2. Nothing describes how balls relate to each other (clusters, who blocks whom),
     except the few counts in the layout score.

This module builds features that fix both. Everything is
  - the same under any renumbering of balls inside a group (sorted lists, counts, sums),
  - the same under the 4 table symmetries (positions only enter as distances, or
    folded: fx = |x - W/2|, fy = |y - L/2|), so no mirror augmentation is needed,
  - per group with the prefix sol_ / str_, so swapping solids <-> stripes is a column
    swap; group-neutral features (8-ball, cue ball) have no prefix.

Per group g (own balls = g's balls still on the table, opp = the other group's):

  order-free summaries (idea 1)
    n_left                 balls left
    q_s1..q_s7             per-ball "get through this ball" chance q from layout_score,
                           sorted hardest first; NaN past n_left
    area_s1..7, maxp_s1..7 same for the makeable area and the best make chance
    q_min, q_mean, logq    hardest, mean, sum of log q (log runout without the 8)
    n_easy, n_mid          q >= 0.8, 0.5 <= q < 0.8 (n_problem in the score is q < 0.5)
    pnow_1, pnow_2, n_now  best and 2nd best shot from where the cue ball is now
                           (ball in hand after a scratch), shots with p > 0.5
    fx_mean, fy_mean       folded centroid; fy_mean small = balls near the side pockets
    spread, span           mean and max distance between own balls
    pocket_d_mean          mean distance to the nearest pocket mouth
    n_near_pocket          balls within 25 cm of a mouth
    n_near_rail            balls within one ball width of a cushion, away from pockets
    tour                   greedy nearest-neighbour path cue -> own balls -> 8 (m),
                           a rough "how far the cue ball has to travel"

  relationships (idea 2)
    clu_n, clu_max         own balls in a cluster (touching chain), largest cluster
                           holding an own ball
    clu_mixed              own balls in a cluster that also holds an opp ball or the 8
    n_tight                own balls with another ball within one ball width (gap 57 mm)
    n_tight_opp            ... where that ball is an opp ball or the 8
    fut_*                  the same shot measures with only opp balls + 8 as obstacles,
                           i.e. the table once own balls are gone: fut_q_min, fut_q_mean,
                           fut_logq, fut_area_mean, fut_n_dead (no open pocket)
    opp_blocks             sum over own balls of pocket paths open with no other balls
                           but closed by opp balls / the 8
    self_blocks            ... closed by own balls only (these clear as you run)
    eight_near             distance from the 8 to the nearest own ball
    eight_fut_maxp, eight_fut_area, eight_fut_open
                           the 8's shot measures with only opp balls as obstacles
                           (the 8 when g has run its balls)
    cue_d_best, cue_d_near distance from the cue ball to own ball with the best shot now,
                           and to the nearest own ball (NaN after a scratch)

  group-neutral
    eight_maxp, eight_area, eight_open, eight_fx, eight_fy, eight_pocket_d,
    eight_clu (size of the 8's cluster), cue_fx, cue_fy, cue_rail_d, scratch

Usage:
  uv run python core/board_features.py --out data/board_features_100k.parquet --workers 10
  uv run python core/board_features.py --n 200 --out /tmp/x.parquet          # quick check
"""

from __future__ import annotations

import argparse
import glob
import time

import numpy as np

from core.layout_score import (CLUSTER_GAP, MOUTH, OBJECT_BALLS, R, SOLIDS, STRIPES, W, L, ball_features,
                          layout_from_row, pot_geometry)

NEAR_POCKET = 0.25
TIGHT_GAP = 2 * R  # one ball width of clear space
SORTED_K = 7


def _fold(xy):
    return abs(xy[0] - W / 2), abs(xy[1] - L / 2)


def _rail_gap(xy):
    return min(xy[0], W - xy[0], xy[1], L - xy[1]) - R


def _mouth_d(xy):
    return float(np.linalg.norm(MOUTH - xy, axis=1).min())


def _n_open(xy, obstacles):
    obs = np.array(obstacles, float).reshape(-1, 2)
    return int(pot_geometry(xy, obs)["ok"].sum())


def _clusters(balls):
    """Connected components of touching balls: {ball id: component index}, component sizes."""
    ids = list(balls)
    parent = {b: b for b in ids}

    def find(b):
        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = parent[b]
        return b

    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if np.linalg.norm(balls[a] - balls[b]) - 2 * R < CLUSTER_GAP:
                parent[find(a)] = find(b)
    comp = {b: find(b) for b in ids}
    size = {}
    for c in comp.values():
        size[c] = size.get(c, 0) + 1
    return comp, size


def _sorted(vals, k=SORTED_K):
    v = sorted(vals)
    return v + [np.nan] * (k - len(v))


def _tour(start, own, eight):
    """Greedy nearest-neighbour path length from start through own balls, then to the 8."""
    pts = [p for p in own]
    cur, total = start, 0.0
    while pts:
        d = [np.linalg.norm(p - cur) for p in pts]
        i = int(np.argmin(d))
        total += d[i]
        cur = pts.pop(i)
    if eight is not None:
        total += float(np.linalg.norm(eight - cur))
    return total


def group_features(group, opp_group, balls, cue, per_ball, comp, size):
    own = [b for b in group if b in balls]
    opp = [b for b in opp_group if b in balls]
    e8 = balls.get("8")
    f = {"n_left": len(own)}

    q = [per_ball[b]["q"] for b in own]
    area = [per_ball[b]["area"] for b in own]
    maxp = [per_ball[b]["max_p"] for b in own]
    pnow = sorted((per_ball[b]["p_now"] for b in own), reverse=True)
    for name, vals in (("q", q), ("area", area), ("maxp", maxp)):
        for i, v in enumerate(_sorted(vals), 1):
            f[f"{name}_s{i}"] = v
    f["q_min"] = min(q) if q else np.nan
    f["q_mean"] = float(np.mean(q)) if q else np.nan
    f["logq"] = float(np.sum(np.log(q))) if q else 0.0
    f["n_easy"] = sum(v >= 0.8 for v in q)
    f["n_mid"] = sum(0.5 <= v < 0.8 for v in q)
    f["pnow_1"] = pnow[0] if pnow else np.nan
    f["pnow_2"] = pnow[1] if len(pnow) > 1 else np.nan
    f["n_now"] = sum(p > 0.5 for p in pnow)

    xy = [balls[b] for b in own]
    folded = [_fold(p) for p in xy]
    f["fx_mean"] = float(np.mean([a for a, _ in folded])) if own else np.nan
    f["fy_mean"] = float(np.mean([b for _, b in folded])) if own else np.nan
    pair = [np.linalg.norm(a - b) for i, a in enumerate(xy) for b in xy[i + 1:]]
    f["spread"] = float(np.mean(pair)) if pair else np.nan
    f["span"] = float(np.max(pair)) if pair else np.nan
    md = [_mouth_d(p) for p in xy]
    f["pocket_d_mean"] = float(np.mean(md)) if md else np.nan
    f["n_near_pocket"] = sum(d < NEAR_POCKET for d in md)
    f["n_near_rail"] = sum(_rail_gap(p) < 2 * R and d > 0.2 for p, d in zip(xy, md))
    start = cue if cue is not None else np.array([W / 2, L / 2])
    f["tour"] = _tour(start, xy, e8)

    # clusters and near neighbours
    in_clu = [b for b in own if size[comp[b]] > 1]
    f["clu_n"] = len(in_clu)
    f["clu_max"] = max((size[comp[b]] for b in in_clu), default=1)
    mixed = {c for c in (comp[b] for b in opp + (["8"] if e8 is not None else []))}
    f["clu_mixed"] = sum(comp[b] in mixed for b in in_clu)
    n_tight = n_tight_opp = 0
    for b in own:
        near = [k for k in balls if k != b and np.linalg.norm(balls[k] - balls[b]) - 2 * R < TIGHT_GAP]
        n_tight += bool(near)
        n_tight_opp += any(k in opp or k == "8" for k in near)
    f["n_tight"], f["n_tight_opp"] = n_tight, n_tight_opp

    # the table once own balls are gone: only opp balls + 8 in the way
    fut_balls_base = {k: balls[k] for k in opp + (["8"] if e8 is not None else [])}
    fut = [ball_features(b, {**fut_balls_base, b: balls[b]}, cue) for b in own]
    fq = [x["q"] for x in fut]
    f["fut_q_min"] = min(fq) if fq else np.nan
    f["fut_q_mean"] = float(np.mean(fq)) if fq else np.nan
    f["fut_logq"] = float(np.sum(np.log(fq))) if fq else 0.0
    f["fut_area_mean"] = float(np.mean([x["area"] for x in fut])) if fut else np.nan
    f["fut_n_dead"] = sum(x["n_pockets_open"] == 0 for x in fut)

    opp_blocks = self_blocks = 0
    for b in own:
        free = _n_open(balls[b], [])
        opp_obs = [balls[k] for k in opp] + ([e8] if e8 is not None else [])
        own_obs = [balls[k] for k in own if k != b]
        opp_blocks += free - _n_open(balls[b], opp_obs)
        self_blocks += free - _n_open(balls[b], own_obs)
    f["opp_blocks"], f["self_blocks"] = opp_blocks, self_blocks

    if e8 is not None:
        f["eight_near"] = min((float(np.linalg.norm(balls[b] - e8)) for b in own), default=np.nan)
        e = ball_features("8", {**{k: balls[k] for k in opp}, "8": e8}, cue)
        f["eight_fut_maxp"], f["eight_fut_area"], f["eight_fut_open"] = e["max_p"], e["area"], e["n_pockets_open"]
    else:
        f["eight_near"] = f["eight_fut_maxp"] = f["eight_fut_area"] = f["eight_fut_open"] = np.nan

    if cue is not None and own:
        top = max(per_ball[b]["p_now"] for b in own)  # ties (often p = 1) -> nearest, so numbering can't matter
        f["cue_d_best"] = min(float(np.linalg.norm(balls[b] - cue)) for b in own if per_ball[b]["p_now"] >= top - 1e-9)
        f["cue_d_near"] = min(float(np.linalg.norm(balls[b] - cue)) for b in own)
    else:
        f["cue_d_best"] = f["cue_d_near"] = np.nan
    return f


def board_row(row):
    out = {"seed": int(row["seed"])}
    if row["eight_pocketed"] or row["b8_status"] != 0:
        return out
    balls, cue = layout_from_row(row)
    per_ball = {b: ball_features(b, balls, cue) for b in OBJECT_BALLS if b in balls}
    comp, size = _clusters(balls)
    e8 = balls["8"]
    e = per_ball["8"]
    out.update({"eight_maxp": e["max_p"], "eight_area": e["area"], "eight_open": e["n_pockets_open"],
                "eight_fx": _fold(e8)[0], "eight_fy": _fold(e8)[1], "eight_pocket_d": _mouth_d(e8),
                "eight_clu": size[comp["8"]], "scratch": float(cue is None)})
    if cue is not None:
        out["cue_fx"], out["cue_fy"] = _fold(cue)
        out["cue_rail_d"] = _rail_gap(cue)
    else:
        out["cue_fx"] = out["cue_fy"] = out["cue_rail_d"] = np.nan
    for pfx, g, o in (("sol", SOLIDS, STRIPES), ("str", STRIPES, SOLIDS)):
        out.update({f"{pfx}_{k}": v for k, v in group_features(g, o, balls, cue, per_ball, comp, size).items()})
    return out


def main():
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--breaks", default="data/breaks_100k/breaks_*.parquet")
    ap.add_argument("--n", type=int, default=0, help="only the first n breaks (quick check)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(args.breaks))])
    if "error" in df:
        df = df[df["error"].fillna("") == ""]
    if args.n:
        df = df.head(args.n)
    recs = df.to_dict("records")
    t0 = time.time()
    if args.workers > 1:
        from multiprocessing import Pool

        with Pool(args.workers) as pool:
            rows = pool.map(board_row, recs, chunksize=100)
    else:
        rows = [board_row(r) for r in recs]
    res = pd.DataFrame(rows)
    print(f"{len(res)} breaks, {res.shape[1] - 1} features, {time.time() - t0:.0f}s "
          f"({1000 * (time.time() - t0) * max(args.workers, 1) / max(len(res), 1):.0f} ms per break per core)")
    res.to_parquet(args.out, index=False)
    print("->", args.out)


if __name__ == "__main__":
    main()
