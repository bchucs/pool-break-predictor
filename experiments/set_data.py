"""Export the boards as ball tokens for the set network (experiments/set_net.py).

One token per ball on the table (cue + object balls, up to 16; pocketed balls are masked out).
Token features (TOKEN_FEATURES below):
  x, y            centred and scaled to [-1, 1] (x across the table, y along it), so a table
                  mirror is a sign flip, which set_net.py uses for augmentation
  is_cue, is_solid, is_stripe, is_eight
  per object ball, from core/layout_score.ball_features (0 for the cue ball):
    max_p, area, p_now, q, open_pockets / 6, clustered, on_rail, hanger,
    min_gap (clipped to 0.3 m, / 0.3), pocket_d (to the nearest mouth), rail_d (to the nearest cushion)
  These per-ball numbers don't change under table mirrors, so flipping x, y alone is a valid
  augmentation.

Board-level ("global") inputs, optional in set_net.py: the 149 F12 features from
experiments/feature_test.py (layout-score parts + core/board_features.py), with the column
permutation and signs that swap solids <-> stripes, so the network can be made exactly
antisymmetric.

Splits are the same as experiments/feature_test.py: the 1,000 clean boards (32-game labels) are
"clean"; of the rest, 10% (rng 12345) is "dev"; the remainder is "train". Labels for train / dev
are the 4-game labels.

Output: one compressed .npz (default data/set_data.npz, ~100 MB) with
  tokens (N, 16, F) float32, mask (N, 16) bool (True = ball present), glob (N, G) float32,
  label (N,), split (N,) 0 train / 1 dev / 2 clean, seed (N,), token_features, glob_features,
  glob_swap_perm (G,), glob_swap_sign (G,)

Usage:
  uv run python experiments/set_data.py --workers 10      # ~4 min
"""

from __future__ import annotations

import argparse
import glob
import time

import numpy as np
import pandas as pd

from core.layout_score import MOUTH, OBJECT_BALLS, SOLIDS, STRIPES, W, L, R, ball_features, layout_from_row
from feature_test import IDEA1, IDEA1_NEUTRAL, IDEA2, IDEA2_NEUTRAL, grp
from signal_test import BREAKS_GLOB, CLEAN_SEEDS, SCORE_COLS, load, load_clean

TOKEN_FEATURES = ["x", "y", "is_cue", "is_solid", "is_stripe", "is_eight", "max_p", "area", "p_now", "q",
                  "open_pockets", "clustered", "on_rail", "hanger", "min_gap", "pocket_d", "rail_d"]
N_TOK = 16


def tokens_for(row):
    toks = np.zeros((N_TOK, len(TOKEN_FEATURES)), np.float32)
    mask = np.zeros(N_TOK, bool)
    balls, cue = layout_from_row(row)
    i = 0
    if cue is not None:
        toks[i, :3] = [(cue[0] - W / 2) / (W / 2), (cue[1] - L / 2) / (L / 2), 1]
        toks[i, 15] = np.linalg.norm(MOUTH - cue, axis=1).min()
        toks[i, 16] = min(cue[0], W - cue[0], cue[1], L - cue[1]) - R
        mask[i] = True
        i += 1
    for b in OBJECT_BALLS:
        if b not in balls:
            continue
        xy = balls[b]
        f = ball_features(b, balls, cue)
        toks[i] = [(xy[0] - W / 2) / (W / 2), (xy[1] - L / 2) / (L / 2), 0, b in SOLIDS, b in STRIPES, b == "8",
                   f["max_p"], f["area"], f["p_now"], f["q"], f["n_pockets_open"] / 6, f["clustered"],
                   f["on_rail"], f["hanger"], min(f["min_gap"], 0.3) / 0.3,
                   np.linalg.norm(MOUTH - xy, axis=1).min(), min(xy[0], W - xy[0], xy[1], L - xy[1]) - R]
        mask[i] = True
        i += 1
    return int(row["seed"]), toks, mask


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--features", default="data/board_features_100k.parquet")
    ap.add_argument("--clean", default="data/labels_semipro_clean32")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="first n boards only (quick check)")
    ap.add_argument("--out", default="data/set_data.npz")
    args = ap.parse_args()
    t0 = time.time()

    df = load(0)
    bf = pd.read_parquet(args.features)
    bf = bf.drop(columns=[c for c in bf.columns if c != "seed" and c in df.columns])
    df = df.merge(bf, on="seed")
    clean_lab = load_clean(args.clean)[["seed", "label"]].rename(columns={"label": "label32"})
    df = df.merge(clean_lab, on="seed", how="left")
    is_clean = df["seed"].isin(np.loadtxt(CLEAN_SEEDS, dtype=np.int64, ndmin=1)).to_numpy()
    df = df[~is_clean | df["label32"].notna()].reset_index(drop=True)  # clean boards need their 32-game label
    is_clean = df["seed"].isin(np.loadtxt(CLEAN_SEEDS, dtype=np.int64, ndmin=1)).to_numpy()
    # same dev split as feature_test.py: drawn over the non-clean boards in seed order
    split = np.full(len(df), 2, np.int8)
    pool_idx = np.flatnonzero(~is_clean)
    dev = np.random.default_rng(12345).random(len(pool_idx)) < 0.10
    split[pool_idx] = np.where(dev, 1, 0)
    df["label"] = np.where(is_clean, df["label32"], df["label"])
    if args.limit:
        keep = np.arange(len(df)) < args.limit
        df, split = df[keep].reset_index(drop=True), split[keep]

    gcols = list(dict.fromkeys(SCORE_COLS + grp(IDEA1) + IDEA1_NEUTRAL + grp(IDEA2) + IDEA2_NEUTRAL))
    perm = np.array([gcols.index(("str_" + c[4:]) if c.startswith("sol_") else ("sol_" + c[4:]) if c.startswith("str_")
                                 else c) for c in gcols])
    sign = np.array([-1.0 if c == "diff" else 1.0 for c in gcols], np.float32)
    G = df[gcols].to_numpy(np.float32)

    breaks = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(BREAKS_GLOB))])
    breaks = breaks[breaks["seed"].isin(df["seed"])]
    recs = breaks.to_dict("records")
    if args.workers > 1:
        from multiprocessing import Pool

        with Pool(args.workers) as pool:
            out = pool.map(tokens_for, recs, chunksize=100)
    else:
        out = [tokens_for(r) for r in recs]
    by_seed = {s: (t, m) for s, t, m in out}
    tokens = np.stack([by_seed[s][0] for s in df["seed"]])
    mask = np.stack([by_seed[s][1] for s in df["seed"]])

    np.savez_compressed(args.out, tokens=tokens, mask=mask, glob=G, label=df["label"].to_numpy(np.float32),
                        split=split, seed=df["seed"].to_numpy(), token_features=np.array(TOKEN_FEATURES),
                        glob_features=np.array(gcols), glob_swap_perm=perm, glob_swap_sign=sign)
    n = np.bincount(split, minlength=3)
    print(f"{len(df)} boards (train {n[0]}, dev {n[1]}, clean {n[2]}), tokens {tokens.shape}, glob {G.shape}, "
          f"{time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
