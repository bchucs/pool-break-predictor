"""Gradient-boosted baseline for the solids/stripes pick, with symmetry augmentation
and hyperparameter tuning. Scores the clean 32-game test set exactly once at the end.

Steps
  1. Load the fast-bot labels (data/labels_semipro_fast) joined to the raw post-break
     positions and the hand-made layout-score parts (same inputs as
     signal_test.py --score-features). The 1,000 clean-set boards
     (splits/clean_test_seeds.txt) are removed before anything else.
  2. Augment every training board into 8 versions: 4 table symmetries (as is,
     mirrored left-right, mirrored end-to-end, rotated 180) x solids<->stripes swap
     (the swap negates the label). The table, pockets and layout_score.py's cue grid
     are symmetric, so the layout-score parts of a mirrored board are the same
     numbers; only the raw x/y change. The script checks this on a sample of boards
     each run by recomputing layout_score.py on mirrored copies (--check-n).
  3. Tune: split training boards 85/15 by board (all 8 versions of a board stay on
     the same side), fit each setting in a small grid, pick the number of boosting
     rounds and the setting with the best validation correlation.
  4. Refit the best setting on all training boards, then predict each clean board as
     the average over its 8 versions (swapped versions count with a minus sign), and
     report once against the 32-game labels, next to the hand-made score.

Usage:
  uv run python experiments/train_gbm.py                       # full run (boris runs this)
  uv run python experiments/train_gbm.py --limit 2000 --grid small   # smoke test
  uv run python experiments/train_gbm.py --no-tune             # skip tuning, use the signal-test settings

Output: the report on stdout, the chosen settings and results in
reports/train_gbm_<timestamp>.json, and the fitted model in models/gbm_<timestamp>.pkl.
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import math
import os
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from core import layout_score as ls
from signal_test import (CLEAN_SEEDS, SCORE_COLS, feature_cols, load, load_clean, metrics, noise_ceiling, show,
                         swap_groups)

SYMS = ["id", "flip_x", "flip_y", "rot180"]  # table symmetries
GRIDS = {
    "full": {
        "learning_rate": [0.03, 0.06],
        "max_leaf_nodes": [15, 31, 63],
        "min_samples_leaf": [100, 400],
        "l2_regularization": [1.0, 10.0],
    },
    "small": {"learning_rate": [0.1], "max_leaf_nodes": [15, 31], "min_samples_leaf": [100], "l2_regularization": [1.0]},
}
DEFAULT = {"learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 50, "l2_regularization": 1.0}


# ------------------------------------------------------------- symmetry ----
def mirror(df: pd.DataFrame, sym: str) -> pd.DataFrame:
    """Raw positions under a table symmetry. Layout-score parts are unchanged (see check_invariance)."""
    out = df.copy()
    fx, fy = sym in ("flip_x", "rot180"), sym in ("flip_y", "rot180")
    for c in df.columns:
        if fx and c.endswith("_x"):
            out[c] = ls.W - df[c]
        if fy and c.endswith("_y"):
            out[c] = ls.L - df[c]
    return out


def versions(df: pd.DataFrame) -> list[tuple[pd.DataFrame, int]]:
    """All 8 versions of the boards, each with its label sign (+1, or -1 if swapped)."""
    out = []
    for sym in SYMS:
        m = mirror(df, sym)
        out += [(m, 1), (swap_groups(m), -1)]
    return out


def augment(df: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([v for v, _ in versions(df)], ignore_index=True)


def predict_avg(model, df: pd.DataFrame, feats: list[str]) -> np.ndarray:
    return np.mean([s * model.predict(v[feats]) for v, s in versions(df)], axis=0)


def check_invariance(seeds: np.ndarray, n: int) -> float:
    """Recompute layout_score.py on mirrored copies of n boards; return the largest change in any score part."""
    if n <= 0:
        return float("nan")
    rows = []
    for f in sorted(glob.glob("data/breaks_100k/breaks_*.parquet")):
        b = pd.read_parquet(f)
        rows.append(b[b["seed"].isin(seeds[:n])])
    br = pd.concat(rows)
    br = br[(br["error"].fillna("") == "") & ~br["eight_pocketed"].astype(bool)]
    num = [c for c in SCORE_COLS]
    worst = 0.0
    for r in br.to_dict("records"):
        base = ls.score_row(r)
        for sym in SYMS[1:]:
            m = dict(r)
            for k in r:
                if k.endswith("_x") and sym in ("flip_x", "rot180"):
                    m[k] = ls.W - r[k]
                if k.endswith("_y") and sym in ("flip_y", "rot180"):
                    m[k] = ls.L - r[k]
            alt = ls.score_row(m)
            for c in num:
                a, b2 = float(base[c]), float(alt[c])
                if not (np.isnan(a) and np.isnan(b2)):
                    worst = max(worst, abs(a - b2))
    return worst


# --------------------------------------------------------------- tuning ----
def fit(X, y, params: dict, n_iter: int, seed: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(max_iter=n_iter, early_stopping=False, random_state=seed, **params).fit(X, y)


def tune(tr: pd.DataFrame, feats: list[str], grid: dict, max_iter: int, seed: int) -> tuple[dict, int, list]:
    rng = np.random.default_rng(seed)
    val_mask = rng.random(len(tr)) < 0.15
    fit_df, val_df = augment(tr[~val_mask]), tr[val_mask]
    y_val = val_df["label"].to_numpy()
    keys = list(grid)
    log, best = [], (-np.inf, None, None)
    print(f"tuning on {int((~val_mask).sum())} boards (x8 = {len(fit_df)} rows), validating on {int(val_mask.sum())} boards")
    for vals in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, vals))
        t0 = time.time()
        m = fit(fit_df[feats], fit_df["label"].to_numpy(), params, max_iter, seed)
        corrs = [np.corrcoef(p, y_val)[0, 1] for p in m.staged_predict(val_df[feats])]
        it = int(np.nanargmax(corrs)) + 1
        log.append({**params, "best_iter": it, "val_corr": float(corrs[it - 1]), "secs": time.time() - t0})
        print(f"  {params}  best at {it} rounds: val corr {corrs[it - 1]:+.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if corrs[it - 1] > best[0]:
            best = (corrs[it - 1], params, it)
    return best[1], best[2], log


# ----------------------------------------------------------------- main ----
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean", default="data/labels_semipro_clean32", help="labels dir of the clean test set")
    ap.add_argument("--limit", type=int, default=0, help="use only the first n training boards (smoke test)")
    ap.add_argument("--grid", choices=list(GRIDS), default="full")
    ap.add_argument("--no-tune", action="store_true", help="skip tuning; use the signal-test settings")
    ap.add_argument("--max-iter", type=int, default=1500, help="most boosting rounds tried per setting")
    ap.add_argument("--check-n", type=int, default=200, help="boards to check mirror invariance on (0 = skip)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()

    df = load(0)
    feats = feature_cols(df, score_features=True)
    clean_seeds = set(np.loadtxt(CLEAN_SEEDS, dtype=np.int64, ndmin=1).tolist())
    is_clean = df["seed"].isin(clean_seeds).to_numpy()
    clean_boards, tr = df[is_clean], df[~is_clean].reset_index(drop=True)
    if args.limit:
        tr = tr.head(args.limit)
    print(f"training boards: {len(tr)} (x8 versions = {8 * len(tr)} rows), clean boards held out: {len(clean_boards)}, "
          f"features: {len(feats)}")

    worst = check_invariance(tr["seed"].to_numpy(), args.check_n)
    print(f"mirror check: recomputed layout_score on {args.check_n} mirrored boards x 3 symmetries, "
          f"largest change in any score part {worst:.2e}")
    if np.isfinite(worst) and worst > 1e-6:
        raise SystemExit("layout-score parts change under mirroring: they would have to be recomputed per version. Stopping.")

    # --no-tune still picks the number of rounds on the board-level validation split
    grid = {k: [v] for k, v in DEFAULT.items()} if args.no_tune else GRIDS[args.grid]
    params, n_iter, log = tune(tr, feats, grid, args.max_iter, args.seed)
    print(f"chosen: {params}, {n_iter} rounds")

    full = augment(tr)
    # the validation split held out 15% of boards; scale rounds up a little for the bigger training set
    n_final = int(round(n_iter / 0.85))
    model = fit(full[feats], full["label"].to_numpy(), params, n_final, args.seed)
    print(f"final model: {n_final} rounds on {len(full)} rows, {time.time() - t0:.0f}s so far")

    lab = load_clean(args.clean)
    cb = clean_boards.drop(columns=["label"]).merge(lab[["seed", "label"]], on="seed")
    y_c = cb["label"].to_numpy()
    var, ceil = noise_ceiling(lab)
    print(f"\nclean test set (scored once): {len(cb)} boards, {int(lab['games'].median())} games per group, "
          f"best reachable corr ~{ceil:.2f}")
    m_model = metrics(predict_avg(model, cb, feats), y_c)
    m_plain = metrics(model.predict(cb[feats]), y_c)
    m_hand = metrics(cb["diff"].to_numpy(), y_c)
    show("GBM, avg of 8 versions", m_model)
    show("GBM, board as is", m_plain)
    show("hand-made score (diff)", m_hand)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    os.makedirs("reports", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    tag = f"_limit{args.limit}" if args.limit else ""
    rep = f"reports/train_gbm_{stamp}{tag}.json"
    clean = lambda m: {k: (list(v) if isinstance(v, tuple) else v) for k, v in m.items()}  # noqa: E731
    with open(rep, "w") as f:
        json.dump({"args": vars(args), "params": params, "rounds": n_final, "tuning": log, "mirror_check_max_diff": worst,
                   "clean": {"gbm_avg8": clean(m_model), "gbm_plain": clean(m_plain), "hand": clean(m_hand),
                             "ceiling": ceil}}, f, indent=1, default=float)
    with open(f"models/gbm_{stamp}{tag}.pkl", "wb") as f:
        pickle.dump({"model": model, "features": feats, "params": params}, f)
    print(f"\n-> {rep}, models/gbm_{stamp}{tag}.pkl  ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
