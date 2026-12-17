"""Quick signal test: can a gradient-boosted model learn anything from the raw
post-break layout that predicts the fast-bot label better than chance, and
better than the hand-made layout score?

Data (fast-bot labels only; the old 2,000 slow-bot labels in data/labels_semipro
are never read):
  labels    data/labels_semipro_fast/*.parquet   label = (wins_solids - wins_stripes) / games
                                                 in {-1, -0.75, ..., +1}; > 0 means solids was better
  layouts   data/breaks_100k/*.parquet           ball positions after the break, joined on seed
  baseline  reports/break_scores_100k.csv        hand-made score; diff = sol_score - str_score

Features (raw layout, nothing hand-made): cue ball x, y and x, y of balls 1-15
after the break. A pocketed ball has NaN position; the model handles NaN natively.
Plus one 0/1 "scratch" flag (ball in hand for the next shooter).

Model: scikit-learn HistGradientBoostingRegressor on the label, early stopping on
a slice of the training set. The held-out set is never touched in training.

Reported on the held-out boards, for the model, the hand-made score, and a
control model trained on shuffled labels (what "no signal" looks like):
  corr      Pearson correlation of prediction with label (chance 0)
  spearman  rank correlation (chance 0)
  pick acc  share of boards with label != 0 where sign(prediction) == sign(label)
            (chance 50%)
with a 95% interval next to each.

Usage:
  uv run python experiments/signal_test.py                    # full run on all fast labels
  uv run python experiments/signal_test.py --limit 500        # smoke test on a few hundred boards
  uv run python experiments/signal_test.py --score-features   # also feed the hand-made score's per-group parts
  uv run python experiments/signal_test.py --swap-aug         # double training data by swapping solids <-> stripes
  uv run python experiments/signal_test.py --score-features --swap-aug --clean data/labels_semipro_clean32
                                                  # also score against the many-game clean test set

Clean test set: the boards listed in splits/clean_test_seeds.txt are ALWAYS left out
of training and of the random held-out split, whether or not --clean is given, so
they stay unseen. --clean DIR points at their many-game labels (label_breaks.py
--seeds ...) and adds a second report on those boards, with an estimate of the best
correlation any model could reach given the leftover game-to-game noise.

--score-features adds eight_q and every sol_* / str_* column of break_scores_100k.csv
(open-shot area, runout proxy, clusters, problem balls, ...) and diff.

--swap-aug adds, for every training board, a copy with balls 1-7 and 9-15 swapped
(1<->9, ..., 7<->15), sol_* <-> str_*, diff negated and the label negated. The rack
puts one solid and one stripe in the back corners and the rest at random, so the
swapped board is just as likely a break. With it the held-out report also shows a
"symmetrized" row: prediction = (f(board) - f(swapped board)) / 2, which forces the
model to treat the two groups the same way.
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor

LABEL_DIR = "data/labels_semipro_fast"
BREAKS_GLOB = "data/breaks_100k/breaks_*.parquet"
SCORES_CSV = "reports/break_scores_100k.csv"
CLEAN_SEEDS = "splits/clean_test_seeds.txt"
SCORE_PARTS = ["n_left", "runout", "p_now", "score", "mean_area", "n_problem", "n_dead", "n_clustered",
               "n_on_rail", "n_hangers", "n_opp_hangers", "eight_touching", "key_ball"]
SCORE_COLS = ["eight_q", "diff"] + [f"{g}_{p}" for g in ("sol", "str") for p in SCORE_PARTS]

BALLS = ["cue"] + [str(i) for i in range(1, 16)]


def load(limit: int) -> pd.DataFrame:
    labels = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{LABEL_DIR}/*.parquet"))])
    labels = labels[labels["error"].fillna("") == ""][["seed", "label"]]

    pos_cols = []
    for b in BALLS:
        pfx = "bcue" if b == "cue" else f"b{b}"
        pos_cols += [f"{pfx}_x", f"{pfx}_y"]
    breaks = pd.concat(
        [pd.read_parquet(f, columns=["seed", "scratch"] + pos_cols) for f in sorted(glob.glob(BREAKS_GLOB))]
    )
    scores = pd.read_csv(SCORES_CSV, usecols=["seed"] + SCORE_COLS)
    for g in ("sol", "str"):
        scores[f"{g}_key_ball"] = scores[f"{g}_key_ball"].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})

    df = labels.merge(breaks, on="seed", how="inner").merge(scores, on="seed", how="left")
    df = df.sort_values("seed").reset_index(drop=True)
    if limit:
        df = df.head(limit)
    df["scratch"] = df["scratch"].astype(float)
    return df


def feature_cols(df: pd.DataFrame, score_features: bool) -> list[str]:
    cols = [c for c in df.columns if c.endswith("_x") or c.endswith("_y")] + ["scratch"]
    return cols + SCORE_COLS if score_features else cols


def swap_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Same boards with solids and stripes swapped: balls i <-> i+8, sol_* <-> str_*, diff and label negated."""
    out = df.copy()
    for i in range(1, 8):
        for ax in ("x", "y"):
            a, b = f"b{i}_{ax}", f"b{i + 8}_{ax}"
            out[a], out[b] = df[b].to_numpy(), df[a].to_numpy()
    for p in SCORE_PARTS:
        a, b = f"sol_{p}", f"str_{p}"
        out[a], out[b] = df[b].to_numpy(), df[a].to_numpy()
    out["diff"] = -df["diff"]
    out["label"] = -df["label"]
    return out


def load_clean(labels_dir: str) -> pd.DataFrame:
    lab = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{labels_dir}/*.parquet"))])
    return lab[lab["error"].fillna("") == ""][["seed", "games", "wins_solids", "wins_stripes", "label"]]


def noise_ceiling(lab: pd.DataFrame) -> tuple[float, float]:
    """(label variance, best reachable correlation) given binomial game-to-game noise.

    Treats each game as an independent coin flip with the board's own win rate. The
    labeler reuses the same random seed for game g on both sides, which makes the
    real noise somewhat smaller, so the true ceiling is a bit higher than this.
    """
    n = lab["games"].to_numpy(float)

    def var_w(w):  # unbiased per-board variance of the win count
        p = w / n
        return p * (1 - p) * n * n / (n - 1)

    noise = float(((var_w(lab["wins_solids"]) + var_w(lab["wins_stripes"])) / n**2).mean())
    total = float(lab["label"].var())
    return total, math.sqrt(max(total - noise, 0.0) / total)


def corr_ci(r: float, n: int) -> tuple[float, float]:
    """95% interval for a correlation (Fisher z)."""
    if n < 4 or not np.isfinite(r):
        return (np.nan, np.nan)
    z, se = math.atanh(max(min(r, 0.999999), -0.999999)), 1 / math.sqrt(n - 3)
    return (math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se))


def metrics(pred: np.ndarray, y: np.ndarray) -> dict:
    ok = np.isfinite(pred)
    pred, y = pred[ok], y[ok]
    n = len(y)
    r = stats.pearsonr(pred, y).statistic if n > 2 and pred.std() > 0 else np.nan
    rho = stats.spearmanr(pred, y).statistic if n > 2 and pred.std() > 0 else np.nan
    nz = y != 0
    acc = float((np.sign(pred[nz]) == np.sign(y[nz])).mean()) if nz.any() else np.nan
    n_nz = int(nz.sum())
    acc_hw = 1.96 * math.sqrt(0.25 / n_nz) if n_nz else np.nan  # half-width under chance
    return {"n": n, "corr": r, "corr_ci": corr_ci(r, n), "spearman": rho, "spearman_ci": corr_ci(rho, n),
            "acc": acc, "acc_hw": acc_hw, "n_nonzero": n_nz}


def fit(X: pd.DataFrame, y: np.ndarray, seed: int, max_iter: int) -> HistGradientBoostingRegressor:
    m = HistGradientBoostingRegressor(
        learning_rate=0.05,
        max_iter=max_iter,
        max_leaf_nodes=31,
        min_samples_leaf=50,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=30,
        random_state=seed,
    )
    return m.fit(X, y)


def show(name: str, m: dict) -> None:
    lo, hi = m["corr_ci"]
    slo, shi = m["spearman_ci"]
    print(f"  {name:<26} corr {m['corr']:+.3f} [{lo:+.3f}, {hi:+.3f}]   "
          f"spearman {m['spearman']:+.3f} [{slo:+.3f}, {shi:+.3f}]   "
          f"pick acc {100 * m['acc']:.1f}%  (chance 50 ± {100 * m['acc_hw']:.1f}, n={m['n_nonzero']})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=0, help="use only the first n labeled boards (smoke test)")
    ap.add_argument("--test-frac", type=float, default=0.2, help="held-out share of boards (default 0.2)")
    ap.add_argument("--seed", type=int, default=0, help="seed for the split and the model")
    ap.add_argument("--max-iter", type=int, default=2000, help="max boosting rounds (early stopping usually ends sooner)")
    ap.add_argument("--score-features", action="store_true", help="add the hand-made score's per-group parts as inputs")
    ap.add_argument("--swap-aug", action="store_true", help="add a solids<->stripes swapped copy of each training board")
    ap.add_argument("--clean", default="", help="labels dir of the many-game clean test set: also report against it")
    ap.add_argument("--no-control", action="store_true", help="skip the shuffled-label control model")
    args = ap.parse_args()

    t0 = time.time()
    df = load(args.limit)
    feats = feature_cols(df, args.score_features)
    clean_seeds = set(np.loadtxt(CLEAN_SEEDS, dtype=np.int64, ndmin=1).tolist()) if os.path.exists(CLEAN_SEEDS) else set()
    is_clean = df["seed"].isin(clean_seeds).to_numpy()
    clean_boards, df = df[is_clean], df[~is_clean].reset_index(drop=True)
    print(f"clean test set: {int(is_clean.sum())} boards from {CLEAN_SEEDS} left out of training")
    rng = np.random.default_rng(args.seed)
    test = rng.random(len(df)) < args.test_frac
    tr, te = df[~test], df[test]
    if args.swap_aug:
        tr = pd.concat([tr, swap_groups(tr)], ignore_index=True)
    y_tr, y_te = tr["label"].to_numpy(), te["label"].to_numpy()
    print(f"inputs: raw positions{' + hand-made score parts' if args.score_features else ''}"
          f"{', solids<->stripes swap augmentation' if args.swap_aug else ''}")
    print(f"boards: {len(df)} (train rows {len(tr)}, held-out {len(te)}), features: {len(feats)}, "
          f"label mean {df.label.mean():+.3f} sd {df.label.std():.3f}, ties (label 0) {100 * (df.label == 0).mean():.0f}%")

    model = fit(tr[feats], y_tr, args.seed, args.max_iter)
    print(f"model: {model.n_iter_} boosting rounds, {time.time() - t0:.0f}s")

    print("\nheld-out results")
    name = "GBM" + (" +score parts" if args.score_features else " raw layout")
    pred = model.predict(te[feats])
    show(name, metrics(pred, y_te))
    if args.swap_aug:
        sym = (pred - model.predict(swap_groups(te)[feats])) / 2
        show(name + " sym", metrics(sym, y_te))
    show("hand-made score (diff)", metrics(te["diff"].to_numpy(), y_te))
    if not args.no_control:
        control = fit(tr[feats], rng.permutation(y_tr), args.seed, args.max_iter)
        show("control: shuffled lbl", metrics(control.predict(te[feats]), y_te))

    if args.clean:
        lab = load_clean(args.clean)
        cb = clean_boards.drop(columns=["label"]).merge(lab[["seed", "label"]], on="seed")
        cb4 = clean_boards.set_index("seed").loc[cb["seed"], "label"].to_numpy()
        y_c = cb["label"].to_numpy()
        var, ceil = noise_ceiling(lab)
        games = int(lab["games"].median())
        print(f"\nclean test set: {len(cb)} boards, {games} games per group, label sd {math.sqrt(var):.3f}; "
              f"best reachable corr ~{ceil:.2f} (rough, see noise_ceiling)")
        pc = model.predict(cb[feats])
        if args.swap_aug:
            pc = (pc - model.predict(swap_groups(cb)[feats])) / 2
        show(name, metrics(pc, y_c))
        show("hand-made score (diff)", metrics(cb["diff"].to_numpy(), y_c))
        show("same boards' 4-game lbl", metrics(cb4, y_c))
        if not args.no_control:
            show("control: shuffled lbl", metrics(control.predict(cb[feats]), y_c))

    print("\ntrain-set fit (for overfitting only, not a result)")
    show(name, metrics(model.predict(tr[feats]), y_tr))
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
