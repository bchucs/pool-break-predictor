"""Label budget test: for the same playout compute, is it better to train on fewer boards
with clean labels (32 games per group) or many boards with noisy labels (4 games)?

Training sets (all exclude the 1,000 clean test boards):
  A  32-game, 2k     the 2,000 boards in splits/train32_seeds.txt with their 32-game labels
  B  4-game, same 2k the same 2,000 boards with their 4-game labels (same boards, 1/8 the compute)
  C  4-game, 16k     16,000 random 4-game boards: same compute as A (2,000 x 32 = 16,000 x 4)
  D  4-game curve    2k, 4k, 8k, 16k, 32k, 64k random 4-game boards, and all ~96k
  E  all + upgrade   all 4-game boards, with the 2,000 upgraded to their 32-game labels
Random draws (C, D) are repeated --repeats times with different draws; the table shows the mean
and the spread across draws; A - C is shown for each draw of C.

Model for every arm: the same GBM as signal_test.py (raw positions + layout-score parts,
solids<->stripes swap, settings from signal_test.py), with the number of rounds picked on a
15% board-level validation split of that arm's own training data. No mirror augmentation or
tuning: train_gbm.py showed they don't change the score, and leaving them out keeps this fast.

Score: correlation and pick accuracy against the 32-game labels of the 1,000 clean test boards
(prediction symmetrized over the swap). The test set is small (each corr is +-0.06), so the key
number is the paired difference "A minus C", with a bootstrap 95% interval over test boards:
both arms are scored on the same boards, which cancels most of the test-set noise.

Usage:
  uv run python experiments/label_budget_test.py                    # needs data/labels_semipro_train32
  uv run python experiments/label_budget_test.py --repeats 1 --curve 2000 8000   # quicker
Label the 2,000 boards first (about 80 CPU-hours):
  python labeling/label_breaks.py --seeds splits/train32_seeds.txt --games 32 --chunk 224 --out data/labels_semipro_train32
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from signal_test import CLEAN_SEEDS, feature_cols, load, load_clean, swap_groups

PARAMS = {"learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 50, "l2_regularization": 1.0}


def train(df: pd.DataFrame, feats: list[str], seed: int, max_iter: int) -> HistGradientBoostingRegressor:
    """Fit on df (+ swapped copies); rounds picked on a 15% board-level validation split, then refit on all."""
    rng = np.random.default_rng(seed)
    val = rng.random(len(df)) < 0.15
    fit_df = pd.concat([df[~val], swap_groups(df[~val])], ignore_index=True)
    m = HistGradientBoostingRegressor(max_iter=max_iter, early_stopping=False, random_state=seed, **PARAMS)
    m.fit(fit_df[feats], fit_df["label"].to_numpy())
    y_val = df.loc[val, "label"].to_numpy()
    corrs = [np.corrcoef(p, y_val)[0, 1] for p in m.staged_predict(df.loc[val, feats])]
    n_iter = max(10, int(round((int(np.nanargmax(corrs)) + 1) / 0.85)))
    full = pd.concat([df, swap_groups(df)], ignore_index=True)
    return HistGradientBoostingRegressor(max_iter=n_iter, early_stopping=False, random_state=seed, **PARAMS).fit(
        full[feats], full["label"].to_numpy())


def predict(m, df: pd.DataFrame, feats: list[str]) -> np.ndarray:
    return (m.predict(df[feats]) - m.predict(swap_groups(df)[feats])) / 2


def corr(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(p, y)[0, 1])


def acc(p: np.ndarray, y: np.ndarray) -> float:
    nz = y != 0
    return float((np.sign(p[nz]) == np.sign(y[nz])).mean())


def paired_diff(pa: np.ndarray, pb: np.ndarray, y: np.ndarray, n_boot: int = 2000) -> tuple[float, float, float]:
    rng = np.random.default_rng(0)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        d.append(corr(pa[i], y[i]) - corr(pb[i], y[i]))
    return corr(pa, y) - corr(pb, y), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train32", default="data/labels_semipro_train32", help="32-game labels of the 2,000 training boards")
    ap.add_argument("--clean", default="data/labels_semipro_clean32", help="32-game labels of the clean test boards")
    ap.add_argument("--repeats", type=int, default=3, help="random draws per 4-game arm")
    ap.add_argument("--curve", type=int, nargs="*", default=[2000, 4000, 8000, 16000, 32000, 64000])
    ap.add_argument("--max-iter", type=int, default=1000)
    args = ap.parse_args()
    t0 = time.time()

    df = load(0)
    feats = feature_cols(df, score_features=True)
    clean_seeds = np.loadtxt(CLEAN_SEEDS, dtype=np.int64, ndmin=1)
    is_clean = df["seed"].isin(clean_seeds).to_numpy()
    test, pool = df[is_clean], df[~is_clean].reset_index(drop=True)
    lab_test = load_clean(args.clean)
    test = test.drop(columns=["label"]).merge(lab_test[["seed", "label"]], on="seed")
    y = test["label"].to_numpy()

    lab32 = load_clean(args.train32)[["seed", "label"]].rename(columns={"label": "label32"})
    b2k = pool.merge(lab32, on="seed")  # the 2,000 boards, both labels
    print(f"pool: {len(pool)} 4-game boards; 32-game training boards: {len(b2k)}; clean test boards: {len(test)}")

    rows, preds = [], {}

    def run(name: str, data: pd.DataFrame, seed: int) -> np.ndarray:
        t = time.time()
        p = predict(train(data, feats, seed, args.max_iter), test, feats)
        rows.append({"arm": name, "boards": len(data), "seed": seed, "corr": corr(p, y), "acc": acc(p, y)})
        print(f"  {name:<22} {len(data):>6} boards  seed {seed}  corr {corr(p, y):+.3f}  acc {100 * acc(p, y):.1f}%  "
              f"({time.time() - t:.0f}s)", flush=True)
        return p

    preds["A"] = run("A 32-game, 2k", b2k.assign(label=b2k["label32"]), 0)
    preds["B"] = run("B 4-game, same 2k", b2k, 0)
    n_c = 8 * len(b2k)
    preds_c = [run("C 4-game, equal compute", pool.sample(n_c, random_state=r), r) for r in range(args.repeats)]
    for n in args.curve:
        if n != n_c:
            for r in range(args.repeats):
                run("D 4-game curve", pool.sample(min(n, len(pool)), random_state=100 + r), r)
    preds["all"] = run("D 4-game, all", pool, 0)
    up = pool.merge(lab32, on="seed", how="left")
    up["label"] = up["label32"].fillna(up["label"])
    preds["E"] = run("E all + upgrade", up.drop(columns=["label32"]), 0)

    res = pd.DataFrame(rows)
    summary = res.groupby(["arm", "boards"]).agg(corr=("corr", "mean"), corr_sd=("corr", "std"), acc=("acc", "mean"),
                                                 draws=("seed", "count")).reset_index().sort_values(["arm", "boards"])
    print("\nsummary (clean test set, 32-game labels; corr_sd = spread across random draws)")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\npaired differences in corr on the same test boards (95% bootstrap interval)")
    for r, pc in enumerate(preds_c):
        d, lo, hi = paired_diff(preds["A"], pc, y)
        print(f"  A - C{r:<3} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]   32-game 2k vs 4-game 16k (same compute), draw {r}")
    for a, b, what in [("A", "B", "32-game vs 4-game labels on the same 2k boards"),
                       ("E", "all", "upgrading 2k of the full set to 32 games")]:
        d, lo, hi = paired_diff(preds[a], preds[b], y)
        print(f"  {a} - {b:<4} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]   {what}")

    out = f"reports/label_budget_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    res.to_csv(out, index=False)
    print(f"\n-> {out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
