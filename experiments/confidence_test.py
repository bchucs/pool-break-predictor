"""How much better do the model's picks get if it only picks when it is confident?

Uses the saved GBM (models/gbm_*.pkl from train_gbm.py), so nothing is trained here. It
predicts the 999 clean boards (32 games per group, never trained on). Confidence is the size
of the predicted win-rate difference |pred|. Boards are ranked by it, and for each share kept:
  cutoff    smallest |pred| kept
  right     how often the pick matches the 32-game winner (tied boards left out)
  gain      mean win-rate gain of the picked group over the other one, in points
  true      estimated chance that the pick is really the better group. The 32-game label is
            itself noisy, so "right" understates this. Assumes the true difference is normal
            around slope * pred, with the spread left after removing binomial game noise.
Brackets are 95% bootstrap ranges over boards.

Usage:
  uv run python experiments/confidence_test.py [--model models/gbm_X.pkl]
"""

from __future__ import annotations

import argparse
import glob
import pickle

import numpy as np
import pandas as pd
from scipy.stats import norm

from signal_test import CLEAN_SEEDS, load, load_clean, noise_ceiling
from train_gbm import predict_avg

SHARES = [1.0, 0.75, 0.5, 0.4, 0.3, 0.25, 0.2, 0.1, 0.05]


def scores(p, y, share):
    k = max(1, int(round(share * len(p))))
    top = np.argsort(-np.abs(p), kind="stable")[:k]
    g = np.sign(p[top]) * y[top]
    return float((g[g != 0] > 0).mean()), float(g.mean()), float(np.abs(p[top]).min())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=sorted(glob.glob("models/gbm_*.pkl"))[-1])
    ap.add_argument("--clean", default="data/labels_semipro_clean32")
    ap.add_argument("--boot", type=int, default=4000)
    args = ap.parse_args()

    with open(args.model, "rb") as f:
        saved = pickle.load(f)
    df = load(0)
    df = df[df["seed"].isin(np.loadtxt(CLEAN_SEEDS, dtype=np.int64, ndmin=1))].drop(columns=["label"])
    lab = load_clean(args.clean)
    df = df.merge(lab[["seed", "label"]], on="seed")
    y = df["label"].to_numpy()
    p = predict_avg(saved["model"], df, saved["features"])

    total, ceil = noise_ceiling(lab)
    signal = total * ceil**2  # variance of the true differences
    slope = float((p @ y) / (p @ p))
    rest = float(np.sqrt(max(signal - slope**2 * p.var(), 1e-9)))
    true_p = norm.cdf(slope * np.abs(p) / rest)
    print(f"{args.model}: {len(y)} boards, corr {np.corrcoef(p, y)[0, 1]:+.3f}, |pred| median {np.median(np.abs(p)):.3f}")
    print(f"true difference sd ~{np.sqrt(signal):.3f}, left over after the model ~{rest:.3f}, "
          f"slope of label on prediction {slope:.2f} (1 = sizes can be taken at face value)")

    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(y), len(y)) for _ in range(args.boot)]
    print(f"\n{'kept':>5} {'boards':>6} {'cutoff':>7}  {'right':<20} {'gain (points)':<20} true")
    for s in SHARES:
        a, g, c = scores(p, y, s)
        b = np.array([scores(p[i], y[i], s)[:2] for i in boots])
        (al, gl), (ah, gh) = np.percentile(b, [2.5, 97.5], axis=0)
        t = true_p[np.abs(p) >= c].mean()
        print(f"{s:5.0%} {int(round(s * len(y))):6d} {c:7.3f}  {a:.0%} [{al:.0%}, {ah:.0%}]{'':<6} "
              f"{100 * g:+.1f} [{100 * gl:+.1f}, {100 * gh:+.1f}]{'':<4} {t:.0%}")

    print("\nseparate bands (not cumulative)")
    q = pd.qcut(np.abs(p), 5, labels=False)
    for k in range(5):
        m = q == k
        g = np.sign(p[m]) * y[m]
        print(f"  {k + 1}/5  |pred| {np.abs(p[m]).min():.3f}-{np.abs(p[m]).max():.3f}  right {(g[g != 0] > 0).mean():.0%}  "
              f"gain {100 * g.mean():+.1f}  predicted {100 * np.abs(p[m]).mean():+.1f}  true {true_p[m].mean():.0%}")


if __name__ == "__main__":
    main()
