"""Pick the boards for the clean test set and write their seeds to a text file.

The clean test set is a fixed, random sample of boards that already have fast-bot
4-game labels. They get relabeled with many more games (label_breaks.py --seeds
... --games 32), and every model must leave them out of training. signal_test.py
--clean does that and scores the model against the clean labels.

Usage:
  uv run python experiments/clean_test_set.py                 # 1000 boards -> splits/clean_test_seeds.txt
  uv run python experiments/clean_test_set.py --n 500 --out splits/clean_test_seeds_500.txt
  # 32-game TRAINING boards for the label-budget test (never the clean test boards)
  uv run python experiments/clean_test_set.py --n 2000 --seed 777 --out splits/train32_seeds.txt --exclude splits/clean_test_seeds.txt
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels", default="data/labels_semipro_fast")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=12345, help="random seed for the sample")
    ap.add_argument("--out", default="splits/clean_test_seeds.txt")
    ap.add_argument("--exclude", nargs="*", default=[], help="seed files whose boards may not be drawn")
    a = ap.parse_args()

    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists; the clean set must stay fixed. Delete it by hand to redraw.")
    lab = pd.concat([pd.read_parquet(f, columns=["seed", "error"]) for f in sorted(glob.glob(f"{a.labels}/*.parquet"))])
    seeds = np.sort(lab.loc[lab["error"].fillna("") == "", "seed"].unique())
    for f in a.exclude:
        seeds = np.setdiff1d(seeds, np.loadtxt(f, dtype=np.int64, ndmin=1))
    pick = np.sort(np.random.default_rng(a.seed).choice(seeds, size=a.n, replace=False))
    np.savetxt(a.out, pick, fmt="%d")
    print(f"{a.n} of {len(seeds)} fast-labeled boards -> {a.out}")


if __name__ == "__main__":
    main()
