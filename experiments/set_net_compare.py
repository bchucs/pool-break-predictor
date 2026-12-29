"""Compare trained set networks (experiments/set_net.py) with the saved GBM.

The variant is chosen on the dev boards (4-game labels). Only then is it scored on the clean boards
(32-game labels), against the saved GBM on the same boards. Brackets are bootstrap 95% ranges over boards.
They cover the luck of which boards were drawn, not the luck of one training run.

--average scores the mean prediction of all the runs instead of choosing one (for repeat runs of one variant).
--f12 adds the averaged feature-test GBM (feature_test.py --save F12), on the dev boards too, since it never
trained on them.

Usage:
  uv run python experiments/set_net_compare.py --runs data/setnet/runs
  uv run python experiments/set_net_compare.py --runs data/setnet/runs2 --average --f12 models/feature_test_F12_<stamp>.pkl
"""

from __future__ import annotations

import argparse
import glob
import os
import pickle

import numpy as np
import pandas as pd

from feature_test import predict
from signal_test import CLEAN_SEEDS, load, load_clean
from train_gbm import predict_avg


def corr(p, y):
    return float(np.corrcoef(p, y)[0, 1])


def acc(p, y):
    nz = y != 0
    return float((np.sign(p[nz]) == np.sign(y[nz])).mean())


def rng_of(f, n, boot):
    r = np.random.default_rng(0)
    return np.percentile([f(r.integers(0, n, n)) for _ in range(boot)], [2.5, 97.5])


def show(name, ps, y, boot):
    """ps: one prediction array, or two for a paired difference (first minus second)."""
    out = []
    for m, k, u in ((corr, 1, ""), (acc, 100, "%")):
        f = lambda i: m(ps[0][i], y[i]) - (m(ps[1][i], y[i]) if len(ps) == 2 else 0)  # noqa: E731
        lo, hi = rng_of(f, len(y), boot)
        d = 3 if k == 1 else 1
        out.append(f"{k * f(np.arange(len(y))):+.{d}f}{u} [{k * lo:+.{d}f}, {k * hi:+.{d}f}]")
    print(f"  {name:<22} corr {out[0]}   right {out[1]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="data/setnet/runs")
    ap.add_argument("--data", default="data/set_data.npz")
    ap.add_argument("--gbm", default=sorted(glob.glob("models/gbm_*.pkl"))[-1])
    ap.add_argument("--average", action="store_true", help="average the runs instead of choosing one on dev")
    ap.add_argument("--f12", default="", help="saved feature-test models to compare with")
    ap.add_argument("--features", default="data/board_features_100k.parquet")
    ap.add_argument("--boot", type=int, default=4000)
    args = ap.parse_args()

    z = np.load(args.data)
    split, seed, label = z["split"], z["seed"], z["label"].astype(float)
    y = {n: label[split == s] for n, s in (("dev", 1), ("clean", 2))}
    pred = {}
    for d in sorted(glob.glob(f"{args.runs}/*/")):
        name = os.path.basename(d[:-1])
        for n, s in (("dev", 1), ("clean", 2)):
            sd, p = np.load(f"{d}pred_{n}.npy")
            assert (sd.astype(np.int64) == seed[split == s]).all(), f"{d}: seeds don't match {args.data}"
            pred[name, n] = p
    names = sorted({k[0] for k in pred})

    print(f"dev, {len(y['dev'])} boards")
    for n in names:
        show(n, [pred[n, "dev"]], y["dev"], args.boot)
    if args.average:
        best = f"mean of {len(names)} runs"
        for s in y:
            pred[best, s] = np.mean([pred[n, s] for n in names], axis=0)
        show(best, [pred[best, "dev"]], y["dev"], args.boot)
    else:
        best = max(names, key=lambda n: corr(pred[n, "dev"], y["dev"]))
    for n in names:
        if n != best and not args.average:
            show(f"{best} - {n}", [pred[best, "dev"], pred[n, "dev"]], y["dev"], args.boot)

    with open(args.gbm, "rb") as f:
        saved = pickle.load(f)
    full = load(0)
    f12 = {}
    if args.f12:
        with open(args.f12, "rb") as f:
            m = pickle.load(f)
        bf = pd.read_parquet(args.features)
        d = full.merge(bf.drop(columns=[c for c in bf.columns if c != "seed" and c in full.columns]), on="seed")
        d = d.set_index("seed", drop=False)
        for n, s in (("dev", 1), ("clean", 2)):
            x = d.loc[seed[split == s]].reset_index(drop=True)
            f12[n] = np.mean([predict(k, x, m["features"]) for k in m["models"]], axis=0)
        show("F12 GBM", [f12["dev"]], y["dev"], args.boot)
        show(f"{best} - F12 GBM", [pred[best, "dev"], f12["dev"]], y["dev"], args.boot)
    df = full
    df = df[df["seed"].isin(np.loadtxt(CLEAN_SEEDS, dtype=np.int64, ndmin=1))].drop(columns=["label"])
    df = df.merge(load_clean("data/labels_semipro_clean32")[["seed", "label"]], on="seed").set_index("seed", drop=False)
    df = df.loc[seed[split == 2]].reset_index(drop=True)
    assert np.allclose(df["label"], y["clean"], atol=1e-6)
    g = predict_avg(saved["model"], df, saved["features"])
    p, yc = pred[best, "clean"], y["clean"]
    print(f"\nclean, {len(yc)} boards; {'averaged' if args.average else 'chosen on dev'}: {best}")
    if args.average:
        for n in names:
            print(f"  {n:<22} corr {corr(pred[n, 'clean'], yc):+.3f}   right {100 * acc(pred[n, 'clean'], yc):.1f}%")
    show(best, [p], yc, args.boot)
    show("saved GBM", [g], yc, args.boot)
    show(f"{best} - saved GBM", [p, g], yc, args.boot)
    if f12:
        show("F12 GBM", [f12["clean"]], yc, args.boot)
        show(f"{best} - F12 GBM", [p, f12["clean"]], yc, args.boot)
    print(f"  same pick as the saved GBM on {100 * (np.sign(p) == np.sign(g)).mean():.0f}% of boards, correlation of the two {corr(p, g):.2f}")


if __name__ == "__main__":
    main()
