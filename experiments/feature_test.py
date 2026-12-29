"""Feature test: do order-free and relational features (core/board_features.py) beat raw
ball positions in the GBM?

Arms (same GBM and training data for all; only the inputs change):
  base       raw positions (cue + balls 1-15) + layout-score parts: today's model
  F1         layout-score parts + order-free group summaries (idea 1), no raw positions
  F12        F1 + ball relationships (idea 2)
  F12+raw    F12 + the raw positions again (do they still add anything?)

Data: all 4-game boards except the 1,000 clean test boards. 10% of them (by board) is a dev
set; the model trains on the other 90%. Each arm is trained with --seeds model seeds (rounds
picked on a 15% validation slice of the training boards, as in label_budget_test.py) and the
seeds' predictions are averaged. Every model gets the solids<->stripes swap augmentation and
its prediction is symmetrized over the swap. No mirror augmentation: the new features are
mirror-invariant by construction, and train_gbm.py showed mirroring doesn't help the base.

Scores: corr and pick accuracy on the dev set (4-game labels, ~9.6k boards: noisy labels but
many boards) and on the clean set (32-game labels, 1,000 boards). The key numbers are the
paired differences against base, with bootstrap 95% intervals, on both sets.

Then a grouped permutation importance for F12 on the dev set: each feature's sol_ and str_
columns are shuffled together and the drop in corr is reported.

Usage:
  uv run python core/board_features.py --out data/board_features_100k.parquet --workers 10   # once, ~3 min
  uv run python experiments/feature_test.py
  uv run python experiments/feature_test.py --seeds 1 --no-importance                         # quicker
  uv run python experiments/feature_test.py --save F12                                        # also keep that arm's models
"""

from __future__ import annotations

import argparse
import os
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from signal_test import CLEAN_SEEDS, SCORE_COLS, load, load_clean

PARAMS = {"learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 50, "l2_regularization": 1.0}

RAW = ["bcue_x", "bcue_y"] + [f"b{i}_{a}" for i in range(1, 16) for a in ("x", "y")] + ["scratch"]
# per-group feature names (without sol_/str_) from core/board_features.py
IDEA1 = (["n_left"] + [f"{n}_s{i}" for n in ("q", "area", "maxp") for i in range(1, 8)]
         + ["q_min", "q_mean", "logq", "n_easy", "n_mid", "pnow_1", "pnow_2", "n_now", "fx_mean", "fy_mean",
            "spread", "span", "pocket_d_mean", "n_near_pocket", "n_near_rail", "tour"])
IDEA1_NEUTRAL = ["eight_maxp", "eight_area", "eight_open", "eight_fx", "eight_fy", "eight_pocket_d",
                 "cue_fx", "cue_fy", "cue_rail_d", "scratch"]
IDEA2 = ["clu_n", "clu_max", "clu_mixed", "n_tight", "n_tight_opp", "fut_q_min", "fut_q_mean", "fut_logq",
         "fut_area_mean", "fut_n_dead", "opp_blocks", "self_blocks", "eight_near", "eight_fut_maxp",
         "eight_fut_area", "eight_fut_open", "cue_d_best", "cue_d_near"]
IDEA2_NEUTRAL = ["eight_clu"]


def grp(names: list[str]) -> list[str]:
    return [f"{g}_{n}" for g in ("sol", "str") for n in names]


def swap(df: pd.DataFrame) -> pd.DataFrame:
    """Solids <-> stripes: balls i <-> i+8, every sol_X <-> str_X, diff and label negated."""
    out = df.copy()
    for i in range(1, 8):
        for a in ("x", "y"):
            out[f"b{i}_{a}"], out[f"b{i + 8}_{a}"] = df[f"b{i + 8}_{a}"].to_numpy(), df[f"b{i}_{a}"].to_numpy()
    for c in df.columns:
        if c.startswith("sol_") and "str_" + c[4:] in df.columns:
            out[c], out["str_" + c[4:]] = df["str_" + c[4:]].to_numpy(), df[c].to_numpy()
    out["diff"], out["label"] = -df["diff"], -df["label"]
    return out


def train(df: pd.DataFrame, feats: list[str], seed: int, max_iter: int) -> HistGradientBoostingRegressor:
    rng = np.random.default_rng(seed)
    val = rng.random(len(df)) < 0.15
    fit_df = pd.concat([df[~val], swap(df[~val])], ignore_index=True)
    m = HistGradientBoostingRegressor(max_iter=max_iter, early_stopping=False, random_state=seed, **PARAMS)
    m.fit(fit_df[feats], fit_df["label"].to_numpy())
    y_val = df.loc[val, "label"].to_numpy()
    corrs = [np.corrcoef(p, y_val)[0, 1] for p in m.staged_predict(df.loc[val, feats])]
    n_iter = max(10, int(round((int(np.nanargmax(corrs)) + 1) / 0.85)))
    full = pd.concat([df, swap(df)], ignore_index=True)
    return HistGradientBoostingRegressor(max_iter=n_iter, early_stopping=False, random_state=seed, **PARAMS).fit(
        full[feats], full["label"].to_numpy())


def predict(m, df: pd.DataFrame, feats: list[str]) -> np.ndarray:
    return (m.predict(df[feats]) - m.predict(swap(df)[feats])) / 2


def corr(p, y) -> float:
    return float(np.corrcoef(p, y)[0, 1])


def acc(p, y) -> float:
    nz = y != 0
    return float((np.sign(p[nz]) == np.sign(y[nz])).mean())


def paired_diff(pa, pb, y, n_boot: int = 2000) -> tuple[float, float, float]:
    rng = np.random.default_rng(0)
    d = [corr(pa[i], y[i]) - corr(pb[i], y[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n_boot))]
    return corr(pa, y) - corr(pb, y), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="data/board_features_100k.parquet")
    ap.add_argument("--clean", default="data/labels_semipro_clean32")
    ap.add_argument("--seeds", type=int, default=3, help="model seeds averaged per arm")
    ap.add_argument("--dev-frac", type=float, default=0.10)
    ap.add_argument("--max-iter", type=int, default=1500)
    ap.add_argument("--no-importance", action="store_true")
    ap.add_argument("--save", nargs="+", default=[], choices=["base", "F1", "F12", "F12+raw"], metavar="ARM",
                    help="save these arms' models to models/feature_test_<arm>_<timestamp>.pkl (default: save nothing)")
    args = ap.parse_args()
    t0 = time.time()

    df = load(0)
    bf = pd.read_parquet(args.features)
    bf = bf.drop(columns=[c for c in bf.columns if c != "seed" and c in df.columns])  # scratch, sol/str_n_left
    df = df.merge(bf, on="seed", how="inner")
    is_clean = df["seed"].isin(np.loadtxt(CLEAN_SEEDS, dtype=np.int64, ndmin=1)).to_numpy()
    test, pool = df[is_clean], df[~is_clean].reset_index(drop=True)
    test = test.drop(columns=["label"]).merge(load_clean(args.clean)[["seed", "label"]], on="seed")
    dev_mask = np.random.default_rng(12345).random(len(pool)) < args.dev_frac
    tr, dev = pool[~dev_mask].reset_index(drop=True), pool[dev_mask].reset_index(drop=True)
    y_c, y_d = test["label"].to_numpy(), dev["label"].to_numpy()
    print(f"train {len(tr)} boards, dev {len(dev)} (4-game labels), clean {len(test)} (32-game labels)")

    f1 = SCORE_COLS + grp(IDEA1) + IDEA1_NEUTRAL
    f12 = f1 + grp(IDEA2) + IDEA2_NEUTRAL
    arms = {"base": RAW + SCORE_COLS, "F1": f1, "F12": f12, "F12+raw": f12 + [c for c in RAW if c not in f12]}
    arms = {k: list(dict.fromkeys(v)) for k, v in arms.items()}
    missing = sorted({c for v in arms.values() for c in v} - set(df.columns))
    if missing:
        raise SystemExit(f"missing columns: {missing}")

    preds, models, rows = {}, {}, []
    for name, feats in arms.items():
        t = time.time()
        ms = [train(tr, feats, s, args.max_iter) for s in range(args.seeds)]
        pc = np.mean([predict(m, test, feats) for m in ms], axis=0)
        pd_ = np.mean([predict(m, dev, feats) for m in ms], axis=0)
        preds[name], models[name] = (pc, pd_), ms
        rows.append({"arm": name, "features": len(feats), "rounds": int(np.mean([m.n_iter_ for m in ms])),
                     "clean_corr": corr(pc, y_c), "clean_acc": acc(pc, y_c),
                     "dev_corr": corr(pd_, y_d), "dev_acc": acc(pd_, y_d)})
        r = rows[-1]
        print(f"  {name:<8} {len(feats):>4} feats  {r['rounds']:>5} rounds  clean corr {r['clean_corr']:+.3f} "
              f"acc {100 * r['clean_acc']:.1f}%   dev corr {r['dev_corr']:+.3f} acc {100 * r['dev_acc']:.1f}%  "
              f"({time.time() - t:.0f}s)", flush=True)

    print("\npaired differences in corr vs base (95% bootstrap interval)")
    for name in arms:
        if name == "base":
            continue
        dc = paired_diff(preds[name][0], preds["base"][0], y_c)
        dd = paired_diff(preds[name][1], preds["base"][1], y_d)
        print(f"  {name:<8} clean {dc[0]:+.3f} [{dc[1]:+.3f}, {dc[2]:+.3f}]   dev {dd[0]:+.3f} [{dd[1]:+.3f}, {dd[2]:+.3f}]")
    d = paired_diff(preds["F12"][0], preds["F1"][0], y_c)
    dd = paired_diff(preds["F12"][1], preds["F1"][1], y_d)
    print(f"  F12 - F1  clean {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]   dev {dd[0]:+.3f} [{dd[1]:+.3f}, {dd[2]:+.3f}]   (relationships on top of idea 1)")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    pd.DataFrame(rows).to_csv(f"reports/feature_test_{stamp}.csv", index=False)

    for name in args.save:  # one file per arm: all its seeds' models; average predict() over them
        os.makedirs("models", exist_ok=True)
        path = f"models/feature_test_{name}_{stamp}.pkl"
        with open(path, "wb") as f:
            pickle.dump({"models": models[name], "features": arms[name], "params": PARAMS, "arm": name}, f)
        print(f"saved {name}: {len(models[name])} models -> {path}")

    if not args.no_importance:
        feats, ms = arms["F12"], models["F12"]
        base_c = corr(np.mean([predict(m, dev, feats) for m in ms], axis=0), y_d)
        groups = {}
        for c in feats:
            groups.setdefault(c[4:] if c[:4] in ("sol_", "str_") else c, []).append(c)
        rng = np.random.default_rng(0)
        imp = []
        for g, cols in groups.items():
            sh = dev.copy()
            perm = rng.permutation(len(dev))
            for c in cols:
                sh[c] = dev[c].to_numpy()[perm]
            imp.append((g, base_c - corr(np.mean([predict(m, sh, feats) for m in ms], axis=0), y_d)))
        imp = pd.DataFrame(imp, columns=["feature", "corr_drop"]).sort_values("corr_drop", ascending=False)
        imp.to_csv(f"reports/feature_importance_{stamp}.csv", index=False)
        print("\nF12 grouped permutation importance on dev (drop in corr; noise level ~0.002)")
        print(imp.head(25).to_string(index=False, float_format=lambda v: f"{v:+.4f}"))

    print(f"\n-> reports/feature_test_{stamp}.csv  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
