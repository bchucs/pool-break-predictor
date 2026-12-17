"""Extra-target test (idea 7): can the other numbers in the label files (each group's win
rate, game length in shots) help predict the solids-minus-stripes label?

What the labels record per board, per group, over 4 games: wins, draws, and shots = mean
length of the game in shots (both players together, not the shooter's own shots).

Arms (all on the F12 features from core/board_features.py, same GBM as feature_test.py):
  diff        today's setup: one model on label = (wins_sol - wins_str) / 4, swap-augmented
  per-group   one model on a board seen from one group's side: own group's features, the
              other group's features, neutral features -> that group's win rate (wins / 4).
              Each board gives two rows (solids' view, stripes' view). Prediction =
              f(solids view) - f(stripes view). The model also has to learn the part both
              groups share (how winnable the table is for the player at it).
  diff+stack  diff model with 2 extra inputs: out-of-fold predictions (5 folds) of game
              length (mean of the two groups' shots) and of the player's overall win rate
              (mean of the two win rates)
  blend       the average of the diff and per-group predictions

Scores: corr and pick accuracy on the dev set (4-game labels) and the clean set (32-game
labels), paired differences against "diff" with bootstrap 95% intervals. Seeds are averaged.

Usage:
  uv run python experiments/aux_target_test.py
  uv run python experiments/aux_target_test.py --seeds 1    # quicker
"""

from __future__ import annotations

import argparse
import glob
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from feature_test import IDEA1, IDEA1_NEUTRAL, IDEA2, IDEA2_NEUTRAL, PARAMS, acc, corr, grp, paired_diff, predict, train
from signal_test import CLEAN_SEEDS, LABEL_DIR, SCORE_COLS, SCORE_PARTS, load, load_clean

GROUP_NAMES = SCORE_PARTS + IDEA1 + IDEA2
NEUTRAL = ["eight_q"] + IDEA1_NEUTRAL + IDEA2_NEUTRAL


def views(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each board from solids' side and from stripes' side: own_X, opp_X, neutral columns, target wr."""
    out = []
    for me, them, wins in (("sol", "str", "wins_solids"), ("str", "sol", "wins_stripes")):
        v = pd.DataFrame({f"own_{n}": df[f"{me}_{n}"].to_numpy() for n in dict.fromkeys(GROUP_NAMES)})
        for n in dict.fromkeys(GROUP_NAMES):
            v[f"opp_{n}"] = df[f"{them}_{n}"].to_numpy()
        for n in NEUTRAL:
            v[n] = df[n].to_numpy()
        if wins in df:
            v["wr"] = (df[wins] / df["games"]).to_numpy()
        out.append(v)
    return out[0], out[1]


def fit_rounds(X, y, Xv, yv, seed, max_iter, score):
    m = HistGradientBoostingRegressor(max_iter=max_iter, early_stopping=False, random_state=seed, **PARAMS).fit(X, y)
    s = [score(p, yv) for p in m.staged_predict(Xv)]
    return max(10, int(round((int(np.nanargmax(s)) + 1) / 0.85)))


def train_per_group(df: pd.DataFrame, seed: int, max_iter: int):
    rng = np.random.default_rng(seed)
    val = rng.random(len(df)) < 0.15
    s_tr, t_tr = views(df[~val])
    s_v, t_v = views(df[val])
    X = pd.concat([s_tr, t_tr], ignore_index=True)
    feats = [c for c in X.columns if c != "wr"]
    y_val = df.loc[val, "label"].to_numpy()
    m = HistGradientBoostingRegressor(max_iter=max_iter, early_stopping=False, random_state=seed, **PARAMS)
    m.fit(X[feats], X["wr"])
    corrs = [corr(a - b, y_val) for a, b in zip(m.staged_predict(s_v[feats]), m.staged_predict(t_v[feats]))]
    n_iter = max(10, int(round((int(np.nanargmax(corrs)) + 1) / 0.85)))
    s_all, t_all = views(df)
    X = pd.concat([s_all, t_all], ignore_index=True)
    m = HistGradientBoostingRegressor(max_iter=n_iter, early_stopping=False, random_state=seed, **PARAMS)
    return m.fit(X[feats], X["wr"]), feats


def predict_per_group(m, feats, df):
    s, t = views(df)
    return m.predict(s[feats]) - m.predict(t[feats])


def aux_model(df, feats, target, seed, max_iter):
    """Symmetric target (same under the group swap): fit on the board + its swap, rounds by validation."""
    from feature_test import swap
    rng = np.random.default_rng(seed + 7)
    val = rng.random(len(df)) < 0.15
    tr = pd.concat([df[~val], swap(df[~val])], ignore_index=True)
    n = fit_rounds(tr[feats], tr[target], df.loc[val, feats], df.loc[val, target].to_numpy(), seed, max_iter, corr)
    full = pd.concat([df, swap(df)], ignore_index=True)
    return HistGradientBoostingRegressor(max_iter=n, early_stopping=False, random_state=seed, **PARAMS).fit(
        full[feats], full[target])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="data/board_features_100k.parquet")
    ap.add_argument("--clean", default="data/labels_semipro_clean32")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--max-iter", type=int, default=1500)
    args = ap.parse_args()
    t0 = time.time()

    df = load(0)
    lab = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{LABEL_DIR}/*.parquet"))])
    lab = lab[lab["error"].fillna("") == ""][["seed", "games", "wins_solids", "wins_stripes", "shots_solids", "shots_stripes"]]
    bf = pd.read_parquet(args.features)
    bf = bf.drop(columns=[c for c in bf.columns if c != "seed" and c in df.columns])
    df = df.merge(bf, on="seed").merge(lab, on="seed")
    df["game_len"] = (df["shots_solids"] + df["shots_stripes"]) / 2
    df["overall_wr"] = (df["wins_solids"] + df["wins_stripes"]) / (2 * df["games"])

    is_clean = df["seed"].isin(np.loadtxt(CLEAN_SEEDS, dtype=np.int64, ndmin=1)).to_numpy()
    test, pool = df[is_clean], df[~is_clean].reset_index(drop=True)
    test = test.drop(columns=["label"]).merge(load_clean(args.clean)[["seed", "label"]], on="seed")
    dev_mask = np.random.default_rng(12345).random(len(pool)) < 0.10  # same dev split as feature_test.py
    tr, dev = pool[~dev_mask].reset_index(drop=True), pool[dev_mask].reset_index(drop=True)
    y_c, y_d = test["label"].to_numpy(), dev["label"].to_numpy()
    print(f"train {len(tr)}, dev {len(dev)}, clean {len(test)}")
    print(f"label sd {tr.label.std():.3f}; game length mean {tr.game_len.mean():.1f} sd {tr.game_len.std():.1f}; "
          f"overall win rate mean {tr.overall_wr.mean():.3f}")

    f12 = list(dict.fromkeys(SCORE_COLS + grp(IDEA1) + IDEA1_NEUTRAL + grp(IDEA2) + IDEA2_NEUTRAL))
    stack = f12 + ["p_game_len", "p_overall_wr"]

    # out-of-fold aux predictions on train; full-train aux models for dev and clean
    t = time.time()
    folds = np.random.default_rng(99).integers(0, 5, len(tr))
    for target, col in (("game_len", "p_game_len"), ("overall_wr", "p_overall_wr")):
        tr[col] = np.nan
        for k in range(5):
            m = aux_model(tr[folds != k].reset_index(drop=True), f12, target, k, args.max_iter)
            tr.loc[folds == k, col] = m.predict(tr.loc[folds == k, f12])
        m = aux_model(tr, f12, target, 0, args.max_iter)
        dev[col], test[col] = m.predict(dev[f12]), m.predict(test[f12])
        print(f"  aux {target:<10} oof corr with its target {corr(tr[col], tr[target]):+.3f}, "
              f"corr with label {corr(tr[col], tr['label']):+.3f}  ({time.time() - t:.0f}s)", flush=True)

    preds, rows = {}, []

    def report(name, pc, pd_, t):
        preds[name] = (pc, pd_)
        rows.append({"arm": name, "clean_corr": corr(pc, y_c), "clean_acc": acc(pc, y_c),
                     "dev_corr": corr(pd_, y_d), "dev_acc": acc(pd_, y_d)})
        print(f"  {name:<11} clean corr {corr(pc, y_c):+.3f} acc {100 * acc(pc, y_c):.1f}%   "
              f"dev corr {corr(pd_, y_d):+.3f} acc {100 * acc(pd_, y_d):.1f}%  ({time.time() - t:.0f}s)", flush=True)

    t = time.time()
    ms = [train(tr, f12, s, args.max_iter) for s in range(args.seeds)]
    report("diff", np.mean([predict(m, test, f12) for m in ms], 0), np.mean([predict(m, dev, f12) for m in ms], 0), t)
    t = time.time()
    mg = [train_per_group(tr, s, args.max_iter) for s in range(args.seeds)]
    report("per-group", np.mean([predict_per_group(m, f, test) for m, f in mg], 0),
           np.mean([predict_per_group(m, f, dev) for m, f in mg], 0), t)
    t = time.time()
    msk = [train(tr, stack, s, args.max_iter) for s in range(args.seeds)]
    report("diff+stack", np.mean([predict(m, test, stack) for m in msk], 0),
           np.mean([predict(m, dev, stack) for m in msk], 0), t)
    z = lambda p: (p - p.mean()) / p.std()  # noqa: E731
    report("blend", (z(preds["diff"][0]) + z(preds["per-group"][0])) / 2,
           (z(preds["diff"][1]) + z(preds["per-group"][1])) / 2, time.time())

    print("\npaired differences in corr vs diff (95% bootstrap interval)")
    for name in ("per-group", "diff+stack", "blend"):
        dc = paired_diff(preds[name][0], preds["diff"][0], y_c)
        dd = paired_diff(preds[name][1], preds["diff"][1], y_d)
        print(f"  {name:<11} clean {dc[0]:+.3f} [{dc[1]:+.3f}, {dc[2]:+.3f}]   dev {dd[0]:+.3f} [{dd[1]:+.3f}, {dd[2]:+.3f}]")
    out = f"reports/aux_target_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\n-> {out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
