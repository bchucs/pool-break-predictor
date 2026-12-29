"""Does the first turn say who wins? Test of a cheaper label for a post-break board.

For each board, player A (at the table after the break) plays only the first turn,
--games times as solids and --games times as stripes, then the opponent plays one
turn. Game seeds start at 50, so no game is shared with the 32-game labels (0-31):
the comparison can't profit from the same luck being in both.

Labels compared, each as solids minus stripes, averaged over the games:
  balls1   balls A legally makes in the first turn (the 8 for the win counts as one)
  net2     balls1 minus the balls the opponent makes in the turn after it
The yardstick is the 32-game win rate difference (data/labels_semipro_clean32).

Boards: a fixed random 300 of the clean test boards, in splits/first_turn_seeds.txt.

Usage:
  uv run python experiments/first_turn_test.py run --workers 3
  uv run python experiments/first_turn_test.py report
"""

from __future__ import annotations

import argparse
import glob
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

SEEDS = "splits/first_turn_seeds.txt"
OUT = "data/first_turn_semipro.parquet"
FULL_OUT = "data/first_turn_full_game_time.parquet"
WINS = "data/labels_semipro_clean32"
G0 = 50


def pick_seeds(n=300):
    if not os.path.exists(SEEDS):
        lab = load_wins()
        clean = np.sort(lab.seed.to_numpy())
        np.savetxt(SEEDS, np.sort(np.random.default_rng(2026).choice(clean, n, replace=False)), fmt="%d")
    return np.loadtxt(SEEDS, dtype=np.int64)


def load_wins():
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{WINS}/*.parquet"))])
    return d[d["error"].fillna("") == ""]


def play_board(job):
    from core.bot import SOLIDS, STRIPES, layout_from_break, play_game

    row, games, skill, full = job
    balls, cue = layout_from_break(row)
    out = []
    for name, grp, opp in (("solids", SOLIDS, STRIPES), ("stripes", STRIPES, SOLIDS)):
        for g in range(G0, G0 + games):
            t0 = time.perf_counter()
            winner, n, hist = play_game(balls, cue, grp, skill, seed=int(row["seed"]) * 100 + g, log=True,
                                        max_turns=None if full else 2)
            rec = {"seed": int(row["seed"]), "group": name, "game": g, "winner": winner or "", "shots": n,
                   "secs": time.perf_counter() - t0, "bih": cue is None}
            first = []
            for h in hist:  # A's first turn
                if h["player"] != "A":
                    break
                first.append(h)
            second = []
            for h in hist[len(first):]:
                if h["player"] != "B":
                    break
                second.append(h)
            for k, turn, own in ((1, first, grp), (2, second, opp)):
                good = [h for h in turn if h["res"] in ("continue", "win")]
                rec[f"balls{k}"] = sum(b in own or b == "8" for h in good for b in h["pocketed"])
                rec[f"shots{k}"] = len(turn)
                rec[f"end{k}"] = "" if not turn else ("safety" if turn[-1]["safety"] and turn[-1]["res"] == "turnover"
                                                      else turn[-1]["res"])
                rec[f"secs{k}"] = sum(h["secs"] for h in turn)
            out.append(rec)
    return out


def run(a):
    seeds = pick_seeds()
    df = pd.read_parquet(a.breaks)
    df = df[df["seed"].isin(set(seeds.tolist()))].sort_values("seed")
    if a.limit:
        df = df.sample(a.limit, random_state=1)
    rows = df.to_dict("records")
    t0, res = time.time(), []
    with Pool(a.workers) as pool:
        if a.time_full:  # a few whole games, only to compare the cost
            jobs = [(r, 1, a.skill, True) for r in rows[:: max(1, len(rows) // a.time_full)]]
            full = [x for b in pool.imap_unordered(play_board, jobs) for x in b]
            pd.DataFrame(full).to_parquet(a.full_out, index=False)
        for i, b in enumerate(pool.imap_unordered(play_board, [(r, a.games, a.skill, False) for r in rows])):
            res += b
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{len(rows)} boards, {(time.time() - t0) / 60:.1f} min", flush=True)
    pd.DataFrame(res).to_parquet(a.out, index=False)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {a.out}")


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def report(a):
    d = pd.read_parquet(a.out)
    d["net2"] = d.balls1 - d.balls2
    d["runout"] = (d.winner == "A").astype(float)
    n = int(d.groupby(["seed", "group"]).size().iloc[0])
    w = load_wins().set_index("seed")
    seeds = np.sort(d.seed.unique())
    w = w.loc[seeds]
    nw = int(w.games.iloc[0])
    win = w.label.to_numpy()
    pq = sum((w[f"wins_{g}"] / nw) * (1 - w[f"wins_{g}"] / nw) for g in ("solids", "stripes")).to_numpy()
    win_noise = pq / (nw - 1)  # per-board noise variance of the win label

    print(f"{len(seeds)} boards, {n} games per group; yardstick: {nw}-game win difference")
    print(d.groupby("group")[["balls1", "shots1", "balls2", "runout"]].mean().round(3))
    print("first turn ends in:", d.end1.value_counts(normalize=True).round(3).to_dict())

    arr = {}
    for m in ("balls1", "net2"):
        p = d.pivot_table(index="seed", columns=["group", "game"], values=m).loc[seeds]
        s, t = p["solids"].to_numpy(), p["stripes"].to_numpy()
        arr[m] = (s.mean(1) - t.mean(1), s.var(1, ddof=1) + t.var(1, ddof=1))  # label, one-game noise variance

    def stats(m, i):
        x, v1 = arr[m][0][i], arr[m][1][i].mean()
        y = win[i]
        sx = max(x.var(ddof=1) - v1 / n, 1e-9)  # real variance between boards
        sy = max(y.var(ddof=1) - win_noise[i].mean(), 1e-9)
        cov = np.cov(x, y)[0, 1]
        # real correlation with the true win difference, and share of a one-game label that is real
        real = cov / np.sqrt(sx * sy)
        out = {"corr": corr(x, y), "agree": float(np.mean((x * y > 0)[(x != 0) & (y != 0)])),
               "real corr": real, "reliability": sx / x.var(ddof=1)}
        for k in (1, 4, 16):
            out[f"value@{k}"] = real * np.sqrt(sx / (sx + v1 / k))
            out[f"win@{k}"] = np.sqrt(sy / (sy + win_noise[i].mean() * nw / k))
        return out

    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(seeds), len(seeds)) for _ in range(a.boot)]
    for m in arr:
        base = stats(m, np.arange(len(seeds)))
        bs = pd.DataFrame([stats(m, i) for i in boots])
        print(f"\n{m}")
        for k, v in base.items():
            print(f"  {k:12s} {v:+.3f}  [{bs[k].quantile(.025):+.3f}, {bs[k].quantile(.975):+.3f}]")
    print("\nvalue@k: estimated correlation of a k-game label with the TRUE win difference; "
          "win@k: the same for a k-game win label")
    if os.path.exists(a.full_out):
        f = pd.read_parquet(a.full_out)
        full = f.secs.mean()
        for k, name in ((1, "first turn"), (2, "two turns")):
            c = d.secs1.mean() if k == 1 else d.secs.mean()
            print(f"cost: {name} {c:.2f} s, full game {full:.2f} s ({full / c:.1f}x)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("run", "report"))
    ap.add_argument("--breaks", default="data/breaks_100k")
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--skill", default="semipro")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--time-full", type=int, default=30, help="boards that also get one full game per group, for timing")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--full-out", default=FULL_OUT)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    (run if a.cmd == "run" else report)(a)


if __name__ == "__main__":
    main()
