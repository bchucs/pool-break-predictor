"""Do banks and combos (core/bank_combo.py) make the solids/stripes labels clearer?

Replays 300 clean test boards with both players using the wider bot and compares with the
default bot's 32-game labels on the same boards (data/labels_semipro_clean32).
Label = win rate as solids - win rate as stripes. For each bot:
  real var    variance between boards after taking out coin-flip noise (bigger = clearer)
  noise1      noise variance of a one-game label
  real@32     share of a 32-game label's variance that is real
  same boards correlation of the two bots' true labels (noise taken out)

Game numbers start at 200, so no game shares its luck with the default bot's labels (0-31).
Finished chunks are saved, so a run can be stopped and restarted. Runs only on mains power.

Usage:
  uv run python experiments/bank_label_test.py run --workers 3
  uv run python experiments/bank_label_test.py report
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

SEEDS = "splits/clean_test_seeds.txt"
OLD = "data/labels_semipro_clean32"


def wait_for_mains():
    while True:
        try:
            if "AC Power" in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout:
                return
        except FileNotFoundError:  # not a Mac
            return
        time.sleep(30)


def play(job):
    from core import bank_combo
    from core.bot import SOLIDS, STRIPES, layout_from_break, play_game

    row, name, first, games = job
    bank_combo.install()
    planners = {s: bank_combo.WidePlanner() for s in "AB"}
    balls, cue = layout_from_break(row)
    out = []
    for g in range(first, first + games):
        rec = {"seed": int(row["seed"]), "group": name, "game": g, "winner": "", "shots": 0, "error": ""}
        try:
            w, n, _ = play_game(balls, cue, SOLIDS if name == "solids" else STRIPES, "semipro",
                                seed=int(row["seed"]) * 100 + g, planners=planners)
            rec.update(winner=w or "", shots=n)
        except Exception as e:  # pooltool fails on a rare game
            rec["error"] = repr(e)
        out.append(rec)
    return out


def run(a):
    seeds = np.random.default_rng(300).permutation(np.loadtxt(SEEDS, dtype=np.int64))[: a.boards]
    df = pd.read_parquet(a.breaks)
    rows = df[df["seed"].isin(seeds)].sort_values("seed").to_dict("records")
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i in range(0, len(rows), a.chunk):
            path = os.path.join(a.out, f"b{a.boards}_g{a.first}-{a.first + a.games - 1}_{i:04d}.parquet")
            if os.path.exists(path):
                continue
            if not a.on_battery:
                wait_for_mains()
            jobs = [(r, g, a.first, a.games) for r in rows[i : i + a.chunk] for g in ("solids", "stripes")]
            res = pd.DataFrame([x for b in pool.imap_unordered(play, jobs) for x in b])
            res.to_parquet(path + ".tmp", index=False)
            os.replace(path + ".tmp", path)
            print(f"{min(i + a.chunk, len(rows))}/{len(rows)} boards, {(time.time() - t0) / 60:.1f} min", flush=True)


def report(a):
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{a.out}/*.parquet"))])
    print(f"{len(d)} games, {(d.error != '').sum()} errors")
    d = d[d.error == ""].drop_duplicates(["seed", "group", "game"])
    c = d.assign(win=(d.winner == "A").astype(float)).groupby(["seed", "group"]).win.agg(["mean", "size"]).unstack().dropna()
    old = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{OLD}/*.parquet"))])
    old = old[old["error"].fillna("") == ""].set_index("seed")
    seeds = [s for s in c.index if s in old.index and (c.loc[s, "size"] > 1).all()]
    c, old = c.loc[seeds], old.loc[seeds]

    def pack(p, n):  # p, n: (boards, 2) win rates and games
        v = p * (1 - p) * n / (n - 1)
        return p[:, 0] - p[:, 1], (v / n).sum(1), v.sum(1)

    g = ["solids", "stripes"]
    bots = {"wide": pack(c["mean"][g].to_numpy(float), c["size"][g].to_numpy(float)),
            "default": pack(old[[f"wins_{x}" for x in g]].to_numpy(float) / old.games.to_numpy(float)[:, None],
                            np.repeat(old.games.to_numpy(float)[:, None], 2, 1))}

    def stats(i):
        o, real = {}, {}
        for k, (lab, noise, n1) in bots.items():
            real[k] = lab[i].var(ddof=1) - noise[i].mean()
            o[f"{k} real var"], o[f"{k} noise1"] = real[k], n1[i].mean()
            r = max(real[k], 0.0)
            o[f"{k} real@32"] = r / (r + n1[i].mean() / 32)
        o["wide - default real var"] = real["wide"] - real["default"]
        cov = np.cov(bots["wide"][0][i], bots["default"][0][i])[0, 1]
        o["same boards"] = cov / np.sqrt(real["wide"] * real["default"]) if min(real.values()) > 0 else np.nan
        return o

    rng = np.random.default_rng(0)
    bs = pd.DataFrame([stats(rng.integers(0, len(seeds), len(seeds))) for _ in range(2000)])
    print(f"{len(seeds)} boards [bootstrap 95% over boards]")
    for k, v in stats(np.arange(len(seeds))).items():
        print(f"  {k:26s} {v:+.4f}  [{bs[k].quantile(.025):+.4f}, {bs[k].quantile(.975):+.4f}]")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("run", "report"))
    ap.add_argument("--breaks", default="data/breaks_100k")
    ap.add_argument("--boards", type=int, default=300)
    ap.add_argument("--first", type=int, default=200, help="first game number (part of the random seed)")
    ap.add_argument("--games", type=int, default=32, help="games per group per board")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=15)
    ap.add_argument("--on-battery", action="store_true", help="don't wait for mains power")
    ap.add_argument("--out", default="data/bank_label_test")
    a = ap.parse_args()
    (run if a.cmd == "run" else report)(a)


if __name__ == "__main__":
    main()
