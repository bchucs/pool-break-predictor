"""Do pro-level playouts give less noisy labels than semi-pro ones?

Same boards as first_turn_test.py (splits/first_turn_seeds.txt, 300 clean test boards), which
already have 32 full semi-pro games per group in data/labels_semipro_clean32. This plays full
pro games on them and compares how much of a label is real difference between boards.

Game seeds start at 100, so no game shares its luck with the semi-pro labels (0-31) or with
the first-turn test (50-57). Results are saved per game and per game block, so a run can be
stopped and restarted, or extended with more games (--first 108 --games 24).

For each skill, label = win rate as solids - win rate as stripes:
  real var    variance between boards after taking out coin-flip noise
  noise1      noise variance of a one-game label
  real@k      share of a k-game label's variance that is real (reliability)
  ceiling@k   best correlation any model could reach against k-game labels
  same boards correlation of the true pro and true semi-pro labels (noise taken out)

Usage:
  uv run python experiments/pro_label_test.py run --wait      # waits for mains power and the first-turn run
  uv run python experiments/pro_label_test.py report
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

SEEDS = "splits/first_turn_seeds.txt"
OUT = "data/pro_label_test"
SEMI = "data/labels_semipro_clean32"
SCORES = "data/layout_scores_100k.parquet"
FIRST_TURN_OUT = "data/first_turn_semipro.parquet"


def on_mains():
    """True on mains power; True as well where there is no pmset (not a Mac)."""
    try:
        return "AC Power" in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return True


def wait_for_mains():
    if not on_mains():
        print("on battery: waiting for mains power", flush=True)
        while not on_mains():
            time.sleep(30)
        print("on mains power", flush=True)


def wait_for_first_turn(grace=30 * 60):
    """Wait until the first-turn run has written its result. If it is neither running nor
    done after `grace` seconds on mains power, go ahead."""
    idle = 0
    while True:
        wait_for_mains()
        busy = subprocess.run(["pgrep", "-f", "first_turn_test.py run"], capture_output=True).returncode == 0
        if not busy and (os.path.exists(FIRST_TURN_OUT) or idle >= grace):
            return
        idle = 0 if busy else idle + 30
        time.sleep(30)


def play_board(job):
    from core.bot import SOLIDS, STRIPES, layout_from_break, play_game

    row, first, games, skill = job
    balls, cue = layout_from_break(row)
    out = []
    for name, grp in (("solids", SOLIDS), ("stripes", STRIPES)):
        for g in range(first, first + games):
            t0 = time.perf_counter()
            rec = {"seed": int(row["seed"]), "skill": skill, "group": name, "game": g, "error": ""}
            try:
                winner, n, hist = play_game(balls, cue, grp, skill, seed=int(row["seed"]) * 100 + g, log=True)
                turns = 1 + sum(a["player"] != b["player"] for a, b in zip(hist, hist[1:]))
                rec.update(winner=winner or "", shots=n, turns=turns)
            except Exception as e:  # pooltool fails on a rare game
                rec["error"] = repr(e)
            rec["secs"] = time.perf_counter() - t0
            out.append(rec)
    return out


def run(a):
    if a.wait:
        wait_for_first_turn()
    seeds = set(np.loadtxt(SEEDS, dtype=np.int64).tolist())
    df = pd.read_parquet(a.breaks)
    rows = df[df["seed"].isin(seeds)].sort_values("seed").to_dict("records")
    if a.limit:
        rows = rows[: a.limit]
    os.makedirs(a.out, exist_ok=True)
    t0, played = time.time(), 0
    with Pool(a.workers) as pool:
        for i in range(0, len(rows), a.chunk):
            path = os.path.join(a.out, f"{a.skill}_g{a.first}-{a.first + a.games - 1}_{i:04d}.parquet")
            if os.path.exists(path):
                continue
            wait_for_mains()  # pauses between chunks if the charger comes out
            jobs = [(r, a.first, a.games, a.skill) for r in rows[i : i + a.chunk]]
            res = pd.DataFrame([x for b in pool.imap_unordered(play_board, jobs) for x in b])
            res.to_parquet(path + ".tmp", index=False)
            os.replace(path + ".tmp", path)
            played += len(jobs)
            print(f"{i + len(jobs)}/{len(rows)} boards, errors {int((res.error != '').sum())}, "
                  f"{res.secs.mean():.2f} s per game, {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"done: {played} boards in {(time.time() - t0) / 60:.1f} min -> {a.out}")


def report(a):
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{a.out}/pro_*.parquet"))])
    print(f"pro games {len(d)}, errors {int((d.error != '').sum())}")
    d = d[d.error == ""].drop_duplicates(["seed", "group", "game"])
    d["win"] = (d.winner == "A").astype(float)
    c = d.groupby(["seed", "group"]).win.agg(["mean", "size"]).unstack().dropna()
    c = c[(c["size"] > 1).all(axis=1)]
    semi = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{SEMI}/*.parquet"))])
    semi = semi[semi["error"].fillna("") == ""].set_index("seed")
    seeds = np.array(sorted(set(c.index) & set(semi.index)))
    c, semi = c.loc[seeds], semi.loc[seeds]
    hand = pd.read_parquet(SCORES).set_index("seed").loc[seeds, "diff"].to_numpy(float)

    def pack(ps, pt, ns, nt):
        vs, vt = ps * (1 - ps) * ns / (ns - 1), pt * (1 - pt) * nt / (nt - 1)  # one-game variances
        return {"label": ps - pt, "noise": vs / ns + vt / nt, "noise1": vs + vt, "pa": (ps + pt) / 2}

    sk = {"pro": pack(*(c[k][g].to_numpy(float) for k in ("mean", "size") for g in ("solids", "stripes"))),
          "semipro": pack(*((semi[f"wins_{g}"] / semi.games).to_numpy(float) for g in ("solids", "stripes")),
                          *(semi.games.to_numpy(float),) * 2)}

    def stats(i):
        o, real = {}, {}
        for s, v in sk.items():
            real[s] = v["label"][i].var(ddof=1) - v["noise"][i].mean()
            n1, r = v["noise1"][i].mean(), max(real[s], 0.0)
            o[f"{s} real var"], o[f"{s} noise1"] = real[s], n1
            for k in (4, 32):
                o[f"{s} real@{k}"] = r / (r + n1 / k)
                o[f"{s} ceiling@{k}"] = np.sqrt(r / (r + n1 / k))
            o[f"{s} hand slope"] = np.polyfit(hand[i], v["label"][i], 1)[0]
            o[f"{s} first player wins"] = v["pa"][i].mean()
        cov = np.cov(sk["pro"]["label"][i], sk["semipro"]["label"][i])[0, 1]
        o["pro - semipro real var"] = real["pro"] - real["semipro"]
        o["pro - semipro hand slope"] = o["pro hand slope"] - o["semipro hand slope"]
        o["pro/semipro covariance"] = cov
        o["same boards"] = cov / np.sqrt(real["pro"] * real["semipro"]) if min(real.values()) > 0 else np.nan
        return o

    rng = np.random.default_rng(0)
    base = stats(np.arange(len(seeds)))
    bs = pd.DataFrame([stats(rng.integers(0, len(seeds), len(seeds))) for _ in range(a.boot)])
    print(f"{len(seeds)} boards; pro {int(c['size'].to_numpy().min())}+ games per group, "
          f"semi-pro {int(semi.games.min())}; [bootstrap 95% over boards]")
    for k, v in base.items():
        print(f"  {k:26s} {v:+.4f}  [{bs[k].quantile(.025):+.4f}, {bs[k].quantile(.975):+.4f}]")
    print(f"pro: {d.shots.mean():.1f} shots, {d.turns.mean():.1f} turns, {d.secs.mean():.2f} s per game, "
          f"first-turn runouts {((d.winner == 'A') & (d.turns == 1)).mean():.3f}; "
          f"semi-pro: {((semi.shots_solids + semi.shots_stripes) / 2).mean():.1f} shots")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("run", "report"))
    ap.add_argument("--breaks", default="data/breaks_100k")
    ap.add_argument("--skill", default="pro")
    ap.add_argument("--first", type=int, default=100, help="first game number (part of the random seed)")
    ap.add_argument("--games", type=int, default=8, help="games per group per board")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=15)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--wait", action="store_true", help="wait for mains power and for the first-turn run to finish")
    a = ap.parse_args()
    (run if a.cmd == "run" else report)(a)


if __name__ == "__main__":
    main()
