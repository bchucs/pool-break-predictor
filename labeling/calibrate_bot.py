"""Play bot games on re-simulated breaks and compare planned make chance with actual makes.

Usage: uv run python labeling/calibrate_bot.py --breaks 8 --games 2 --skill semipro
"""
import argparse, os, time
from multiprocessing import Pool

import numpy as np
import pandas as pd


def _job(args):
    seed, g, skill, group, old = args
    from core import bot
    bot.FAST = not old
    from core.bot import SOLIDS, STRIPES, layout_from_break, play_game
    from core.simulate_breaks import simulate_break
    row, _ = simulate_break(seed)
    if row["eight_pocketed"]:
        return []
    balls, cue = layout_from_break(row)
    grp = SOLIDS if group == "solids" else STRIPES
    t0 = time.time()
    winner, n, hist = play_game(balls, cue, grp, skill, seed=g, log=True)
    for h in hist:
        h.update(seed=seed, game=g, group=group, winner=winner, shots=n, secs=time.time() - t0)
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--breaks", type=int, default=8)
    ap.add_argument("--games", type=int, default=2)
    ap.add_argument("--skill", default="semipro")
    ap.add_argument("--out", default="data/bot_calibration.parquet")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--old", action="store_true", help="use the old all-physics planner")
    a = ap.parse_args()
    jobs = [(s, g, a.skill, grp, a.old) for s in range(1000, 1000 + a.breaks) for g in range(a.games) for grp in ("solids", "stripes")]
    t0 = time.time()
    with Pool(a.workers) as pool:
        rows = [h for hist in pool.imap_unordered(_job, jobs) for h in hist]
    df = pd.DataFrame(rows)
    df.to_parquet(a.out)
    print(f"{len(jobs)} games, {len(df)} shots in {time.time()-t0:.0f}s")
    planned = df[df.pocket != ""]
    planned = planned.assign(bucket=pd.cut(planned.p, [0, .3, .5, .7, .9, .99, 1.0]))
    print(planned.groupby("bucket", observed=True).made.agg(["mean", "count"]).round(2))
    print("safety share:", round(df.safety.mean(), 3), " fallback share:", round(((df.pocket == "") & ~df.safety).mean(), 3))
    print("results:", df.res.value_counts().to_dict())
    games = df.drop_duplicates(["seed", "game", "group"])
    print("mean shots/game", games.shots.mean().round(1), " mean secs/game", games.secs.mean().round(1))
    print("A wins:", (games.winner == "A").mean().round(2), " no winner:", games.winner.isna().mean().round(2))


if __name__ == "__main__":
    main()
