"""Label post-break layouts by the first turn: how many balls the player at the table
makes before the turn ends, as solids and as stripes (see experiments/first_turn_test.py).

Each game stops when the first turn ends, so it costs about a quarter of a full game.
Same bot, skill and rules as the win labels in data/labels_semipro_fast (after a break
scratch the cue ball goes anywhere). Game seeds start at 50, so no luck is shared with
those labels.

Output: one Parquet file per chunk of boards in --out; finished chunks are skipped on a
restart. One row per game: seed, group, game, balls (made legally; the 8 counts when it
wins), shots, end (win, loss, foul, turnover, safety), left (own balls left before the
turn, without the 8), bih (break scratch), error. The label is mean balls as solids minus as stripes; with
own balls still left after the turn instead of balls made, use left - balls.

Usage:
  uv run python labeling/label_first_turn.py --pick 10000   # writes the seed file once
  uv run python labeling/label_first_turn.py --workers 56
"""

from __future__ import annotations

import argparse
import glob
import os
import time
import traceback
from multiprocessing import Pool

import numpy as np
import pandas as pd

G0 = 50


def label_board(job):
    from core.bot import SOLIDS, STRIPES, layout_from_break, play_game

    row, games, skill = job
    seed = int(row["seed"])
    out = []
    try:
        balls, cue = layout_from_break(row)
        for name, grp in (("solids", SOLIDS), ("stripes", STRIPES)):
            left = sum(b in balls for b in grp)
            for g in range(G0, G0 + games):
                _, n, hist = play_game(balls, cue, grp, skill, seed=seed * 100 + g, log=True, max_turns=1)
                last = hist[-1]
                made = sum(b in grp or b == "8" for h in hist if h["res"] in ("continue", "win") for b in h["pocketed"])
                end = "safety" if last["safety"] and last["res"] == "turnover" else last["res"]
                out.append({"seed": seed, "group": name, "game": g, "balls": made, "shots": n, "end": end,
                            "left": left, "bih": cue is None, "error": ""})
        return out
    except Exception:
        return [{"seed": seed, "group": "", "game": -1, "balls": 0, "shots": 0, "end": "", "left": 0,
                 "bih": False, "error": traceback.format_exc(limit=3)}]


def pick(a):
    if os.path.exists(a.seeds):
        raise SystemExit(f"{a.seeds} exists; delete it by hand to redraw")
    lab = pd.concat([pd.read_parquet(f, columns=["seed", "error"]) for f in sorted(glob.glob(f"{a.win_labels}/*.parquet"))])
    ok = np.setdiff1d(lab.loc[lab["error"].fillna("") == "", "seed"].unique(),
                      np.loadtxt("splits/clean_test_seeds.txt", dtype=np.int64))
    np.savetxt(a.seeds, np.sort(np.random.default_rng(2027).choice(ok, a.pick, replace=False)), fmt="%d")
    print(f"{a.pick} of {len(ok)} boards with win labels, none from the clean test set -> {a.seeds}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pick", type=int, default=0, help="draw this many boards into --seeds and stop")
    ap.add_argument("--win-labels", default="data/labels_semipro_fast")
    ap.add_argument("--seeds", default="splits/first_turn_train_seeds.txt")
    ap.add_argument("--breaks", default="data/breaks_100k")
    ap.add_argument("--out", default="data/labels_first_turn_semipro")
    ap.add_argument("--skill", default="semipro")
    ap.add_argument("--games", type=int, default=4, help="first turns per group per board")
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.pick:
        return pick(a)

    df = pd.read_parquet(a.breaks)
    df = df[df["seed"].isin(set(np.loadtxt(a.seeds, dtype=np.int64).tolist()))].sort_values("seed")
    if a.limit:
        df = df.head(a.limit)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i in range(0, len(df), a.chunk):
            path = os.path.join(a.out, f"first_turn_{i // a.chunk:04d}.parquet")
            if os.path.exists(path):
                continue
            jobs = [(r, a.games, a.skill) for r in df.iloc[i:i + a.chunk].to_dict("records")]
            res = pd.DataFrame([x for b in pool.imap_unordered(label_board, jobs, chunksize=2) for x in b])
            res.sort_values(["seed", "group", "game"]).to_parquet(path + ".tmp", index=False)
            os.replace(path + ".tmp", path)
            print(f"{min(i + a.chunk, len(df))}/{len(df)} boards, errors {int((res.error != '').sum())}, "
                  f"mean balls {res.balls.mean():.2f}, {(time.time() - t0) / 60:.1f} min", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
