"""Label post-break layouts with bot playouts: win rate as solids vs as stripes.

For every break (8 not pocketed), the player at the table (A) plays --games full
games as solids and --games as stripes against an opponent of the same skill
(see bot.py). Game g uses the same random seed for both groups, so the two
sides see the same execution errors where their shots line up (less noise in
the difference).

Output: one Parquet file per chunk of breaks in --out, so the run can be
stopped and restarted: finished chunks are skipped.

Columns: seed, skill, games, wins_solids, wins_stripes, draws_solids,
draws_stripes, shots_solids, shots_stripes (mean per game), label
(= (wins_solids - wins_stripes) / games), secs, error.

Usage:
  uv run python labeling/label_breaks.py --breaks data/breaks_100k --out data/labels_semipro --games 4
  # on 3 machines: --part 1/3, --part 2/3, --part 3/3, then copy all labels_*.parquet together
  # clean test set: only the seeds listed in a file, many games each
  uv run python labeling/label_breaks.py --seeds splits/clean_test_seeds.txt --games 32 --chunk 50 --out data/labels_semipro_clean32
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

_ARGS = {}


def _init(skill, games):
    _ARGS.update(skill=skill, games=games)


def label_one(row):
    from core.bot import SOLIDS, STRIPES, layout_from_break, play_game

    skill, games = _ARGS["skill"], _ARGS["games"]
    out = {"seed": int(row["seed"]), "skill": skill, "games": games, "error": ""}
    t0 = time.time()
    try:
        balls, cue = layout_from_break(row)
        for name, grp in (("solids", SOLIDS), ("stripes", STRIPES)):
            wins = draws = shots = 0
            for g in range(games):
                winner, n, _ = play_game(balls, cue, grp, skill, seed=int(row["seed"]) * 100 + g)
                wins += winner == "A"
                draws += winner is None
                shots += n
            out[f"wins_{name}"] = wins
            out[f"draws_{name}"] = draws
            out[f"shots_{name}"] = shots / games
        out["label"] = (out["wins_solids"] - out["wins_stripes"]) / games
    except Exception:
        out["error"] = traceback.format_exc(limit=3)
    out["secs"] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--breaks", default="data/breaks_100k")
    ap.add_argument("--out", default="data/labels_semipro")
    ap.add_argument("--skill", default="semipro")
    ap.add_argument("--games", type=int, default=4, help="games per group per break")
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--limit", type=int, default=0, help="label only the first n breaks")
    ap.add_argument("--seeds", default="", help="text file of break seeds (one per line): label only these")
    ap.add_argument("--part", default="1/1", help="i/N: this machine does chunks i-1, i-1+N, ... (split across N machines)")
    a = ap.parse_args()

    df = pd.read_parquet(a.breaks)
    df = df[(df["error"].fillna("") == "") & (~df["eight_pocketed"].astype(bool))].sort_values("seed")
    if a.seeds:
        want = set(np.loadtxt(a.seeds, dtype=np.int64, ndmin=1).tolist())
        df = df[df["seed"].isin(want)]
        print(f"--seeds: {len(df)} of {len(want)} listed seeds found", flush=True)
    if a.limit:
        df = df.head(a.limit)
    os.makedirs(a.out, exist_ok=True)
    done = {os.path.basename(p) for p in glob.glob(os.path.join(a.out, "labels_*.parquet"))}
    chunks = [df.iloc[i : i + a.chunk] for i in range(0, len(df), a.chunk)]
    part, nparts = (int(x) for x in a.part.split("/"))
    todo = [(i, c) for i, c in enumerate(chunks)
            if i % nparts == part - 1 and f"labels_{i:04d}.parquet" not in done]
    print(f"{len(df)} breaks, {len(chunks)} chunks, {len(chunks) - len(todo)} already done; "
          f"{a.games} games per group, skill {a.skill}, {a.workers} workers", flush=True)

    t0, n_done = time.time(), 0
    with Pool(a.workers, initializer=_init, initargs=(a.skill, a.games)) as pool:
        for i, c in todo:
            rows = pool.map(label_one, c.to_dict("records"), chunksize=4)
            res = pd.DataFrame(rows)
            path = os.path.join(a.out, f"labels_{i:04d}.parquet")
            res.to_parquet(path + ".tmp", index=False)
            os.replace(path + ".tmp", path)
            n_done += len(c)
            rate = n_done / (time.time() - t0)
            left = sum(len(cc) for j, cc in todo if j > i)
            ok = res[res.error == ""]
            print(f"chunk {i}: {len(c)} breaks, errors {int((res.error != '').sum())}, "
                  f"mean label {ok.label.mean():+.3f}, A wins {(ok.wins_solids + ok.wins_stripes).sum() / (2 * a.games * len(ok)):.2f} | "
                  f"{rate:.2f} breaks/s, ~{left / rate / 3600:.1f} h left", flush=True)
    print(f"done in {(time.time() - t0) / 3600:.2f} h -> {a.out}")


if __name__ == "__main__":
    main()
