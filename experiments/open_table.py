"""Open-table games: after a first shot that makes nothing, the next player picks a group.

The pick comes from the trained model behind pick_group.py, run on the balls and cue
ball as they lie. Record the model file with any labels made this way: they depend on it.

  from open_table import model_picker
  play_game(balls, cue, SOLIDS, seed=1, pick_group=model_picker("models/gbm_....pkl"))

The test plays every board of splits/first_turn_seeds.txt as solids and as stripes, with
the same game seeds with the rule off and on, and shows how much the rule changes.

Usage (from the repo root):
  uv run python experiments/open_table.py --boards 300 --games 2 --workers 4
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from functools import lru_cache
from multiprocessing import Pool

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.bot import SOLIDS, STRIPES, layout_from_break, play_game  # noqa: E402
from pick_group import CUTOFF_MODEL, pick, row_from_positions  # noqa: E402

MODEL = f"models/{CUTOFF_MODEL}"


@lru_cache(maxsize=2)
def _load(path):
    with open(path, "rb") as f:
        saved = pickle.load(f)
    if "model" not in saved:
        raise ValueError(f"{path} holds several averaged models, which pick_group.py doesn't support yet")
    return saved


def model_picker(path=MODEL):
    """-> function (balls, cue) -> SOLIDS or STRIPES, for play_game(pick_group=...)."""
    saved = _load(path)

    def pick_group(balls, cue):
        left = [any(b in balls for b in g) for g in (SOLIDS, STRIPES)]
        if not all(left):  # the model needs both groups on the table
            return SOLIDS if left[0] else STRIPES
        pos = {b: (float(v[0]), float(v[1])) for b, v in balls.items()}
        if cue is not None:
            pos["cue"] = (float(cue[0]), float(cue[1]))
        with threadpool_limits(1):  # one board: starting more threads costs far more than it saves
            group = pick(saved, row_from_positions(pos))[0]
        return SOLIDS if group == "solids" else STRIPES

    return pick_group


def play_board(job):
    row, games, skill, model = job
    balls, cue = layout_from_break(row)
    picker, spent = model_picker(model), []

    def timed(b, c):
        t0 = time.perf_counter()
        g = picker(b, c)
        spent.append(time.perf_counter() - t0)
        return g

    out = []
    for name, grp in (("solids", SOLIDS), ("stripes", STRIPES)):
        for g in range(games):
            for rule in ("off", "on"):
                spent.clear()
                t0 = time.perf_counter()
                w, n, hist = play_game(balls, cue, grp, skill, seed=int(row["seed"]) * 100 + 90 + g, log=True,
                                       pick_group=timed if rule == "on" else None)
                rec = {"seed": int(row["seed"]), "group": name, "game": g, "rule": rule, "winner": w or "",
                       "shots": n, "secs": time.perf_counter() - t0, "picks": len(spent), "pick_secs": sum(spent)}
                if rule == "on":
                    closed = [h for h in hist if not h["open"]]
                    last = closed[0] if closed else hist[-1]
                    a_solids = (last["group"] == "solids") == (last["player"] == "A")
                    rec["a_swapped"] = bool(closed) and a_solids != (name == "solids")
                out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--breaks", default="data/breaks_100k")
    ap.add_argument("--seeds", default="splits/first_turn_seeds.txt")
    ap.add_argument("--boards", type=int, default=300)
    ap.add_argument("--games", type=int, default=2, help="per group, with the rule off and again with it on")
    ap.add_argument("--skill", default="semipro")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()
    seeds = np.loadtxt(a.seeds, dtype=np.int64)[: a.boards]
    df = pd.read_parquet(a.breaks)
    rows = df[df["seed"].isin(set(seeds.tolist()))].sort_values("seed").to_dict("records")
    with Pool(a.workers) as pool:
        d = pd.DataFrame([x for b in pool.imap_unordered(play_board, [(r, a.games, a.skill, a.model) for r in rows])
                          for x in b])
    key = ["seed", "group", "game"]
    on, off = (d[d.rule == r].set_index(key).sort_index() for r in ("on", "off"))
    opened = on.picks > 0
    print(f"{len(rows)} boards, {len(on)} games with the rule off and on, model {os.path.basename(a.model)}")
    print(f"next player had to pick: {opened.mean():.1%} of games; {on.picks[opened].mean():.2f} picks in those")
    print(f"first player ended up with the other group: {on.a_swapped.mean():.1%} of games")
    print(f"winner changed: {(on.winner != off.winner).mean():.1%} of all games, "
          f"{(on.winner != off.winner)[opened].mean():.1%} of the games with a pick")
    diff = ((on.winner == "A").astype(float) - (off.winner == "A")).groupby("seed").mean().to_numpy()
    rng = np.random.default_rng(0)
    ci = np.quantile([rng.choice(diff, len(diff)).mean() for _ in range(2000)], [0.025, 0.975])
    print(f"first player wins: off {(off.winner == 'A').mean():.1%}, on {(on.winner == 'A').mean():.1%}, "
          f"change {diff.mean():+.1%} [{ci[0]:+.1%}, {ci[1]:+.1%}]")
    print(f"unfinished games: off {(off.winner == '').sum()}, on {(on.winner == '').sum()}")
    print(f"time per game: off {off.secs.mean():.2f} s, on {on.secs.mean():.2f} s; "
          f"one pick {on.pick_secs.sum() / max(on.picks.sum(), 1) * 1000:.0f} ms")


if __name__ == "__main__":
    main()
