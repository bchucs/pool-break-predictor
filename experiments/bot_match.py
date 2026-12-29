"""Head-to-head match: a new bot planner against the current one, full games from post-break boards.

Every board is played 4 times, so neither side gains from the layout, the group
or going first: the new bot shoots first as solids and as stripes, then the
current bot does. Both have the same skill error and both follow the APA head
string rule after a break scratch. Boards in splits/ (clean test set, 32-game
training boards) are never used.

The win rate range is a bootstrap over boards (the 4 games of a board go together).

Usage:
  uv run python experiments/bot_match.py --depth 2 --boards 1000
  uv run python experiments/bot_match.py --safety-cutoff 0.25 --boards 1000
  uv run python experiments/bot_match.py --bih-position --scratch-only --boards 1000
  uv run python experiments/bot_match.py --indirect --boards 1000    # banks and combos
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

from core import bank_combo
from core.bot import SOLIDS, STRIPES, Planner, layout_from_break, play_game

_ARGS = {}


def _init(new, skill):
    _ARGS.update(new=new, skill=skill)
    if isinstance(new, bank_combo.WidePlanner):
        bank_combo.install()  # the current bot's plain Planner still plays as before


def play_board(row):
    """The 4 games of one board -> one record per game."""
    balls, cue = layout_from_break(row)
    recs = []
    for first in ("new", "old"):
        bots = {"A": first, "B": "old" if first == "new" else "new"}
        planners = {s: _ARGS["new"] if b == "new" else Planner() for s, b in bots.items()}
        for name, grp in (("solids", SOLIDS), ("stripes", STRIPES)):
            rec = {"seed": int(row["seed"]), "scratch": cue is None, "first": first, "first_group": name, "error": ""}
            try:
                winner, n, hist = play_game(balls, cue, grp, _ARGS["skill"], seed=int(row["seed"]) * 100, log=True,
                                            planners=planners, head_string=True)
            except Exception:
                rec["error"] = traceback.format_exc(limit=3)
                recs.append(rec)
                continue
            rec.update(winner="draw" if winner is None else bots[winner], shots=n)
            sides = {"A": set(grp), "B": set(STRIPES if grp is SOLIDS else SOLIDS)}
            for s, b in bots.items():
                h = [x for x in hist if x["player"] == s]
                # a turn starts at this player's first shot after the opponent (or the start of the game)
                turns = sum(x["player"] == s and (i == 0 or hist[i - 1]["player"] != s) for i, x in enumerate(hist))
                rec[f"{b}_shots"] = len(h)
                rec[f"{b}_turns"] = turns
                rec[f"{b}_made"] = sum(len(sides[s] & set(x["pocketed"])) for x in h)
                rec[f"{b}_fouls"] = sum(x["res"] == "foul" for x in h)
                rec[f"{b}_safeties"] = sum(x["safety"] for x in h)
                rec[f"{b}_secs"] = sum(x["secs"] for x in h)
            # first player wins without the opponent ever shooting
            rec["runout"] = winner == "A" and all(x["player"] == "A" for x in hist)
            recs.append(rec)
    return recs


def summarize(g):
    score = g.winner.map({"new": 1.0, "old": 0.0, "draw": 0.5})
    per = score.groupby(g.seed).mean().to_numpy()
    rng = np.random.default_rng(0)
    boot = [per[rng.integers(0, len(per), len(per))].mean() for _ in range(4000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"\nnew bot wins {score.mean():.1%} [{lo:.1%}, {hi:.1%}]  ({len(g)} games, {len(per)} boards, {(g.winner == 'draw').sum()} draws)")
    for col in ("first_group", "first", "scratch"):
        print(f"  by {col}: " + ", ".join(f"{k} {v:.1%} (n={n})" for k, v, n in
              ((k, score[g[col] == k].mean(), (g[col] == k).sum()) for k in sorted(g[col].unique()))))
    print(f"\n{'':22s}{'new':>8s}{'current':>9s}")
    T = {b: {c: g[f"{b}_{c}"].sum() for c in ("shots", "turns", "made", "fouls", "safeties", "secs")} for b in ("new", "old")}
    for label, f in (("balls per turn", lambda t: t["made"] / t["turns"]), ("fouls per 100 shots", lambda t: 100 * t["fouls"] / t["shots"]),
                     ("safeties per 100 shots", lambda t: 100 * t["safeties"] / t["shots"]), ("planning ms per shot", lambda t: 1000 * t["secs"] / t["shots"])):
        print(f"{label:22s}{f(T['new']):8.2f}{f(T['old']):9.2f}")
    print(f"{'first-turn runouts %':22s}" + "".join(f"{100 * g[g['first'] == b].runout.mean():{w}.2f}" for b, w in (("new", 8), ("old", 9))))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--breaks", default="data/breaks_100k")
    ap.add_argument("--boards", type=int, default=1000)
    ap.add_argument("--scratch-only", action="store_true")
    ap.add_argument("--depth", type=int, default=1, choices=(1, 2))
    ap.add_argument("--bih-position", action="store_true")
    ap.add_argument("--safety-cutoff", type=float, default=Planner().safety_cutoff)
    ap.add_argument("--indirect", action="store_true", help="new bot also tries banks and combos when it has no direct pot")
    ap.add_argument("--skill", default="semipro")
    ap.add_argument("--pick-seed", type=int, default=2026, help="random seed for choosing boards")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default="", help="parquet of all games (default reports/bot_match_<settings>_<time>.parquet)")
    a = ap.parse_args()
    new = (bank_combo.WidePlanner if a.indirect else Planner)(depth=a.depth, bih_position=a.bih_position, safety_cutoff=a.safety_cutoff)

    df = pd.read_parquet(a.breaks)
    df = df[(df["error"].fillna("") == "") & (~df["eight_pocketed"].astype(bool))]
    held = np.concatenate([np.loadtxt(p, dtype=np.int64, ndmin=1) for p in glob.glob("splits/*.txt")])
    df = df[~df["seed"].isin(held)].sort_values("seed")
    if a.scratch_only:
        df = df[df["bcue_status"] != 0]
    rows = df.sample(a.boards, random_state=a.pick_seed).to_dict("records")
    print(f"{new} vs {Planner()}, {a.boards} boards{' (scratch only)' if a.scratch_only else ''}, {a.skill}, {a.workers} workers", flush=True)

    t0, recs = time.time(), []
    with Pool(a.workers, initializer=_init, initargs=(new, a.skill)) as pool:
        for i, r in enumerate(pool.imap_unordered(play_board, rows), 1):
            recs += r
            if i % 100 == 0 or i == len(rows):
                print(f"{i}/{len(rows)} boards, {(time.time() - t0) / 60:.1f} min", flush=True)
    g = pd.DataFrame(recs).sort_values(["seed", "first", "first_group"])
    out = a.out or f"reports/bot_match_d{a.depth}{'_bih' if a.bih_position else ''}{f'_safe{a.safety_cutoff}' if a.safety_cutoff != Planner().safety_cutoff else ''}{'_indirect' if a.indirect else ''}{'_scratch' if a.scratch_only else ''}_{time.strftime('%Y%m%d_%H%M%S')}.parquet"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    g.to_parquet(out, index=False)
    bad = set(g[g.error != ""].seed)  # drop whole boards so the sides stay balanced
    print(f"errors on {len(bad)} boards (dropped)")
    for e in g[g.error != ""].error.head(2):
        print(e)
    summarize(g[~g.seed.isin(bad)])
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
