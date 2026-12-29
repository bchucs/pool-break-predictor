"""Pick solids or stripes for one post-break board, with a confidence level.

  strong pick   predicted win-rate gain of 6.5+ points
  lean          3 to 6.5 points
  toss-up       under 3 points: either group is fine

The model is the averaged set network (pick_net.py). How often each level is right on the clean
test boards: docs/DECISIONS.md, "Pick command uses the averaged set network". The cutoffs belong
to CUTOFF_MODEL and need checking for a new model. --model still takes the older GBM file.

The board is a simulated break (--seed) or a JSON file (--board): either what
vision/pipeline.py prints, or just the positions in meters, x along the short side
(0 to 0.9906) and y along the long side (0 to 1.9812):
  {"cue": [0.4, 0.5], "8": [0.5, 1.2], "1": [0.2, 0.9], "9": [0.7, 1.6]}
1-7 are solids, 9-15 stripes. Leave out pocketed balls. No cue ball means ball in hand.

Usage (from the repo root):
  uv run python experiments/pick_group.py --seed 65900
  uv run python experiments/pick_group.py --board board.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import pickle

import numpy as np
import pandas as pd

from core.layout_score import L, W, score_row
from signal_test import BALLS, SCORE_COLS
from train_gbm import predict_avg

CUTOFF_MODEL = "setnet_avg5_20261229.pt"
STRONG, LEAN = 0.065, 0.03
JAWS = 0.03  # m a ball hanging in a pocket may sit past the cushion line


def level(gain: float) -> str:
    return "strong pick" if gain >= STRONG else "lean" if gain >= LEAN else "toss-up"


def column(ball: str) -> str:
    return "bcue" if ball == "cue" else f"b{ball}"


def row_from_positions(pos: dict) -> dict:
    """{ball: [x, y]} -> a row like the break data's."""
    unknown = set(pos) - set(BALLS)
    if unknown:
        raise SystemExit(f"unknown balls {sorted(unknown)}: use cue and 1 to 15")
    row = {}
    for b in BALLS:
        x, y = pos.get(b) or (np.nan, np.nan)
        row.update({f"{column(b)}_x": x, f"{column(b)}_y": y})
    return row


def load_board(path: str) -> dict:
    with open(path) as f:
        d = json.load(f)
    if "row" in d:  # vision/pipeline.py output
        if d.get("unassigned"):
            print(f"warning: {len(d['unassigned'])} detected balls have no number and are ignored")
        return d["row"]
    return row_from_positions(d)


def load_seed(seed: int) -> dict:
    df = pd.read_parquet("data/breaks_100k", filters=[("seed", "==", seed)])
    if df.empty:
        raise SystemExit(f"no simulated break with seed {seed}")
    return df.iloc[0].to_dict()


def features(row: dict) -> pd.DataFrame:
    """Model inputs for one board, built from its ball positions."""
    r = {"seed": 0, "label": 0.0}  # swap_groups expects a label column; the model never sees it
    for b in BALLS:
        c = column(b)
        x, y = (np.nan if row.get(f"{c}_{a}") is None else float(row[f"{c}_{a}"]) for a in ("x", "y"))
        on = np.isfinite(x) and np.isfinite(y)
        if on and not (-JAWS <= x <= W + JAWS and -JAWS <= y <= L + JAWS):
            raise SystemExit(f"ball {b} at ({x}, {y}) is off the table ({W} x {L} m)")
        r.update({f"{c}_x": x if on else np.nan, f"{c}_y": y if on else np.nan, f"{c}_status": 0 if on else 1})
    if r["b8_status"]:
        raise SystemExit("the 8 is not on the table, so there is no group to pick")
    for name, balls in (("solids", range(1, 8)), ("stripes", range(9, 16))):
        if all(r[f"b{i}_status"] for i in balls):
            raise SystemExit(f"no {name} on the table: the model has not been checked on boards like that")
    r["eight_pocketed"] = False
    r["scratch"] = float(r["bcue_status"])
    s = score_row(r)
    r.update({c: round(float(s[c]), 4) for c in SCORE_COLS})  # the training scores are stored to 4 decimals
    return pd.DataFrame([r])


def load_model(path: str) -> dict:
    """A saved set network (.pt from pick_net.py) or GBM (.pkl from train_gbm.py), for pick()."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model file {path} not found (run from the repo root). Model files are not on GitHub: copy it from the "
            "Mac it was made on, or, if data/setnet2/runs2 and data/set_data.npz are there, rebuild it with: "
            f"uv run python experiments/pick_net.py --out models/{CUTOFF_MODEL}\n"
            f"Models here: {sorted(glob.glob('models/*')) or 'none'}")
    if path.endswith(".pt"):
        from pick_net import NetPicker  # needs torch, which the GBM doesn't

        return {"net": NetPicker(path)}
    with open(path, "rb") as f:
        saved = pickle.load(f)
    if "model" not in saved:
        raise ValueError(f"{path} holds several averaged GBMs (feature_test.py --save), not supported")
    return saved


def pick(saved: dict, row: dict) -> tuple[str, float, str]:
    """(group, predicted win-rate gain over the other group, level)."""
    f = features(row)
    if "net" in saved:
        p = saved["net"].predict(f.iloc[0].to_dict())
    else:
        p = float(predict_avg(saved["model"], f, saved["features"])[0])
    return ("solids" if p > 0 else "stripes"), abs(p), level(abs(p))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--seed", type=int, help="a simulated break in data/breaks_100k")
    src.add_argument("--board", help="JSON file with ball positions")
    ap.add_argument("--model", default=f"models/{CUTOFF_MODEL}")
    args = ap.parse_args()

    try:
        saved = load_model(args.model)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(str(e)) from None
    if os.path.basename(args.model) != CUTOFF_MODEL:
        print(f"warning: the levels were set for {CUTOFF_MODEL}, so they may be off for this model")

    group, gain, lev = pick(saved, load_board(args.board) if args.board else load_seed(args.seed))
    other = "stripes" if group == "solids" else "solids"
    if lev == "toss-up":
        print(f"Toss-up: either group is fine. {group.capitalize()} by {100 * gain:.1f} points.")
    else:
        print(f"{lev.capitalize()}: {group}. Predicted to win about {100 * gain:.1f} points more often than {other}.")


if __name__ == "__main__":
    main()
