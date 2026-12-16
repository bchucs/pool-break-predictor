"""Score the pipeline on synthetic renders (synth.py output).

Reports, over all balls on the table: detection recall, group accuracy
(cue / 8 / solid / stripe), exact-number accuracy, and position error in mm.

  uv run python eval_synth.py out/synth [--debug out/debug]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline import draw_debug, run


def group(bid):
    if bid in ("cue", "8"):
        return bid
    return "solid" if int(bid) < 8 else "stripe"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--debug")
    ap.add_argument("--weights")
    ap.add_argument("--pocket-weights")
    args = ap.parse_args()
    tot = found = grp_ok = num_ok = false_pos = fails = 0
    errs = []
    for jp in sorted(Path(args.dir).glob("*.json")):
        gt = {k: np.array(v) for k, v in json.loads(jp.read_text())["balls"].items()}
        img = cv2.imread(str(jp.with_suffix(".jpg")))
        try:
            # head/foot can't be told apart from the photo alone; the app will ask
            # the user which end is the break end. Here: pick the orientation that
            # matches ground truth (equivalent to the user answering).
            cands = [run(img, flip=f, weights=args.weights, pocket_weights=args.pocket_weights) for f in (False, True)]
            def _score(r):
                return sum(min([np.linalg.norm(np.array(p) - xy) for p in r["balls"].values()] or [1]) < 0.03 for xy in gt.values())
            res = max(cands, key=_score)
        except Exception as e:  # noqa: BLE001
            print(jp.stem, "failed:", e)
            fails += 1
            tot += len(gt)
            continue
        if args.debug:
            Path(args.debug).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(Path(args.debug) / f"{jp.stem}.jpg"), draw_debug(res))
        preds = [(np.array(xy), bid) for bid, xy in res["balls"].items()] + [(np.array(xy), None) for xy in res["unassigned"]]
        used = set()
        for bid, xy in gt.items():
            tot += 1
            d = [np.linalg.norm(p - xy) if i not in used else 1e9 for i, (p, _) in enumerate(preds)]
            if not d or min(d) > 0.03:
                continue
            i = int(np.argmin(d))
            used.add(i)
            found += 1
            errs.append(d[i])
            pid = preds[i][1]
            grp_ok += pid is not None and group(pid) == group(bid)
            num_ok += pid == bid
        false_pos += len(preds) - len(used)
    e = np.array(errs) * 1000
    print(f"images {len(list(Path(args.dir).glob('*.json')))}  table-find failures {fails}")
    print(f"balls {tot}  detected {found / tot:.1%}  false positives {false_pos}")
    print(f"group correct {grp_ok / tot:.1%}  number correct {num_ok / tot:.1%}")
    if len(e):
        print(f"position error mm: median {np.median(e):.1f}  p90 {np.percentile(e, 90):.1f}")


if __name__ == "__main__":
    main()
