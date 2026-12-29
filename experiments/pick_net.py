"""The averaged set network behind pick_group.py: several set_net.py runs in one file.

A board's inputs are the ones experiments/set_data.py exports (ball tokens + board-level features),
built here from its ball positions. The prediction is the mean over the runs.

Usage (from the repo root), to pack the runs into one file:
  uv run python experiments/pick_net.py --runs data/setnet2/runs2 --out models/setnet_avg5_20261229.pt
"""

from __future__ import annotations

import argparse
import glob

import numpy as np
import torch

from core.board_features import board_row
from set_data import tokens_for
from set_net import SetNet, Wrapped, predict


def pack(runs: str, data: str, out: str) -> None:
    files = sorted(glob.glob(f"{runs}/*/best.pt"))
    if not files:
        raise SystemExit(f"no */best.pt in {runs}")
    z = np.load(data)
    keys = ("glob_features", "glob_swap_perm", "glob_swap_sign")
    cks = [torch.load(f, map_location="cpu", weights_only=False) for f in files]
    if any(c["args"]["no_glob"] or c["args"]["raw_tokens"] for c in cks):
        raise SystemExit("only the full variant (ball tokens + board features) is supported")
    torch.save({"kind": "setnet", "runs": cks, **{k: z[k] for k in keys}}, out)
    print(f"{len(cks)} runs -> {out}")


class NetPicker:
    def __init__(self, path: str):
        d = torch.load(path, map_location="cpu", weights_only=False)
        torch.set_num_threads(1)  # one board at a time: more threads only add overhead
        self.cols = d["glob_features"].tolist()
        perm, sign = torch.as_tensor(d["glob_swap_perm"], dtype=torch.long), torch.as_tensor(d["glob_swap_sign"])
        self.runs = []
        for ck in d["runs"]:
            a = ck["args"]
            net = SetNet(len(ck["tok_mu"]), len(ck["glob_mu"]), a["d"], a["layers"], a["heads"], a["drop"])
            m = Wrapped(net, perm, sign)
            m.load_state_dict(ck["state"])
            self.runs.append((m.eval(), ck))

    def inputs(self, row: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """row: pick_group.features, ball positions and statuses plus the SCORE_COLS."""
        _, tok, mask = tokens_for(row)
        f = {**board_row(row), **{c: row[c] for c in self.cols if c in row}}  # score parts win, as in training
        return tok[None], mask[None], np.array([[f[c] for c in self.cols]], np.float32)

    def predict(self, row: dict) -> float:
        tok, mask, g = self.inputs(row)
        ps = []
        for m, ck in self.runs:
            t = np.where(mask[..., None], (tok - ck["tok_mu"]) / ck["tok_sd"], 0).astype(np.float32)
            ps.append(predict(m, t, mask, np.nan_to_num((g - ck["glob_mu"]) / ck["glob_sd"]).astype(np.float32), "cpu"))
        return float(np.mean(ps))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="data/setnet2/runs2")
    ap.add_argument("--data", default="data/set_data.npz")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pack(a.runs, a.data, a.out)
