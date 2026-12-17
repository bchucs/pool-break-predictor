"""Set network for the solids/stripes label: a small transformer over ball tokens.

Input: data/set_data.npz from experiments/set_data.py (one token per ball on the table, per-ball
shot features, optional board-level F12 features). Needs only numpy + torch, so it runs on Colab
as is (see experiments/colab/train_set_net.ipynb) or locally with the vision env:
  uv run --project vision python experiments/set_net.py --data data/set_data.npz --epochs 1 --limit 5000   # smoke test

Model:
  token MLP -> d, then --layers transformer encoder layers (pre-norm, --heads heads, padding masked)
  -> pooled: mean over solids, mean over stripes, mean over all, the 8's token, the cue token
     (zeros if missing), plus an MLP of the board-level features if --glob
  -> MLP head -> one number g(board)
  prediction = (g(board) - g(board with solids and stripes swapped)) / 2
The swap exchanges the is_solid / is_stripe token columns and permutes the board-level features,
so the prediction is exactly antisymmetric: swapping the groups flips its sign. No swap
augmentation needed.

Training: MSE on the label (4-game labels), AdamW, cosine schedule with warmup. Table mirrors
(x -> -x, y -> -y, both) are drawn at random for each board in each batch; the per-ball features
don't change under mirrors. At evaluation the prediction is averaged over the 4 mirror versions.
10% of the train split (by board) is a validation set; the epoch with the best validation corr
is kept. At the end the best checkpoint is scored once on the dev split (4-game labels, the same
boards as experiments/feature_test.py) and the clean split (32-game labels).

GBM to beat (feature_test.py, F12): clean corr 0.368, dev corr 0.158.

Outputs in --out: best.pt (weights + args + normalization), log.csv (per epoch), result.json.
Usage:
  python set_net.py --data set_data.npz --out runs/setnet_base
  python set_net.py --data set_data.npz --out runs/setnet_noglob --no-glob     # tokens only
  python set_net.py --data set_data.npz --out runs/setnet_raw --raw-tokens     # x, y + type only
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

# token column indices (must match experiments/set_data.py TOKEN_FEATURES)
X, Y, IS_CUE, IS_SOLID, IS_STRIPE, IS_EIGHT = 0, 1, 2, 3, 4, 5


def mlp(i, h, o, drop=0.0):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, o))


class SetNet(nn.Module):
    def __init__(self, f_tok, f_glob, d=128, layers=3, heads=4, drop=0.1):
        super().__init__()
        self.embed = mlp(f_tok, d, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.glob = mlp(f_glob, d, d, drop) if f_glob else None
        self.head = mlp(5 * d + (d if f_glob else 0), d, 1, drop)

    def g(self, tok, mask, glob):
        h = self.norm(self.enc(self.embed(tok), src_key_padding_mask=~mask))
        m = mask.unsqueeze(-1).float()

        def pool(sel):
            w = m * sel.unsqueeze(-1)
            return (h * w).sum(1) / w.sum(1).clamp(min=1)

        parts = [pool(tok[..., IS_SOLID]), pool(tok[..., IS_STRIPE]), pool(torch.ones_like(tok[..., 0])),
                 pool(tok[..., IS_EIGHT]), pool(tok[..., IS_CUE])]
        if self.glob is not None:
            parts.append(self.glob(glob))
        return self.head(torch.cat(parts, -1)).squeeze(-1)


def swap_tokens(tok):
    t = tok.clone()
    t[..., IS_SOLID], t[..., IS_STRIPE] = tok[..., IS_STRIPE], tok[..., IS_SOLID]
    return t


def mirror(tok, fx, fy):
    """fx, fy: (B,) tensors of +1 / -1."""
    t = tok.clone()
    t[..., X] = t[..., X] * fx[:, None]
    t[..., Y] = t[..., Y] * fy[:, None]
    return t


class Wrapped(nn.Module):
    """Antisymmetric prediction: (g(x) - g(swap(x))) / 2."""

    def __init__(self, net, perm, sign):
        super().__init__()
        self.net = net
        self.register_buffer("perm", perm)
        self.register_buffer("sign", sign)

    def forward(self, tok, mask, glob):
        gs = glob[:, self.perm] * self.sign if glob.shape[1] else glob
        return (self.net.g(tok, mask, glob) - self.net.g(swap_tokens(tok), mask, gs)) / 2


def corr(p, y):
    return float(np.corrcoef(p, y)[0, 1])


def acc(p, y):
    nz = y != 0
    return float((np.sign(p[nz]) == np.sign(y[nz])).mean())


@torch.no_grad()
def predict(model, tok, mask, glob, device, bs=2048):
    model.eval()
    out = []
    for i in range(0, len(tok), bs):
        t, m, g = (torch.as_tensor(a[i:i + bs], device=device) for a in (tok, mask, glob))
        ps = []
        for fx, fy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            f = lambda v: torch.full((len(t),), float(v), device=device)  # noqa: E731
            ps.append(model(mirror(t, f(fx), f(fy)), m, g))
        out.append(torch.stack(ps).mean(0).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/set_data.npz")
    ap.add_argument("--out", default="runs/setnet")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=float, default=0.05, help="share of steps spent warming up")
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--no-glob", action="store_true", help="don't feed the board-level F12 features")
    ap.add_argument("--raw-tokens", action="store_true", help="tokens carry only x, y and ball type")
    ap.add_argument("--limit", type=int, default=0, help="use only the first n train boards (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="", help="cuda / mps / cpu (default: best available)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    z = np.load(args.data, allow_pickle=False)
    tok, mask, label, split = z["tokens"].astype(np.float32), z["mask"], z["label"].astype(np.float32), z["split"]
    if args.raw_tokens:
        tok = tok[..., :6].copy()
    glob = z["glob"].astype(np.float32)
    perm, sign = z["glob_swap_perm"], z["glob_swap_sign"].astype(np.float32)

    tr_idx = np.flatnonzero(split == 0)
    val = rng.random(len(tr_idx)) < 0.10
    va_idx, tr_idx = tr_idx[val], tr_idx[~val]
    if args.limit:
        tr_idx = tr_idx[:args.limit]

    # normalize token features after x, y and the 4 type flags (fit on train, present balls only)
    present = tok[tr_idx][mask[tr_idx]]
    mu, sd = np.zeros(tok.shape[-1], np.float32), np.ones(tok.shape[-1], np.float32)
    mu[6:], sd[6:] = present[:, 6:].mean(0), present[:, 6:].std(0) + 1e-6
    tok = np.where(mask[..., None], (tok - mu) / sd, 0).astype(np.float32)
    # board-level: standardize, then NaN -> 0 (plus nothing else: GBM-style missingness is rare here)
    if args.no_glob:
        glob = np.zeros((len(glob), 0), np.float32)
        gmu = gsd = np.zeros(0, np.float32)
    else:
        gmu = np.nanmean(glob[tr_idx], 0)
        gsd = np.nanstd(glob[tr_idx], 0) + 1e-6
        # the swap maps column c to perm[c] with a sign; keep it valid after scaling: use shared stats per pair
        gmu = (gmu + gmu[perm] * sign) / 2 * np.where(sign < 0, 0, 1)  # antisymmetric columns centred at 0
        gsd = (gsd + gsd[perm]) / 2
        glob = np.nan_to_num((glob - gmu) / gsd).astype(np.float32)

    net = SetNet(tok.shape[-1], glob.shape[1], args.d, args.layers, args.heads, args.drop)
    model = Wrapped(net, torch.as_tensor(perm, dtype=torch.long), torch.as_tensor(sign)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * math.ceil(len(tr_idx) / args.batch)
    warm = max(1, int(args.warmup * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    n_par = sum(p.numel() for p in model.parameters())
    print(f"device {device}; train {len(tr_idx)}, val {len(va_idx)}, dev {(split == 1).sum()}, clean {(split == 2).sum()}; "
          f"tokens {tok.shape[-1]} feats, glob {glob.shape[1]}; {n_par / 1e3:.0f}k params; {steps} steps")

    T, M, G, Yl = (torch.as_tensor(a) for a in (tok, mask, glob, label))
    best, log, t0 = -1.0, [], time.time()
    for ep in range(args.epochs):
        model.train()
        order = rng.permutation(tr_idx)
        tot = 0.0
        for i in range(0, len(order), args.batch):
            b = torch.as_tensor(order[i:i + args.batch])
            t, m, g, y = T[b].to(device), M[b].to(device), G[b].to(device), Yl[b].to(device)
            fx = (torch.randint(0, 2, (len(b),), device=device) * 2 - 1).float()
            fy = (torch.randint(0, 2, (len(b),), device=device) * 2 - 1).float()
            loss = ((model(mirror(t, fx, fy), m, g) - y) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        pv = predict(model, tok[va_idx], mask[va_idx], glob[va_idx], device)
        c = corr(pv, label[va_idx])
        log.append({"epoch": ep + 1, "train_mse": tot / len(order), "val_corr": c, "val_acc": acc(pv, label[va_idx]),
                    "lr": sched.get_last_lr()[0], "secs": time.time() - t0})
        flag = ""
        if c > best:
            best, flag = c, " *"
            torch.save({"state": model.state_dict(), "args": vars(args), "tok_mu": mu, "tok_sd": sd,
                        "glob_mu": gmu, "glob_sd": gsd, "epoch": ep + 1}, f"{args.out}/best.pt")
        print(f"  epoch {ep + 1:>3}  train mse {tot / len(order):.4f}  val corr {c:+.4f}  "
              f"({time.time() - t0:.0f}s){flag}", flush=True)
        with open(f"{args.out}/log.csv", "w") as fh:
            fh.write(",".join(log[0]) + "\n" + "\n".join(",".join(str(v) for v in r.values()) for r in log) + "\n")

    ck = torch.load(f"{args.out}/best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["state"])
    res = {"best_epoch": ck["epoch"], "val_corr": best}
    for name, s in (("dev", 1), ("clean", 2)):
        idx = np.flatnonzero(split == s)
        p = predict(model, tok[idx], mask[idx], glob[idx], device)
        res[f"{name}_corr"], res[f"{name}_acc"] = corr(p, label[idx]), acc(p, label[idx])
        np.save(f"{args.out}/pred_{name}.npy", np.stack([z["seed"][idx].astype(np.float64), p]))
    print(f"\nbest epoch {res['best_epoch']}: val corr {best:+.3f} | dev corr {res['dev_corr']:+.3f} acc "
          f"{100 * res['dev_acc']:.1f}% | clean corr {res['clean_corr']:+.3f} acc {100 * res['clean_acc']:.1f}%   "
          f"(GBM F12: dev 0.158, clean 0.368)")
    json.dump({**res, "args": vars(args)}, open(f"{args.out}/result.json", "w"), indent=1)


if __name__ == "__main__":
    main()
