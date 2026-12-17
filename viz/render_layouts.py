"""Draw post-break layouts with their hand-made group scores, as one HTML page.

Usage:
  uv run python viz/render_layouts.py data/breaks_100k/breaks_0_0000.parquet --seeds 12 40 77 --out layouts.html
"""

from __future__ import annotations

import argparse
import html

import numpy as np

from core.layout_score import MOUTH, OBJECT_BALLS, R, W, L, layout_from_row, score_row

COLORS = {1: "#f2c200", 2: "#1f4fd1", 3: "#d8261c", 4: "#6a2c91", 5: "#f27a1a", 6: "#1d8a3a", 7: "#7a1f1f", 8: "#111"}
S = 400  # px per metre
PAD = 22


def _xy(p):
    # table is portrait (x across, y along); draw it landscape, head rail on the left
    return PAD + p[1] * S, PAD + (W - p[0]) * S


def table_svg(row, sc):
    balls, cue = layout_from_row(row)
    w, h = L * S + 2 * PAD, W * S + 2 * PAD
    out = [f'<svg viewBox="0 0 {w:.0f} {h:.0f}" width="{w:.0f}" height="{h:.0f}">',
           f'<rect x="0" y="0" width="{w:.0f}" height="{h:.0f}" rx="14" fill="#5b3a1e"/>',
           f'<rect x="{PAD}" y="{PAD}" width="{L*S:.0f}" height="{W*S:.0f}" fill="#1f7a4a"/>',
           f'<line x1="{PAD+L/4*S:.0f}" y1="{PAD}" x2="{PAD+L/4*S:.0f}" y2="{PAD+W*S:.0f}" stroke="#ffffff40"/>']
    for m in MOUTH:
        x, y = _xy(m)
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{0.055*S:.1f}" fill="#000"/>')
    r = R * S
    info = sc["balls"]
    for bid, p in balls.items():
        x, y = _xy(p)
        n = int(bid)
        col = COLORS[n if n <= 8 else n - 8]
        if n <= 8:
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{col}"/>')
        else:
            cid = f"c{row['seed']}_{bid}"
            out.append(f'<clipPath id="{cid}"><circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}"/></clipPath>'
                       f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="#fff"/>'
                       f'<rect x="{x-r:.1f}" y="{y-r*0.55:.1f}" width="{2*r:.1f}" height="{1.1*r:.1f}" fill="{col}" clip-path="url(#{cid})"/>')
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r*0.5:.1f}" fill="#fff"/>'
                   f'<text x="{x:.1f}" y="{y+3.5:.1f}" font-size="10" text-anchor="middle" font-family="sans-serif" font-weight="700">{bid}</text>')
        f = info.get(bid)
        if f and f["q"] < 0.5:
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r+4:.1f}" fill="none" stroke="#ff3b3b" stroke-width="2.5" stroke-dasharray="4 3"/>')
        if f:
            out.append(f'<text x="{x:.1f}" y="{y-r-5:.1f}" font-size="10" text-anchor="middle" font-family="sans-serif" fill="#fff">{f["q"]:.2f}</text>')
    if cue is not None:
        x, y = _xy(cue)
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="#fafaf0" stroke="#999"/>')
    out.append("</svg>")
    return "".join(out)


def stats_table(sc):
    keys = [("n_left", "balls left"), ("runout", "runout proxy"), ("p_now", "best shot now"),
            ("score", "score"), ("n_problem", "problem balls (q<0.5)"), ("n_dead", "no open pocket"),
            ("n_clustered", "in a cluster"), ("n_on_rail", "frozen on rail"), ("n_hangers", "hanging in a pocket"),
            ("n_opp_hangers", "opponent hangers"), ("eight_touching", "touching the 8"), ("key_ball", "key ball for 8")]
    rows = []
    for k, label in keys:
        a, b = sc[f"sol_{k}"], sc[f"str_{k}"]
        fmt = (lambda v: f"{v:.2f}") if isinstance(a, float) else str
        rows.append(f"<tr><td>{label}</td><td>{fmt(a)}</td><td>{fmt(b)}</td></tr>")
    return ("<table><tr><th></th><th>solids</th><th>stripes</th></tr>" + "".join(rows) + "</table>")


def page(rows, titles=None):
    parts = ["<!DOCTYPE html><html><head><meta charset='utf-8'><title>Break layouts</title><style>"
             "body{font-family:-apple-system,sans-serif;margin:24px;color:#222}"
             ".ex{display:flex;gap:24px;align-items:flex-start;margin-bottom:36px;flex-wrap:wrap}"
             "table{border-collapse:collapse;font-size:13px}td,th{padding:3px 10px;border-bottom:1px solid #ddd;text-align:right}"
             "td:first-child{text-align:left}h2{font-size:16px;margin:0 0 8px}</style></head><body>"
             "<h1 style='font-size:20px'>Post-break layouts and the hand-made group score</h1>"
             "<p>Head rail (where the break came from) on the left. Number over each ball = its q, the estimated chance of "
             "getting through that ball in a run. Red dashed ring = problem ball (q &lt; 0.5). Score = runout proxy x (0.6 + 0.4 x best shot now).</p>"]
    for i, row in enumerate(rows):
        sc = score_row(row, with_balls=True)
        t = titles[i] if titles else ""
        head = (f"Seed {row['seed']} ({row['skill']} break, pocketed: {row['pocketed'] or 'none'}"
                f"{', scratch: ball in hand' if row['scratch'] else ''}). Score picks <b>{sc['pick']}</b> "
                f"({sc['sol_score']:.2f} vs {sc['str_score']:.2f})")
        parts.append(f"<div><h2>{html.escape(t)}</h2><p>{head}</p><div class='ex'>{table_svg(row, sc)}{stats_table(sc)}</div></div>")
    parts.append("</body></html>")
    return "".join(parts)


def main():
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--out", default="layouts.html")
    a = ap.parse_args()
    df = pd.read_parquet(a.path).set_index("seed", drop=False)
    rows = [df.loc[s].to_dict() for s in a.seeds]
    with open(a.out, "w") as f:
        f.write(page(rows))
    print("->", a.out)


if __name__ == "__main__":
    main()
