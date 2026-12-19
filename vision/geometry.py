"""Table coordinates shared with the break dataset.

Same frame as simulate_breaks.py: meters, portrait table, x across the width
(0..table_w), y along the length (0..table_l), head rail (break end) at y=0.
Values come from data/breaks_100k/_meta.json so the two never drift apart.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
META_PATH = ROOT / "data" / "breaks_100k" / "_meta.json"

_FALLBACK = {"table_w": 0.9906, "table_l": 1.9812, "ball_radius": 0.028575}


def load_meta() -> dict:
    if META_PATH.exists():
        return json.loads(META_PATH.read_text())
    return dict(_FALLBACK)


META = load_meta()
TABLE_W: float = META["table_w"]
TABLE_L: float = META["table_l"]
BALL_R: float = META["ball_radius"]

# Warped "table image": the playing surface (cushion nose to cushion nose) plus
# a border. Balls stand above the cloth, so from an angle one against a rail
# lands up to ~3 cm past the cushion line; the border keeps it in the picture.
PX_PER_M = 500.0
BORDER = 0.05  # m, on every side
WARP_W = int(round((TABLE_W + 2 * BORDER) * PX_PER_M))
WARP_H = int(round((TABLE_L + 2 * BORDER) * PX_PER_M))
BALL_R_PX = BALL_R * PX_PER_M

BALL_IDS = ["cue"] + [str(i) for i in range(1, 16)]
SOLIDS = [str(i) for i in range(1, 8)]
STRIPES = [str(i) for i in range(9, 16)]
ON_TABLE, POCKETED, OFF_TABLE = 0, 1, 2


def px_to_table(u: float, v: float) -> tuple[float, float]:
    """Warped-image pixel (u right, v down) -> table meters.

    Image top row is the foot rail (y = table_l), bottom row the head rail
    (y = 0), so a portrait photo with the break end at the bottom reads
    naturally.
    """
    return u / PX_PER_M - BORDER, TABLE_L + BORDER - v / PX_PER_M


def table_to_px(x: float, y: float) -> tuple[float, float]:
    return (x + BORDER) * PX_PER_M, (TABLE_L + BORDER - y) * PX_PER_M


def to_row(balls: dict[str, tuple[float, float]]) -> dict:
    """Ball positions -> one row with the break dataset's end-state columns
    (b{id}_x, b{id}_y, b{id}_status). Balls not seen are marked pocketed
    (status 1, NaN position): a photo can't tell pocketed from missing."""
    row = {}
    for bid in BALL_IDS:
        if bid in balls:
            x, y = balls[bid]
            row[f"b{bid}_x"], row[f"b{bid}_y"], row[f"b{bid}_status"] = float(x), float(y), ON_TABLE
        else:
            row[f"b{bid}_x"], row[f"b{bid}_y"], row[f"b{bid}_status"] = float("nan"), float("nan"), POCKETED
    return row
