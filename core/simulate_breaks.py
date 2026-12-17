"""Simulate many randomized 8-ball breaks with pooltool and save the outcomes.

Each break gets its own seed, so any row can be re-simulated exactly with
``simulate_break(seed, engine)``.

Randomized per break:
  - rack: 8 in the middle, one solid and one stripe in the back corners (random
    side), every other slot random; plus small gaps between balls (spacing_factor)
  - cue ball placement in the kitchen (behind the head string), within the
    middle 25% of the table's width
  - aim: centred on the apex ball, with a Gaussian lateral miss (aim_offset, in
    ball radii)
  - skill level (pro / semipro / amateur, see SKILLS), which sets the speed
    range, aim precision and spin mix; --skill mix (default) uses all three
  - break speed V0
  - spin: one of stun / top / draw (spin_type), with a little Gaussian jitter on
    the cue tip height b. No side spin (a=0), level cue (theta=0)

Output: one row per break, written as Parquet (or CSV) shards to --out, plus a
_meta.json (ignored by pd.read_parquet(dir)) describing the table, the parameter ranges and the column layout.

Coordinates are in meters. The table is portrait: x runs across the width
(0..table_w), y runs along the length (0..table_l). The head rail (where the
cue breaks from) is y=0, the head string is y=table_l/4, the foot spot (rack
apex) is (table_w/2, 3*table_l/4).

Usage:
  uv run python core/simulate_breaks.py --n 1000 --out data/breaks
  uv run python core/simulate_breaks.py --n 200 --engine 3d --out data/breaks_3d
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
import traceback
from multiprocessing import Pool

import numpy as np

BALL_IDS = ["cue"] + [str(i) for i in range(1, 16)]
SOLIDS = {str(i) for i in range(1, 8)}
STRIPES = {str(i) for i in range(9, 16)}

# Ball status codes in the output
ON_TABLE, POCKETED, OFF_TABLE = 0, 1, 2

# Break settings per skill level. Edit here to change them.
#   V0: cue speed range, m/s (uniform). From Dr. Dave Alciatore's measured break
#     speeds: casual 15-20 mph, good players 20-25 mph, top pros 25-30 mph
#   cue_x_frac: cue ball x range, as a fraction of table width (uniform)
#   spin_b: cue tip height per spin type, fraction of R (+ top, - draw)
#   spin_weights: how often each spin type is chosen
#   spin_b_sigma: Gaussian jitter around the chosen tip height
#   aim_offset_sigma: std of the lateral miss of the apex ball centre, in ball
#     radii (mean 0). 0.01 R ~ 0.3 mm, 0.1 R ~ 2.9 mm, 0.2 R ~ 5.7 mm.
#     Ball diameter is 57.15 mm; aim numbers are estimates, not measured data
#   spacing_factor_log10: rack gap jitter (pooltool spacing_factor), log10 range
_COMMON = {
    "cue_x_frac": (0.375, 0.625),
    "spin_b": {"stun": 0.0, "top": 0.3, "draw": -0.1},
    "aim_offset_max": 1.0,
    "spacing_factor_log10": (-4.0, -1.5),
}
SKILLS = {
    "pro": {
        **_COMMON,
        "V0": (11.18, 13.41),  # 25-30 mph
        "spin_weights": {"stun": 0.8, "top": 0.1, "draw": 0.1},
        "spin_b_sigma": 0.02,
        "aim_offset_sigma": 0.01,
    },
    "semipro": {
        **_COMMON,
        "V0": (8.94, 11.18),  # 20-25 mph
        "spin_weights": {"stun": 0.6, "top": 0.2, "draw": 0.2},
        "spin_b_sigma": 0.04,
        "aim_offset_sigma": 0.1,
    },
    "amateur": {
        **_COMMON,
        "V0": (6.71, 8.94),  # 15-20 mph
        "spin_weights": {"stun": 1 / 3, "top": 1 / 3, "draw": 1 / 3},
        "spin_b_sigma": 0.06,
        "aim_offset_sigma": 0.2,
    },
}
SKILL_NAMES = list(SKILLS)
PARAM_RANGES = SKILLS["semipro"]  # backwards-compatible default for custom use

_ENGINE_CACHE: dict = {}


def _engine(engine: str):
    from pooltool.evolution.engine import SimulationEngine

    if engine not in _ENGINE_CACHE:
        _ENGINE_CACHE[engine] = SimulationEngine(is_3d=(engine == "3d"))
    return _ENGINE_CACHE[engine]


def sample_params(seed: int, ranges: dict, table_w: float, table_l: float, R: float):
    rng = np.random.default_rng(seed)
    eps = 1e-3
    kinds = sorted(ranges["spin_b"])
    weights = ranges.get("spin_weights")
    probs = None if weights is None else np.array([weights[k] for k in kinds], float)
    p = {
        "cue_x": rng.uniform(*ranges["cue_x_frac"]) * table_w,
        "cue_y": rng.uniform(R + eps, table_l / 4 - eps),
        "V0": rng.uniform(*ranges["V0"]),
        "spin_type": str(rng.choice(kinds, p=None if probs is None else probs / probs.sum())),
        "a": 0.0,
        "theta": 0.0,
        "aim_offset": float(
            np.clip(
                rng.normal(0.0, ranges["aim_offset_sigma"]),
                -ranges["aim_offset_max"],
                ranges["aim_offset_max"],
            )
        ),
        "spacing_factor": 10 ** rng.uniform(*ranges["spacing_factor_log10"]),
    }
    p["b"] = ranges["spin_b"][p["spin_type"]] + rng.normal(0.0, ranges["spin_b_sigma"])
    return p


def rack_order(seed: int) -> list[str]:
    """Ball ids for the 15 rack slots, front (apex) to back, left to right per row.

    The 8 is in the middle of row 3, the two back corners are one solid and one
    stripe (random which side), and every other slot is random.
    """
    rng = np.random.default_rng([seed, 2])
    corner_solid = str(rng.choice(sorted(SOLIDS)))
    corner_stripe = str(rng.choice(sorted(STRIPES)))
    corners = [corner_solid, corner_stripe]
    rng.shuffle(corners)
    rest = sorted((SOLIDS | STRIPES) - {corner_solid, corner_stripe})
    rng.shuffle(rest)
    rest = list(rest)
    order = []
    for slot in range(15):
        if slot == 4:  # middle of row 3
            order.append("8")
        elif slot == 10:  # row 5, left corner
            order.append(corners[0])
        elif slot == 14:  # row 5, right corner
            order.append(corners[1])
        else:
            order.append(rest.pop())
    return order


def make_rack(table, seed: int, spacing_factor: float):
    """8-ball rack with the slot rules in rack_order, built on pooltool's layout code."""
    import pooltool as pt
    from pooltool.layouts import (
        DEFAULT_STANDARD_BALLSET,
        BallPos,
        Jump,
        ball_cluster_blueprint,
        generate_layout,
    )

    order = rack_order(seed)
    # Slots in pooltool's walk order (apex; row 2 L,R; row 3 R,M,L; row 4 L..R;
    # row 5 R..L), mapped to our front-to-back, left-to-right slot numbers.
    walk_slots = [0, 1, 2, 5, 4, 3, 6, 7, 8, 9, 14, 13, 12, 11, 10]
    jumps = [
        Jump.UPLEFT(), Jump.RIGHT(),
        Jump.UPRIGHT(), Jump.LEFT(), Jump.LEFT(),
        Jump.UPLEFT(), Jump.RIGHT(), Jump.RIGHT(), Jump.RIGHT(),
        Jump.UPRIGHT(), Jump.LEFT(), Jump.LEFT(), Jump.LEFT(), Jump.LEFT(),
    ]
    ids = [{order[s]} for s in walk_slots]
    blueprint = ball_cluster_blueprint(
        seed=BallPos([], (0.5, 0.75), ids[0]),
        jump_sequence=list(zip(jumps, ids[1:])),
    )
    blueprint.append(BallPos([], (0.6, 0.23), {"cue"}))
    return generate_layout(
        blueprint,
        table,
        ballset=DEFAULT_STANDARD_BALLSET,
        ball_params=pt.BallParams.default(game_type=pt.GameType.EIGHTBALL),
        spacing_factor=spacing_factor,
    )


def pick_skill(seed: int, skill: str) -> str:
    """'mix' picks one of the skill levels uniformly, deterministically from the seed."""
    if skill != "mix":
        return skill
    return SKILL_NAMES[np.random.default_rng([seed, 1]).integers(len(SKILL_NAMES))]


def simulate_break(
    seed: int,
    engine: str = "2d",
    skill: str = "mix",
    ranges: dict | None = None,
    max_events: int = 20000,
):
    """Simulate one break. Returns (row dict, simulated pooltool System).

    skill: 'pro', 'semipro', 'amateur' or 'mix'. Passing ranges overrides the
    skill's settings (the row's skill is then 'custom').
    """
    import pooltool as pt
    from pooltool.events.datatypes import EventType
    from pooltool.ruleset.utils import (
        balls_that_hit_cushion,
        get_id_of_first_ball_hit,
    )

    if ranges is None:
        skill = pick_skill(seed, skill)
        ranges = SKILLS[skill]
    else:
        skill = "custom"
    table = pt.Table.from_game_type(pt.GameType.EIGHTBALL)
    W, L = table.w, table.l

    # pooltool's rack generator uses the global RNGs
    random.seed(seed)
    np.random.seed(seed % (2**32))
    R = pt.BallParams.default(game_type=pt.GameType.EIGHTBALL).R
    p = sample_params(seed, ranges, W, L, R)
    balls = make_rack(table, seed, p["spacing_factor"])

    balls["cue"].state.rvw[0, :2] = (p["cue_x"], p["cue_y"])

    foot_spot = np.array([W / 2, L * 0.75])
    apex = min(
        (k for k in balls if k != "cue"),
        key=lambda k: np.linalg.norm(balls[k].xyz[:2] - foot_spot),
    )

    # Aim at the apex centre shifted sideways (perpendicular to the line of aim)
    cue_xy = balls["cue"].xyz[:2].astype(float)
    apex_xy = balls[apex].xyz[:2].astype(float)
    d = apex_xy - cue_xy
    d /= np.linalg.norm(d)
    perp = np.array([-d[1], d[0]])
    target = apex_xy + perp * p["aim_offset"] * R
    v = target - cue_xy
    phi = math.degrees(math.atan2(v[1], v[0])) % 360

    system = pt.System(
        table=table, balls=balls, cue=pt.Cue.from_game_type(pt.GameType.EIGHTBALL)
    )
    system.strike(V0=p["V0"], phi=phi, theta=p["theta"], a=p["a"], b=p["b"])

    init_xy = {bid: system.balls[bid].xyz[:2].astype(float).copy() for bid in BALL_IDS}

    t0 = time.perf_counter()
    shot = pt.simulate(system, engine=_engine(engine), max_events=max_events)
    wall = time.perf_counter() - t0

    pocket_of: dict[str, str] = {}
    pocket_order: list[str] = []
    for e in shot.events:
        if e.event_type == EventType.BALL_POCKET:
            bid, pid = e.ids
            pocket_of[bid] = pid
            pocket_order.append(bid)
    off_table = [
        e.ids[0] for e in shot.events if e.event_type == EventType.BALL_OFF_TABLE
    ]

    obj_pocketed = [b for b in pocket_order if b != "cue"]
    rails = balls_that_hit_cushion(shot, exclude={"cue"})
    scratch = "cue" in pocket_of or "cue" in off_table
    obj_off = [b for b in off_table if b != "cue"]
    requirement_met = bool(obj_pocketed) or len(rails) >= 4
    truncated = max_events > 0 and len(shot.events) >= max_events

    row = {
        "seed": seed,
        "engine": engine,
        "skill": skill,
        **p,
        "phi": phi,
        "apex_ball": apex,
        # outcome summary
        "pocketed": ",".join(obj_pocketed),  # in pocketing order
        "n_pocketed": len(obj_pocketed),
        "n_solids_pocketed": sum(b in SOLIDS for b in obj_pocketed),
        "n_stripes_pocketed": sum(b in STRIPES for b in obj_pocketed),
        "eight_pocketed": "8" in pocket_of,
        "scratch": scratch,
        "off_table": ",".join(off_table),
        "n_obj_off_table": len(obj_off),
        "n_obj_rails": len(rails),
        "break_requirement_met": requirement_met,  # pocketed a ball or 4+ to a rail
        "legal_break": requirement_met and not scratch and not obj_off,
        "first_ball_hit": get_id_of_first_ball_hit(shot) or "",
        "sim_duration": float(shot.events[-1].time),
        "n_events": len(shot.events),
        "truncated": truncated,
        "wall_time": wall,
    }
    for bid in BALL_IDS:
        b = shot.balls[bid]
        s = b.state.s
        status = POCKETED if s == 4 else OFF_TABLE if s == 6 else ON_TABLE
        x, y = (float(v) for v in b.state.rvw[0, :2])
        row[f"b{bid}_x0"], row[f"b{bid}_y0"] = map(float, init_xy[bid])
        row[f"b{bid}_x"] = x if status == ON_TABLE else float("nan")
        row[f"b{bid}_y"] = y if status == ON_TABLE else float("nan")
        row[f"b{bid}_status"] = status
        row[f"b{bid}_pocket"] = pocket_of.get(bid, "")
    return row, shot


def _worker(args):
    seed, engine, skill, ranges, max_events = args
    try:
        row, _ = simulate_break(seed, engine, skill, ranges, max_events)
        row["error"] = ""
    except Exception:
        row = {"seed": seed, "engine": engine, "error": traceback.format_exc(limit=3)}
    return row


def write_shard(rows, path, fmt):
    import pandas as pd

    df = pd.DataFrame(rows)
    if fmt == "parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=1000, help="number of breaks")
    ap.add_argument("--start-seed", type=int, default=0)
    ap.add_argument("--engine", choices=["2d", "3d"], default="2d")
    ap.add_argument(
        "--skill", choices=SKILL_NAMES + ["mix"], default="mix",
        help="break skill level; 'mix' picks one per break, equally often",
    )
    ap.add_argument("--out", default="data/breaks")
    ap.add_argument("--format", choices=["parquet", "csv"], default="parquet")
    ap.add_argument("--shard-size", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--max-events", type=int, default=20000)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    import pooltool as pt

    table = pt.Table.from_game_type(pt.GameType.EIGHTBALL)
    meta = {
        "pooltool_version": pt.__version__,
        "engine": args.engine,
        "table_w": table.w,
        "table_l": table.l,
        "ball_radius": pt.BallParams.default(game_type=pt.GameType.EIGHTBALL).R,
        "pockets": {
            pid: [float(v) for v in pk.center[:2]] for pid, pk in table.pockets.items()
        },
        "head_string_y": table.l / 4,
        "foot_spot": [table.w / 2, table.l * 3 / 4],
        "skill": args.skill,
        "skills": SKILLS,
        "status_codes": {"on_table": ON_TABLE, "pocketed": POCKETED, "off_table": OFF_TABLE},
        "ball_columns": "b{id}_x0/_y0 = start position; b{id}_x/_y = end position "
        "(NaN if pocketed/off table); b{id}_status; b{id}_pocket = pocket id or ''",
        "start_seed": args.start_seed,
        "n": args.n,
    }
    with open(os.path.join(args.out, "_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    seeds = range(args.start_seed, args.start_seed + args.n)
    tasks = [(s, args.engine, args.skill, None, args.max_events) for s in seeds]
    ext = "parquet" if args.format == "parquet" else "csv"

    t0 = time.time()
    rows, shard, done, errors = [], 0, 0, 0
    with Pool(args.workers) as pool:
        for row in pool.imap(_worker, tasks, chunksize=8):
            rows.append(row)
            done += 1
            errors += bool(row.get("error"))
            if len(rows) >= args.shard_size:
                write_shard(rows, os.path.join(args.out, f"breaks_{args.start_seed}_{shard:04d}.{ext}"), args.format)
                rows, shard = [], shard + 1
            if done % 500 == 0 or done == args.n:
                rate = done / (time.time() - t0)
                print(f"{done}/{args.n} breaks  {rate:.1f}/s  errors={errors}", flush=True)
    if rows:
        write_shard(rows, os.path.join(args.out, f"breaks_{args.start_seed}_{shard:04d}.{ext}"), args.format)
    print(f"done in {time.time() - t0:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
