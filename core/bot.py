"""A shot-picking 8-ball bot on pooltool, used to play out post-break racks.

The label for a break is the bot's win rate when the player at the table takes
solids versus stripes. Groups are fixed from the first shot (player A has the
group being tested, B has the other), both players have the same skill, and
the game follows APA 8-ball after the break (play_game(pick_group=...) keeps the
table open until a ball is made instead):

  - fouls (scratch, no ball hit, wrong ball first, no rail after contact,
    ball off the table) give the opponent ball in hand anywhere
  - you keep shooting after legally pocketing one of your balls
  - the 8 must go in the pocket you aimed at, after your group is cleared;
    pocketing it early, in another pocket, or scratching on it loses

How a shot is picked (the hand-made geometry is only used here, as the bot's
heuristic, not as a label):
  1. candidate pots: every (own ball, pocket) with a clear path, ranked by the
     estimated make chance p from layout_score.shot_probs; keep the top few.
     With ball in hand, candidate cue placements are put behind each pot.
  2. for each candidate, try a set of cue actions (soft/medium/firm x
     stun/follow/draw, plus a little side), aimed at the ghost ball and
     corrected for throw with a secant step, simulated without error.
  3. score = p * (0.15 + 0.85 * best make chance for the next shot from where
     the cue ball stops); a shot that drops the 8 legally scores p.
  4. execute the best one with skill-dependent error on aim, speed and tip.
  If no pot works, the bot just rolls into its best visible ball (no real
  safety play yet).

Usage:
  uv run python core/bot.py --seed 3 --games 10 --skill semipro
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass, field

import numpy as np
import pooltool as pt
from pooltool.events.datatypes import EventType
from pooltool.evolution.engine import SimulationEngine

from core import fastplan

from core.layout_score import (
    MOUTH,
    POCKET_IDS,
    R,
    SOLIDS,
    STRIPES,
    L,
    W,
    pot_geometry,
    seg_dist,
    shot_probs,
)

# Execution error per skill level (sd): aim in degrees, speed as a fraction,
# tip offset in ball radii. Estimates, to be checked against make rates.
SKILLS = {
    "pro": {"phi_deg": 0.06, "v": 0.03, "tip": 0.03},
    "semipro": {"phi_deg": 0.12, "v": 0.05, "tip": 0.05},
    "amateur": {"phi_deg": 0.25, "v": 0.08, "tip": 0.08},
}

# Cue actions tried for every candidate pot: (speed m/s, b follow(+)/draw(-), a side)
ACTIONS = [(v, b, 0.0) for v in (1.3, 2.2, 3.6) for b in (-0.4, 0.0, 0.35)]
ACTIONS += [(2.2, b, a) for b in (-0.4, 0.35) for a in (-0.25, 0.25)]
N_CANDIDATES = 4
CUSHION_EVENTS = (EventType.BALL_LINEAR_CUSHION, EventType.BALL_CIRCULAR_CUSHION)

_TABLE = pt.Table.from_game_type(pt.GameType.EIGHTBALL)
_ENGINE = SimulationEngine(is_3d=False)


# ----------------------------------------------------------- physics ----
@dataclass
class Outcome:
    first_hit: str | None
    pocketed: dict  # ball id -> pocket id
    rail_after_contact: bool
    off_table: list
    balls: dict  # object balls still on the table, id -> xy
    cue: np.ndarray | None  # None if scratched
    ob_dir: np.ndarray | None = None  # first object ball's direction after contact


def simulate(balls, cue_xy, V, phi, a=0.0, b=0.0):
    objs = {"cue": pt.Ball.create("cue", xy=tuple(cue_xy))}
    for k, xy in balls.items():
        objs[k] = pt.Ball.create(k, xy=tuple(xy))
    system = pt.System(table=_TABLE, balls=objs, cue=pt.Cue.from_game_type(pt.GameType.EIGHTBALL))
    system.strike(V0=V, phi=phi, a=a, b=b, theta=0.0)
    shot = pt.simulate(system, engine=_ENGINE, max_events=5000)

    first_hit, t_contact, ob_dir = None, None, None
    pocketed, off = {}, []
    rail = False
    for e in shot.events:
        et = e.event_type
        if et == EventType.BALL_BALL and first_hit is None and "cue" in e.ids:
            first_hit = e.ids[0] if e.ids[1] == "cue" else e.ids[1]
            t_contact = e.time
            for ag in e.agents:
                if ag.id == first_hit and ag.final is not None:
                    v = ag.final.state.rvw[1, :2]
                    n = np.linalg.norm(v)
                    ob_dir = v / n if n > 0 else None
        elif et in CUSHION_EVENTS and t_contact is not None and e.time >= t_contact:
            rail = True
        elif et == EventType.BALL_POCKET:
            pocketed[e.ids[0]] = e.ids[1]
        elif et == EventType.BALL_OFF_TABLE:
            off.append(e.ids[0])
    left = {}
    for k in balls:
        st = shot.balls[k].state
        if st.s not in (4, 6):
            left[k] = st.rvw[0, :2].copy()
    cst = shot.balls["cue"].state
    cue = None if cst.s in (4, 6) else cst.rvw[0, :2].copy()
    return Outcome(first_hit, pocketed, rail, off, left, cue, ob_dir)


# ------------------------------------------------------------- rules ----
def targets_for(group, balls):
    own = [b for b in group if b in balls]
    return own if own else ["8"]


def judge(out: Outcome, group, balls_before, called_pocket):
    """-> ('win'|'loss'|'continue'|'turnover'|'foul')"""
    on_eight = not any(b in balls_before for b in group)
    legal_first = out.first_hit == "8" if on_eight else out.first_hit in group
    foul = (
        out.cue is None
        or out.first_hit is None
        or not legal_first
        or bool(out.off_table)
        or (not out.pocketed and not out.rail_after_contact)
    )
    if "8" in out.pocketed:
        ok = on_eight and not foul and out.pocketed["8"] == called_pocket
        return "win" if ok else "loss"
    if foul:
        return "foul"
    if any(b in group for b in out.pocketed):
        return "continue"
    return "turnover"


# ------------------------------------------------------ shot picking ----
def best_next_p(balls, cue, group, sigma):
    """Best estimated make chance for the next shot from cue position."""
    tg = targets_for(group, balls)
    best = 0.0
    for t in tg:
        others = np.array([v for k, v in balls.items() if k != t]).reshape(-1, 2)
        geo = pot_geometry(balls[t], others)
        if geo["ok"].any():
            best = max(best, float(shot_probs(cue, geo, others, sigma).max()))
    return best


@dataclass(frozen=True)
class Planner:
    """How far the bot thinks ahead. The defaults are the bot that made the labels."""
    depth: int = 1  # shots ahead used to judge position: 1, or 2
    bih_position: bool = False  # ball in hand: choose the cue spot by the next shot too, not just make chance
    safety_cutoff: float = 0.35  # always go for a pot worth at least this; below it, compare with a safety


HEAD_STRING = L / 4  # APA 8-ball: after a break scratch the cue ball goes behind this line
KITCHEN_GRID = np.stack(np.meshgrid(np.linspace(0.06, W - 0.06, 11), np.linspace(0.06, HEAD_STRING - 0.02, 6)), -1).reshape(-1, 2)


def _bih_targets(group, balls, cue, kitchen):
    """Legal targets. With ball in hand behind the head string only balls on or past the
    line count (if there are none we allow any; the real rule spots a ball)."""
    tg = targets_for(group, balls)
    if cue is None and kitchen:
        tg = [t for t in tg if balls[t][1] >= HEAD_STRING] or tg
    return tg


def _cue_spot_ok(xy, balls):
    if not (R < xy[0] < W - R and R < xy[1] < L - R):
        return False
    return all(np.linalg.norm(xy - v) > 2 * R + 1e-3 for v in balls.values())


def candidate_pots(balls, cue, group, sigma, kitchen=False, spots_per_pot=1):
    """List of (p, cue_xy, target, pocket_index, geo). kitchen: ball in hand is behind
    the head string. spots_per_pot: ball-in-hand cue spots kept for each pot."""
    cands = []
    for t in _bih_targets(group, balls, cue, kitchen):
        others = np.array([v for k, v in balls.items() if k != t]).reshape(-1, 2)
        geo = pot_geometry(balls[t], others)
        if not geo["ok"].any():
            continue
        if cue is not None:
            spots = [cue]
        elif kitchen:
            spots = [xy for xy in KITCHEN_GRID if _cue_spot_ok(xy, balls)]
        else:  # ball in hand: a few spots behind each pot, slightly off line for position
            spots = []
            for k in np.flatnonzero(geo["ok"]):
                u = geo["uhat"][k]
                for d in (0.12, 0.3):
                    for ang in (0.0, 0.35, -0.35):
                        c, s = math.cos(ang), math.sin(ang)
                        dirv = np.array([c * u[0] - s * u[1], s * u[0] + c * u[1]])
                        xy = geo["ghost"][k] - dirv * d
                        if _cue_spot_ok(xy, balls):
                            spots.append(xy)
        for xy in spots:
            p = shot_probs(xy, geo, others, sigma)[0]
            for k in np.flatnonzero(p > 0.02):
                cands.append((float(p[k]), np.asarray(xy, float), t, int(k), geo))
    cands.sort(key=lambda c: -c[0])
    if spots_per_pot > 1:
        # the N_CANDIDATES best pots, each with several spread-out spots that keep most of the make chance
        gap = 0.1 if kitchen else 0.03
        pots = {}
        for c in cands:
            key = (c[2], c[3])
            if key not in pots:
                if len(pots) < N_CANDIDATES:
                    pots[key] = [c]
            elif (len(pots[key]) < spots_per_pot and c[0] >= 0.7 * pots[key][0][0]
                  and all(np.linalg.norm(c[1] - q[1]) >= gap for q in pots[key])):
                pots[key].append(c)
        return [c for v in pots.values() for c in v]
    # keep the best spot per (target, pocket)
    seen, out = set(), []
    for c in cands:
        if (c[2], c[3]) not in seen:
            seen.add((c[2], c[3]))
            out.append(c)
    return out[:N_CANDIDATES]


def _aim_error(out, uhat):
    """Signed angle (rad) between the object ball's direction and the pocket line."""
    if out.ob_dir is None:
        return None
    return math.atan2(uhat[0] * out.ob_dir[1] - uhat[1] * out.ob_dir[0], float(uhat @ out.ob_dir))


@dataclass
class Plan:
    cue: np.ndarray
    target: str
    pocket: str
    V: float
    phi: float
    a: float
    b: float
    value: float
    p: float
    notes: dict = field(default_factory=dict)


def plan_shot(balls, cue, group, sigma):
    on_eight = not any(b in balls for b in group)
    best = None
    for p, cue_xy, t, k, geo in candidate_pots(balls, cue, group, sigma):
        # value <= p, and candidates come in order of p: nothing left can win
        if best is not None and p <= best.value:
            break
        uhat = geo["uhat"][k]
        g = geo["ghost"][k] - cue_xy
        phi0 = math.degrees(math.atan2(g[1], g[0]))
        # sensitivity of the object ball's direction to aim (rad per degree),
        # from two noiseless medium stun shots; reused for every action
        s1 = simulate(balls, cue_xy, 2.2, phi0)
        s2 = simulate(balls, cue_xy, 2.2, phi0 + 0.2)
        e_a = _aim_error(s1, uhat) if s1.first_hit == t else None
        e_b = _aim_error(s2, uhat) if s2.first_hit == t else None
        if e_a is None or e_b is None or e_a == e_b:
            continue
        sens = (e_b - e_a) / 0.2
        for V, b, a in ACTIONS:
            # throw/squirt correction: aim at the ghost ball, then up to two
            # corrective steps using the sensitivity above
            phi = phi0 - e_a / sens
            for _ in range(3):
                o1 = simulate(balls, cue_xy, V, phi, a, b)
                e1 = _aim_error(o1, uhat) if o1.first_hit == t else None
                if e1 is None or abs(e1) < 1.5e-3:
                    break
                phi -= e1 / sens
            if e1 is None:
                continue
            res = judge(o1, group, balls, POCKET_IDS[k])
            if on_eight:
                val = p if res == "win" else -1.0
            elif res == "continue" and t in o1.pocketed:
                val = p * (0.15 + 0.85 * best_next_p(o1.balls, o1.cue, group, sigma))
            else:
                continue
            if best is None or val > best.value:
                best = Plan(cue_xy, t, POCKET_IDS[k], V, phi % 360, a, b, val, p)
                if val >= 0.95 * p:  # near-perfect position already: stop searching actions
                    break
    return best


N_VERIFY = 3  # predicted-best actions checked with full physics per round
FAST = True  # plan with fastplan predictions; False = old all-physics planner


def _phys_pot(balls, cue_xy, t, k, geo, V, b, a, group, phi_offset=0.0):
    """Run the action in pooltool, correcting the aim for throw. Returns (outcome, phi) or None.
    phi_offset: starting aim correction (deg), e.g. what worked for another action on this pot."""
    uhat = geo["uhat"][k]
    g = geo["ghost"][k] - cue_xy
    d1 = np.linalg.norm(g)
    cosc = max(float(g @ uhat) / d1, 0.1)
    sens = -math.radians(1.0) * d1 / (2 * R * cosc)  # object ball angle per degree of aim
    phi = math.degrees(math.atan2(g[1], g[0])) + phi_offset
    for _ in range(4):
        o = simulate(balls, cue_xy, V, phi, a, b)
        e = _aim_error(o, uhat) if o.first_hit == t else None
        if e is None:
            return None
        if abs(e) < 1.5e-3:
            break
        phi -= e / sens
    return o, phi % 360


def plan_shot_fast(balls, cue, group, sigma, kitchen=False):
    on_eight = not any(b in balls for b in group)
    cands = candidate_pots(balls, cue, group, sigma, kitchen)
    if not cands:
        return None
    ids = list(balls)
    bxy = np.array([balls[i] for i in ids])
    acts = np.array(ACTIONS)
    ok, cue_f, pk, ks = fastplan.predict_pot_batch(
        [c[1] for c in cands], [c[4]["ghost"][c[3]] for c in cands], [c[4]["uhat"][c[3]] for c in cands],
        [c[4]["d2"][c[3]] for c in cands], [c[2] for c in cands], acts, ids, bxy)
    ranked = []
    for ci, (p, cue_xy, t, k, geo) in enumerate(cands):
        rest = {kk: v for kk, v in balls.items() if kk != t}
        for ai in range(len(acts)):
            j = ci * len(acts) + ai
            if not ok[j] or pk[j]:
                continue
            if on_eight:
                pv = p
            else:
                nxt = best_next_p(rest, cue_f[j], group, sigma) if rest else 1.0
                pv = p * (0.15 + 0.85 * nxt * (0.6 if ks[j] else 1.0))
            ranked.append((pv, ci, ai))
    ranked.sort(key=lambda x: -x[0])
    best = None
    offsets = {}  # aim correction that worked per candidate, reused as a first guess
    for rnd in range(2):  # verify the top N_VERIFY; if none works, the next N_VERIFY
        for pv, ci, ai in ranked[rnd * N_VERIFY:(rnd + 1) * N_VERIFY]:
            p, cue_xy, t, k, geo = cands[ci]
            V, b, a = ACTIONS[ai]
            r = _phys_pot(balls, cue_xy, t, k, geo, V, b, a, group, offsets.get(ci, 0.0))
            if r is None:
                continue
            o, phi = r
            g = geo["ghost"][k] - cue_xy
            offsets[ci] = (phi - math.degrees(math.atan2(g[1], g[0])) + 180) % 360 - 180
            res = judge(o, group, balls, POCKET_IDS[k])
            if on_eight:
                val = p if res == "win" else -1.0
            elif res == "continue" and t in o.pocketed:
                val = p * (0.15 + 0.85 * best_next_p(o.balls, o.cue, group, sigma))
            else:
                continue
            if best is None or val > best.value:
                best = Plan(cue_xy, t, POCKET_IDS[k], V, phi, a, b, val, p)
        if best is not None and best.value > 0:
            break
    return best


def _next_probs(balls, cues, group, sigma):
    """Make chances of every next shot from many cue positions (C,2):
    [(target, geo, p (C,K))]. Same numbers as best_next_p, vectorized."""
    out = []
    for t in targets_for(group, balls):
        others = np.array([v for k, v in balls.items() if k != t]).reshape(-1, 2)
        geo = pot_geometry(balls[t], others)
        if geo["ok"].any():
            out.append((t, geo, shot_probs(cues, geo, others, sigma)))
    return out


def _next_best(balls, cues, group, sigma):
    """best_next_p for many cue positions at once (C,)."""
    best = np.zeros(len(cues))
    for _, _, p in _next_probs(balls, cues, group, sigma):
        best = np.maximum(best, p.max(1))
    return best


N_NEXT = 3  # two shots ahead: next pots considered from each predicted cue position
N_DEEP = 15  # two shots ahead: first shots (best by one-shot value) looked at deeper


def _next_value(balls, cues, group, sigma):
    """Value (C,) of the next shot from each cue position, counting the shot after it:
    max over next pots and actions of p2 * (0.15 + 0.85 * best p3)."""
    val = np.zeros(len(cues))
    probs = _next_probs(balls, cues, group, sigma)
    if not probs:
        return val
    if not any(b in balls for b in group):  # the next shot is the 8: making it wins
        return np.max([p.max(1) for _, _, p in probs], axis=0)
    allp = np.concatenate([p for _, _, p in probs], axis=1)  # (C, T*6)
    jobs = []  # (cue index, target index, pocket, p2)
    for c in range(len(cues)):
        for j in np.argsort(-allp[c])[:N_NEXT]:
            if allp[c, j] > 0.02:
                jobs.append((c, j // 6, j % 6, allp[c, j]))
    if not jobs:
        return val
    acts = np.array(ACTIONS)
    ids = list(balls)
    geos = [probs[ti][1] for _, ti, _, _ in jobs]
    ok, cue_f, pk, ks = fastplan.predict_pot_batch(
        [cues[c] for c, _, _, _ in jobs], [g["ghost"][j[2]] for g, j in zip(geos, jobs)],
        [g["uhat"][j[2]] for g, j in zip(geos, jobs)], [g["d2"][j[2]] for g, j in zip(geos, jobs)],
        [probs[j[1]][0] for j in jobs], acts, ids, np.array([balls[i] for i in ids]))
    n_act = len(acts)
    tis = np.repeat([j[1] for j in jobs], n_act)
    p3 = np.zeros(len(tis))
    for ti in set(tis.tolist()):
        m = (tis == ti) & ok & ~pk
        if m.any():
            rest = {k: v for k, v in balls.items() if k != probs[ti][0]}
            p3[m] = _next_best(rest, cue_f[m], group, sigma)
    p2 = np.repeat([j[3] for j in jobs], n_act)
    v = np.where(ok & ~pk, p2 * (0.15 + 0.85 * p3 * np.where(ks, 0.6, 1.0)), 0.0)
    np.maximum.at(val, np.repeat([j[0] for j in jobs], n_act), v)
    return val


def plan_shot_ahead(balls, cue, group, sigma, planner, kitchen=False):
    """plan_shot_fast with the Planner options. Shots are chosen by the deeper value;
    Plan.value stays the one-shot value, so pot-or-safety is decided on the usual scale."""
    on_eight = not any(b in balls for b in group)
    spots = 6 if cue is None and planner.bih_position else 1
    cands = candidate_pots(balls, cue, group, sigma, kitchen, spots)
    if not cands:
        return None
    ids = list(balls)
    acts = np.array(ACTIONS)
    n_act = len(acts)
    ok, cue_f, pk, ks = fastplan.predict_pot_batch(
        [c[1] for c in cands], [c[4]["ghost"][c[3]] for c in cands], [c[4]["uhat"][c[3]] for c in cands],
        [c[4]["d2"][c[3]] for c in cands], [c[2] for c in cands], acts, ids, np.array([balls[i] for i in ids]))
    good = ok & ~pk
    targets = np.repeat([c[2] for c in cands], n_act)
    p1 = np.repeat([c[0] for c in cands], n_act)
    keep = np.where(ks, 0.6, 1.0)  # predictions that end in a kiss are less sure
    rest = {t: {k: v for k, v in balls.items() if k != t} for t in set(targets.tolist())}
    if on_eight:
        val = p1.copy()
    else:
        nxt = np.zeros(len(p1))
        for t in rest:
            m = good & (targets == t)
            if m.any():
                nxt[m] = _next_best(rest[t], cue_f[m], group, sigma)
        val = p1 * (0.15 + 0.85 * nxt * keep)
    order = np.array([j for j in np.argsort(-val, kind="stable") if good[j]], int)
    if planner.depth > 1 and not on_eight and len(order):
        order = order[:N_DEEP]
        deep = np.zeros(len(order))
        for t in set(targets[order].tolist()):
            m = targets[order] == t
            deep[m] = _next_value(rest[t], cue_f[order[m]], group, sigma)
        order = order[np.argsort(-p1[order] * (0.15 + 0.85 * deep * keep[order]), kind="stable")]
    best, best_key = None, 0.0
    offsets = {}
    for rnd in range(2):
        for j in order[rnd * N_VERIFY:(rnd + 1) * N_VERIFY]:
            ci, ai = divmod(int(j), n_act)
            p, cue_xy, t, k, geo = cands[ci]
            V, b, a = ACTIONS[ai]
            r = _phys_pot(balls, cue_xy, t, k, geo, V, b, a, group, offsets.get(ci, 0.0))
            if r is None:
                continue
            o, phi = r
            g = geo["ghost"][k] - cue_xy
            offsets[ci] = (phi - math.degrees(math.atan2(g[1], g[0])) + 180) % 360 - 180
            res = judge(o, group, balls, POCKET_IDS[k])
            if on_eight:
                v1 = key = p if res == "win" else -1.0
            elif res == "continue" and t in o.pocketed:
                v1 = key = p * (0.15 + 0.85 * best_next_p(o.balls, o.cue, group, sigma))
                if planner.depth > 1:
                    key = p * (0.15 + 0.85 * float(_next_value(o.balls, o.cue[None], group, sigma)[0]))
            else:
                continue
            if best is None or key > best_key:
                best, best_key = Plan(cue_xy, t, POCKET_IDS[k], V, phi, a, b, v1, p), key
        if best is not None and best.value > 0:
            break
    return best


def fallback_shot(balls, cue, group, kitchen=False):
    """No pot found: roll into the best visible legal ball (or anything)."""
    tg = _bih_targets(group, balls, cue, kitchen)
    if cue is None and kitchen:
        free = [xy for xy in KITCHEN_GRID if _cue_spot_ok(xy, balls)]
        for t in tg:
            others = np.array([v for k, v in balls.items() if k != t]).reshape(-1, 2)
            for xy in free:
                if len(others) == 0 or (seg_dist(others, xy, balls[t]) >= 2 * R).all():
                    cue = xy
                    break
            if cue is not None:
                break
        if cue is None:
            cue = free[0]
    if cue is None:
        # ball in hand: put it 0.3 m from the first target, on a free spot
        for t in tg:
            for ang in np.linspace(0, 2 * np.pi, 12, endpoint=False):
                xy = balls[t] + 0.3 * np.array([math.cos(ang), math.sin(ang)])
                if _cue_spot_ok(xy, balls):
                    cue = xy
                    break
            if cue is not None:
                break
        if cue is None:
            cue = np.array([W / 2, L / 4])
    for t in tg:
        others = np.array([v for k, v in balls.items() if k != t]).reshape(-1, 2)
        if len(others) == 0 or (seg_dist(others, cue, balls[t]) >= 2 * R).all():
            d = balls[t] - cue
            return Plan(cue, t, "", 2.0, math.degrees(math.atan2(d[1], d[0])) % 360, 0.0, 0.0, 0.0, 0.0)
    d = balls[tg[0]] - cue
    return Plan(cue, tg[0], "", 2.0, math.degrees(math.atan2(d[1], d[0])) % 360, 0.0, 0.0, 0.0, 0.0)


SAFETY_SPEEDS = (1.2, 2.5)
SAFETY_CUTS = (-0.8, -0.4, 0.0, 0.4, 0.8)  # aim offset across the ball, in units of 2R
SAFETY_WEIGHT = 0.35


def plan_safety(balls, cue, group, opp_group, sigma, kitchen=False):
    """Legal contacts (first hit own ball, then a rail) scored by how bad a shot
    they leave the opponent: value = SAFETY_WEIGHT * (1 - opponent's best p)."""
    tg = _bih_targets(group, balls, cue, kitchen)
    ref = cue if cue is not None else np.array([W / 2, L / 2])
    tg = sorted(tg, key=lambda t: np.linalg.norm(balls[t] - ref))[:3]  # nearest three
    spots = [cue] if cue is not None else []
    if cue is None and kitchen:
        spots = [xy for xy in KITCHEN_GRID[::4] if _cue_spot_ok(xy, balls)]
    elif cue is None:  # ball in hand: try spots around each target
        for t in tg:
            for ang in np.linspace(0, 2 * np.pi, 6, endpoint=False):
                xy = balls[t] + 0.25 * np.array([math.cos(ang), math.sin(ang)])
                if _cue_spot_ok(xy, balls):
                    spots.append(xy)
    best = None
    for cxy in spots:
        for t in tg:
            d = balls[t] - cxy
            dist = np.linalg.norm(d)
            base = math.degrees(math.atan2(d[1], d[0]))
            for c in SAFETY_CUTS:
                phi = base + math.degrees(math.asin(np.clip(c * 2 * R / max(dist, 2 * R), -1, 1)))
                for V in SAFETY_SPEEDS:
                    o = simulate(balls, cxy, V, phi)
                    res = judge(o, group, balls, "")
                    if res in ("foul", "loss", "win"):
                        continue
                    if res == "continue":  # dropped one of ours by luck: fine, judge by our next shot
                        val = SAFETY_WEIGHT + 0.5 * best_next_p(o.balls, o.cue, group, sigma)
                    else:
                        val = SAFETY_WEIGHT * (1 - best_next_p(o.balls, o.cue, opp_group, sigma))
                    if best is None or val > best.value:
                        best = Plan(np.asarray(cxy, float), t, "", V, phi % 360, 0.0, 0.0, val, 0.0, {"safety": True})
    return best


def plan_safety_fast(balls, cue, group, opp_group, sigma, kitchen=False):
    """Like plan_safety, but rank contacts with fastplan and simulate only the top few."""
    tg = _bih_targets(group, balls, cue, kitchen)
    ref = cue if cue is not None else np.array([W / 2, L / 2])
    tg = sorted(tg, key=lambda t: np.linalg.norm(balls[t] - ref))[:3]
    spots = [cue] if cue is not None else []
    if cue is None and kitchen:
        spots = [xy for xy in KITCHEN_GRID[::4] if _cue_spot_ok(xy, balls)]
    elif cue is None:
        for t in tg:
            for ang in np.linspace(0, 2 * np.pi, 6, endpoint=False):
                xy = balls[t] + 0.25 * np.array([math.cos(ang), math.sin(ang)])
                if _cue_spot_ok(xy, balls):
                    spots.append(xy)
    ranked = []
    any_line = False
    for cxy in spots:
        cxy = np.asarray(cxy, float)
        for t in tg:
            others = np.array([v for k, v in balls.items() if k != t]).reshape(-1, 2)
            if len(others) and (seg_dist(others, cxy, balls[t]) < 2 * R - 0.01).any():
                continue  # no clear line at the ball
            any_line = True
            pr = fastplan.predict_contacts(cxy, balls[t], SAFETY_CUTS, SAFETY_SPEEDS, others)
            for i in range(len(pr["phi"])):
                if not pr["reach"][i] or pr["cue_pocketed"][i]:
                    continue
                if pr["ob_pocketed"][i]:
                    if t == "8":
                        continue
                    lay = {k: v for k, v in balls.items() if k != t}
                    val = SAFETY_WEIGHT + 0.5 * best_next_p(lay, pr["cue"][i], group, sigma)
                elif not pr["rail"][i]:
                    continue
                else:
                    lay = dict(balls)
                    lay[t] = pr["ob"][i]
                    val = SAFETY_WEIGHT * (1 - best_next_p(lay, pr["cue"][i], opp_group, sigma))
                    if pr["kiss"][i]:
                        val *= 0.8
                ranked.append((val, cxy, t, pr["phi"][i], pr["speed"][i]))
    ranked.sort(key=lambda x: -x[0])
    best = None
    for n_tried, (_, cxy, t, phi, V) in enumerate(ranked[:3 * N_VERIFY]):
        if best is not None and n_tried >= N_VERIFY:
            break
        o = simulate(balls, cxy, V, phi)
        res = judge(o, group, balls, "")
        if res in ("foul", "loss", "win"):
            continue
        if res == "continue":
            val = SAFETY_WEIGHT + 0.5 * best_next_p(o.balls, o.cue, group, sigma)
        else:
            val = SAFETY_WEIGHT * (1 - best_next_p(o.balls, o.cue, opp_group, sigma))
        if best is None or val > best.value:
            best = Plan(cxy, t, "", V, phi % 360, 0.0, 0.0, val, 0.0, {"safety": True})
    if best is None and any_line:  # predictions found nothing legal: full physics search
        best = plan_safety(balls, cue, group, opp_group, sigma, kitchen)
    return best


def choose(balls, cue, group, opp_group, sigma, planner=Planner(), kitchen=False):
    if planner.depth > 1 or planner.bih_position:
        pot = plan_shot_ahead(balls, cue, group, sigma, planner, kitchen)
    elif FAST:
        pot = plan_shot_fast(balls, cue, group, sigma, kitchen)
    else:
        if kitchen:
            raise ValueError("the all-physics planner has no head string rule")
        pot = plan_shot(balls, cue, group, sigma)
    if pot is not None and pot.value >= planner.safety_cutoff:
        return pot
    safe = (plan_safety_fast if FAST else plan_safety)(balls, cue, group, opp_group, sigma, kitchen)
    if safe is not None and pot is not None:
        safe.notes["pot_value"] = pot.value  # the pot that was passed up
    cands = [x for x in (pot, safe) if x is not None]
    return max(cands, key=lambda x: x.value) if cands else fallback_shot(balls, cue, group, kitchen)


def execute(plan, balls, skill, rng):
    s = SKILLS[skill]
    phi = plan.phi + rng.normal(0, s["phi_deg"])
    V = plan.V * (1 + rng.normal(0, s["v"]))
    a = float(np.clip(plan.a + rng.normal(0, s["tip"]), -0.5, 0.5))
    b = float(np.clip(plan.b + rng.normal(0, s["tip"]), -0.5, 0.5))
    return simulate(balls, plan.cue, V, phi, a, b)


# -------------------------------------------------------------- game ----
def _groups_for(player, group):
    other = STRIPES if group == SOLIDS else SOLIDS
    return {"A": group, "B": other} if player == "A" else {"A": other, "B": group}


def play_game(balls, cue, group_a, skill="semipro", seed=0, max_shots=120, log=False,
              planners=None, head_string=False, max_turns=None, pick_group=None):
    """Player A (at the table, cue=None means ball in hand) has group_a.
    planners: {"A": Planner, "B": Planner}, default the standard bot for both.
    head_string: a break scratch (cue=None at the start) gives ball in hand behind
    the head string only, as in APA 8-ball. Off by default, like the existing labels.
    max_turns: stop after this many turns at the table (1 = A's first turn only), with
    winner None if the game isn't over. The turns played are the same as in the full game.
    pick_group: None (default, like the existing labels) fixes the groups from the first shot.
    A function (balls, cue) -> SOLIDS or STRIPES leaves the table open until a solid or stripe
    is legally made: A starts on group_a, and each player who comes to a still open table shoots
    for the group the function returns. While the table is open, hitting either group first is
    legal, a made ball of only the other group gives the shooter that group, and making one of
    each keeps the table open with the same player shooting (APA).
    Returns (winner 'A'/'B'/None, shots, history)."""
    rng = np.random.default_rng(seed)
    sigma = math.radians(SKILLS[skill]["phi_deg"])
    groups = {"A": group_a, "B": STRIPES if group_a is SOLIDS else SOLIDS}
    balls = {k: np.asarray(v, float) for k, v in balls.items()}
    planners = planners or {"A": Planner(), "B": Planner()}
    player, hist, turns = "A", [], 0
    table_open = pick_group is not None
    for n in range(max_shots):
        was_open = table_open
        if was_open and n > 0:  # nobody has a group yet: whoever is at the table picks
            groups = _groups_for(player, pick_group(balls, cue))
        group = groups[player]
        kitchen = head_string and n == 0 and cue is None
        t0 = time.perf_counter()
        # on an open table a safety has to hide both groups from the opponent
        opp_group = SOLIDS + STRIPES if was_open else groups["B" if player == "A" else "A"]
        plan = choose(balls, cue, group, opp_group, sigma, planners[player], kitchen)
        secs = time.perf_counter() - t0
        out = execute(plan, balls, skill, rng)
        res = judge(out, SOLIDS + STRIPES if was_open else group, balls, plan.pocket)
        if (kitchen and res in ("continue", "turnover") and balls[out.first_hit][1] < HEAD_STRING
                and balls[plan.target][1] >= HEAD_STRING):
            res = "foul"  # hit a ball behind the head string first
        if was_open and res == "continue":
            made = [any(b in g for b in out.pocketed) for g in (SOLIDS, STRIPES)]
            if not all(made):  # one of each leaves the table open (APA)
                table_open = False
                groups = _groups_for(player, SOLIDS if made[0] else STRIPES)
        if log:
            hist.append({"player": player, "target": plan.target, "pocket": plan.pocket, "p": plan.p,
                         "made": out.pocketed.get(plan.target) == plan.pocket and plan.pocket != "",
                         "bih": cue is None, "safety": bool(plan.notes.get("safety")), "pot_value": plan.notes.get("pot_value"), "res": res, "pocketed": sorted(out.pocketed),
                         "secs": secs})
            if pick_group is not None:
                hist[-1].update(open=was_open, group="solids" if groups[player] == SOLIDS else "stripes")
        other = "B" if player == "A" else "A"
        if res == "win":
            return player, n + 1, hist
        if res == "loss":
            return other, n + 1, hist
        balls = out.balls
        if res == "continue":
            cue = out.cue
        elif res == "turnover":
            cue, player = out.cue, other
        else:  # foul: ball in hand
            cue, player = None, other
        turns += player == other
        if turns == max_turns:
            return None, n + 1, hist
    return None, max_shots, hist


def layout_from_break(row):
    balls = {str(i): (row[f"b{i}_x"], row[f"b{i}_y"]) for i in range(1, 16) if row[f"b{i}_status"] == 0}
    cue = (row["bcue_x"], row["bcue_y"]) if row["bcue_status"] == 0 else None
    return balls, (None if cue is None else np.array(cue, float))


def win_rates(row, skill="semipro", games=10, seed=0):
    """Win rate of the player at the table taking solids vs stripes."""
    balls, cue = layout_from_break(row)
    out = {}
    for name, grp in (("solids", SOLIDS), ("stripes", STRIPES)):
        wins = [play_game(balls, cue, grp, skill, seed=seed * 1000 + g)[0] == "A" for g in range(games)]
        out[name] = float(np.mean(wins))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=3, help="break seed (re-simulated)")
    ap.add_argument("--games", type=int, default=4)
    ap.add_argument("--skill", choices=list(SKILLS), default="semipro")
    ap.add_argument("--log", action="store_true")
    args = ap.parse_args()
    from core.simulate_breaks import simulate_break

    row, _ = simulate_break(args.seed)
    balls, cue = layout_from_break(row)
    for name, grp in (("solids", SOLIDS), ("stripes", STRIPES)):
        t0 = time.time()
        res = [play_game(balls, cue, grp, args.skill, seed=g, log=args.log) for g in range(args.games)]
        wins = np.mean([r[0] == "A" for r in res])
        print(f"{name}: A wins {wins:.2f}, shots {[r[1] for r in res]}, {time.time() - t0:.1f}s")
        if args.log:
            for h in res[0][2]:
                print("   ", h["player"], h["target"], h["pocket"], round(h["p"], 2), h["res"], h["pocketed"])


if __name__ == "__main__":
    main()
