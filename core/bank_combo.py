"""One-cushion banks and two-ball combos for the bot, tried only when it has no direct pot.

Off unless a player's planner is a WidePlanner and install() has been called, so
the bot that made the labels is unchanged. How a shot is found:
  1. geometry: banks aim at the pocket mirrored across a cushion; combos send one
     of our balls into another of ours at its ghost spot. Paths must be clear.
     A rough make chance ranks them and the best N_GEO are kept.
  2. each is aimed in pooltool at a few speeds, correcting the aim until the ball
     leaves the cushion (or the other ball) on line for the pocket.
  3. make chance and value come from replays with the player's execution error.
     Only the intended ball in the intended pocket counts, so luck earns nothing.
     The best shot is replayed again with fresh errors for its final numbers.
The value is on the bot's usual scale (p * (0.15 + 0.85 * next shot)), and the
shot is played only if that beats the safety. Not tried with ball in hand.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pooltool as pt
from pooltool.events.datatypes import EventType

from core import bot
from core.layout_score import INWARD, L, MAX_APPROACH_DEG, H0, MOUTH, PATH_TOL, POCKET_IDS, R, W, erf, pot_geometry, seg_dist

SPEEDS = (1.8, 3.0)
N_GEO = 6  # geometric candidates aimed in full physics
N_FIRST = 8  # replays with error for every aimed shot
N_FINAL = 24  # fresh replays for the best one
MIN_P_GEO = 0.05
MAX_CUT = math.cos(math.radians(70))
MIN_BOUNCE = 0.12  # a bank must hit the cushion at least this far from a pocket mouth
# cushion lines for a ball's center: (axis, coordinate)
CUSHIONS = ((0, R), (0, W - R), (1, R), (1, L - R))


@dataclass(frozen=True)
class WidePlanner(bot.Planner):
    indirect: bool = True


@dataclass
class Candidate:
    kind: str  # 'bank' or 'combo'
    first: str  # ball the cue ball hits
    target: str  # ball that should drop
    k: int  # pocket index
    ghost: np.ndarray  # cue ball centre at contact
    p_geo: float


def _on_table(xy):
    return R - 0.001 <= xy[0] <= W - R + 0.001 and R - 0.001 <= xy[1] <= L - R + 0.001


def _clear(a, b, balls, skip):
    o = np.array([v for i, v in balls.items() if i not in skip]).reshape(-1, 2)
    return len(o) == 0 or bool((seg_dist(o, a, b) >= 2 * R - PATH_TOL).all())


def _pocket_width(k, u):
    """Usable half-width of pocket k for a ball arriving in direction u."""
    c, cmax = float(-u @ INWARD[k]), math.cos(math.radians(MAX_APPROACH_DEG[k]))
    return H0[k] * min(max((c - cmax) / (1 - cmax), 0.0), 1.0)


def _approach(balls, cue, t, u, skip):
    """Cue ball sending ball t in direction u: (ghost, distance, cos cut) or None."""
    ghost = balls[t] - 2 * R * u
    d = ghost - cue
    dist = max(float(np.linalg.norm(d)), 1e-6)
    cosc = float(d @ u) / dist
    if cosc < MAX_CUT or not _on_table(ghost) or not _clear(cue, ghost, balls, skip):
        return None
    return ghost, max(dist, 0.05), cosc


def candidates(balls, cue, group, sigma):
    """Banks and combos with clear paths, best rough make chance first."""
    out = []

    def add(kind, first, target, k, ghost, tol):
        p = float(erf(np.array(tol / (math.sqrt(2) * sigma))))
        if p >= MIN_P_GEO:
            out.append(Candidate(kind, first, target, k, ghost, p))

    own = bot.targets_for(group, balls)
    for t in own:
        for axis, c in CUSHIONS:
            for k in range(6):
                if abs(MOUTH[k][axis] - c) < 2 * R:
                    continue  # the pocket is on this cushion
                image = MOUTH[k].copy()
                image[axis] = 2 * c - image[axis]
                d = image - balls[t]
                if abs(balls[t][axis] - c) < 0.02:
                    continue  # on the cushion already: no real bank
                bounce = balls[t] + d * (c - balls[t][axis]) / d[axis]
                if not _on_table(bounce) or np.linalg.norm(MOUTH - bounce, axis=1).min() < MIN_BOUNCE:
                    continue
                dist = float(np.linalg.norm(d))
                u = d / dist
                back = MOUTH[k] - bounce
                h = _pocket_width(k, back / np.linalg.norm(back))
                if h <= 0 or not _clear(balls[t], bounce, balls, {t}) or not _clear(bounce, MOUTH[k], balls, {t}):
                    continue
                a = _approach(balls, cue, t, u, {t})
                if a:
                    add("bank", t, t, k, a[0], 2 * R * a[2] * h / (a[1] * dist))
    if own != ["8"]:
        for t in own:
            geo = pot_geometry(balls[t], np.array([v for i, v in balls.items() if i != t]).reshape(-1, 2))
            loose = {i: v for i, v in balls.items() if i != t}
            for f in own:
                if f == t:
                    continue
                # f itself may sit in t's ghost spot, so leave it out of the obstacles
                g2 = pot_geometry(balls[t], np.array([v for i, v in loose.items() if i != f]).reshape(-1, 2))
                for k in np.flatnonzero(g2["ok"]):
                    if not geo["ok"][k] and not _clear(balls[t], MOUTH[k], balls, {t}):
                        continue  # f blocks t's path to the pocket
                    d = g2["ghost"][k] - balls[f]
                    dist = float(np.linalg.norm(d))
                    if dist < 1e-4:
                        continue
                    u = d / dist
                    cos2 = float(u @ g2["uhat"][k])
                    if cos2 < MAX_CUT or not _clear(balls[f], g2["ghost"][k], balls, {f, t}):
                        continue
                    a = _approach(balls, cue, f, u, {f})
                    if a:
                        tol = (2 * R) ** 2 * a[2] * cos2 * g2["h"][k] / (a[1] * max(dist, 0.03) * g2["d2"][k])
                        add("combo", f, t, int(k), a[0], tol)
    out.sort(key=lambda c: -c.p_geo)
    return out[:N_GEO]


def _angle_off(v, want):
    return math.atan2(want[0] * v[1] - want[1] * v[0], float(want @ v))


def _miss(balls, cue, V, phi, c):
    """Angle (rad) between the target's path toward the pocket and the right one, or None."""
    objs = {"cue": pt.Ball.create("cue", xy=tuple(cue))}
    objs.update({i: pt.Ball.create(i, xy=tuple(v)) for i, v in balls.items()})
    system = pt.System(table=bot._TABLE, balls=objs, cue=pt.Cue.from_game_type(pt.GameType.EIGHTBALL))
    system.strike(V0=V, phi=phi, a=0.0, b=0.0, theta=0.0)
    shot = pt.simulate(system, engine=bot._ENGINE, max_events=5000)
    hit = False
    for e in shot.events:
        if e.event_type == EventType.BALL_BALL:
            if not hit:
                if set(e.ids) != {"cue", c.first}:
                    return None
                hit = True
                continue
            if c.kind == "bank" or set(e.ids) != {c.first, c.target}:
                if c.target in e.ids or c.first in e.ids:
                    return None
                continue
        elif e.event_type in bot.CUSHION_EVENTS:
            if c.kind == "combo" and c.first in e.ids:
                return None
            if c.kind == "combo" or c.target not in e.ids:
                continue
        else:
            continue
        for ag in e.agents:
            if ag.id == c.target and ag.final is not None:
                pos, vel = ag.final.state.rvw[0, :2], ag.final.state.rvw[1, :2]
                return _angle_off(vel, MOUTH[c.k] - pos) if np.linalg.norm(vel) > 0 else None
    return None


def _aim(balls, cue, V, c):
    """Aim angle (deg) that puts the target on line for the pocket, by secant steps, or None."""
    g = c.ghost - cue
    phi = math.degrees(math.atan2(g[1], g[0]))
    e = _miss(balls, cue, V, phi, c)
    if e is None:
        return None
    phi2 = phi + 0.05
    for _ in range(5):
        e2 = _miss(balls, cue, V, phi2, c)
        if e2 is None:
            return None
        if abs(e2) < 4e-3:
            return phi2 % 360
        if e2 == e:
            return None
        step = float(np.clip(-e2 * (phi2 - phi) / (e2 - e), -1.0, 1.0))
        phi, e, phi2 = phi2, e2, phi2 + step
    return None


def _replay(balls, plan, group, sigma, skill, rng, n):
    """(make chance, value) over n replays with execution error."""
    made = val = 0.0
    for _ in range(n):
        o = bot.execute(plan, balls, skill, rng)
        res = bot.judge(o, group, balls, plan.pocket)
        if res not in ("win", "continue") or o.pocketed.get(plan.target) != plan.pocket:
            continue
        made += 1
        val += 1.0 if res == "win" else 0.15 + 0.85 * bot.best_next_p(o.balls, o.cue, group, sigma)
    return made / n, val / n


def plan_indirect(balls, cue, group, sigma, skill, floor=0.0):
    """Best bank or combo worth more than floor (the safety's value), or None."""
    rng = np.random.default_rng(0)  # own stream: the game's random errors are untouched
    best = None
    for c in candidates(balls, cue, group, sigma):
        for V in SPEEDS:
            phi = _aim(balls, cue, V, c)
            if phi is None:
                continue
            plan = bot.Plan(cue, c.target, POCKET_IDS[c.k], V, phi, 0.0, 0.0, 0.0, 0.0, {"indirect": c.kind, "first": c.first})
            plan.p, plan.value = _replay(balls, plan, group, sigma, skill, rng, N_FIRST)
            if best is None or plan.value > best.value:
                best = plan
    if best is None or best.value <= floor:
        return None
    best.p, best.value = _replay(balls, best, group, sigma, skill, rng, N_FINAL)
    return best if best.value > floor else None


_base_choose = bot.choose


def choose(balls, cue, group, opp_group, sigma, planner=bot.Planner(), kitchen=False):
    """bot.choose, plus banks and combos for a WidePlanner that found no direct pot."""
    plan = _base_choose(balls, cue, group, opp_group, sigma, planner, kitchen)
    if not getattr(planner, "indirect", False) or cue is None:
        return plan
    no_pot = plan.pocket == "" and "pot_value" not in plan.notes
    if not no_pot:
        return plan
    skill = min(bot.SKILLS, key=lambda s: abs(math.radians(bot.SKILLS[s]["phi_deg"]) - sigma))
    return plan_indirect(balls, cue, group, sigma, skill, plan.value) or plan


def install():
    """Make play_game use choose() above. Players with a plain Planner are unaffected."""
    bot.choose = choose
