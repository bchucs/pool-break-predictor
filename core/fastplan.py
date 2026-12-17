"""Fast approximate shot outcomes for the bot's planning, without pooltool.

The bot used to run ~20+ full pooltool simulations per shot to compare cue
actions. Here we predict, for many actions at once (numpy, vectorized), where
the cue ball and the struck object ball end up, using the standard
sliding/rolling ball model:

  - stick hit: speed v0 = 1.538 V0 / (1 + 1.92 (a^2 + b^2)) and spin "roll
    velocity" w0 = 2.5 b v0 along the aim line (fitted to pooltool's cue model)
  - sliding: friction mu_s g opposes the slip u = v - w; v changes by
    -mu_s g u_hat, w by +2.5 mu_s g u_hat, until v = w (rolling)
  - rolling: deceleration mu_r g until the ball stops
  - ball-ball contact: the struck ball takes (1+e)/2 of the velocity along the
    line of centres, the cue ball keeps the rest and its spin (stun runs along
    the tangent line, follow bends forward, draw bends back). No throw here;
    the physics check of the finalists corrects the aim for it.
  - cushions: mirror with restitution e_c; spin is reset to rolling
  - a ball whose centre comes near a pocket mouth is pocketed; a ball that
    touches another ball stops there and is flagged ("kiss": uncertain)

Only the top few predicted actions are then checked with real pooltool physics
(see bot.plan_shot). Constants from pooltool's default 8-ball ball params.
"""

from __future__ import annotations

import numba
import numpy as np

from core.layout_score import L, MOUTH, R, W

MU_S, MU_R, G = 0.2, 0.01, 9.81
E_BALL, E_CUSH, T_CUSH = 0.95, 0.55, 0.75  # cushion: normal restitution, tangential keep (fitted to pooltool)
V_GAIN, SPIN_LOSS = 1.538, 1.92
CAPTURE = np.where(np.array([1, 1, 0, 0, 1, 1], bool), 0.06, 0.045)  # mouth capture radius
DT = 0.002
T_MAX = 10.0


def stick(V0, a, b):
    """Cue ball speed and roll velocity (signed, along the aim) right after the hit."""
    v0 = V_GAIN * V0 / (1 + SPIN_LOSS * (a * a + b * b))
    return v0, 2.5 * b * v0


def along_line(v0, w0, d):
    """1D slide/roll over distance d. Returns (v, w) on arrival, or (nan, nan) if it stops short."""
    v0, w0, d = np.broadcast_arrays(np.asarray(v0, float), np.asarray(w0, float), np.asarray(d, float))
    u0 = v0 - w0
    sg = np.sign(u0)
    tau = np.abs(u0) / (3.5 * MU_S * G)
    s_tau = v0 * tau - 0.5 * MU_S * G * sg * tau**2
    v_tau = v0 - MU_S * G * sg * tau
    # arrival while still sliding
    acc = MU_S * G * sg
    disc = v0**2 - 2 * acc * d
    t_hit = np.where(np.abs(acc) > 0, (v0 - np.sqrt(np.maximum(disc, 0))) / np.where(acc == 0, 1, acc), d / np.maximum(v0, 1e-9))
    v_s = v0 - acc * t_hit
    w_s = w0 + 2.5 * acc * t_hit
    # arrival while rolling
    v_r2 = v_tau**2 - 2 * MU_R * G * (d - s_tau)
    v_r = np.sqrt(np.maximum(v_r2, 0))
    sliding = (s_tau >= d) & (disc >= 0)
    v = np.where(sliding, v_s, v_r)
    w = np.where(sliding, w_s, v_r)
    dead = (~sliding & (v_r2 <= 0)) | (v_tau <= 0) & ~sliding
    return np.where(dead, np.nan, v), np.where(dead, np.nan, w)


@numba.njit(cache=True)
def _roll_kernel(pos, v, w, obstacles, ignore, mouths, capture, out_flags,
                 R_, W_, L_, mu_s, mu_r, g, e_c, t_c, dt, t_max):
    n = pos.shape[0]
    m = obstacles.shape[0]
    lo0, lo1, hi0, hi1 = R_, R_, W_ - R_, L_ - R_
    for i in range(n):
        x, y = pos[i, 0], pos[i, 1]
        vx, vy = v[i, 0], v[i, 1]
        wx, wy = w[i, 0], w[i, 1]
        t = 0.0
        while t < t_max:
            t += dt
            ux, uy = vx - wx, vy - wy
            un = (ux * ux + uy * uy) ** 0.5
            if un > 1e-4:
                dv = mu_s * g * dt
                if un <= 3.5 * dv:
                    rx, ry = (5 * vx + 2 * wx) / 7, (5 * vy + 2 * wy) / 7
                    vx, vy, wx, wy = rx, ry, rx, ry
                else:
                    vx -= dv * ux / un
                    vy -= dv * uy / un
                    wx += 2.5 * dv * ux / un
                    wy += 2.5 * dv * uy / un
            else:
                vn = (vx * vx + vy * vy) ** 0.5
                k = 1.0 - mu_r * g * dt / max(vn, 1e-9)
                if k < 0:
                    k = 0.0
                vx *= k
                vy *= k
                wx, wy = vx, vy
            x += vx * dt
            y += vy * dt
            if x < lo0 or x > hi0:
                x = 2 * lo0 - x if x < lo0 else 2 * hi0 - x
                vx, vy = -e_c * vx, t_c * vy
                wx, wy = vx, vy
                out_flags[i, 2] = 1
            if y < lo1 or y > hi1:
                y = 2 * lo1 - y if y < lo1 else 2 * hi1 - y
                vx, vy = t_c * vx, -e_c * vy
                wx, wy = vx, vy
                out_flags[i, 2] = 1
            done = False
            for k2 in range(mouths.shape[0]):
                dx, dy = x - mouths[k2, 0], y - mouths[k2, 1]
                if dx * dx + dy * dy < capture[k2] * capture[k2]:
                    out_flags[i, 0] = 1
                    done = True
                    break
            if done:
                break
            for j in range(m):
                if ignore[i, j]:
                    continue
                dx, dy = x - obstacles[j, 0], y - obstacles[j, 1]
                if dx * dx + dy * dy < 4 * R_ * R_:
                    out_flags[i, 1] = 1
                    done = True
                    break
            if done:
                break
            if vx * vx + vy * vy < 1e-6:
                break
        pos[i, 0], pos[i, 1] = x, y


def roll_out(pos, v, w, obstacles, ignore=None):
    """Evolve N balls (pos, v, w: (N,2)) until they stop.

    obstacles: (M,2) stationary balls; ignore: optional (N,M) bool, obstacles a
    given ball passes through (e.g. the ball it just struck, which has moved).
    Returns final pos (N,2), and flags pocketed, kissed, railed (touched a
    cushion) (N,).
    """
    pos = np.ascontiguousarray(pos, dtype=np.float64).copy()
    n = len(pos)
    obstacles = np.ascontiguousarray(np.asarray(obstacles, float).reshape(-1, 2))
    if ignore is None:
        ignore = np.zeros((n, len(obstacles)), np.bool_)
    flags = np.zeros((n, 3), np.int64)
    _roll_kernel(pos, np.ascontiguousarray(v, dtype=np.float64), np.ascontiguousarray(w, dtype=np.float64),
                 obstacles, np.ascontiguousarray(ignore, dtype=np.bool_), MOUTH, CAPTURE, flags,
                 R, W, L, MU_S, MU_R, G, E_CUSH, T_CUSH, DT, T_MAX)
    return pos, flags[:, 0].astype(bool), flags[:, 1].astype(bool), flags[:, 2].astype(bool)


def ob_travel(v_ob, d):
    """Does a ball starting at speed v_ob with no spin roll at least d?"""
    tau = v_ob / (3.5 * MU_S * G)
    s_slide = v_ob * tau - 0.5 * MU_S * G * tau**2
    v_roll = 5 / 7 * v_ob
    return s_slide + v_roll**2 / (2 * MU_R * G) >= d


def predict_pots(cue_xy, ghost, ob_xy, uhat, d2, actions, obstacles):
    """Cue ball outcome for a straight-line aim at the ghost ball, for each action.

    actions: (N,3) of (V0, b, a). Returns dict of arrays (N,): ok (object ball
    reaches the pocket), cue (N,2) final, scratch, kiss.
    """
    actions = np.asarray(actions, float)
    V0, b, a = actions[:, 0], actions[:, 1], actions[:, 2]
    dvec = ghost - cue_xy
    d1 = np.linalg.norm(dvec)
    dhat = dvec / d1
    v0, w0 = stick(V0, a, b)
    v, w = along_line(v0, w0, max(d1, 0.0))
    ok = ~np.isnan(v)
    v, w = np.nan_to_num(v), np.nan_to_num(w)
    cosc = float(dhat @ uhat)
    v_ob = v * cosc * (1 + E_BALL) / 2
    ok &= ob_travel(v_ob, d2)
    vc = v[:, None] * dhat[None] - (v_ob)[:, None] * uhat[None]
    wc = w[:, None] * dhat[None]
    start = np.repeat(ghost[None], len(actions), 0)
    final, pk, ks, _ = roll_out(start, vc, wc, obstacles)
    return {"ok": ok, "cue": final, "scratch": pk, "kiss": ks}


def predict_contacts(cue_xy, ob_xy, offsets, speeds, obstacles):
    """Safety-style shots: aim so the cue passes offset*2R beside the object ball centre.

    Returns dict of arrays over all (offset, speed) pairs: phi (deg), cue final,
    ob final, cue/ob pocketed, kiss, rail (either ball touched a cushion after
    contact), reach (cue reaches the ball).
    """
    r = ob_xy - cue_xy
    dist = np.linalg.norm(r)
    rhat = r / dist
    offs, spd = np.meshgrid(np.asarray(offsets, float), np.asarray(speeds, float), indexing="ij")
    offs, spd = offs.ravel(), spd.ravel()
    # aim angle so the perpendicular miss is offs*2R
    ang = np.arcsin(np.clip(offs * 2 * R / max(dist, 2 * R), -1, 1))
    c, s = np.cos(ang), np.sin(ang)
    dhat = np.stack([c * rhat[0] - s * rhat[1], s * rhat[0] + c * rhat[1]], 1)
    along = dhat @ r
    perp = np.abs(offs) * 2 * R
    s_hit = along - np.sqrt(np.maximum((2 * R) ** 2 - perp**2, 0))
    contact = cue_xy[None] + s_hit[:, None] * dhat
    n = (ob_xy[None] - contact) / (2 * R)
    v0, w0 = stick(spd, 0.0, 0.0)
    v, w = along_line(v0, w0, np.maximum(s_hit, 0))
    reach = ~np.isnan(v)
    v, w = np.nan_to_num(v), np.nan_to_num(w)
    vin = v[:, None] * dhat
    vn = (vin * n).sum(1)
    v_ob = vn * (1 + E_BALL) / 2
    vc = vin - v_ob[:, None] * n
    wc = w[:, None] * dhat
    pos = np.concatenate([contact, np.repeat(ob_xy[None], len(contact), 0)])
    vel = np.concatenate([vc, v_ob[:, None] * n])
    spin = np.concatenate([wc, np.zeros_like(vc)])
    final, pk, ks, rail = roll_out(pos, vel, spin, obstacles)
    k = len(contact)
    phi = np.degrees(np.arctan2(dhat[:, 1], dhat[:, 0])) % 360
    return {
        "phi": phi, "speed": spd, "reach": reach,
        "cue": final[:k], "ob": final[k:],
        "cue_pocketed": pk[:k], "ob_pocketed": pk[k:],
        "kiss": ks[:k] | ks[k:], "rail": rail[:k] | rail[k:],
    }


def pot_starts(cue_xy, ghost, uhat, d2, actions):
    """Initial cue ball state just after contact for each action (straight aim at the ghost).
    Returns ok (N,), v (N,2), w (N,2)."""
    actions = np.asarray(actions, float)
    V0, b, a = actions[:, 0], actions[:, 1], actions[:, 2]
    dvec = ghost - cue_xy
    d1 = np.linalg.norm(dvec)
    dhat = dvec / d1
    v0, w0 = stick(V0, a, b)
    v, w = along_line(v0, w0, d1)
    ok = ~np.isnan(v)
    v, w = np.nan_to_num(v), np.nan_to_num(w)
    v_ob = v * float(dhat @ uhat) * (1 + E_BALL) / 2
    ok &= ob_travel(v_ob, d2)
    return ok, v[:, None] * dhat[None] - v_ob[:, None] * uhat[None], w[:, None] * dhat[None]


def predict_pot_batch(cue_xy_list, ghosts, uhats, d2s, targets, actions, ball_ids, ball_xy):
    """All candidates x actions in one roll-out.

    cue_xy_list/ghosts/uhats/d2s/targets: per candidate. ball_xy (M,2) all object
    balls with ids ball_ids; each candidate's target is ignored as an obstacle.
    Returns ok, cue (C*A,2), scratch, kiss, in candidate-major order.
    """
    A = len(actions)
    oks, vs, ws, starts, ign = [], [], [], [], []
    for cxy, g, u, d2, t in zip(cue_xy_list, ghosts, uhats, d2s, targets):
        ok, v, w = pot_starts(cxy, g, u, d2, actions)
        oks.append(ok); vs.append(v); ws.append(w)
        starts.append(np.repeat(g[None], A, 0))
        ign.append(np.repeat((np.asarray(ball_ids) == t)[None], A, 0))
    final, pk, ks, _ = roll_out(np.concatenate(starts), np.concatenate(vs), np.concatenate(ws),
                                ball_xy, np.concatenate(ign))
    return np.concatenate(oks), final, pk, ks
