"""
Facing layer: the robot looks the way Jerry looks.

Jerry faces the way he moves, so the robot should drive nose first, not backwards. The Task 2 trajectory always keeps
the nose towards the audience's right (heading 0) and drives backwards for Jerry's movements to the left. This layer
turns the robot around (180 degrees) where it can, so that it then drives nose first: after a turn, the same path is
driven with heading + 180 degrees and the opposite sign of the speed.

Where the robot can turn ("chances"), at least as long as the turn takes (about 2.2 s at the turn-rate and
angular-acceleration limits):
  - standing still or slow (under turn_speed m/s): the turn may start while the robot is still braking and end while
    it already speeds up again
  - between scenes (Jerry out of view): the turn may happen during the repositioning move, which then becomes a curve
During the turn the robot drives along its turning nose and gets a smooth extra speed term that makes it cover exactly
the same displacement, so it ends up where the plan is (slow phases: a few cm of curve; between scenes: a visible
arc, but nobody on screen to match). Turns that would break the speed or acceleration limits or come too close to
the stage edge are not made. At each chance the robot faces the way it will mostly move until the next chance (only if
that is clear: >= 60 % of the moving time). Turns finish just before the chance ends and alternate their direction,
so the rotation cancels out.

Needs a gyro on the real robot (scout_player.py --imu-topic): skid-steer wheel odometry misjudges a 180-degree turn
by tens of degrees, and the robot would then drive off at an angle.
"""
import numpy as np

import floor_common as fc
import floor_robot as fr


def turn_rates(angle, args, dt, smooth=0.08):
    """Turn-rate profile (rad/s at dt steps) for a turn by `angle`: accelerate, cruise, brake (smoothed)."""
    w_max, alpha = args.w_max, 0.85 * args.alpha_max  # some room for what the robot already does
    t_acc = min(w_max / alpha, np.sqrt(abs(angle) / alpha))
    w_peak = alpha * t_acc
    t_cruise = max(0.0, abs(angle) / w_peak - t_acc)
    t = np.arange(0.0, 2 * t_acc + t_cruise + 2 * smooth, dt)
    w = np.clip(np.minimum(t, 2 * t_acc + t_cruise - t) * alpha, 0.0, w_peak)
    w = fc.gaussian_smooth(w, smooth / dt)
    return np.sign(angle) * w * abs(angle) / (w.sum() * dt)


def nose_direction(theta):
    """+1 if the nose points towards the audience's right (stage +X), -1 if to the left."""
    return np.where(np.cos(theta) >= 0, 1.0, -1.0)


def facing_score(sim, min_speed=0.1):
    """Share (%) of the time the robot moves sideways (faster than min_speed) with its nose first."""
    vx = sim["v"] * np.cos(sim["theta"])
    moving = np.abs(vx) > min_speed
    if not moving.any():
        return float("nan")
    return round(float(np.mean(np.sign(vx[moving]) == nose_direction(sim["theta"][moving])) * 100), 1)


def turn_move(sim, i0, rates, args, min_clearance=0.1):
    """
    The window i0 .. i0+len(rates)-1 of sim with a turn by sum(rates)*dt that covers the same displacement as the
    plan: the robot moves along its turning nose (the plan's speed projected onto it) plus a smooth extra speed
    c1*b*cos(theta) + c2*b*sin(theta) (b = sin^2 bump, zero at both ends) that closes the gap. Returns (v, theta, w,
    x, y) for the window, or None if it would break the limits or come closer than min_clearance to the stage edge.
    """
    t, dt = sim["t"], sim["t"][1] - sim["t"][0]
    n = len(rates)
    w_ = slice(i0, i0 + n)
    vb, thb = sim["v"][w_], sim["theta"][w_]
    offset = np.cumsum(rates) * dt
    th = thb + offset
    v = vb * np.cos(offset)
    goal = np.array([np.sum(vb * np.cos(thb)), np.sum(vb * np.sin(thb))]) * dt
    have = np.array([np.sum(v * np.cos(th)), np.sum(v * np.sin(th))]) * dt
    bump = np.sin(np.pi * (np.arange(n) + 0.5) / n) ** 2
    f1, f2 = bump * np.cos(th), bump * np.sin(th)
    m = np.array([[np.sum(f1 * np.cos(th)), np.sum(f2 * np.cos(th))],
                  [np.sum(f1 * np.sin(th)), np.sum(f2 * np.sin(th))]]) * dt
    c = np.linalg.solve(m, goal - have)
    v = v + c[0] * f1 + c[1] * f2
    x = sim["x"][i0] + np.concatenate([[0.0], np.cumsum(v[:-1] * np.cos(th[:-1])) * dt])
    y = sim["y"][i0] + np.concatenate([[0.0], np.cumsum(v[:-1] * np.sin(th[:-1])) * dt])
    after = -sim["v"][i0 + n] if i0 + n < len(t) else 0.0
    accel = np.abs(np.diff(np.concatenate([[sim["v"][i0 - 1]], v, [after]])))
    a_max = max(args.a_max, getattr(args, "gesture_accel", args.a_max))
    w = sim["w"][w_] + rates  # with what the robot already turns (depth diagonals)
    if (np.abs(v).max() > args.v_max or accel.max() / dt > 1.1 * a_max or np.abs(w).max() > 1.02 * args.w_max
            or fr.body_clearance(x, y, th, args).min() < min_clearance):
        return None
    return v, th, w, x, y


def apply_facing(sim, args, gaps=(), blocked=(), turn_speed=0.15, margin=0.15):
    """
    Turn the robot around where it can (see the module docstring). `gaps` are the time intervals in which Jerry is out
    of view, `blocked` those of other turns on the spot. Changes sim in place; returns the turns as [(t0, t1)].
    """
    t, dt = sim["t"], sim["t"][1] - sim["t"][0]
    allowed = np.abs(sim["v"]) < turn_speed
    for g0, g1 in gaps:
        allowed |= (t >= g0 + 0.3) & (t <= g1 - 0.3)  # keep a little distance from the frames with Jerry
    for b0, b1 in blocked:
        allowed &= ~((t >= b0 - 0.1) & (t <= b1 + 0.1))
    allowed[0] = False  # the robot starts as placed
    profile = turn_rates(np.pi, args, dt)
    pad = int(round(margin / dt))
    chances = [run for run in fc.runs(list(np.flatnonzero(allowed))) if len(run) >= len(profile) + 2 * pad]
    vx = sim["v"] * np.cos(sim["theta"])  # sideways velocity: the same with or without turns
    turns = []
    direction = 1.0
    for n_c, run in enumerate(chances):
        # Until the next chance to turn: which way does the robot mostly move?
        end = chances[n_c + 1][0] if n_c + 1 < len(chances) else len(t)
        seg = np.arange(run[-1] + 1, end)
        right, left = np.sum(vx[seg] > 0.1), np.sum(vx[seg] < -0.1)
        if right + left == 0 or max(right, left) < 0.6 * (right + left):
            continue  # no clear direction: not worth a turn
        if (1.0 if right > left else -1.0) == nose_direction(sim["theta"][run[-1]]):
            continue
        i0 = run[-1] - pad - len(profile) + 1  # finish just before the chance ends
        new = None
        for sign in (direction, -direction):  # the other way round if this one does not fit
            new = turn_move(sim, i0, sign * profile, args)
            if new is not None:
                break
        if new is None:
            continue
        v, th, w, x, y = new
        i1 = i0 + len(profile)
        sim["v"], sim["theta"], sim["w"] = sim["v"].copy(), sim["theta"].copy(), sim["w"].copy()
        sim["x"], sim["y"] = sim["x"].copy(), sim["y"].copy()
        if i1 < len(t):  # close the tiny numerical gap to the rest of the plan
            sim["x"][i1:] += x[-1] + v[-1] * np.cos(th[-1]) * dt - sim["x"][i1]
            sim["y"][i1:] += y[-1] + v[-1] * np.sin(th[-1]) * dt - sim["y"][i1]
        sim["v"][i0:i1], sim["theta"][i0:i1], sim["w"][i0:i1] = v, th, w
        sim["x"][i0:i1], sim["y"][i0:i1] = x, y
        sim["theta"][i1:] += np.sum(sign * profile) * dt
        sim["v"][i1:] *= -1  # same path, nose first
        direction = -sign  # alternate: the turns cancel out
        turns.append((float(t[i0]), float(t[i1 - 1])))
    sim["theta"] = fc.wrap(sim["theta"])
    return turns
