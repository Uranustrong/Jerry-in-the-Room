"""
Facing layer: the robot looks the way Jerry looks.

Jerry faces the way he moves, so the robot should drive nose first, not backwards. The Task 2 trajectory always keeps
the nose towards the audience's right (heading 0) and drives backwards for Jerry's movements to the left. This layer
turns the robot around (180 degrees) where it can, so that it then drives nose first: after a turn, the same path is
driven with heading + 180 degrees and the opposite sign of the speed.

The robot only turns when nothing is happening, and the turn (about 2.4 s at the turn-rate and angular-acceleration
limits) must be over before the next movement starts:
  - while Jerry stands still on screen and the robot stands (never while it drives, not even slowly)
  - while Jerry is out of view (between scenes): the turn may happen during the repositioning move, which then
    becomes a curve; nobody sees it
During the turn the robot covers exactly the same displacement as the plan (standing: a turn on the spot; between
scenes: an arc), so it ends up where the plan is. Turns that would break the speed or acceleration limits or come too
close to the stage edge are not made. The turns are planned over the whole clip, per movement run (one sideways
direction): the robot can turn before a run if the quiet time before it is long enough, and the turns are chosen
(dynamic programming) to minimise the time it faces away from where it goes next while Jerry is on screen (driving
backwards, and standing in view just before a visible run), with a penalty per turn so that it does not turn for a
short run. Each turn happens early in the quiet time, so the robot already faces the next movement while it waits,
and the turns alternate their direction, so the rotation cancels out.

Needs a gyro on the real robot for the heading: skid-steer wheel odometry misjudges a 180-degree turn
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
    x, y) for the window, or None if it would break the limits or come closer than min_clearance (with --edge-margin:
    the robot's centre closer than that) to the stage edge.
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
            or fr.body_clearance(x, y, th, args).min() < (args.edge_margin or min_clearance)):
        return None
    return v, th, w, x, y


def movement_runs(vx, min_speed):
    """Stretches (first, last sample) in which the robot moves sideways in one direction faster than min_speed."""
    sgn = np.where(np.abs(vx) > min_speed, np.sign(vx), 0.0)
    out, k = [], 0
    while k < len(sgn):
        if sgn[k] == 0:
            k += 1
            continue
        e = k
        while e + 1 < len(sgn) and sgn[e + 1] == sgn[k]:
            e += 1
        out.append((k, e))
        k = e + 1
    return out


def plan_turns(runs, sgn, dur, can_turn, start_nose, penalty):
    """
    Which runs to turn around before (dynamic programming): minimise the time driven backwards plus `penalty` seconds
    per turn, where a turn is only possible before runs with can_turn. Returns the run indices to turn before.
    """
    inf = float("inf")
    cost = {start_nose: 0.0, -start_nose: inf}
    back = []
    for i in range(len(runs)):
        new, choice = {}, {}
        for nose in (1.0, -1.0):
            stay = cost[nose]
            turn = cost[-nose] + penalty if can_turn[i] else inf
            new[nose], choice[nose] = (stay, False) if stay <= turn else (turn, True)
            new[nose] += dur[i] if nose != sgn[i] else 0.0
        cost = new
        back.append(choice)
    nose = min(cost, key=cost.get)
    turn_before = []
    for i in range(len(runs) - 1, -1, -1):
        if back[i][nose]:
            turn_before.append(i)
            nose = -nose
    return sorted(turn_before)


def apply_facing(sim, args, gaps=(), standing=(), blocked=(), stop_speed=0.02, run_speed=0.1, margin=0.25,
                 penalty=1.0, standing_s=3.0, min_shown=0.5):
    """
    Turn the robot around where nothing is happening (see the module docstring). `gaps` are the time intervals in
    which Jerry is out of view, `standing` those in which he stands still on screen, `blocked` those of other turns on
    the spot. Changes sim in place; returns the turns as [(t0, t1)].
    The plan is split into movement runs (one sideways direction each); before a run, the robot can turn in a quiet
    stretch (Jerry out of view, or Jerry standing and the robot standing) that ends at least `margin` seconds before
    the run is seen. The turns are chosen over the whole clip to minimise the time the robot faces away from where it
    goes next while Jerry is on screen (driving backwards, and standing in view just before a run that is seen for at
    least `min_shown` seconds), plus `penalty` seconds per turn. Each turn happens early in the quiet stretch.
    """
    t, dt = sim["t"], sim["t"][1] - sim["t"][0]
    allowed = np.zeros(len(t), dtype=bool)
    for s0, s1 in standing:
        allowed |= (t >= s0) & (t <= s1)
    allowed &= np.abs(sim["v"]) < stop_speed  # Jerry stands and so does the robot
    for g0, g1 in gaps:
        allowed |= (t >= g0 + 0.3) & (t <= g1 - 0.3)  # keep a little distance from the frames with Jerry
    for b0, b1 in blocked:
        allowed &= ~((t >= b0 - 0.1) & (t <= b1 + 0.1))
    allowed[0] = False  # the robot starts as placed
    profile = turn_rates(np.pi, args, dt)
    n, pad = len(profile), int(round(margin / dt))
    vx = sim["v"] * np.cos(sim["theta"])  # sideways velocity: the same with or without turns
    runs = movement_runs(vx, run_speed)
    sgn = [float(np.sign(vx[k0])) for k0, _ in runs]
    visible = np.ones(len(t), dtype=bool)
    for g0, g1 in gaps:
        visible &= ~((t >= g0) & (t <= g1))
    # What counts for a run: only what is on screen, i.e. its driving time while Jerry is visible, plus the time
    # Jerry is visible and standing just before it (up to `standing_s` s), in which he already faces where he will
    # go, if the run itself is seen for at least `min_shown` s. Repositioning moves while he is out of view do not
    # count (nobody sees which way the robot faces then).
    dur = []
    for i, (k0, k1) in enumerate(runs):
        shown = np.sum(visible[k0:k1 + 1]) * dt
        lo = max(runs[i - 1][1] + 1 if i else 0, k0 - int(round(standing_s / dt)))
        dur.append(shown + (np.sum(visible[lo:k0]) * dt if shown >= min_shown else 0.0))
    # Where could the robot turn before each run? Early in the latest long enough quiet stretch between the previous
    # run and the moment this run is seen (its first visible frame; a repositioning move out of view may hold the
    # turn), so that it already faces the next movement while it waits. Never during a visible movement.
    slots = []
    for i, (k0, k1) in enumerate(runs):
        # from the end of the last run that was seen (moves out of view before this run are quiet time too)
        before = [e for s, e in runs[:i] if visible[s:e + 1].any()]
        lo = before[-1] + 1 if before else 0
        seen = np.flatnonzero(visible[k0:k1 + 1])
        hi = k0 + seen[0] if len(seen) else k1 + 1
        stretches = [s for s in fc.runs([j for j in range(lo, hi) if allowed[j]]) if len(s) >= n + 2 * pad]
        slots.append(stretches[-1][0] + pad if stretches else None)
    start_nose = float(nose_direction(sim["theta"][0]))
    while True:
        chosen = plan_turns(runs, sgn, dur, [s is not None for s in slots], start_nose, penalty)
        # Try the turns in time order; one that does not fit (limits, stage edge) is ruled out and the plan redone
        failed = None
        trial = {k: sim[k].copy() for k in ("v", "theta", "w", "x", "y")}
        trial["t"] = t
        made, direction = [], 1.0
        for i in chosen:
            i0 = slots[i]
            new, sign = None, direction
            for sign in (direction, -direction):  # the other way round if this one does not fit
                new = turn_move(trial, i0, sign * profile, args)
                if new is not None:
                    break
            if new is None:
                failed = i
                break
            apply_turn(trial, i0, sign * profile, new, dt)
            made.append((float(t[i0]), float(t[i0 + n - 1])))
            direction = -sign  # alternate: the turns cancel out
        if failed is None:
            break
        slots[failed] = None
    for k, val in trial.items():
        sim[k] = val
    sim["theta"] = fc.wrap(sim["theta"])
    return made


def apply_turn(sim, i0, rates, new, dt):
    """Put a turn computed by turn_move into sim: the window, then the rest of the plan turned around."""
    v, th, w, x, y = new
    i1 = i0 + len(rates)
    if i1 < len(sim["v"]):  # close the tiny numerical gap to the rest of the plan
        sim["x"][i1:] += x[-1] + v[-1] * np.cos(th[-1]) * dt - sim["x"][i1]
        sim["y"][i1:] += y[-1] + v[-1] * np.sin(th[-1]) * dt - sim["y"][i1]
    sim["v"][i0:i1], sim["theta"][i0:i1], sim["w"][i0:i1] = v, th, w
    sim["x"][i0:i1], sim["y"][i0:i1] = x, y
    sim["theta"][i1:] += np.sum(rates) * dt
    sim["v"][i1:] *= -1  # same path, nose first
