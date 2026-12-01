"""
Facing layer: the robot looks the way Jerry looks.

Jerry faces the way he moves, so the robot should drive nose first, not backwards. The Task 2 trajectory always keeps
the nose towards the audience's right (heading 0) and drives backwards for Jerry's movements to the left. This layer
turns the robot around (180 degrees on the spot) whenever it stands still long enough before a movement in the
other direction, so it then drives nose first. The position never changes: after a turn, the same path is driven
with heading + 180 degrees and the opposite sign of the speed. The robot can only turn where it stands still long
enough (about 2.2 s for 180 degrees within the turn-rate and angular-acceleration limits), so at each such chance
it faces the way it will mostly move until the next chance (only if that is clear: >= 60 % of the moving time).
Turns finish just before the robot moves again and alternate their direction, so the rotation cancels out.

Needs a gyro on the real robot (scout_player.py --imu-topic): skid-steer wheel odometry misjudges a 180-degree turn
by tens of degrees, and the robot would then drive off at an angle.
"""
import numpy as np

import floor_common as fc


def turn_rates(angle, args, dt, smooth=0.08):
    """Turn-rate profile (rad/s at dt steps) for an on-the-spot turn by `angle`: accelerate, cruise, brake (smoothed)."""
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


def apply_facing(sim, args, blocked=(), still_speed=0.005, margin=0.15):
    """
    Turn the robot around before movements against its nose (see the module docstring), but not in the `blocked`
    time intervals (other turns on the spot). Changes sim in place and returns the turns as [(t_start, t_end)].
    """
    t, dt = sim["t"], sim["t"][1] - sim["t"][0]
    still = np.abs(sim["v"]) < still_speed
    for b0, b1 in blocked:
        still &= ~((t >= b0 - 0.1) & (t <= b1 + 0.1))
    profile = turn_rates(np.pi, args, dt)
    need = len(profile) + int(round(margin / dt))
    turns = []
    direction = 1.0
    chances = [run for run in fc.runs(list(np.flatnonzero(still))) if len(run) >= need]
    vx = sim["v"] * np.cos(sim["theta"])  # sideways velocity: the same with or without turns
    for n_c, run in enumerate(chances):
        # Until the next chance to turn: which way does the robot mostly move?
        end = chances[n_c + 1][0] if n_c + 1 < len(chances) else len(t)
        seg = np.arange(run[-1] + 1, end)
        right = np.sum(vx[seg] > 0.1)
        left = np.sum(vx[seg] < -0.1)
        if right + left == 0 or max(right, left) < 0.6 * (right + left):
            continue  # no clear direction: not worth a turn
        moves = 1.0 if right > left else -1.0
        nose = nose_direction(sim["theta"][run[-1]])  # includes the turns so far
        if moves == nose:
            continue
        i0 = run[-1] - int(round(margin / dt)) - len(profile) + 1  # finish just before it moves
        i1 = i0 + len(profile)
        rates = direction * profile
        offset = np.zeros(len(t))
        offset[i0:i1] = np.cumsum(rates) * dt
        offset[i1:] = offset[i1 - 1]
        sim["theta"] = sim["theta"] + offset
        sim["w"] = sim["w"].copy()
        sim["w"][i0:i1] += rates
        sim["v"] = np.where(np.arange(len(t)) >= i1, -sim["v"], sim["v"])  # same path, nose first
        direction = -direction  # alternate: the turns cancel out
        turns.append((float(t[i0]), float(t[i1 - 1])))
    sim["theta"] = fc.wrap(sim["theta"])
    return turns
