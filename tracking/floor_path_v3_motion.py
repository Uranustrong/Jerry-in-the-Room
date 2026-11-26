"""
Variant v3: copy Jerry's motion (velocity) instead of his position, shaped for a skid-steer robot.

The audience follows how Jerry moves (direction, speed, starts and stops) far more than where exactly he is,
and his position jumps at every cut anyway. So:
  1. Velocity     Jerry's smoothed velocity from the Kalman smoother of v2 (no lag), 0 while he is not visible
  2. Scale        metres per Jerry size from his typical lateral speed, so the robot's speed range is used well
  3. No lag       acceleration limiting applied forwards and backwards and averaged: the robot starts slightly
                  before and stops slightly after a dash, centred on Jerry's timing (it is planned offline)
  4. Stage        the velocities are integrated into a path; near a wall, motion towards it is faded out, and
                  whenever Jerry is idle the robot drifts slowly back to the centre. Cuts cause no jumps.
  5. Depth        a skid-steer robot cannot move sideways: pure depth motion means turning on the spot first.
                  Depth changes are therefore only made as a slight diagonal (at most --v3-max-angle degrees)
                  while the robot moves left/right anyway, so it never has to turn in place.

Usage (from the project root):
  python tracking/floor_path_v3_motion.py
  python tracking/floor_path_v3_motion.py --start 340 --end 400 --v3-max-angle 35
"""
import argparse

import numpy as np

from floor_common import add_common_args, run_variant, speed_scale, stage_centre, workspace
from floor_path_v2_kalman import add_args as add_kalman_args
from floor_path_v2_kalman import smooth_measurements

NAME = "v3_motion"
TITLE = "v3 motion copy"


def add_args(p):
    p.add_argument("--v3-max-angle", type=float, default=25.0,
                   help="largest diagonal (degrees off the left/right axis) used to realise depth changes")
    p.add_argument("--v3-wall", type=float, default=0.3, help="distance from the workspace edge where motion fades")
    p.add_argument("--v3-recentre", type=float, default=0.4, help="drift back to the centre while idle (1/s)")
    p.add_argument("--v3-fill", type=float, default=0.8, help="share of the speed limit used by fast movements")


def zero_lag_rate_limit(values, max_step):
    """Limit the change per sample, forwards and backwards, and average: no net delay."""
    fwd, bwd = values.copy(), values.copy()
    for k in range(1, len(values)):
        fwd[k] = fwd[k - 1] + np.clip(values[k] - fwd[k - 1], -max_step, max_step)
    for k in range(len(values) - 2, -1, -1):
        bwd[k] = bwd[k + 1] + np.clip(values[k] - bwd[k + 1], -max_step, max_step)
    return (fwd + bwd) / 2


def wall_factor(pos, vel, lo, hi, wall):
    """1 far from the walls; fades to 0 for motion towards a wall within `wall` metres of it."""
    if vel > 0:
        return float(np.clip((hi - pos) / wall, 0.0, 1.0))
    if vel < 0:
        return float(np.clip((pos - lo) / wall, 0.0, 1.0))
    return 1.0


def compute(feat, meas, win, args):
    s = smooth_measurements(feat, meas, args)
    fps = float(feat["meta"]["fps"])
    dt = 1.0 / fps
    vx = np.nan_to_num(s["vx"][win])
    vz = np.nan_to_num(s["vz"][win])
    k = speed_scale(vx, np.zeros_like(vx), args.v_max, fill=args.v3_fill)
    v_lim = 0.9 * args.v_max
    VX = zero_lag_rate_limit(np.clip(k * vx, -v_lim, v_lim), 0.8 * args.a_max * dt)
    VY = zero_lag_rate_limit(np.clip(k * vz, -v_lim, v_lim), 0.8 * args.a_max * dt)
    lo, hi = workspace(args)
    cx, cy = stage_centre(args)
    tan_max = np.tan(np.radians(args.v3_max_angle))
    X, Y = np.empty(len(win)), np.empty(len(win))
    x, y = cx, cy
    vx_prev = vy_prev = 0.0
    for j in range(len(win)):
        X[j], Y[j] = x, y
        vxd = VX[j] * wall_factor(x, VX[j], lo[0], hi[0], args.v3_wall)
        idle = max(0.0, 1.0 - abs(VX[j]) / 0.05)
        vxd += idle * np.clip(-args.v3_recentre * (x - cx), -0.15, 0.15)
        # Causal acceleration limit on top (the wall fade and the drift can change the velocity)
        vx_prev += np.clip(vxd - vx_prev, -args.a_max * dt, args.a_max * dt)
        # Depth only as a diagonal of the actual sideways motion (including the slow drift back to the centre)
        vyd = VY[j] - args.v3_recentre * (y - cy)
        vyd *= wall_factor(y, vyd, lo[1], hi[1], args.v3_wall)
        vy_prev += np.clip(vyd - vy_prev, -args.a_max * dt, args.a_max * dt)
        vy_prev = np.clip(vy_prev, -tan_max * abs(vx_prev), tan_max * abs(vx_prev))
        x = np.clip(x + vx_prev * dt, lo[0], hi[0])
        y = np.clip(y + vy_prev * dt, lo[1], hi[1])
    return {"X": X, "Y": Y, "k": k}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    add_kalman_args(p)
    add_args(p)
    run_variant(NAME, TITLE, compute, p.parse_args())


if __name__ == "__main__":
    main()
