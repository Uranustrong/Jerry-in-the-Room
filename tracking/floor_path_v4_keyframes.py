"""
Variant v4: Jerry's motion as a sequence of key poses connected by one smooth curve (robot choreography).

  1. Key moments  the Kalman-smoothed path (v2) is simplified with Ramer-Douglas-Peucker on (x, z, time):
                  key points sit where Jerry starts, stops or changes direction
  2. Key poses    Jerry's displacement between two key points becomes the robot's displacement between two
                  poses, at exactly the same times. A move whose average speed would exceed the robot's
                  limits is shortened (never slowed down, which would break the timing); moves are also
                  shortened at the walls
  3. Curve        a shape-preserving cubic curve (PCHIP) through all poses: the robot stops exactly where
                  Jerry reverses or pauses, and flows through key points where he keeps going
  4. Like v3      motion is copied (relative), so cuts cause no jumps; depth changes only as a diagonal of
                  at most --v4-max-angle degrees during sideways moves (no turning in place); while Jerry
                  is not visible, the robot glides back towards the centre

Usage (from the project root):
  python tracking/floor_path_v4_keyframes.py
  python tracking/floor_path_v4_keyframes.py --start 340 --end 400 --v4-simplify 1.5
"""
import argparse

import numpy as np

from floor_common import add_common_args, run_variant, speed_scale, stage_centre, workspace
from floor_path import pchip, runs, simplify
from floor_path_v2_kalman import add_args as add_kalman_args
from floor_path_v2_kalman import smooth_measurements

NAME = "v4_keyframes"
TITLE = "v4 key-frame moves"


def add_args(p):
    p.add_argument("--v4-simplify", type=float, default=1.0, help="RDP tolerance in Jerry sizes")
    p.add_argument("--v4-time-weight", type=float, default=4.0, help="Jerry sizes per second of timing error")
    p.add_argument("--v4-max-angle", type=float, default=25.0, help="largest diagonal used for depth changes")
    p.add_argument("--v4-recentre", type=float, default=0.5,
                   help="share of the way back to the centre covered during each gap without Jerry")
    p.add_argument("--v4-fill", type=float, default=0.8, help="share of the speed limit used by fast movements")


def limit_move(d, duration, args, v_frac=0.55):
    """
    Shorten displacement vector d so that its average speed stays below v_frac of the speed limit
    (the cubic curve peaks at up to about 1.5x the average speed).
    """
    dist = np.hypot(*d)
    if dist < 1e-9 or duration <= 0:
        return np.zeros(2)
    return d * min(1.0, v_frac * args.v_max * duration / dist)


def clamp_target(p, d, lo, hi):
    """Shorten d so that p + d stays inside the box [lo, hi] (arrays of x, y), keeping the direction."""
    scale = 1.0
    for axis in (0, 1):
        if d[axis] > 1e-12:
            scale = min(scale, (hi[axis] - p[axis]) / d[axis])
        elif d[axis] < -1e-12:
            scale = min(scale, (lo[axis] - p[axis]) / d[axis])
    return d * max(0.0, scale)


def compute(feat, meas, win, args):
    s = smooth_measurements(feat, meas, args)
    t_all = feat["time_s"]
    k = speed_scale(np.nan_to_num(s["vx"][win]), np.zeros(len(win)), args.v_max, fill=args.v4_fill)
    lo, hi = workspace(args)
    centre = stage_centre(args)
    tan_max = np.tan(np.radians(args.v4_max_angle))
    in_win = np.zeros(len(t_all), dtype=bool)
    in_win[win] = True
    visible = in_win & np.isfinite(s["x"])

    # Key poses: (time, position in metres); the robot holds its pose between runs unless it recentres
    t_win = t_all[win]
    p = centre.copy()
    poses = [(t_win[0], p.copy())]

    def add_pose(t, pos):
        if t > poses[-1][0] + 1e-6:
            poses.append((t, pos.copy()))

    last_end = t_win[0]
    for sid in np.unique(feat["shot"][win]):
        shot_frames = [i for i in win if feat["shot"][i] == sid and visible[i]]
        for run in runs(shot_frames):
            if len(run) < 2:
                continue
            t = t_all[run]
            gap = t[0] - last_end
            if gap >= 0.5:
                # Glide back towards the centre while Jerry is not visible
                p = p + limit_move((centre - p) * args.v4_recentre, gap, args)
            add_pose(t[0], p)
            xr, zr = s["x"][run], s["z"][run]
            keys = simplify(np.column_stack([xr, zr, (t - t[0]) * args.v4_time_weight]), args.v4_simplify)
            for a, b in zip(keys[:-1], keys[1:]):
                d = k * np.array([xr[b] - xr[a], zr[b] - zr[a]])
                d[1] = np.clip(d[1] - 0.2 * (p[1] - centre[1]), -tan_max * abs(d[0]), tan_max * abs(d[0]))
                p = p + clamp_target(p, limit_move(d, t[b] - t[a], args), lo, hi)
                add_pose(t[b], p)
            last_end = t[-1]
    add_pose(t_win[-1] + 1e-3, p)

    times = np.array([q[0] for q in poses])
    pos = np.array([q[1] for q in poses])
    X = np.clip(pchip(times, pos[:, 0], t_win), lo[0], hi[0])
    Y = np.clip(pchip(times, pos[:, 1], t_win), lo[1], hi[1])
    return {"X": X, "Y": Y, "k": k}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    add_kalman_args(p)
    add_args(p)
    run_variant(NAME, TITLE, compute, p.parse_args())


if __name__ == "__main__":
    main()
