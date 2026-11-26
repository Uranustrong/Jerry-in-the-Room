"""
Variant v5: motion copy with a washout filter, the technique motion simulators and 4D-cinema seats use.

A motion platform cannot follow a long sustained motion inside its small workspace, so it reproduces the onset
of every movement and lets the platform drift back to its centre slowly enough that nobody notices
("washout"). The same idea for the robot on the stage:
  1. Path       Jerry's Kalman-smoothed velocity (v2) is integrated over the whole clip into one continuous
                path (velocity 0 while he is not visible, so cuts cause no jumps)
  2. Washout    a first-order high-pass filter (time constant --v5-washout seconds) keeps the fast part of
                that path: every movement onset passes through immediately, and the path only drifts back
                towards the centre gradually. It is causal on purpose: a zero-phase (future-looking) version
                makes the robot drift the opposite way just before Jerry starts to run
  3. Soft limit the result is squeezed into the workspace with a tanh curve: near a wall the robot slows down
                but keeps moving with Jerry, instead of stopping dead as in v3
  4. Scale      metres per Jerry size chosen so that both the stage (98th percentile of the washed-out path)
                and the speed limit (95th percentile of Jerry's speed) are used well
  5. Robot      as in v3: acceleration limited without lag, and depth changes only as a diagonal of at most
                --v5-max-angle degrees during sideways motion, so the skid-steer robot never turns in place

Usage (from the project root):
  python tracking/floor_path_v5_washout.py
  python tracking/floor_path_v5_washout.py --start 340 --end 400 --v5-washout 4
"""
import argparse

import numpy as np

from floor_common import add_common_args, run_variant, stage_centre, workspace
from floor_path_v2_kalman import add_args as add_kalman_args
from floor_path_v2_kalman import smooth_measurements
from floor_path_v3_motion import zero_lag_rate_limit

NAME = "v5_washout"
TITLE = "v5 washout"


def add_args(p):
    p.add_argument("--v5-washout", type=float, default=2.0,
                   help="washout time scale in seconds: higher = longer movements kept, more wall contact")
    p.add_argument("--v5-max-angle", type=float, default=25.0, help="largest diagonal used for depth changes")
    p.add_argument("--v5-fill", type=float, default=1.3,
                   help="share of the stage and of the speed limit used by typical movements (the soft limit "
                        "keeps the robot inside, so values above 1 just use the edges more)")
    p.add_argument("--v5-k-max", type=float, default=0.2, help="largest scale in metres per Jerry size")


def high_pass(values, tau, dt):
    """First-order (causal) high-pass filter with time constant tau: the classic motion-simulator washout."""
    alpha = tau / (tau + dt)
    out = np.zeros(len(values))
    for k in range(1, len(values)):
        out[k] = alpha * (out[k - 1] + values[k] - values[k - 1])
    return out


def soft_limit(u, half_range):
    """Squeeze u into (-half_range, half_range) with a tanh curve (linear near 0, flattening at the edges)."""
    return half_range * np.tanh(u / half_range)


def compute(feat, meas, win, args):
    s = smooth_measurements(feat, meas, args)
    fps = float(feat["meta"]["fps"])
    dt = 1.0 / fps
    vx = np.nan_to_num(s["vx"][win])
    vz = np.nan_to_num(s["vz"][win])
    path_x = np.cumsum(vx) * dt
    path_z = np.cumsum(vz) * dt
    hp_x = high_pass(path_x, args.v5_washout, dt)
    hp_z = high_pass(path_z, args.v5_washout, dt)
    lo, hi = workspace(args)
    half_x, half_y = (hi - lo) / 2
    cx, cy = stage_centre(args)
    # Scale: fill the stage width with typical excursions and the speed range with typical fast movements
    speed = np.abs(np.gradient(hp_x, dt))
    k_speed = args.v5_fill * args.v_max / max(np.percentile(speed[speed > 1e-6], 95), 1e-6)
    k_stage = args.v5_fill * half_x / max(np.percentile(np.abs(hp_x), 98), 1e-6)
    k = float(min(k_speed, k_stage, args.v5_k_max))
    target_x = cx + soft_limit(k * hp_x, half_x)
    target_y = cy + soft_limit(k * hp_z, half_y)
    # Velocities of the target path, acceleration limited without lag, then depth only as a diagonal
    v_lim = 0.9 * args.v_max
    VX = zero_lag_rate_limit(np.clip(np.gradient(target_x, dt), -v_lim, v_lim), 0.8 * args.a_max * dt)
    VY = zero_lag_rate_limit(np.clip(np.gradient(target_y, dt), -v_lim, v_lim), 0.8 * args.a_max * dt)
    tan_max = np.tan(np.radians(args.v5_max_angle))
    X, Y = np.empty(len(win)), np.empty(len(win))
    x, y = target_x[0], cy
    for j in range(len(win)):
        X[j], Y[j] = x, y
        vxa = VX[j] + 0.2 * (target_x[j] - x)  # actual sideways velocity (with a weak pull to the target)
        vyd = VY[j] + 0.5 * (target_y[j] - y)  # follow the depth target, but ...
        vyd = np.clip(vyd, -tan_max * abs(vxa), tan_max * abs(vxa))  # ... only as a diagonal of that motion
        x = np.clip(x + vxa * dt, lo[0], hi[0])
        y = np.clip(y + vyd * dt, lo[1], hi[1])
    return {"X": X, "Y": Y, "k": k}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    add_kalman_args(p)
    add_args(p)
    run_variant(NAME, TITLE, compute, p.parse_args())


if __name__ == "__main__":
    main()
