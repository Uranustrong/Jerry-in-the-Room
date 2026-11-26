"""
Variant v2: Kalman smoothing instead of simplification.

Path: the robust measurements (floor_common.measure) are smoothed per run of consecutive frames with a
constant-velocity Kalman filter followed by a Rauch-Tung-Striebel backward pass. The smoother sees the
whole run (past and future), so it adds no lag, and it estimates a smooth velocity along with the position.
Measurements far off the prediction (tracking slips, camera-estimate errors) are down-weighted.
Stage: "absolute" mapping as in v1 (each shot scaled and placed to start where the previous one ended).

Usage (from the project root):
  python tracking/floor_path_v2_kalman.py
  python tracking/floor_path_v2_kalman.py --start 340 --end 400 --v2-q-x 20
"""
import argparse

import numpy as np

from floor_common import add_common_args, calm_motion, map_absolute, run_variant, speed_scale
from floor_path import runs

NAME = "v2_kalman"
TITLE = "v2 Kalman smoother"


def add_args(p):
    p.add_argument("--v2-q-x", type=float, default=30.0,
                   help="lateral process noise (how quickly Jerry may change speed); lower = smoother")
    p.add_argument("--v2-q-z", type=float, default=3.0, help="depth process noise; lower = smoother")
    p.add_argument("--v2-r-x", type=float, default=0.3, help="lateral measurement noise, Jerry sizes")
    p.add_argument("--v2-r-z", type=float, default=1.5, help="depth measurement noise, Jerry sizes")


def rts_smooth(t, y, q, r, gate=3.0):
    """
    Constant-velocity Kalman filter + Rauch-Tung-Striebel smoother for one series.
    q: process noise (acceleration spectral density), r: measurement standard deviation.
    Innovations beyond `gate` standard deviations are down-weighted (robust to outliers).
    Returns (position, velocity).
    """
    n = len(y)
    x_f = np.zeros((n, 2))
    p_f = np.zeros((n, 2, 2))
    x_p = np.zeros((n, 2))
    p_p = np.zeros((n, 2, 2))
    r2 = r * r
    for k in range(n):
        if k == 0:
            x_p[k] = (y[0], 0.0)
            p_p[k] = np.diag([r2, 100.0])
        else:
            dt = t[k] - t[k - 1]
            f = np.array([[1.0, dt], [0.0, 1.0]])
            qm = q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
            x_p[k] = f @ x_f[k - 1]
            p_p[k] = f @ p_f[k - 1] @ f.T + qm
        innov = y[k] - x_p[k, 0]
        s = p_p[k, 0, 0] + r2
        rk = r2
        if innov ** 2 > gate ** 2 * s:
            rk = r2 * innov ** 2 / (gate ** 2 * s) * 10
        s = p_p[k, 0, 0] + rk
        gain = p_p[k, :, 0] / s
        x_f[k] = x_p[k] + gain * innov
        p_f[k] = p_p[k] - np.outer(gain, p_p[k, 0, :])
    x_s = x_f.copy()
    p_s = p_f.copy()
    for k in range(n - 2, -1, -1):
        dt = t[k + 1] - t[k]
        f = np.array([[1.0, dt], [0.0, 1.0]])
        c = p_f[k] @ f.T @ np.linalg.inv(p_p[k + 1])
        x_s[k] = x_f[k] + c @ (x_s[k + 1] - x_p[k + 1])
        p_s[k] = p_f[k] + c @ (p_s[k + 1] - p_p[k + 1]) @ c.T
    return x_s[:, 0], x_s[:, 1]


def smooth_measurements(feat, meas, args):
    """
    Kalman-smoothed position and velocity (Jerry sizes, depth already scaled) for every visible frame, with
    small motions removed: zero speed while Jerry stands still (gesturing, talking) and a soft deadband on
    the speed otherwise (floor_common.calm_motion). Used by v2-v5.
    """
    n = len(feat["time_s"])
    out = {k: np.full(n, np.nan) for k in ("x", "z", "vx", "vz")}
    deadband = getattr(args, "deadband", 0.0)
    for a, b in feat["shots"]:
        vis = [i for i in range(a, b) if np.isfinite(meas["x_meas"][i])]
        if len(vis) < 2:
            continue
        z_ref = np.median(meas["z_meas"][vis])
        for run in runs(vis):
            if len(run) < 3:
                continue
            t = feat["time_s"][run]
            still = meas["still"][run]
            x, vx = rts_smooth(t, meas["x_meas"][run], args.v2_q_x, args.v2_r_x)
            z, vz = rts_smooth(t, meas["z_meas"][run], args.v2_q_z, args.v2_r_z)
            z = z_ref + args.depth_scale * (z - z_ref)
            out["x"][run], out["vx"][run] = calm_motion(t, x, vx, still, deadband)
            out["z"][run], out["vz"][run] = calm_motion(t, z, args.depth_scale * vz, still, deadband)
    return out


def compute(feat, meas, win, args):
    s = smooth_measurements(feat, meas, args)
    k = speed_scale(s["vx"][win], s["vz"][win], args.v_max)
    X, Y = map_absolute(s["x"], s["z"], feat, win, k, args)
    return {"X": X, "Y": Y, "k": k}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    add_args(p)
    run_variant(NAME, TITLE, compute, p.parse_args())


if __name__ == "__main__":
    main()
