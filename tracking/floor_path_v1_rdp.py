"""
Variant v1: the current floor_path.py algorithm, placed on the stage and driven by a simulated Scout Mini.

Path (exactly as floor_path.py): robust depth (size outliers, rate limit, depth scale), light smoothing,
Ramer-Douglas-Peucker simplification on (x, z, time), PCHIP curve through the key points.
Stage: each shot scaled and placed so that it starts where the previous shot ended ("absolute" mapping).

Usage (from the project root):
  python tracking/floor_path_v1_rdp.py
  python tracking/floor_path_v1_rdp.py --start 340 --end 400
"""
import argparse

import numpy as np

from floor_common import add_common_args, map_absolute, path_velocity, run_variant, speed_scale
from floor_path import gaussian_smooth, pchip, robust_depth, runs, simplify

NAME = "v1_rdp"
TITLE = "v1 RDP + curve"


def add_args(p):
    p.add_argument("--v1-simplify", type=float, default=1.0, help="RDP tolerance in Jerry sizes")
    p.add_argument("--v1-time-weight", type=float, default=4.0, help="Jerry sizes per second of timing error")


def compute(feat, meas, win, args):
    fps = float(feat["meta"]["fps"])
    w = feat["hw"][1]
    focal = args.focal or w
    n = len(feat["time_s"])
    x_all, z_all = np.full(n, np.nan), np.full(n, np.nan)
    for a, b in feat["shots"]:
        vis = [i for i in range(a, b) if feat["visible"][i]]
        if len(vis) < 2:
            continue
        raw_size = feat["size"][vis]
        world_u = feat["u"][vis] + feat["cam_x"][vis]
        z, size = robust_depth(raw_size.copy(), np.array(vis), fps, focal, 1.35, 6.0, 0.1 * fps)
        x = np.empty(len(vis))
        x[0] = (feat["u"][vis[0]] - w / 2) / size[0]
        for k in range(1, len(vis)):
            x[k] = x[k - 1] + (world_u[k] - world_u[k - 1]) / ((size[k] + size[k - 1]) / 2)
        z_ref = np.median(z)
        z = z_ref + args.depth_scale * (z - z_ref)
        pos = 0
        for run in runs(vis):
            sl = slice(pos, pos + len(run))
            pos += len(run)
            xr = gaussian_smooth(x[sl], 0.1 * fps)
            zr = z[sl]
            t = feat["time_s"][run]
            keys = simplify(np.column_stack([xr, zr, (t - t[0]) * args.v1_time_weight]), args.v1_simplify)
            x_all[run] = pchip(t[keys], xr[keys], t)
            z_all[run] = pchip(t[keys], zr[keys], t)
    k = speed_scale(path_velocity(x_all, feat)[win], path_velocity(z_all, feat)[win], args.v_max)
    X, Y = map_absolute(x_all, z_all, feat, win, k, args)
    return {"X": X, "Y": Y, "k": k}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    add_args(p)
    run_variant(NAME, TITLE, compute, p.parse_args())


if __name__ == "__main__":
    main()
