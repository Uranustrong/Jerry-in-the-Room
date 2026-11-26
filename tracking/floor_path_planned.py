"""
Planned variant: planned positioning. The robot uses the moments Jerry is out of view (and, only when needed, long
moments where he stands still) to move to where his next movement needs it, so the whole stage is used.

Shared with the center variant (floor_common.plan_scenes): movement blocks separated by gaps, cuts and standing phases; within a
block the robot copies Jerry's calmed velocity without lag and without drift, so it stands still when he does.
The only difference to the center variant is where each block starts, chosen with the next block's motion known in advance:
  gap       Jerry is out of view: the robot glides to the best starting point inside the range where the whole
            block fits, leaning towards the side where Jerry appears on screen (--planned-screen-weight), within
            --reposition of the limits, keeping --align seconds free at the end to turn back
  standing  Jerry stands still: the robot stays where it is if the next block fits from there; only if it does
            not, it glides slowly (--planned-standing-reposition of the limits) just far enough to make it fit
            (plus --planned-margin)
  cut       no time: the block starts where the robot is
A block that needs more room than the stage has is scaled down to fit.

Usage (from the project root):
  python tracking/floor_path_planned.py
  python tracking/floor_path_planned.py --start 340 --end 400 --planned-screen-weight 0.8
"""
import argparse

import numpy as np

from floor_common import add_common_args, choose_start, plan_scenes, reach, run_variant

NAME = "planned"
TITLE = "planned positioning"


def add_args(p):
    p.add_argument("--planned-screen-weight", type=float, default=0.5,
                   help="0 = start each block where it has the most room, 1 = on the side where Jerry appears "
                        "on screen")
    p.add_argument("--planned-standing-reposition", type=float, default=0.35,
                   help="share of the limits used for repositioning while Jerry stands still (slow, less noticeable)")
    p.add_argument("--planned-margin", type=float, default=0.15,
                   help="extra room (metres) kept when repositioning during a standing phase")


def make_start_rule(args):
    def start_rule(kind, prev, box_lo, box_hi, j0, window, ctx):
        if window <= 0:
            return prev, window
        lo, room, feat, win = ctx["lo"], ctx["room"], ctx["feat"], ctx["win"]
        move_time = max(window - args.align, 0.5 * window)
        if kind == "gap":
            width = float(feat["hw"][1])
            u0 = feat["u_low"][win[j0]] if np.isfinite(feat["u_low"][win[j0]]) else width / 2
            screen_x = lo[0] + np.clip(u0 / width, 0.0, 1.0) * room[0]
            preferred = np.array([(1 - args.planned_screen_weight) * (box_lo[0] + box_hi[0]) / 2 +
                                  args.planned_screen_weight * screen_x, (box_lo[1] + box_hi[1]) / 2])
            return choose_start(prev, box_lo, box_hi, preferred, reach(move_time, args.reposition, args)), move_time
        if kind == "still":
            if np.all(prev >= box_lo - 1e-6) and np.all(prev <= box_hi + 1e-6):
                return prev, window  # the next block fits from here: keep standing still
            inner_lo = np.minimum(box_lo + args.planned_margin, (box_lo + box_hi) / 2)
            inner_hi = np.maximum(box_hi - args.planned_margin, (box_lo + box_hi) / 2)
            nearest = np.clip(prev, inner_lo, inner_hi)
            return choose_start(prev, inner_lo, inner_hi, nearest,
                                reach(move_time, args.planned_standing_reposition, args)), move_time
        return prev, window
    return start_rule


def compute(feat, meas, win, args):
    X, Y, k, c = plan_scenes(feat, meas, win, args, "planned", make_start_rule(args))
    print(f"  planned: {c['blocks']} movement blocks; repositioned in {c['gap'][1]}/{c['gap'][0]} gaps, "
          f"{c['still'][1]}/{c['still'][0]} standing phases (only where needed), {c['cut'][0]} blocks start right "
          f"after a cut; {c['scaled']} blocks scaled down to fit")
    return {"X": X, "Y": Y, "k": k}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    add_args(p)
    run_variant(NAME, TITLE, compute, p.parse_args())


if __name__ == "__main__":
    main()
