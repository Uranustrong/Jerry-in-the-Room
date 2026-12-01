"""
Planned variant: planned positioning. The robot uses the moments Jerry is out of view (and, only when needed, long
moments where he stands still) to move to where his next movement needs it, so the whole stage is used.

Shared with the center variant (floor_robot.plan_scenes): movement blocks separated by gaps, cuts and standing
phases; within a block the robot copies Jerry's calmed velocity without lag, stands still when he does, and turns
depth changes into slight straight diagonals. The trajectory is made for a real Scout Mini (no crawling, jerk-limited,
barely any turning) and checked on a simulated imperfect one. The only difference to the center variant is where
each block starts, chosen with the next block's motion known in advance:
  gap       Jerry is out of view: the robot moves to the best starting point inside the range where the whole
            block fits, leaning towards the side where Jerry appears on screen (--planned-screen-weight); one
            decisive move at --reposition-speed, then it waits
  standing  Jerry stands still: the robot stays where it is if the next block fits from there; only if it does
            not, it moves at --standing-speed just far enough to make it fit (plus --planned-margin)
  cut       no time: the block starts where the robot is
A block that needs more room than the stage has is scaled down to fit.

Usage (from the project root):
  python tracking/floor_path_planned.py --start 340 --end 400
  python tracking/floor_path_planned.py --start 340 --end 400 --planned-screen-weight 0.8
"""
import argparse

import numpy as np

import floor_common as fc
import floor_robot as fr

NAME = "planned"
TITLE = "planned positioning"


def add_args(p):
    fr.add_robot_args(p)
    p.add_argument("--planned-screen-weight", type=float, default=0.5,
                   help="0 = start each block where it has the most room, 1 = on the side where Jerry appears on "
                        "screen")
    p.add_argument("--planned-standing-reposition", type=float, default=0.35,
                   help="largest share of the limits used for repositioning while Jerry stands still")
    p.add_argument("--planned-margin", type=float, default=0.15,
                   help="extra room (metres) kept when repositioning during a standing phase")


def make_start_rule(args):
    def start_rule(kind, prev, box_lo, box_hi, j0, avail, ctx):
        lo, room, feat, win = ctx["lo"], ctx["room"], ctx["feat"], ctx["win"]
        if kind == "gap":
            width = float(feat["hw"][1])
            u0 = feat["u_low"][win[j0]] if np.isfinite(feat["u_low"][win[j0]]) else width / 2
            screen_x = lo[0] + np.clip(u0 / width, 0.0, 1.0) * room[0]
            preferred = np.array([(1 - args.planned_screen_weight) * (box_lo[0] + box_hi[0]) / 2 +
                                  args.planned_screen_weight * screen_x, (box_lo[1] + box_hi[1]) / 2])
            target = fc.choose_start(prev, box_lo, box_hi, preferred, fc.reach(avail, args.reposition, args))
            return target, args.reposition_speed
        if kind == "still":
            if np.all(prev >= box_lo - 1e-6) and np.all(prev <= box_hi + 1e-6):
                return prev, 0.0  # the next block fits from here: keep standing still
            inner_lo = np.minimum(box_lo + args.planned_margin, (box_lo + box_hi) / 2)
            inner_hi = np.maximum(box_hi - args.planned_margin, (box_lo + box_hi) / 2)
            nearest = np.clip(prev, inner_lo, inner_hi)
            share = min(args.planned_standing_reposition, args.standing_speed / args.v_max)
            return fc.choose_start(prev, inner_lo, inner_hi, nearest, fc.reach(avail, share, args)), args.standing_speed
        return prev, 0.0
    return start_rule


def compute(feat, meas, win, args):
    X, Y, k, c = fr.plan_scenes(feat, meas, win, args, "planned", make_start_rule(args))
    print(f"  planned: {c['blocks']} movement blocks; repositioned in {c['gap'][1]}/{c['gap'][0]} gaps, "
          f"{c['still'][1]}/{c['still'][0]} standing phases (only where needed), {c['cut'][0]} blocks start right "
          f"after a cut; {c['scaled']} blocks scaled down to fit")
    return {"X": X, "Y": Y, "k": k}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    fc.add_common_args(p)
    add_args(p)
    fr.run_variant(NAME, TITLE, compute, p.parse_args())


if __name__ == "__main__":
    main()
