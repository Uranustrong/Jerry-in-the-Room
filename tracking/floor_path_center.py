"""
Center variant: back to the centre between scenes. Whenever Jerry is out of view, the robot moves back to the
middle of the stage, so every scene starts from the centre. This is the simple counterpart to the planned variant.

Shared with the planned variant (floor_robot.plan_scenes): movement blocks separated by gaps, cuts and standing
phases; within a block the robot copies Jerry's calmed velocity without lag, stands still when he does, and turns
depth changes into slight straight diagonals. The trajectory is made for a real Scout Mini (no crawling, jerk-limited,
barely any turning) and checked on a simulated imperfect one. The only difference to the planned variant is where
each block starts:
  gap       Jerry is out of view: the robot moves back to the stage centre (one decisive move at
            --reposition-speed, then it waits); if the gap is too short, it gets as close as it can
  standing  Jerry stands still: the robot stays where it is
  cut       no time: the block starts where the robot is
Starting from the centre, a long movement can run out of stage: the whole path is squeezed into the workspace
with a soft limit around the centre, so near a wall the robot slows down instead of stopping dead.

Usage (from the project root):
  python tracking/floor_path_center.py --start 340 --end 400
"""
import argparse

import floor_common as fc
import floor_robot as fr

NAME = "center"
TITLE = "back to center"


def add_args(p):
    fr.add_robot_args(p)


def make_start_rule(args):
    def start_rule(kind, prev, box_lo, box_hi, j0, avail, ctx):
        if kind != "gap":
            return prev, 0.0
        # Box = the whole stage: the centre is the target no matter what the next scene needs
        far = ctx["lo"] - 10.0, ctx["hi"] + 10.0
        target = fc.choose_start(prev, far[0], far[1], ctx["centre"], fc.reach(avail, args.reposition, args))
        return target, args.reposition_speed
    return start_rule


def compute(feat, meas, win, args):
    X, Y, k, c = fr.plan_scenes(feat, meas, win, args, "centre", make_start_rule(args))
    print(f"  center: {c['blocks']} movement blocks; back to the centre in {c['gap'][1]}/{c['gap'][0]} gaps, "
          f"{c['cut'][0]} blocks start right after a cut")
    return {"X": X, "Y": Y, "k": k}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    fc.add_common_args(p)
    add_args(p)
    fr.run_variant(NAME, TITLE, compute, p.parse_args())


if __name__ == "__main__":
    main()
