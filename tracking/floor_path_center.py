"""
Center variant: back to the centre between scenes. Whenever Jerry is out of view, the robot glides back to the
middle of the stage, so every scene starts from the centre. This is the simple counterpart to the planned variant.

Shared with the planned variant (floor_common.plan_scenes): movement blocks separated by gaps, cuts and standing phases; within a
block the robot copies Jerry's calmed velocity without lag and without drift, so it stands still when he does
and keeps running while he runs. The only difference to the planned variant is where each block starts:
  gap       Jerry is out of view: the robot glides back to the stage centre (within --reposition of the limits,
            keeping --align seconds free at the end to turn back parallel to the screen); if the gap is too
            short, it gets as close as it can
  standing  Jerry stands still: the robot stays where it is
  cut       no time: the block starts where the robot is
Starting from the centre, a long movement can run out of stage: the whole path is squeezed into the workspace
with a soft limit around the centre, so near a wall the robot slows down instead of stopping dead.

Usage (from the project root):
  python tracking/floor_path_center.py
  python tracking/floor_path_center.py --start 340 --end 400
"""
import argparse

from floor_common import add_common_args, choose_start, plan_scenes, reach, run_variant

NAME = "center"
TITLE = "back to center"


def add_args(p):
    pass  # only the shared options are used


def make_start_rule(args):
    def start_rule(kind, prev, box_lo, box_hi, j0, window, ctx):
        if kind != "gap" or window <= 0:
            return prev, window
        move_time = max(window - args.align, 0.5 * window)
        centre = ctx["centre"]
        # Box = the whole stage: the centre is the target no matter what the next scene needs
        far = ctx["lo"] - 10.0, ctx["hi"] + 10.0
        return choose_start(prev, far[0], far[1], centre, reach(move_time, args.reposition, args)), move_time
    return start_rule


def compute(feat, meas, win, args):
    X, Y, k, c = plan_scenes(feat, meas, win, args, "centre", make_start_rule(args))
    print(f"  center: {c['blocks']} movement blocks; back to the centre in {c['gap'][1]}/{c['gap'][0]} gaps, "
          f"{c['cut'][0]} blocks start right after a cut")
    return {"X": X, "Y": Y, "k": k}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    add_args(p)
    run_variant(NAME, TITLE, compute, p.parse_args())


if __name__ == "__main__":
    main()
