"""
Run both Task 2 variants (center, planned) on the same clip (or time range) and compare them side by side.

Each variant turns Jerry's tracked movement into a reference path on the stage (3 x 2 m by default) and a Scout Mini
trajectory (floor_robot.py). Both are scored the same way: how well they match Jerry (floor_common.evaluate), how
easy they are to drive and how they would come out on a real, imperfect Scout Mini (floor_robot.exec_metrics and
execution_check, with the same follower as scout_player.py).

Output in <in>/floor_variants/:
  comparison_<mode>.md    score tables (and per variant: <variant>/path_*.csv, robot_*.csv, scores_*.json)
  comparison_<mode>.mp4   the clip next to one stage view per variant (orange = Jerry's motion on the stage,
                          green = the robot; a red mask = frame ignored as a tracking slip)

Usage (from the project root):
  python tracking/compare_floor_paths.py --start 340 --end 400      # a 1-minute part of the clip
  python tracking/compare_floor_paths.py --no-video --exec-runs 0    # matching scores only, whole clip
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import floor_common as fc
import floor_path_center as center
import floor_path_planned as planned
import floor_robot as fr

VARIANTS = [center, planned]
MATCH_COLUMNS = [
    ("direction_agreement_pct", "same direction as Jerry %"),
    ("lateral_velocity_corr", "velocity correlation"),
    ("lag_s", "lag s"),
    ("robot_speed_jerry_still_cms", "robot speed while Jerry still cm/s"),
    ("tracking_error_rms_cm", "robot error cm"),
    ("stage_width_used_pct", "stage width used %"),
    ("at_side_wall_pct", "at side wall %"),
    ("robot_max_speed_ms", "max speed m/s"),
]
EXEC_COLUMNS = [
    ("jerk_p99_ms3", "jerk p99 m/s^3"),
    ("crawling_pct", "crawling %"),
    ("heading_off_axis_p95_deg", "heading off axis p95 deg"),
    ("turning_rad_per_min", "turning rad/min"),
    ("turning_in_place_pct", "turning in place %"),
    ("forward_backward_switches_per_min", "fwd/back switches / min"),
    ("min_clearance_cm", "clearance cm"),
    ("exec_error_rms_cm", "real robot: error cm"),
    ("exec_error_max_p95_cm", "real robot: max error p95 cm"),
    ("exec_error_end_p95_cm", "real robot: end error p95 cm"),
    ("exec_min_clearance_cm", "real robot: clearance cm"),
    ("exec_runs_off_stage_pct", "real robot: runs off stage %"),
]


def table(rows, columns):
    lines = ["| variant | " + " | ".join(label for _, label in columns) + " |", "|---|" + "---|" * len(columns)]
    for name, scores in rows:
        lines.append(f"| {name} | " + " | ".join(str(scores.get(k, "-")) for k, _ in columns) + " |")
    return lines


def write_table(path, rows, args, n_slip, n_vis):
    span = "whole clip" if args.start is None and args.end is None else f"{args.start or 0:g}-{args.end or 'end'} s"
    heading = "wheel odometry only" if args.exec_heading == "odom" else "gyro heading"
    lines = [f"# Task 2 variants ({args.mode} mode, {span})", "",
             f"Robot limits: {args.v_max} m/s, {args.a_max} m/s^2, {args.w_max} rad/s on a {args.stage_width:g} m wide x "
             f"{args.stage_depth:g} m deep stage. Tracking slips ignored: {n_slip} of {n_vis} frames with a "
             "mask.", "", "## Matching Jerry", ""]
    lines += table(rows, MATCH_COLUMNS)
    lines += ["", "Higher is better for the first two columns and for stage width used, lower for the rest "
              "(max speed is for information).", "",
              f"## Driving it on a Scout Mini ({args.exec_runs} simulated runs of an imperfect robot, {heading})", ""]
    lines += table(rows, EXEC_COLUMNS)
    lines += ["", "Lower is better, except clearance. \"Real robot\" = latency 0.05-0.2 s, motor lag, deadzone, "
              "wheel slip while turning (75-100 %, +-5 % left/right) and +-3 % speed error.", ""]
    for k, text in {**fc.SCORE_HELP, **fr.EXEC_HELP}.items():
        lines.append(f"- `{k}`: {text}")
    path.write_text("\n".join(lines) + "\n")


def legend_panel(width, height):
    img = np.full((height, width, 3), 20, np.uint8)
    items = [((0, 165, 255), "orange: Jerry's motion on the stage (reference)"),
             (fc.ROBOT_COLOR, "green: Scout Mini (footprint, heading, trail)"),
             ((70, 70, 100), "inner box: area the robot's centre may use"),
             ((40, 40, 230), "red mask on the clip: ignored as a tracking slip")]
    for k, (color, text) in enumerate(items):
        y = 30 + k * 30
        cv2.rectangle(img, (12, y - 12), (28, y + 2), color, -1)
        cv2.putText(img, text, (38, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
    return img


def render_grid(path, inp, feat, meas, win, results, args, panel=360):
    """The clip (with legend below) on the left, one stage view per variant on the right, two per column."""
    h, w = (int(v) for v in feat["hw"])
    cols = (len(results) + 1) // 2
    clip_w, clip_h = 2 * panel, int(round(2 * panel * h / w))
    width, height = clip_w + cols * panel, 2 * panel
    views = [fc.StageView(args, panel) for _ in results]
    ff = fc.open_writer(path, width, height, feat["meta"]["fps"])
    t_win = feat["time_s"][win]
    masks_cache = {}
    legend = legend_panel(clip_w, height - clip_h)
    for j, i in enumerate(win):
        canvas = np.zeros((height, width, 3), np.uint8)
        frame = fc.clip_frame(inp, feat, i, masks_cache, bool(meas["slip"][i]), bool(meas["still"][i]))
        canvas[:clip_h, :clip_w] = cv2.resize(frame, (clip_w, clip_h))
        canvas[clip_h:, :clip_w] = legend
        for k, (m, r) in enumerate(results):
            img = views[k].draw(m.TITLE, t_win[j], t_win, r["X"], r["Y"], j, r["sim"], args.trail)
            col, row = divmod(k, 2)
            canvas[row * panel:(row + 1) * panel, clip_w + col * panel:clip_w + (col + 1) * panel] = img
        ff.stdin.write(canvas.tobytes())
    ff.stdin.close()
    assert ff.wait() == 0, "ffmpeg encoding failed"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    fc.add_common_args(p)
    for m in VARIANTS:
        m.add_args(p)
    fr.add_robot_args(p)
    p.add_argument("--variants", nargs="+", choices=[m.NAME for m in VARIANTS], default=[m.NAME for m in VARIANTS],
                   help="variants to compare (default: all)")
    args = p.parse_args()
    inp = Path(args.inp)
    feat = fc.load_features(inp, args.mode)
    meas = fc.measure(feat, args)
    win = fc.window_frames(feat, args)
    if len(win) < 2:
        raise SystemExit("No frames in the selected time range")
    n_slip = int((meas["slip"][win] & feat["visible"][win]).sum())
    n_vis = int(feat["visible"][win].sum())
    results = []
    for m in (m for m in VARIANTS if m.NAME in args.variants):
        r = m.compute(feat, meas, win, args)
        r["sim"] = fr.simulate(feat["time_s"][win], r["X"], r["Y"], args)
        r["scores"] = fc.evaluate(feat, meas, win, r["X"], r["Y"], r["sim"], args)
        r["scores"].update(fr.exec_metrics(r["sim"], args))
        print(f"  {m.NAME}: execution check ...")
        r["scores"].update(fr.execution_check(r["sim"], args))
        fc.write_outputs(inp / "floor_variants" / m.NAME, m.NAME, feat, meas, win, r, r["sim"], r["scores"], args)
        results.append((m, r))
    out_dir = inp / "floor_variants"
    table_path = out_dir / f"comparison_{args.mode}.md"
    write_table(table_path, [(m.NAME, r["scores"]) for m, r in results], args, n_slip, n_vis)
    print(table_path.read_text())
    if not args.no_video:
        video = out_dir / f"comparison_{args.mode}.mp4"
        print("Rendering comparison video ...")
        render_grid(video, inp, feat, meas, win, results, args)
        print(f"Wrote {video}")


if __name__ == "__main__":
    main()
