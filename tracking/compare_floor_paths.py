"""
Run all Task 2 variants on the same clip (or time range) and compare them side by side.

Each variant turns Jerry's tracked movement into a reference path on the stage (3 x 2 m by default); a simulated Scout Mini
drives every path under the same limits, and every result is scored the same way (see floor_common.py).

Output in <in>/floor_variants/:
  comparison_<mode>.md    score table (and per variant: <variant>/path_*.csv, robot_*.csv, scores_*.json)
  comparison_<mode>.mp4   the clip next to one stage view per variant (orange = Jerry's motion on the stage,
                          green = the simulated Scout Mini; a red mask = frame ignored as a tracking slip)

Usage (from the project root):
  python tracking/compare_floor_paths.py --start 340 --end 400      # a 1-minute part of the clip
  python tracking/compare_floor_paths.py --no-video                 # scores only, whole clip
  python tracking/compare_floor_paths.py --v5-washout 3 --v-max 0.8 # any variant or robot option works here
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import floor_common as fc
import floor_path_v1_rdp as v1
import floor_path_v2_kalman as v2
import floor_path_v3_motion as v3
import floor_path_v4_keyframes as v4
import floor_path_v5_washout as v5

VARIANTS = [v1, v2, v3, v4, v5]
TABLE_COLUMNS = [
    ("direction_agreement_pct", "same direction as Jerry %"),
    ("lateral_velocity_corr", "velocity correlation"),
    ("lag_s", "lag s"),
    ("robot_speed_jerry_still_cms", "robot speed while Jerry still cm/s"),
    ("tracking_error_rms_cm", "robot error cm"),
    ("lateral_reversals_per_min", "reversals / min"),
    ("turning_in_place_pct", "turning in place %"),
    ("outside_workspace_pct", "outside stage %"),
    ("robot_max_speed_ms", "max speed m/s"),
]


def write_table(path, rows, args, n_slip, n_vis):
    span = "whole clip" if args.start is None and args.end is None else f"{args.start or 0:g}-{args.end or 'end'} s"
    lines = [f"# Task 2 variants ({args.mode} mode, {span})", "",
             f"Robot limits: {args.v_max} m/s, {args.a_max} m/s^2, {args.w_max} rad/s on a {args.stage_width:g} m wide x "
             f"{args.stage_depth:g} m deep stage. Tracking slips ignored by v2-v5: {n_slip} of {n_vis} frames with a "
             "mask.", "",
             "| variant | " + " | ".join(label for _, label in TABLE_COLUMNS) + " |",
             "|---|" + "---|" * len(TABLE_COLUMNS)]
    for name, scores in rows:
        lines.append(f"| {name} | " + " | ".join(str(scores[k]) for k, _ in TABLE_COLUMNS) + " |")
    lines += ["", "Higher is better for the first two columns, lower for the rest (except max speed)."]
    for k, text in fc.SCORE_HELP.items():
        lines.append(f"- `{k}`: {text}")
    path.write_text("\n".join(lines) + "\n")


def legend_panel(width, height):
    img = np.full((height, width, 3), 20, np.uint8)
    items = [((0, 165, 255), "orange: Jerry's motion on the stage (reference)"),
             (fc.ROBOT_COLOR, "green: simulated Scout Mini (footprint, heading, trail)"),
             ((70, 70, 100), "inner box: area the robot's centre may use"),
             ((40, 40, 230), "red mask on the clip: ignored as a tracking slip")]
    for k, (color, text) in enumerate(items):
        y = 30 + k * 30
        cv2.rectangle(img, (12, y - 12), (28, y + 2), color, -1)
        cv2.putText(img, text, (38, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
    return img


def scores_panel(size, rows):
    img = np.full((size, size, 3), 20, np.uint8)
    cv2.putText(img, "same dir. / corr / lag", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
    for k, (name, s) in enumerate(rows):
        text = f"{name}: {s['direction_agreement_pct']}% / {s['lateral_velocity_corr']} / {s['lag_s']}s"
        cv2.putText(img, text, (10, 60 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
    return img


def render_grid(path, inp, feat, meas, win, results, args, panel=320):
    h, w = (int(v) for v in feat["hw"])
    clip_w, clip_h = 2 * panel, int(round(2 * panel * h / w))
    width, height = clip_w + 3 * panel, 2 * panel
    views = [fc.StageView(args, panel) for _ in results]
    ff = fc.open_writer(path, width, height, feat["meta"]["fps"])
    t_win = feat["time_s"][win]
    masks_cache = {}
    legend = legend_panel(clip_w, height - clip_h)
    scores = scores_panel(panel, [(m.NAME, r["scores"]) for m, r in results])
    for j, i in enumerate(win):
        canvas = np.zeros((height, width, 3), np.uint8)
        frame = fc.clip_frame(inp, feat, i, masks_cache, bool(meas["slip"][i]), bool(meas["still"][i]))
        canvas[:clip_h, :clip_w] = cv2.resize(frame, (clip_w, clip_h))
        canvas[clip_h:, :clip_w] = legend
        for k, (m, r) in enumerate(results):
            img = views[k].draw(m.TITLE, t_win[j], t_win, r["X"], r["Y"], j, r["sim"], args.trail)
            row, col = divmod(k, 3)
            canvas[row * panel:(row + 1) * panel, clip_w + col * panel:clip_w + (col + 1) * panel] = img
        if len(results) < 6:
            canvas[panel:2 * panel, clip_w + 2 * panel:clip_w + 3 * panel] = scores
        ff.stdin.write(canvas.tobytes())
    ff.stdin.close()
    assert ff.wait() == 0, "ffmpeg encoding failed"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    fc.add_common_args(p)
    for m in VARIANTS:
        m.add_args(p)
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
    for m in VARIANTS:
        r = m.compute(feat, meas, win, args)
        r["sim"] = fc.simulate_robot(feat["time_s"][win], r["X"], r["Y"], args)
        r["scores"] = fc.evaluate(feat, meas, win, r["X"], r["Y"], r["sim"], args)
        fc.write_outputs(inp / "floor_variants" / m.NAME, m.NAME, feat, meas, win, r, r["sim"], r["scores"], args)
        results.append((m, r))
    out_dir = inp / "floor_variants"
    table = out_dir / f"comparison_{args.mode}.md"
    write_table(table, [(m.NAME, r["scores"]) for m, r in results], args, n_slip, n_vis)
    print(table.read_text())
    if not args.no_video:
        video = out_dir / f"comparison_{args.mode}.mp4"
        print("Rendering comparison video ...")
        render_grid(video, inp, feat, meas, win, results, args)
        print(f"Wrote {video}")


if __name__ == "__main__":
    main()
