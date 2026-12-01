"""
Task 3: the facing layer and the events (robot_events.py, robot_facing.py), compared with the plain Task 2 robot
next to the clip.

Modes: back to center and planned positioning (Task 2), each without and with Task 3 (facing + events). Every mode
is scored the same way as in Task 2 (matching Jerry, driving it, execution check on a simulated imperfect Scout
Mini); the Task 3 modes are checked with a gyro heading, which the facing layer needs (180-degree turns).

Output in <in>/floor_variants/:
  events_<mode>.json      the detected events (kind, time, direction)
  events_<mode>.md        the events and the score tables
  events_<mode>.mp4       the clip with the current event, an event timeline, and the stage views: plain Task 2
                          (top) and with Task 3 (bottom); the gesture or turn the robot performs is shown in each view
  center_events/, planned_events/   path_*.csv, robot_*.csv (for scout_player.py), scores_*.json

Usage (from the project root):
  python tracking/compare_events.py --start 340 --end 400
  python tracking/compare_events.py --events startle sneak           # only some event kinds
  python tracking/compare_events.py --no-facing                      # events only
"""
import argparse
import copy
import json
from pathlib import Path

import cv2
import numpy as np

import compare_floor_paths as cmp
import floor_common as fc
import floor_path_center as center
import floor_path_planned as planned
import floor_robot as fr
import robot_events as ev
import robot_facing as rf

MODES = [("center", center, False), ("center_events", center, True), ("planned", planned, False),
         ("planned_events", planned, True)]


def title(name, args):
    base = "back to center" if name.startswith("center") else "planned positioning"
    return base + ((" + Task 3" if args.facing else " + events") if name.endswith("_events") else "")


def active_event(events, t):
    """The detected event at time t (shown for at least a second), or None."""
    for e in events:
        if e["t0"] - 0.3 <= t <= max(e["t1"], e["t0"] + 1.0):
            return e
    return None


def strip_chart(img, box, t_now, series, v_max, label, before=4.0, after=2.0):
    """Plot series [(t, values, colour)] over [t_now - before, t_now + after] into box (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box
    cv2.rectangle(img, (x0, y0), (x1, y1), (60, 60, 60), 1)
    mid = (y0 + y1) // 2
    cv2.line(img, (x0, mid), (x1, mid), (45, 45, 45), 1)
    x_now = int(x0 + before / (before + after) * (x1 - x0))
    cv2.line(img, (x_now, y0), (x_now, y1), (200, 200, 200), 1)
    for t, values, color in series:
        sel = np.flatnonzero((t >= t_now - before) & (t <= t_now + after))[::2]
        if len(sel) < 2:
            continue
        xs = x0 + (t[sel] - (t_now - before)) / (before + after) * (x1 - x0)
        ys = mid - np.clip(values[sel] / v_max, -1, 1) * (y1 - y0) / 2
        cv2.polylines(img, [np.column_stack([xs, ys]).astype(np.int32)], False, color, 1, cv2.LINE_AA)
    cv2.putText(img, label, (x0 + 4, y0 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (170, 170, 170), 1)


def timeline_panel(width, height, events, t_win, t_now, compare=None):
    """
    Legend, strip charts of the planned variant without (grey) and with events (green) around now, and every event
    as a coloured mark on a time axis with the current time as a cursor.
    """
    img = np.full((height, width, 3), 20, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    items = [((0, 165, 255), "orange: Jerry's motion on the stage"), (fc.ROBOT_COLOR, "green: Scout Mini")]
    for k, (color, text) in enumerate(items):
        x = 12 + k * 330
        cv2.rectangle(img, (x, 12), (x + 14, 26), color, -1)
        cv2.putText(img, text, (x + 22, 25), font, 0.45, (220, 220, 220), 1)
    for k, (kind, (label, color, motion)) in enumerate(ev.EVENTS.items()):
        x, y = 12 + (k % 3) * 236, 50 + (k // 3) * 22
        cv2.rectangle(img, (x, y - 11), (x + 14, y + 3), color, -1)
        cv2.putText(img, f"{label} -> {motion}", (x + 22, y), font, 0.4, (220, 220, 220), 1)
    if compare is not None:
        base, with_events = compare
        grey = (150, 150, 150)
        for k, (key, v_max, label) in enumerate([("vx", 0.6, "planned: sideways speed (+-0.6 m/s), grey = Task 2, "
                                                 "green = with Task 3"), ("heading", 30.0, "heading (+-30 deg, turning around goes off the chart)")]):
            box = (12, 86 + k * 78, width - 12, 156 + k * 78)
            strip_chart(img, box, t_now, [(base["t"], base[key], grey), (with_events["t"], with_events[key],
                                                                         fc.ROBOT_COLOR)], v_max, label)
    y0, y1, x0, x1 = height - 60, height - 30, 12, width - 12
    cv2.rectangle(img, (x0, y0), (x1, y1), (60, 60, 60), 1)
    span = max(t_win[-1] - t_win[0], 1e-6)

    def px(t):
        return int(x0 + (t - t_win[0]) / span * (x1 - x0))
    for e in events:
        cv2.rectangle(img, (px(e["t0"]), y0 + 2), (max(px(max(e["t1"], e["t0"] + 1.0)), px(e["t0"]) + 3), y1 - 2),
                      ev.EVENTS[e["kind"]][1], -1)
    cv2.line(img, (px(t_now), y0 - 6), (px(t_now), y1 + 6), (255, 255, 255), 2)
    cv2.putText(img, f"{t_win[0]:.0f} s", (x0, y1 + 20), font, 0.4, (170, 170, 170), 1)
    cv2.putText(img, f"{t_win[-1]:.0f} s", (x1 - 40, y1 + 20), font, 0.4, (170, 170, 170), 1)
    cv2.putText(img, "events", (x0 + 4, y0 - 8), font, 0.4, (170, 170, 170), 1)
    return img


def render(path, inp, feat, meas, win, results, events, args, panel=360):
    h, w = (int(v) for v in feat["hw"])
    clip_w, clip_h = 2 * panel, int(round(2 * panel * h / w))
    width, height = clip_w + 2 * panel, 2 * panel
    views = [fc.StageView(args, panel) for _ in results]
    ff = fc.open_writer(path, width, height, feat["meta"]["fps"])
    t_win = feat["time_s"][win]
    masks_cache = {}
    font = cv2.FONT_HERSHEY_SIMPLEX
    sims = dict((name, r["sim"]) for name, r in results)
    compare = None
    if "planned" in sims and "planned_events" in sims:
        compare = [{"t": s["t"], "vx": s["v"] * np.cos(s["theta"]), "heading": np.degrees(fc.wrap(s["theta"]))}
                   for s in (sims["planned"], sims["planned_events"])]
    for j, i in enumerate(win):
        t = t_win[j]
        canvas = np.zeros((height, width, 3), np.uint8)
        frame = cv2.resize(fc.clip_frame(inp, feat, i, masks_cache, bool(meas["slip"][i]), bool(meas["still"][i])),
                           (clip_w, clip_h))
        e = active_event(events, t)
        if e is not None:
            label, color, motion = ev.EVENTS[e["kind"]]
            cv2.rectangle(frame, (clip_w - 300, 8), (clip_w - 8, 44), color, -1)
            cv2.putText(frame, f"{label} -> {motion}", (clip_w - 292, 32), font, 0.55, (20, 20, 20), 2)
        canvas[:clip_h, :clip_w] = frame
        canvas[clip_h:, :clip_w] = timeline_panel(clip_w, height - clip_h, events, t_win, t, compare)
        for k, (name, r) in enumerate(results):
            img = views[k].draw(title(name, args), t, t_win, r["X"], r["Y"], j, r["sim"], args.trail)
            labels = [label for label, g0, g1 in r.get("gestures", []) if g0 <= t <= g1]
            if labels:
                cv2.putText(img, " + ".join(dict.fromkeys(labels)), (8, 48), font, 0.6, (255, 255, 255), 2)
            col, row = divmod(k, 2)
            canvas[row * panel:(row + 1) * panel, clip_w + col * panel:clip_w + (col + 1) * panel] = img
        ff.stdin.write(canvas.tobytes())
    ff.stdin.close()
    assert ff.wait() == 0, "ffmpeg encoding failed"


def write_report(path, events, rows, args):
    span = "whole clip" if args.start is None and args.end is None else f"{args.start or 0:g}-{args.end or 'end'} s"
    lines = [f"# Task 3: events ({args.mode} mode, {span})", "", "| time s | event | robot motion | direction |",
             "|---|---|---|---|"]
    for e in events:
        label, _, motion = ev.EVENTS[e["kind"]]
        when = f"{e['t0']:.1f}" if e["t1"] - e["t0"] < 0.5 else f"{e['t0']:.1f}-{e['t1']:.1f}"
        lines.append(f"| {when} | {label} | {motion} | {'right' if e['dir'] > 0 else 'left' if e['dir'] < 0 else '-'} |")
    lines += ["", "## Matching Jerry", ""] + cmp.table(rows, cmp.MATCH_COLUMNS)
    lines += ["", f"## Driving it on a Scout Mini ({args.exec_runs} simulated runs of an imperfect robot; "
              f"Task 3 modes{' with a gyro heading (needed for the facing turns)' if args.facing else ''})", ""]
    lines += cmp.table(rows, cmp.EXEC_COLUMNS + [("nose_first_pct", "nose first %")])
    lines += ["", "`nose_first_pct`: share of the sideways driving time with the robot's nose first (the way Jerry "
              "faces)"]
    path.write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    fc.add_common_args(p)
    center.add_args(p)
    planned.add_args(p)
    ev.add_event_args(p)
    args = p.parse_args()
    inp = Path(args.inp)
    feat = fc.load_features(inp, args.mode)
    meas = fc.measure(feat, args)
    win = fc.window_frames(feat, args)
    if len(win) < 2:
        raise SystemExit("No frames in the selected time range")
    t_win = feat["time_s"][win]
    events = [e for e in ev.detect_events(feat, meas, args) if e["t1"] >= t_win[0] and e["t0"] <= t_win[-1]]
    print(f"{len(events)} events: " + ", ".join(f"{e['kind']} {e['t0']:.1f}s" for e in events))
    results = []
    for name, variant, with_events in MODES:
        if with_events:
            r = ev.compute_with_events(variant, feat, meas, win, args, events)
        else:
            r = variant.compute(feat, meas, win, args)
            r["sim"] = fr.simulate(t_win, r["X"], r["Y"], args)
        r["scores"] = fc.evaluate(feat, meas, win, r["X"], r["Y"], r["sim"], args)
        r["scores"].update(fr.exec_metrics(r["sim"], args))
        r["scores"]["nose_first_pct"] = rf.facing_score(r["sim"])
        print(f"  {name}: execution check ...")
        check_args = copy.copy(args)
        if with_events and args.facing:
            check_args.exec_heading = "gyro"  # the facing turns need a gyro on the real robot
        r["scores"].update(fr.execution_check(r["sim"], check_args))
        if with_events:
            fc.write_outputs(inp / "floor_variants" / name, name, feat, meas, win, r, r["sim"], r["scores"], args)
        results.append((name, r))
    out_dir = inp / "floor_variants"
    (out_dir / f"events_{args.mode}.json").write_text(json.dumps(events, indent=1))
    report = out_dir / f"events_{args.mode}.md"
    write_report(report, events, [(name, r["scores"]) for name, r in results], args)
    print(report.read_text())
    if not args.no_video:
        video = out_dir / f"events_{args.mode}.mp4"
        print("Rendering video ...")
        render(video, inp, feat, meas, win, results, events, args)
        print(f"Wrote {video}")


if __name__ == "__main__":
    main()
