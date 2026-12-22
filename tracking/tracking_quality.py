"""
Compare Jerry tracking results (jerry_full.csv files of track_full.py), e.g. before and after the YOLO repair.

Per shot and in total: frames with Jerry visible, glitches (jumps, size jumps, flicker; see jerry_masks.py) and,
if yolo_boxes.csv exists, how often SAM2 and a confident YOLO box agree (IoU >= 0.3) or disagree.

Usage (from the project root):
  python tracking/tracking_quality.py outputs/yolo/before/jerry_full.csv outputs/full/jerry_full.csv \
      --names before after --md outputs/yolo/quality.md
"""
import argparse
from pathlib import Path

import numpy as np

import jerry_masks as jm


def stats(d, boxes, conf, shot_ranges):
    """{shot: {...counts}} plus "total" for one tracking CSV."""
    flags = jm.glitches(d["shot"], d["visible"], d["cx"], d["cy"], d["area"])
    out = {}
    for sid, (a, b) in enumerate(shot_ranges):
        sel = slice(a, b)
        s = {"visible": int(d["visible"][sel].sum()),
             "jumps": int(flags["jump"][sel].sum()), "size": int(flags["size"][sel].sum()),
             "flicker": int(flags["flicker"][sel].sum())}
        s["glitches"] = s["jumps"] + s["size"] + s["flicker"]
        if boxes:
            dets = jm.stable_detections(boxes, (a, b), conf)
            agree = 0
            for gi, (_, box) in dets.items():
                mbox = (d["x1"][gi], d["y1"][gi], d["x2"][gi], d["y2"][gi]) if d["visible"][gi] else None
                agree += jm.iou(mbox, box) >= 0.3
            s["yolo_frames"], s["yolo_agree"] = len(dets), int(agree)
            s["yolo_disagree"] = len(dets) - int(agree)
        out[sid] = s
    out["total"] = {k: sum(out[sid][k] for sid in range(len(shot_ranges))) for k in out[0]}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csvs", nargs="+", help="jerry_full.csv files to compare")
    p.add_argument("--names", nargs="+", help="a short name per file")
    p.add_argument("--out", default="outputs/full", help="track_full.py folder (shots.json, yolo_boxes.csv)")
    p.add_argument("--conf", type=float, default=0.6, help="min confidence of the YOLO boxes compared with")
    p.add_argument("--md", help="also write the table to this Markdown file")
    args = p.parse_args()
    names = args.names or [Path(c).parent.name for c in args.csvs]
    shot_ranges = jm.load_json(Path(args.out) / "shots.json")["shots"]
    boxes = jm.read_yolo_boxes(Path(args.out) / "yolo_boxes.csv")
    results = [stats(jm.read_track_csv(c), boxes, args.conf, shot_ranges) for c in args.csvs]
    keys = ["visible", "glitches", "jumps", "size", "flicker"] + (["yolo_disagree"] if boxes else [])
    header = "| shot | " + " | ".join(f"{k} ({n})" for k in keys for n in names) + " |"
    lines = ["# Jerry tracking quality", "",
             "Glitches = frames flagged as a jump (> %d px), a size jump (> %gx) or flicker (<= %d frames)."
             % (jm.JUMP_PX, jm.SIZE_RATIO, jm.FLICKER_FRAMES)]
    if boxes:
        lines.append(f"yolo_disagree = frames with a confident YOLO box (conf >= {args.conf}, confirmed by a "
                     "neighbouring frame) that the SAM2 box does not overlap (IoU < 0.3).")
    lines += ["", header, "|---|" + "---|" * (len(keys) * len(names))]
    for sid in list(range(len(shot_ranges))) + ["total"]:
        row = [results[k][sid] for k in range(len(names))]
        if sid != "total" and all(r == row[0] for r in row) and row[0]["glitches"] == 0:
            continue  # unchanged and clean: leave it out
        lines.append(f"| {sid} | " + " | ".join(str(r[k]) for k in keys for r in row) + " |")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.md:
        Path(args.md).write_text(text)


if __name__ == "__main__":
    main()
