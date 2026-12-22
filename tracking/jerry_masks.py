"""
Shared helpers for Jerry's tracking output (outputs/full/): masks, boxes and a glitch check.

Used by track_full.py (YOLO box prompts), yolo_jerry.py (training set from the SAM2 masks) and
tracking_quality.py (before / after comparison).

A glitch is a frame-to-frame change inside one shot that a cartoon mouse cannot make in 1/8 s:
  - jump    the box centre moves more than JUMP_PX pixels
  - size    the mask area changes more than SIZE_RATIO times
  - flicker Jerry is visible (or not) for at most FLICKER_FRAMES frames between two longer stretches
"""
import csv
import json
from pathlib import Path

import numpy as np

JUMP_PX = 80
SIZE_RATIO = 2.0
FLICKER_FRAMES = 2


def load_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def shot_masks(out, sid):
    """Bool masks (frames, h, w) of shot sid, or None if it was not tracked."""
    path = Path(out) / "masks" / f"shot_{sid:03d}.npz"
    if not path.exists():
        return None
    d = np.load(path)
    return np.unpackbits(d["masks"], axis=-1, count=int(d["width"])).astype(bool)


def mask_box(m):
    """(x1, y1, x2, y2) of a mask's pixels, or None if it is empty."""
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return None
    return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


def iou(a, b):
    """Intersection over union of two boxes (x1, y1, x2, y2); 0 if one is missing."""
    if a is None or b is None:
        return 0.0
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def main_blob_share(m):
    """Share of the mask's pixels in its largest connected blob (1 = one piece)."""
    import cv2
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n <= 1:
        return 0.0
    areas = stats[1:, cv2.CC_STAT_AREA]
    return float(areas.max() / areas.sum())


def glitches(shot, visible, cx, cy, area):
    """
    Per-frame glitch flags (arrays over the frames of one video, in order): {"jump", "size", "flicker"}, each a
    bool array; a jump / size change between two frames flags both of them (it is not known which one is wrong).
    """
    n = len(shot)
    flags = {k: np.zeros(n, dtype=bool) for k in ("jump", "size", "flicker")}
    same = shot[1:] == shot[:-1]
    both = visible[1:] & visible[:-1] & same
    with np.errstate(divide="ignore", invalid="ignore"):
        jump = both & (np.hypot(np.diff(cx), np.diff(cy)) > JUMP_PX)
        size = both & (np.abs(np.diff(np.log(np.where(area > 0, area, np.nan)))) > np.log(SIZE_RATIO))
    for k, pair in (("jump", jump), ("size", size)):
        flags[k][:-1] |= pair
        flags[k][1:] |= pair
    # Flicker: a short stretch of (in)visibility inside a shot, with longer stretches on both sides
    k = 0
    while k < n:
        e = k
        while e + 1 < n and visible[e + 1] == visible[k] and shot[e + 1] == shot[k]:
            e += 1
        inside = k > 0 and e + 1 < n and shot[k - 1] == shot[k] == shot[e + 1]
        if inside and e - k + 1 <= FLICKER_FRAMES:
            flags["flicker"][k:e + 1] = True
        k = e + 1
    return flags


def visible_runs(shot, visible):
    """Stretches (first, last frame) in which Jerry is visible without a break, each inside one shot."""
    runs, k, n = [], 0, len(visible)
    while k < n:
        e = k
        while e + 1 < n and visible[e + 1] == visible[k] and shot[e + 1] == shot[k]:
            e += 1
        if visible[k]:
            runs.append((k, e))
        k = e + 1
    return runs


def in_clicked_runs(shot, visible, clicked):
    """
    Bool per frame: Jerry is visible and the stretch he is visible in contains a clicked frame. After Jerry has been
    gone, SAM2 sometimes picks up something else (a lamp) on its own; stretches without a click are not trusted.
    """
    ok = np.zeros(len(visible), dtype=bool)
    for k, e in visible_runs(shot, visible):
        if any(k <= f <= e for f in clicked):
            ok[k:e + 1] = True
    return ok


def clicked_frames(prompts):
    """All frames with clicks in prompts.json."""
    return {c["frame"] for pr in prompts.values() if pr for c in pr["clicks"]}


def read_track_csv(path):
    """jerry_full.csv as numpy arrays: frame, time_s, shot, visible, x1, y1, x2, y2, cx, cy, area."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for key in ("frame", "time_s", "shot", "visible", "x1", "y1", "x2", "y2", "cx", "cy", "area"):
        out[key] = np.array([float(r[key]) if r[key] != "" else np.nan for r in rows])
    out["shot"] = out["shot"].astype(int)
    out["frame"] = out["frame"].astype(int)
    out["visible"] = out["visible"] > 0
    return out


def read_yolo_boxes(path):
    """yolo_boxes.csv -> {frame: [(conf, (x1, y1, x2, y2)), ...] sorted by confidence, best first}."""
    boxes = {}
    if not Path(path).exists():
        return boxes
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            box = tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))
            boxes.setdefault(int(r["frame"]), []).append((float(r["conf"]), box))
    for v in boxes.values():
        v.sort(key=lambda cb: -cb[0])
    return boxes


def stable_detections(boxes, shot_range, conf, min_iou=0.5):
    """
    {frame: (conf, box)} of the frames in [a, b) whose best YOLO box has at least `conf` and is confirmed by a box
    on a neighbouring frame of the same shot (IoU >= min_iou), so one-frame false detections are left out.
    """
    a, b = shot_range
    out = {}
    for gi in range(a, b):
        if not boxes.get(gi) or boxes[gi][0][0] < conf:
            continue
        c, box = boxes[gi][0]
        if any(iou(box, nb) >= min_iou for gj in (gi - 1, gi + 1) if a <= gj < b for _, nb in boxes.get(gj, [])):
            out[gi] = (c, box)
    return out
