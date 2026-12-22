"""
Track Jerry through the whole video with SAM2, one shot at a time.

Why per shot: SAM2 loads every frame of a clip into memory and tends to lose the
target at scene cuts, so the video is split at cuts and each shot is tracked on its own.

Pipeline (each stage is cached in --out, so re-running resumes where it stopped):
  1. Extract frames      ffmpeg, downsampled to --fps            -> frames/
  2. Detect shots        ffmpeg scene detection on those frames  -> shots.json
  3. Annotate            one click window per shot; click Jerry on one or
                         more frames, or Enter with no points to skip -> prompts.json
  4. Track               SAM2 per shot; long shots are processed in
                         chunks of --max-chunk frames, each chunk
                         seeded with the mask from the previous one -> masks/shot_XXX.npz
  4b. Repair (--yolo)    compare each shot with the YOLO detections (yolo_jerry.py): where a confident YOLO box
                         and the mask disagree, the box becomes a SAM2 prompt and the shot is re-tracked; mask
                         stretches without a click or prompt that YOLO does not confirm are dropped -> yolo_prompts.json
  5. Render              full-length H.264 video + per-frame CSV  -> jerry_full.mp4, jerry_full.csv

Usage (from the project root):
  PYTORCH_ENABLE_MPS_FALLBACK=1 python tracking/track_full.py
  # quick test on part of the video:
  PYTORCH_ENABLE_MPS_FALLBACK=1 python tracking/track_full.py --start 00:00:30 --end 00:02:00 --out outputs/full_test
  # re-click specific shots (their tracking is redone too):
  PYTORCH_ENABLE_MPS_FALLBACK=1 python tracking/track_full.py --redo 3 7
  # re-click every shot that was marked "skip":
  PYTORCH_ENABLE_MPS_FALLBACK=1 python tracking/track_full.py --redo-skipped
  # work on specific shots only: annotate (if needed), track, and render just those shots
  # to outputs/full/shots/shot_XXX.mp4 (+ .csv); the full video is not re-rendered:
  PYTORCH_ENABLE_MPS_FALLBACK=1 python tracking/track_full.py --shots 3
  PYTORCH_ENABLE_MPS_FALLBACK=1 python tracking/track_full.py --shots 3 --redo 3   # re-click shot 3 and check it
  # re-click shots without tracking them here (track them later, e.g. on a GPU, with --no-annotate):
  PYTORCH_ENABLE_MPS_FALLBACK=1 python tracking/track_full.py --redo 8 24 40 --annotate-only
  # track/render only what is annotated so far, without opening any click window:
  PYTORCH_ENABLE_MPS_FALLBACK=1 python tracking/track_full.py --no-annotate
  # repair the tracking with YOLO (after yolo_jerry.py dataset / train / detect):
  PYTORCH_ENABLE_MPS_FALLBACK=1 python tracking/track_full.py --no-annotate --yolo

Reusing clicks:
  Clicks are matched to shots by their time in the original video, so they survive changes to
  --fps, --start/--end and --scene-threshold. A shot gets a saved click if the click time falls
  inside it, and a saved "skip" if it lies entirely inside a previously skipped shot; anything else
  is asked again. --import-clicks DIR reuses clicks from another output folder of the same video.

Controls in the click window:
  Left / Right arrow : previous / next frame within the shot
  Down / Up arrow    : jump 10 frames back / forward
  Left click         : mark Jerry
  Right click        : mark background / Tom (a frame with only right clicks = Jerry is not in this frame)
  [ / ]              : jump to the previous / next frame that has marks
  Backspace          : clear points on the current frame
  Enter              : confirm; clicks on *every* frame of the shot are kept and all are used
                       (no points anywhere in the shot = Jerry not in this shot, skip)
  Esc / close window : stop annotating; progress so far is saved, the current shot is asked next time
                       (a shot being redone keeps its previous marks and tracking)

Redo (--redo / --redo-skipped) opens the window with the shot's existing marks already drawn, so you
can add to them, clear single frames with Backspace, or press Enter to keep them unchanged.
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

import jerry_masks as jm

ROOT = Path(__file__).resolve().parent.parent

p = argparse.ArgumentParser()
p.add_argument("--video", default=str(ROOT / "data" / "tomAndJerry.mp4"))
p.add_argument("--start", default=None, help="optional start time (hh:mm:ss) to process only part of the video")
p.add_argument("--end", default=None, help="optional end time (hh:mm:ss)")
p.add_argument("--fps", type=float, default=8, help="processing fps (lower = faster, less memory)")
p.add_argument("--scene-threshold", type=float, default=0.3, help="ffmpeg scene score above which a cut is detected")
p.add_argument("--max-chunk", type=int, default=160, help="max frames SAM2 loads at once (memory bound)")
p.add_argument("--model", default="tiny", choices=["tiny", "small", "base_plus", "large"])
p.add_argument("--max-cond-frames", type=int, default=4,
               help="each frame attends only to this many temporally closest marked frames "
                    "(SAM2 default -1 = all, which gets very slow when many frames are marked)")
p.add_argument("--ckpt-dir", default=str(ROOT / "sam2" / "checkpoints"))
p.add_argument("--out", default=str(ROOT / "outputs" / "full"))
p.add_argument("--redo", type=int, nargs="*", default=[], help="shot ids to re-annotate and re-track")
p.add_argument("--redo-skipped", action="store_true", help="re-annotate every shot currently marked as skip")
p.add_argument("--import-clicks", nargs="*", default=[], metavar="DIR",
               help="other output folders (same video) whose saved clicks should be reused")
p.add_argument("--shots", type=int, nargs="+", default=None, metavar="ID",
               help="process only these shot ids; renders each to shots/shot_XXX.mp4 instead of the full video")
p.add_argument("--no-annotate", action="store_true",
               help="do not open click windows; track and render only the shots annotated so far")
p.add_argument("--annotate-only", action="store_true",
               help="only open the click windows and save the clicks; track later (e.g. on a GPU) with --no-annotate")
p.add_argument("--yolo", action="store_true",
               help="use the YOLO detections (yolo_boxes.csv from yolo_jerry.py detect) to repair the tracking")
p.add_argument("--yolo-conf", type=float, default=0.6, help="min YOLO confidence for a box prompt")
p.add_argument("--yolo-iou", type=float, default=0.3, help="mask and YOLO box disagree below this overlap (IoU)")
p.add_argument("--yolo-spacing", type=int, default=8, help="one box prompt per this many disagreeing frames")
p.add_argument("--yolo-rounds", type=int, default=2, help="repair rounds (compare, add prompts, re-track)")
args = p.parse_args()

out = Path(args.out)
frames_dir = out / "frames"
masks_dir = out / "masks"
shots_path = out / "shots.json"
prompts_path = out / "prompts.json"
yolo_prompts_path = out / "yolo_prompts.json"
meta_path = out / "meta.json"
out.mkdir(parents=True, exist_ok=True)
masks_dir.mkdir(exist_ok=True)

# Free the arrow keys and backspace from matplotlib's default navigation shortcuts
for k in ("keymap.back", "keymap.forward"):
    plt.rcParams[k] = [x for x in plt.rcParams[k] if x not in ("left", "right", "backspace")]


def load_json(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=1))


def parse_time(s):
    """'hh:mm:ss', 'mm:ss' or seconds -> seconds (None -> 0)."""
    return sum(float(v) * 60 ** i for i, v in enumerate(reversed(s.split(":")))) if s else 0.0


def same_video(a, b):
    """Same video file? Compared by file name only, so an output folder made on another computer (other path) still
    counts as the same video."""
    return os.path.basename(str(a).replace("\\", "/")).lower() == os.path.basename(str(b).replace("\\", "/")).lower()


def clicks_of(pr):
    """Clicks of a saved shot answer as [{"frame", "points", "labels"}, ...] (also reads the old one-frame format)."""
    if "clicks" in pr:
        return pr["clicks"]
    return [{"frame": pr["frame"], "points": pr["points"], "labels": pr["labels"]}]


def load_click_records(folder):
    """
    Read the clicks saved in an output folder and convert them to time-based records
    (seconds in the original video), so they can be matched to shots under any settings.
    Each record: {"t0", "t1"} = shot time range, plus {"t", "points", "labels"} for one clicked frame
    (a shot clicked on several frames gives several records); a record without "t" is a skipped shot.
    """
    folder = Path(folder)
    old_meta = load_json(folder / "meta.json", None)
    old_shots = load_json(folder / "shots.json", None)
    old_prompts = load_json(folder / "prompts.json", None)
    if not (old_meta and old_shots and old_prompts):
        return []
    if not same_video(old_meta["video"], args.video):
        print(f"  ignoring clicks in {folder}: they belong to a different video")
        return []
    off, f = parse_time(old_meta["start"]), old_meta["fps"]
    records = []
    for sid, pr in old_prompts.items():
        a, b = old_shots["shots"][int(sid)]
        t0, t1 = off + a / f, off + b / f
        if not pr:
            records.append({"t0": t0, "t1": t1})
            continue
        for c in clicks_of(pr):
            records.append({"t0": t0, "t1": t1, "t": off + c["frame"] / f,
                            "points": c["points"], "labels": c["labels"]})
    return records


# Read saved clicks before anything below can invalidate them (current folder first = highest priority)
click_records = load_click_records(out)
for d in args.import_clicks:
    click_records += load_click_records(d)


# ---------- 1. Extract frames ----------
# The extraction settings are stored in meta.json; if they change, everything is rebuilt. The video is compared by
# file name only, so frames extracted on another computer (other path) are kept.
meta = {"video": os.path.abspath(args.video), "start": args.start, "end": args.end, "fps": args.fps}
old_meta = load_json(meta_path, None)
if (not frames_dir.exists() or old_meta is None or not same_video(old_meta["video"], meta["video"])
        or any(old_meta[k] != meta[k] for k in ("start", "end", "fps"))):
    print("Extracting frames ...")
    for path in (frames_dir, masks_dir):
        shutil.rmtree(path, ignore_errors=True)
        path.mkdir(parents=True)
    for path in (shots_path, prompts_path, yolo_prompts_path):
        path.unlink(missing_ok=True)
    cmd = ["ffmpeg", "-loglevel", "error"]
    if args.start:
        cmd += ["-ss", args.start]
    if args.end:
        cmd += ["-to", args.end]
    cmd += ["-i", args.video, "-vf", f"fps={args.fps}", "-q:v", "2", "-start_number", "0",
            str(frames_dir / "%05d.jpg")]
    subprocess.run(cmd, check=True)
    save_json(meta_path, meta)
frame_names = sorted(f for f in os.listdir(frames_dir) if f.endswith(".jpg"))
n_frames = len(frame_names)
assert n_frames > 0, "No frames extracted; check --video / --start / --end"
h, w = cv2.imread(str(frames_dir / frame_names[0])).shape[:2]
print(f"{n_frames} frames at {args.fps} fps ({n_frames / args.fps:.0f} s), {w}x{h}")


def load_rgb(i):
    return cv2.cvtColor(cv2.imread(str(frames_dir / frame_names[i])), cv2.COLOR_BGR2RGB)


# ---------- 2. Detect shots ----------
shots = load_json(shots_path, None)
if shots is None or shots.get("threshold") != args.scene_threshold:
    print("Detecting scene cuts ...")
    res = subprocess.run(
        ["ffmpeg", "-hide_banner", "-framerate", str(args.fps), "-i", str(frames_dir / "%05d.jpg"),
         "-vf", f"select='gt(scene,{args.scene_threshold})',showinfo", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    # With -framerate fps, frame i has pts_time = i / fps
    cut_frames = sorted({round(float(t) * args.fps) for t in re.findall(r"pts_time:([0-9.]+)", res.stderr)})
    bounds = [0] + [c for c in cut_frames if 0 < c < n_frames] + [n_frames]
    shots = {"threshold": args.scene_threshold,
             "shots": [[a, b] for a, b in zip(bounds[:-1], bounds[1:]) if b > a]}  # [start, end) frame ranges
    save_json(shots_path, shots)
    for f in masks_dir.glob("*.npz"):  # shot ids changed, old masks are invalid
        f.unlink()
    prompts_path.unlink(missing_ok=True)
    yolo_prompts_path.unlink(missing_ok=True)
shot_ranges = shots["shots"]
print(f"{len(shot_ranges)} shots")
if args.shots:
    bad = [sid for sid in args.shots if not 0 <= sid < len(shot_ranges)]
    if bad:
        raise SystemExit(f"--shots: no such shot(s) {bad}; valid ids are 0-{len(shot_ranges) - 1}")
selected = set(args.shots) if args.shots else set(range(len(shot_ranges)))

# ---------- 3. Annotate (one click window per shot) ----------
# shot id (str) -> {"clicks": [{"frame": global idx, "points": [[x, y], ...], "labels": [1/0, ...]}, ...]}
#                  or None (skipped: Jerry not in this shot)
prompts = load_json(prompts_path, {})
prompts = {k: (v and {"clicks": clicks_of(v)}) for k, v in prompts.items()}
offset = parse_time(args.start)  # frame gi is at time offset + gi / fps in the original video

# Fill shots that have no answer yet from the saved click records (matched by time).
# Cut positions shift by a frame or so between settings, so a click is matched by its *shot*:
# it goes to the new shot that overlaps its old shot the most, and is moved inside that overlap.
shot_times = [(offset + a / args.fps, offset + b / args.fps) for a, b in shot_ranges]
answered = set(prompts)
filled = set()
for r in click_records:
    if "t" not in r:
        continue
    overlaps = [min(T1, r["t1"]) - max(T0, r["t0"]) for T0, T1 in shot_times]
    sid = int(np.argmax(overlaps)) if overlaps else 0
    if not overlaps or overlaps[sid] <= 0 or str(sid) in answered:
        continue
    a, b = shot_ranges[sid]
    lo = max(a, int(np.ceil((max(shot_times[sid][0], r["t0"]) - offset) * args.fps)))
    hi = min(b - 1, int(np.floor((min(shot_times[sid][1], r["t1"]) - offset) * args.fps - 1e-6)))
    gi = min(max(round((r["t"] - offset) * args.fps), lo), max(lo, hi))
    clicks = prompts.setdefault(str(sid), {"clicks": []})["clicks"]
    same = next((c for c in clicks if c["frame"] == gi), None)
    if same is None:
        clicks.append({"frame": gi, "points": list(r["points"]), "labels": list(r["labels"])})
    else:  # two old clicked frames landed on the same new frame: merge, dropping exact duplicates
        for pt, lab in zip(r["points"], r["labels"]):
            if pt not in same["points"]:
                same["points"].append(pt); same["labels"].append(lab)
    filled.add(sid)
n_click, n_skip = len(filled), 0
# A shot inherits "skip" only if it lies entirely inside a previously skipped shot (one frame of slack)
eps = 1.0 / args.fps
for sid, (T0, T1) in enumerate(shot_times):
    if str(sid) not in prompts and any(
            "t" not in r and r["t0"] - eps <= T0 and T1 <= r["t1"] + eps for r in click_records):
        prompts[str(sid)] = None
        n_skip += 1
if n_click or n_skip:
    print(f"Reused saved clicks: {n_click} shots clicked, {n_skip} shots skipped")

redo = set(args.redo)
if args.redo_skipped:
    redo |= {int(sid) for sid, pr in prompts.items() if pr is None and int(sid) in selected}
# Redo shots keep their old answer until a new one is confirmed with Enter: the click window opens
# with the old marks pre-filled, and stopping (Esc) leaves the old answer and its tracking untouched.
save_json(prompts_path, prompts)


QUIT = "quit"


def annotate_shot(sid, a, b, previous=None):
    """
    Show the click window for frames [a, b), pre-filled with `previous` clicks (when redoing a shot).
    Returns a prompt dict, None if the shot was skipped (Enter with no points),
    or QUIT if the window was closed / Esc was pressed without confirming.
    """
    pts = {c["frame"]: (list(c["points"]), list(c["labels"])) for c in (previous or {}).get("clicks", [])}
    sel = {"idx": min(pts) if pts else a, "pts": pts, "confirmed": False}

    def marked_frames():
        return sorted(f for f, (p_, _) in sel["pts"].items() if p_)
    fig, ax = plt.subplots(figsize=(10, 6))

    def cur_pts():
        return sel["pts"].setdefault(sel["idx"], ([], []))

    def redraw():
        ax.clear()
        ax.imshow(load_rgb(sel["idx"]))
        points, labels = cur_pts()
        for (x, y), lab in zip(points, labels):
            ax.scatter(x, y, c="lime" if lab else "red", marker="*", s=200, edgecolors="white")
        marked = marked_frames()
        ax.set_title(
            f"Shot {sid}/{len(shot_ranges) - 1}{' (redo)' if previous is not None or sid in redo else ''}   "
            f"frame {sel['idx'] - a}/{b - a - 1}   t={offset + sel['idx'] / args.fps:.1f}s   "
            f"({len(points)} pts here; marked frames: {[f - a for f in marked] or 'none'})\n"
            "Left: Jerry  Right: bg/Tom  <-/->: browse  [ / ]: prev/next marked frame  "
            "Backspace: clear frame  Enter: done (no points = skip)",
            fontsize=9,
        )
        fig.canvas.draw_idle()

    def on_click(e):
        tb_mode = getattr(fig.canvas.toolbar, "mode", "")  # zoom/pan active -> ignore the click
        if e.inaxes != ax or e.button not in (1, 3) or tb_mode:
            return
        points, labels = cur_pts()
        pt, lab = [float(e.xdata), float(e.ydata)], 1 if e.button == 1 else 0
        if any(abs(x - pt[0]) < 1 and abs(y - pt[1]) < 1 for x, y in points):
            return  # the same spot clicked twice (e.g. a double click) adds nothing
        points.append(pt)
        labels.append(lab)
        redraw()

    def on_key(e):
        step = {"left": -1, "right": 1, "down": -10, "up": 10}.get(e.key)
        if step is not None:
            sel["idx"] = min(max(sel["idx"] + step, a), b - 1)
            redraw()
        elif e.key in ("[", "]"):
            marked = marked_frames()
            target = ([f for f in marked if f < sel["idx"]][-1:] if e.key == "[" else
                      [f for f in marked if f > sel["idx"]][:1])
            if target:
                sel["idx"] = target[0]
                redraw()
        elif e.key in ("backspace", "delete"):
            sel["pts"][sel["idx"]] = ([], [])
            redraw()
        elif e.key in ("enter", "return"):
            sel["confirmed"] = True
            plt.close(fig)
        elif e.key == "escape":
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    redraw()
    plt.show()
    if not sel["confirmed"]:
        return QUIT

    # Keep the clicks of every frame that has points
    clicks = [{"frame": f, "points": pts, "labels": labs}
              for f, (pts, labs) in sorted(sel["pts"].items()) if pts]
    return {"clicks": clicks} if clicks else None


todo = [sid for sid in sorted(selected) if str(sid) not in prompts or sid in redo]
if redo and not args.shots:
    # --redo / --redo-skipped on their own: ask only about those shots; other unanswered shots wait
    waiting = [sid for sid in todo if sid not in redo]
    todo = [sid for sid in todo if sid in redo]
    if waiting:
        print(f"Not asking now about other unanswered shots {waiting} (run without --redo to annotate them)")
if todo and args.no_annotate:
    print(f"--no-annotate: shots {todo} have no clicks and are left untracked")
elif todo:
    print(f"Annotating shots {todo} (progress is saved after each shot; Esc to stop)")
else:
    n_skipped = sum(1 for sid in selected if prompts[str(sid)] is None)
    print(f"{'Selected' if args.shots else 'All'} shots already annotated "
          f"({len(selected) - n_skipped} clicked, {n_skipped} skipped). "
          "Use --redo-skipped or --redo <shot ids> to annotate again.")
for sid in [] if args.no_annotate else todo:
    a, b = shot_ranges[sid]
    previous = prompts.get(str(sid))
    result = annotate_shot(sid, a, b, previous)
    if result == QUIT:
        remaining = todo[todo.index(sid):]
        left_redo = [x for x in remaining if x in redo]
        hint = (f"To continue the redo, run with --redo {' '.join(map(str, left_redo))}"
                if left_redo else "Run the same command again to annotate the remaining shots")
        raise SystemExit(
            f"Stopped at shot {sid}; answers confirmed so far are saved in {prompts_path} "
            f"(shot {sid} keeps its previous answer).\n"
            f"{hint}, or add --no-annotate to track only what is annotated.")
    if result != previous:  # changed answer -> its old tracking result (and the YOLO repairs of it) is invalid
        (masks_dir / f"shot_{sid:03d}.npz").unlink(missing_ok=True)
        yolo_prompts = load_json(yolo_prompts_path, {})
        if yolo_prompts.pop(str(sid), None) is not None:
            save_json(yolo_prompts_path, yolo_prompts)
    prompts[str(sid)] = result
    save_json(prompts_path, prompts)
    status = ("skipped" if result is None else
              f"clicks on {len(result['clicks'])} frame(s): {[c['frame'] for c in result['clicks']]}")
    print(f"  shot {sid}: frames {a}-{b - 1}, {status}")

if args.annotate_only:
    untracked = [sid for sid in sorted(selected)
                 if prompts.get(str(sid)) and not (masks_dir / f"shot_{sid:03d}.npz").exists()]
    print(f"--annotate-only: clicks saved in {prompts_path}; shots to track: {untracked} "
          "(run with --no-annotate, e.g. on a GPU)")
    raise SystemExit(0)

# ---------- 4. Track each shot with SAM2 ----------
# shot id (str) -> [{"frame", "box": [x1, y1, x2, y2], "conf"}]: box prompts from YOLO (--yolo), used with the clicks
yolo_prompts = load_json(yolo_prompts_path, {})
to_track = [sid for sid in sorted(selected)
            if prompts.get(str(sid)) and not (masks_dir / f"shot_{sid:03d}.npz").exists()]
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
predictor = None


def load_predictor():
    global predictor
    if predictor is None:
        from sam2.build_sam import build_sam2_video_predictor
        cfg = {"tiny": "t", "small": "s", "base_plus": "b+", "large": "l"}[args.model]
        predictor = build_sam2_video_predictor(
            f"configs/sam2.1/sam2.1_hiera_{cfg}.yaml",
            os.path.join(args.ckpt_dir, f"sam2.1_hiera_{args.model}.pt"),
            device=device,
            hydra_overrides_extra=[f"++model.max_cond_frames_in_attn={args.max_cond_frames}"],
        )


if to_track:
    total = sum(shot_ranges[s][1] - shot_ranges[s][0] for s in to_track)
    print(f"Tracking {len(to_track)} shots ({total} frames) on {device}")


def link_or_copy(src, dst):
    """
    Make `src` available at `dst` as cheaply as possible. Symlinks need admin rights or
    Developer Mode on Windows, so fall back to a hard link (same drive only), then to a copy.
    """
    try:
        os.symlink(src, dst)
    except OSError:
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)


def run_chunk(c0, c1, clicks=(), seed_mask=None, seed_at_end=False):
    """
    Run SAM2 on global frames [c0, c1).
    clicks: [{"frame", "points", "labels"}] or YOLO box prompts [{"frame", "box"}] inside the chunk (global frame ids).
    seed_mask: mask carried over from the neighbouring chunk, placed on the chunk's first frame
    (or last frame with seed_at_end=True, which then propagates backwards only).
    Returns {global frame idx: bool mask}.
    """
    load_predictor()
    with tempfile.TemporaryDirectory() as tmp:
        # SAM2 wants a folder of 00000.jpg, 00001.jpg, ...: link the chunk's frames into one
        for j, gi in enumerate(range(c0, c1)):
            link_or_copy((frames_dir / frame_names[gi]).resolve(), os.path.join(tmp, f"{j:05d}.jpg"))
        with torch.inference_mode():
            state = predictor.init_state(video_path=tmp, offload_video_to_cpu=True)
            for c in clicks:
                if "box" in c:
                    predictor.add_new_points_or_box(state, frame_idx=c["frame"] - c0, obj_id=1,
                                                    box=np.array(c["box"], dtype=np.float32))
                    continue
                if 1 not in c["labels"]:
                    # Only right-clicks: Jerry is not in this frame (SAM2 had slid onto something else)
                    predictor.add_new_mask(state, frame_idx=c["frame"] - c0, obj_id=1, mask=np.zeros((h, w), bool))
                    continue
                predictor.add_new_points_or_box(
                    state, frame_idx=c["frame"] - c0, obj_id=1,
                    points=np.array(c["points"], dtype=np.float32), labels=np.array(c["labels"], dtype=np.int32))
            if seed_mask is not None:
                predictor.add_new_mask(state, frame_idx=(c1 - c0 - 1) if seed_at_end else 0, obj_id=1,
                                       mask=seed_mask)
            result = {}
            # Forward from the earliest prompted frame, then backward from it
            for reverse in ((True,) if seed_at_end else (False, True)):
                for fidx, _, logits in predictor.propagate_in_video(state, reverse=reverse):
                    result[c0 + fidx] = (logits[0] > 0).cpu().numpy().squeeze()
            del state
    if device == "mps":
        torch.mps.empty_cache()
    return result


def track_shot(a, b, clicks):
    """Track one shot [a, b) using clicks on any number of its frames. Returns {global frame: mask}."""
    M = args.max_chunk
    by_frame = {c["frame"]: c for c in clicks}
    click_frames = sorted(by_frame)
    masks = {}
    # Forward, from the first clicked frame to the end of the shot. Each chunk gets the clicks that fall
    # inside it, plus the mask from the previous chunk's last frame (chunks overlap by one frame).
    s = click_frames[0]
    while True:
        e = min(b, s + M)
        inside = [by_frame[f] for f in click_frames if s <= f < e]
        seed = masks.get(s) if s not in by_frame else None
        if seed is not None and not seed.any():
            seed = None
        if not inside and seed is None:
            # Jerry was lost and nothing in this chunk says where he is: resume around the next click
            later = [f for f in click_frames if f >= e]
            if not later:
                break
            s = max(e - 1, later[0] - M // 2)
            continue
        masks.update(run_chunk(s, e, inside, seed))
        if e >= b:
            break
        s = e - 1
    # Backward, from the first clicked frame to the start of the shot (no clicks before it)
    lo = click_frames[0]
    while lo > a and masks.get(lo) is not None and masks[lo].any():
        n0 = max(a, lo + 1 - M)
        masks.update(run_chunk(n0, lo + 1, seed_mask=masks[lo], seed_at_end=True))
        lo = n0
    return masks


def shot_prompts(sid):
    """The clicks of a shot plus its YOLO box prompts (a click wins if both are on the same frame)."""
    clicks = prompts[str(sid)]["clicks"]
    taken = {c["frame"] for c in clicks}
    return clicks + [y for y in yolo_prompts.get(str(sid), []) if y["frame"] not in taken]


def save_masks(sid, arr):
    np.savez_compressed(masks_dir / f"shot_{sid:03d}.npz", masks=np.packbits(arr, axis=-1), width=w)


def track_and_save(sid):
    a, b = shot_ranges[sid]
    masks = track_shot(a, b, shot_prompts(sid))
    # Frames not reached (Jerry lost before a chunk boundary) stay empty
    arr = np.zeros((b - a, h, w), dtype=bool)
    for gi, m in masks.items():
        if a <= gi < b:
            arr[gi - a] = m
    save_masks(sid, arr)


for n_done, sid in enumerate(to_track, 1):
    a, b = shot_ranges[sid]
    n_yolo = len(shot_prompts(sid)) - len(prompts[str(sid)]["clicks"])
    print(f"[{n_done}/{len(to_track)}] shot {sid}: frames {a}-{b - 1}, clicks on {len(prompts[str(sid)]['clicks'])} "
          f"frame(s)" + (f", {n_yolo} YOLO box(es)" if n_yolo else ""))
    track_and_save(sid)


# ---------- 4b. Repair with YOLO (--yolo) ----------
# YOLO (yolo_jerry.py) gives a box per frame, independent of SAM2's memory. Where both disagree, the box is given
# to SAM2 as a prompt and the shot is tracked again; where SAM2 shows a mask on its own (no click, no box prompt in
# that stretch) and YOLO does not see Jerry there, the mask is dropped (SAM2 picked up something else).
def runs_of(frames, gap=2):
    """Sorted frame ids grouped into runs, allowing gaps of up to `gap` frames."""
    out = []
    for f in sorted(frames):
        if out and f - out[-1][-1] <= gap + 1:
            out[-1].append(f)
        else:
            out.append([f])
    return out


def yolo_disagreements(sid, masks, boxes):
    """
    New box prompts for shot sid: at the start of (and every --yolo-spacing frames in) each run of frames where
    a confident, confirmed YOLO box and the SAM2 mask disagree. Frames next to a click or a prompt are left alone.
    YOLO only corrects tracking that a click (or an earlier prompt) stands behind: the frame must lie in a stretch
    of mask that contains a click or prompt (SAM2 slid onto something else or grew too big there). Where there is
    no such mask, YOLO's false detections (motion streaks, the sofa, the MGM lion) would add a "Jerry" that is not
    there, so those detections are only returned as `unused`, to be checked by hand.
    """
    a, b = shot_ranges[sid]
    dets = jm.stable_detections(boxes, (a, b), args.yolo_conf)
    prompted = {c["frame"] for c in shot_prompts(sid)}
    near = {f + d for f in prompted for d in range(-2, 3)}
    visible = np.array([m.any() for m in masks])
    backed = np.zeros(b - a, dtype=bool)
    for k, e in jm.visible_runs(np.zeros(b - a, int), visible):
        if any(a + k <= f <= a + e for f in prompted):
            backed[k:e + 1] = True
    bad, unused = [], []
    for gi, (_, box) in sorted(dets.items()):
        if gi in near or jm.iou(jm.mask_box(masks[gi - a]), box) >= args.yolo_iou:
            continue
        (bad if backed[gi - a] else unused).append(gi)
    new = []
    for run in runs_of(bad):
        if len(run) < 2:
            continue
        for k in range(0, len(run), args.yolo_spacing):
            gi = max(run[k:k + 3], key=lambda f: dets[f][0])  # the most confident of the first frames
            new.append({"frame": int(gi), "box": [round(v, 1) for v in dets[gi][1]], "conf": round(dets[gi][0], 3)})
    return new, [(r[0], r[-1]) for r in runs_of(unused) if len(r) >= 2]


def drop_unconfirmed(sid, masks, boxes, agree=0.5):
    """Empty the masks of stretches without a click or prompt in which YOLO agrees on under `agree` of the frames.
    Returns the number of frames emptied."""
    a, b = shot_ranges[sid]
    visible = np.array([m.any() for m in masks])
    prompted = {c["frame"] for c in shot_prompts(sid)}
    dropped = 0
    for k, e in jm.visible_runs(np.zeros(b - a, int), visible):
        if any(a + k <= f <= a + e for f in prompted):
            continue
        hits = sum(any(cf >= 0.25 and jm.iou(jm.mask_box(masks[j]), box) >= args.yolo_iou
                       for cf, box in boxes.get(a + j, [])) for j in range(k, e + 1))
        if hits < agree * (e - k + 1):
            masks[k:e + 1] = False
            dropped += e - k + 1
    return dropped


if args.yolo:
    yolo_boxes = jm.read_yolo_boxes(out / "yolo_boxes.csv")
    if not yolo_boxes:
        raise SystemExit(f"--yolo: no detections in {out / 'yolo_boxes.csv'}; run yolo_jerry.py detect first")
    clicked_shots = [sid for sid in sorted(selected) if prompts.get(str(sid))]
    for rnd in range(1, args.yolo_rounds + 1):
        changed = []
        for sid in clicked_shots:
            masks = jm.shot_masks(out, sid)
            if masks is None:
                continue
            new, unused = yolo_disagreements(sid, masks, yolo_boxes)
            if unused and rnd == 1:
                print(f"  shot {sid}: YOLO also sees 'Jerry' where the tracking has none, at frames {unused} (not "
                      "used; check with --redo if he is really there)")
            if new:
                # The old mask goes first: if the run stops during the re-tracking, the next run tracks the shot
                # (with the saved prompts) instead of keeping a mask that does not match them
                (masks_dir / f"shot_{sid:03d}.npz").unlink()
                yolo_prompts.setdefault(str(sid), []).extend(new)
                save_json(yolo_prompts_path, yolo_prompts)
                print(f"  YOLO round {rnd}: shot {sid}: {len(new)} box prompt(s) at frames "
                      f"{[c['frame'] for c in new]}, re-tracking ...")
                track_and_save(sid)
                masks = jm.shot_masks(out, sid)
            dropped = drop_unconfirmed(sid, masks, yolo_boxes)
            if dropped:
                save_masks(sid, masks)
                print(f"  YOLO round {rnd}: shot {sid}: dropped {dropped} frame(s) of mask that YOLO does not confirm")
            if new or dropped:
                changed.append(sid)
        print(f"YOLO round {rnd}: {len(changed)} shot(s) changed {changed}")
        if not changed:
            break
    # Skipped shots are left as they are (your decision); list the ones where YOLO is sure it sees Jerry
    hints = []
    for sid in sorted(selected):
        if prompts.get(str(sid), "") is None:
            n = len(jm.stable_detections(yolo_boxes, shot_ranges[sid], args.yolo_conf))
            if n >= 4:
                hints.append(f"{sid} ({n} frames)")
    if hints:
        print("YOLO sees Jerry in these skipped shots (check them with --redo <ids>): " + ", ".join(hints))

# ---------- 5. Render video + CSV ----------
def render(shot_ids, video_path, csv_path):
    """Write the given shots (in order) as one H.264 video plus a per-frame CSV. Returns (visible, total) frames."""
    ff = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
         "-r", str(args.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
         str(video_path)],
        stdin=subprocess.PIPE,
    )
    n_visible = n_total = 0
    with open(csv_path, "w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["frame", "time_s", "shot", "visible", "x1", "y1", "x2", "y2", "cx", "cy", "area"])
        for sid in shot_ids:
            a, b = shot_ranges[sid]
            mpath = masks_dir / f"shot_{sid:03d}.npz"
            shot_masks = None
            if mpath.exists():
                d = np.load(mpath)
                shot_masks = np.unpackbits(d["masks"], axis=-1, count=int(d["width"])).astype(bool)
            for gi in range(a, b):
                frame = cv2.imread(str(frames_dir / frame_names[gi]))
                m = shot_masks[gi - a] if shot_masks is not None else None
                t = round(offset + gi / args.fps, 3)
                if m is not None and m.any():
                    overlay = frame.copy(); overlay[m] = (255, 144, 30)
                    frame = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)
                    ys, xs = np.nonzero(m)
                    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, "Jerry", (x1, max(y1 - 5, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    cw.writerow([gi, t, sid, 1, x1, y1, x2, y2, (x1 + x2) / 2, (y1 + y2) / 2, int(m.sum())])
                    n_visible += 1
                else:
                    cw.writerow([gi, t, sid, 0, "", "", "", "", "", "", 0])
                cv2.putText(frame, f"shot {sid}  t={t:.1f}s", (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 255), 1)
                ff.stdin.write(frame.tobytes())
                n_total += 1
    ff.stdin.close()
    assert ff.wait() == 0, "ffmpeg encoding failed"
    return n_visible, n_total


print("Rendering ...")
if args.shots:
    shots_out = out / "shots"
    shots_out.mkdir(exist_ok=True)
    for sid in sorted(selected):
        state = ("skipped" if prompts.get(str(sid), "") is None else
                 "not annotated" if str(sid) not in prompts else
                 "not tracked" if not (masks_dir / f"shot_{sid:03d}.npz").exists() else "tracked")
        vis, tot = render([sid], shots_out / f"shot_{sid:03d}.mp4", shots_out / f"shot_{sid:03d}.csv")
        print(f"  shot {sid} ({state}): Jerry visible in {vis}/{tot} frames -> {shots_out / f'shot_{sid:03d}.mp4'}")
    print("Full video not re-rendered (--shots); run without --shots to update jerry_full.mp4")
else:
    vis, tot = render(range(len(shot_ranges)), out / "jerry_full.mp4", out / "jerry_full.csv")
    print(f"Done! Jerry visible in {vis}/{tot} frames")
    print(f"Output: {out / 'jerry_full.mp4'}, {out / 'jerry_full.csv'}")
