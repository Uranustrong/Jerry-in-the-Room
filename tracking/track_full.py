"""
Track Jerry through the whole video with SAM2, one shot at a time.

Why per shot: SAM2 loads every frame of a clip into memory and tends to lose the
target at scene cuts, so the video is split at cuts and each shot is tracked on its own.

Pipeline (each stage is cached in --out, so re-running resumes where it stopped):
  1. Extract frames      ffmpeg, downsampled to --fps            -> frames/
  2. Detect shots        ffmpeg scene detection on those frames  -> shots.json
  3. Annotate            one click window per shot; click Jerry,
                         or press Enter with no points to skip   -> prompts.json
  4. Track               SAM2 per shot; long shots are processed in
                         chunks of --max-chunk frames, each chunk
                         seeded with the mask from the previous one -> masks/shot_XXX.npz
  5. Render              full-length H.264 video + per-frame CSV  -> jerry_full.mp4, jerry_full.csv

Usage (from the project root):
  PYTORCH_ENABLE_MPS_FALLBACK=1 python tracking/track_full.py
  # quick test on part of the video:
  PYTORCH_ENABLE_MPS_FALLBACK=1 python tracking/track_full.py --start 00:00:30 --end 00:02:00 --out outputs/full_test
  # re-click specific shots (their tracking is redone too):
  PYTORCH_ENABLE_MPS_FALLBACK=1 python tracking/track_full.py --redo 3 7

Controls in the click window:
  Left / Right arrow : previous / next frame within the shot
  Down / Up arrow    : jump 10 frames back / forward
  Left click         : mark Jerry
  Right click        : mark background / Tom
  Backspace          : clear points on the current frame
  Enter              : confirm (no points anywhere in the shot = Jerry not in this shot, skip)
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

ROOT = Path(__file__).resolve().parent.parent

p = argparse.ArgumentParser()
p.add_argument("--video", default=str(ROOT / "data" / "tomAndJerry.mp4"))
p.add_argument("--start", default=None, help="optional start time (hh:mm:ss) to process only part of the video")
p.add_argument("--end", default=None, help="optional end time (hh:mm:ss)")
p.add_argument("--fps", type=float, default=8, help="processing fps (lower = faster, less memory)")
p.add_argument("--scene-threshold", type=float, default=0.3, help="ffmpeg scene score above which a cut is detected")
p.add_argument("--max-chunk", type=int, default=160, help="max frames SAM2 loads at once (memory bound)")
p.add_argument("--model", default="tiny", choices=["tiny", "small", "base_plus", "large"])
p.add_argument("--ckpt-dir", default=str(ROOT / "sam2" / "checkpoints"))
p.add_argument("--out", default=str(ROOT / "outputs" / "full"))
p.add_argument("--redo", type=int, nargs="*", default=[], help="shot ids to re-annotate and re-track")
args = p.parse_args()

out = Path(args.out)
frames_dir = out / "frames"
masks_dir = out / "masks"
shots_path = out / "shots.json"
prompts_path = out / "prompts.json"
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


# ---------- 1. Extract frames ----------
# The extraction settings are stored in meta.json; if they change, everything is rebuilt.
meta = {"video": os.path.abspath(args.video), "start": args.start, "end": args.end, "fps": args.fps}
if load_json(meta_path, None) != meta or not frames_dir.exists():
    print("Extracting frames ...")
    for path in (frames_dir, masks_dir):
        shutil.rmtree(path, ignore_errors=True)
        path.mkdir(parents=True)
    for path in (shots_path, prompts_path):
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
shot_ranges = shots["shots"]
print(f"{len(shot_ranges)} shots")

# ---------- 3. Annotate (one click window per shot) ----------
prompts = load_json(prompts_path, {})  # shot id (str) -> {"frame": global idx, "points": [...], "labels": [...]} or None (skip)
for sid in args.redo:
    prompts.pop(str(sid), None)
    (masks_dir / f"shot_{sid:03d}.npz").unlink(missing_ok=True)


def annotate_shot(sid, a, b):
    """Show the click window for frames [a, b). Returns a prompt dict, or None if skipped."""
    sel = {"idx": a, "pts": {}, "last": None}
    fig, ax = plt.subplots(figsize=(10, 6))

    def cur_pts():
        return sel["pts"].setdefault(sel["idx"], ([], []))

    def redraw():
        ax.clear()
        ax.imshow(load_rgb(sel["idx"]))
        points, labels = cur_pts()
        for (x, y), lab in zip(points, labels):
            ax.scatter(x, y, c="lime" if lab else "red", marker="*", s=200, edgecolors="white")
        ax.set_title(
            f"Shot {sid}/{len(shot_ranges) - 1}   frame {sel['idx'] - a}/{b - a - 1}   "
            f"t={sel['idx'] / args.fps:.1f}s   ({len(points)} pts)\n"
            "Left: Jerry  Right: background/Tom  <-/->: browse  Backspace: clear  "
            "Enter: done (no points = skip shot)"
        )
        fig.canvas.draw_idle()

    def on_click(e):
        tb_mode = getattr(fig.canvas.toolbar, "mode", "")  # zoom/pan active -> ignore the click
        if e.inaxes != ax or e.button not in (1, 3) or tb_mode:
            return
        points, labels = cur_pts()
        points.append([float(e.xdata), float(e.ydata)])
        labels.append(1 if e.button == 1 else 0)
        sel["last"] = sel["idx"]
        redraw()

    def on_key(e):
        step = {"left": -1, "right": 1, "down": -10, "up": 10}.get(e.key)
        if step is not None:
            sel["idx"] = min(max(sel["idx"] + step, a), b - 1)
            redraw()
        elif e.key in ("backspace", "delete"):
            sel["pts"][sel["idx"]] = ([], [])
            redraw()
        elif e.key in ("enter", "return"):
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    redraw()
    plt.show()

    # Prefer the frame shown when Enter was pressed; fall back to the last frame clicked on
    idx = sel["idx"] if cur_pts()[0] else sel["last"]
    if idx is None or not sel["pts"][idx][0]:
        return None
    points, labels = sel["pts"][idx]
    return {"frame": idx, "points": points, "labels": labels}


todo = [sid for sid in range(len(shot_ranges)) if str(sid) not in prompts]
if todo:
    print(f"Annotating {len(todo)} shots (progress is saved after each shot)")
for sid in todo:
    a, b = shot_ranges[sid]
    prompts[str(sid)] = annotate_shot(sid, a, b)
    save_json(prompts_path, prompts)
    status = "skipped" if prompts[str(sid)] is None else f"prompt on frame {prompts[str(sid)]['frame']}"
    print(f"  shot {sid}: frames {a}-{b - 1}, {status}")

# ---------- 4. Track each shot with SAM2 ----------
to_track = [sid for sid in range(len(shot_ranges))
            if prompts.get(str(sid)) and not (masks_dir / f"shot_{sid:03d}.npz").exists()]
if to_track:
    from sam2.build_sam import build_sam2_video_predictor

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {"tiny": "t", "small": "s", "base_plus": "b+", "large": "l"}[args.model]
    predictor = build_sam2_video_predictor(
        f"configs/sam2.1/sam2.1_hiera_{cfg}.yaml",
        os.path.join(args.ckpt_dir, f"sam2.1_hiera_{args.model}.pt"),
        device=device,
    )
    total = sum(shot_ranges[s][1] - shot_ranges[s][0] for s in to_track)
    print(f"Tracking {len(to_track)} shots ({total} frames) on {device}")


def run_chunk(c0, c1, seed_frame, seed, reverse_only=False):
    """
    Run SAM2 on global frames [c0, c1). `seed` is either ("points", points, labels)
    or ("mask", bool array), applied at global frame `seed_frame`.
    Returns {global frame idx: bool mask}.
    """
    with tempfile.TemporaryDirectory() as tmp:
        # SAM2 wants a folder of 00000.jpg, 00001.jpg, ...: link the chunk's frames into one
        for j, gi in enumerate(range(c0, c1)):
            os.symlink((frames_dir / frame_names[gi]).resolve(), os.path.join(tmp, f"{j:05d}.jpg"))
        with torch.inference_mode():
            state = predictor.init_state(video_path=tmp, offload_video_to_cpu=True)
            local = seed_frame - c0
            if seed[0] == "points":
                predictor.add_new_points_or_box(
                    state, frame_idx=local, obj_id=1,
                    points=np.array(seed[1], dtype=np.float32), labels=np.array(seed[2], dtype=np.int32))
            else:
                predictor.add_new_mask(state, frame_idx=local, obj_id=1, mask=seed[1])
            result = {}
            directions = (True,) if reverse_only else (False, True)
            for reverse in directions:
                for fidx, _, logits in predictor.propagate_in_video(state, reverse=reverse):
                    result[c0 + fidx] = (logits[0] > 0).cpu().numpy().squeeze()
            del state
    if device == "mps":
        torch.mps.empty_cache()
    return result


for n_done, sid in enumerate(to_track, 1):
    a, b = shot_ranges[sid]
    pr = prompts[str(sid)]
    print(f"[{n_done}/{len(to_track)}] shot {sid}: frames {a}-{b - 1}")
    masks = {}
    # Chunk containing the click, centred on it where possible
    c0 = max(a, min(pr["frame"] - args.max_chunk // 2, b - args.max_chunk))
    c1 = min(b, c0 + args.max_chunk)
    masks.update(run_chunk(c0, c1, pr["frame"], ("points", pr["points"], pr["labels"])))
    # Extend forward: each new chunk starts on the previous chunk's last frame, seeded with its mask
    lo, hi = c0, c1
    while hi < b and masks[hi - 1].any():
        n0, n1 = hi - 1, min(b, hi - 1 + args.max_chunk)
        masks.update(run_chunk(n0, n1, n0, ("mask", masks[n0])))
        hi = n1
    # Extend backward the same way, propagating in reverse from the chunk's last frame
    while lo > a and masks[lo].any():
        n1, n0 = lo + 1, max(a, lo + 1 - args.max_chunk)
        masks.update(run_chunk(n0, n1, lo, ("mask", masks[lo]), reverse_only=True))
        lo = n0
    # Frames not reached (Jerry lost before a chunk boundary) stay empty
    arr = np.zeros((b - a, h, w), dtype=bool)
    for gi, m in masks.items():
        if a <= gi < b:
            arr[gi - a] = m
    np.savez_compressed(masks_dir / f"shot_{sid:03d}.npz", masks=np.packbits(arr, axis=-1), width=w)

# ---------- 5. Render full-length video + CSV ----------
print("Rendering ...")
video_path = out / "jerry_full.mp4"
ff = subprocess.Popen(
    ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
     "-r", str(args.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
     str(video_path)],
    stdin=subprocess.PIPE,
)
# Timestamps in the CSV are relative to the original video ("hh:mm:ss", "mm:ss" or seconds)
offset = sum(float(v) * 60 ** i for i, v in enumerate(reversed(args.start.split(":")))) if args.start else 0.0
n_visible = 0
with open(out / "jerry_full.csv", "w", newline="") as f:
    cw = csv.writer(f)
    cw.writerow(["frame", "time_s", "shot", "visible", "x1", "y1", "x2", "y2", "cx", "cy", "area"])
    for sid, (a, b) in enumerate(shot_ranges):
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
            cv2.putText(frame, f"shot {sid}  t={t:.1f}s", (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            ff.stdin.write(frame.tobytes())
ff.stdin.close()
assert ff.wait() == 0, "ffmpeg encoding failed"
print(f"Done! Jerry visible in {n_visible}/{n_frames} frames")
print(f"Output: {video_path}, {out / 'jerry_full.csv'}")
