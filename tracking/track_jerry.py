"""
Track Jerry in tomAndJerry.mp4 with the SAM2 video predictor.

Pipeline:
  1. Extract a short clip from the mp4 as JPEG frames with ffmpeg
     (SAM2 loads every frame into memory, so the full 7.6-minute video is too large).
  2. Browse the clip and pick a frame where Jerry is clearly visible, then click him:
     left click = Jerry (positive), right click = not Jerry (negative), Enter = done.
  3. SAM2 propagates the mask forward and backward through the clip.
  4. Save a video with the mask overlaid, plus Jerry's bounding box per frame (CSV).

Usage (from any directory; paths default to the project layout):
  conda activate roboticsFinal
  PYTORCH_ENABLE_MPS_FALLBACK=1 python tracking/track_jerry.py --start 00:00:30 --duration 10 --fps 8

Controls in the click window:
  Left / Right arrow : previous / next frame
  Down / Up arrow    : jump 10 frames back / forward
  Left click         : mark Jerry
  Right click        : mark background / Tom
  Backspace          : clear points on the current frame
  Enter              : confirm and start tracking
"""
import argparse
import csv
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from sam2.build_sam import build_sam2_video_predictor

# Project root = parent of tracking/
ROOT = Path(__file__).resolve().parent.parent

p = argparse.ArgumentParser()
p.add_argument("--video", default=str(ROOT / "data" / "tomAndJerry.mp4"))
p.add_argument("--start", default="00:00:30", help="clip start time (hh:mm:ss); Jerry first appears around 0:30")
p.add_argument("--duration", type=float, default=10, help="clip length in seconds, keep <= 20")
p.add_argument("--fps", type=float, default=None, help="downsample fps (e.g. 8) to save memory and time")
p.add_argument("--prompt-frame", type=int, default=0, help="frame shown first in the click window")
p.add_argument("--model", default="tiny", choices=["tiny", "small", "base_plus", "large"])
p.add_argument("--out", default=str(ROOT / "outputs" / "jerry_out"))
p.add_argument("--ckpt-dir", default=str(ROOT / "sam2" / "checkpoints"), help="directory with SAM2 .pt checkpoints")
args = p.parse_args()

start_time = datetime.now()
print(f"Start: {start_time:%H:%M:%S}")


def fmt_duration(seconds):
    m, s = divmod(round(seconds), 60)
    return f"{m}m {s:02d}s"


# Free the arrow keys and backspace from matplotlib's default navigation shortcuts
for k in ("keymap.back", "keymap.forward"):
    plt.rcParams[k] = [x for x in plt.rcParams[k] if x not in ("left", "right", "backspace")]

# ---------- 1. Extract frames ----------
frames_dir = os.path.join(args.out, "frames")
os.makedirs(frames_dir, exist_ok=True)
for f in os.listdir(frames_dir):
    os.remove(os.path.join(frames_dir, f))
cmd = ["ffmpeg", "-loglevel", "error", "-ss", args.start, "-t", str(args.duration), "-i", args.video]
if args.fps:
    cmd += ["-vf", f"fps={args.fps}"]
cmd += ["-q:v", "2", "-start_number", "0", os.path.join(frames_dir, "%05d.jpg")]
subprocess.run(cmd, check=True)
frame_names = sorted(f for f in os.listdir(frames_dir) if f.endswith(".jpg"))
n_frames = len(frame_names)
assert n_frames > 0, "No frames extracted; check --start and --duration"
print(f"Extracted {n_frames} frames -> {frames_dir}")


def load_rgb(i):
    return cv2.cvtColor(cv2.imread(os.path.join(frames_dir, frame_names[i])), cv2.COLOR_BGR2RGB)


# ---------- 2. Pick a frame and click Jerry (before loading the model) ----------
# Points are stored per frame, so browsing to another frame does not erase them.
sel = {"idx": min(max(args.prompt_frame, 0), n_frames - 1), "pts": {}, "last": None}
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
        f"Frame {sel['idx']}/{n_frames - 1} ({len(points)} pts)   <- / -> browse (up/down: 10)\n"
        "Left click: Jerry   Right click: background/Tom   Backspace: clear   Enter: done"
    )
    fig.canvas.draw_idle()


def on_click(e):
    tb_mode = getattr(fig.canvas.toolbar, "mode", "")  # zoom/pan active -> ignore the click
    if e.inaxes != ax or e.button not in (1, 3) or tb_mode:
        print(f"[click ignored] button={e.button} inaxes={e.inaxes is ax} toolbar={tb_mode!r}")
        return
    points, labels = cur_pts()
    points.append([e.xdata, e.ydata])
    labels.append(1 if e.button == 1 else 0)
    sel["last"] = sel["idx"]
    print(f"[click] frame {sel['idx']}: ({e.xdata:.0f}, {e.ydata:.0f}) label={labels[-1]}")
    redraw()


def on_key(e):
    print(f"[key] {e.key!r}")
    step = {"left": -1, "right": 1, "down": -10, "up": 10}.get(e.key)
    if step is not None:
        sel["idx"] = min(max(sel["idx"] + step, 0), n_frames - 1)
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

# Use the current frame if it has points; otherwise fall back to the last frame you clicked on.
if not cur_pts()[0] and sel["last"] is not None and sel["pts"][sel["last"]][0]:
    print(f"Current frame {sel['idx']} has no points; using frame {sel['last']} instead")
    sel["idx"] = sel["last"]
prompt_idx = sel["idx"]
points, labels = cur_pts()
if not points:
    raise SystemExit("No points were clicked. Click on Jerry, then press Enter to start tracking.")
print(f"Prompt frame: {prompt_idx}, points: {len(points)}")

# ---------- 3. Load the model ----------
device = "mps" if torch.backends.mps.is_available() else "cpu"
cfg = {"tiny": "t", "small": "s", "base_plus": "b+", "large": "l"}[args.model]
predictor = build_sam2_video_predictor(
    f"configs/sam2.1/sam2.1_hiera_{cfg}.yaml",
    os.path.join(args.ckpt_dir, f"sam2.1_hiera_{args.model}.pt"),
    device=device,
)
print("device:", device)

with torch.inference_mode():
    state = predictor.init_state(
        video_path=frames_dir,
        offload_video_to_cpu=True,  # keep frames on CPU to save GPU / unified memory
        offload_state_to_cpu=False,
    )

    _, _, mask_logits = predictor.add_new_points_or_box(
        inference_state=state,
        frame_idx=prompt_idx,
        obj_id=1,
        points=np.array(points, dtype=np.float32),
        labels=np.array(labels, dtype=np.int32),
    )

    # Preview the mask on the prompt frame so you can check it before tracking
    img = load_rgb(prompt_idx)
    m = (mask_logits[0] > 0).cpu().numpy().squeeze()
    plt.figure(figsize=(10, 6)); plt.imshow(img); plt.imshow(m, alpha=0.5, cmap="Blues")
    plt.title("Mask on prompt frame (close window to start tracking)"); plt.show()

    # ---------- 4. Propagate forward, then backward to cover frames before the prompt ----------
    masks = {}
    track_start = time.time()
    for reverse in (False, True):
        if reverse and prompt_idx == 0:
            break
        for fidx, obj_ids, logits in predictor.propagate_in_video(state, reverse=reverse):
            masks[fidx] = (logits[0] > 0).cpu().numpy().squeeze()
            print(f"\rPropagating frame {fidx}", end="")
    print()
    track_seconds = time.time() - track_start

# ---------- 5. Write the overlay video and bounding boxes ----------
h, w = img.shape[:2]
fps = args.fps or 24000 / 1001
# OpenCV can only write MPEG-4 Part 2 ("mp4v"), which VSCode/QuickTime cannot play,
# so write a temporary file first and re-encode it to H.264 with ffmpeg afterwards.
tmp_path = os.path.join(args.out, "_tmp_mp4v.mp4")
out_path = os.path.join(args.out, "jerry_tracked.mp4")
writer = cv2.VideoWriter(tmp_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
with open(os.path.join(args.out, "jerry_bbox.csv"), "w", newline="") as f:
    cw = csv.writer(f); cw.writerow(["frame", "visible", "x1", "y1", "x2", "y2", "cx", "cy"])
    for i, name in enumerate(frame_names):
        frame = cv2.imread(os.path.join(frames_dir, name))
        m = masks.get(i)
        if m is not None and m.any():
            overlay = frame.copy(); overlay[m] = (255, 144, 30)
            frame = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)
            ys, xs = np.nonzero(m)
            x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, "Jerry", (x1, max(y1 - 5, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cw.writerow([i, 1, x1, y1, x2, y2, (x1 + x2) / 2, (y1 + y2) / 2])
        else:
            cw.writerow([i, 0, "", "", "", "", "", ""])
        writer.write(frame)
writer.release()
subprocess.run(
    ["ffmpeg", "-loglevel", "error", "-y", "-i", tmp_path, "-c:v", "libx264",
     "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_path],
    check=True,
)
os.remove(tmp_path)
print(f"Done! Output: {args.out}/jerry_tracked.mp4, {args.out}/jerry_bbox.csv")

end_time = datetime.now()
print(f"Start: {start_time:%H:%M:%S}")
print(f"End:   {end_time:%H:%M:%S}")
print(f"Total: {fmt_duration((end_time - start_time).total_seconds())} "
      f"(SAM2 tracking: {fmt_duration(track_seconds)} for {n_frames} frames, "
      f"{track_seconds / n_frames:.1f} s/frame)")
