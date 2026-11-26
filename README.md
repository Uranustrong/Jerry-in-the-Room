# Jerry in the Room

Robotics final project. This repo currently contains the **Jerry tracking** part:
segmenting and tracking Jerry in a Tom and Jerry clip with [SAM 2](https://github.com/facebookresearch/sam2).

## Layout

```
.
├── proposal.tex              # project proposal (build with latexmk -xelatex)
├── tracking/
│   ├── track_jerry.py        # interactive SAM2 video tracking of Jerry
│   └── check_sam2.py         # sanity check that SAM2 + checkpoint load
├── sam2/                     # git submodule: facebookresearch/sam2 (pinned commit)
├── data/                     # not tracked: put tomAndJerry.mp4 here
└── outputs/                  # not tracked: tracking results
```

## Setup

```bash
# 1. Clone with the SAM2 submodule
git clone --recursive https://github.com/Uranustrong/Jerry-in-the-Room.git
cd Jerry-in-the-Room
# (already cloned without --recursive?  git submodule update --init)

# 2. Environment
conda create -n roboticsFinal python=3.11 -y
conda activate roboticsFinal
pip install torch torchvision          # see pytorch.org for your platform
pip install -e sam2
pip install opencv-python matplotlib

# 3. SAM2 checkpoints (~1.5 GB, not tracked)
cd sam2/checkpoints && ./download_ckpts.sh && cd ../..

# 4. Video (not tracked): copy tomAndJerry.mp4 into data/
mkdir -p data && cp /path/to/tomAndJerry.mp4 data/

# 5. Check the install
python tracking/check_sam2.py
```

`ffmpeg` must be on your `PATH` (`brew install ffmpeg` on macOS).

## Tracking Jerry

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python tracking/track_jerry.py --start 00:00:30 --duration 10 --fps 8
```

1. A window opens on the clip. Browse with ← / → (↓ / ↑ jumps 10 frames) to a frame where Jerry is clearly visible.
2. Left-click on Jerry, right-click on background/Tom to exclude it, Backspace to clear, Enter to confirm.
3. Check the mask preview, close it, and SAM2 tracks Jerry through the clip.

Outputs in `outputs/jerry_out/`:

- `jerry_tracked.mp4`: clip with Jerry's mask and bounding box (H.264)
- `jerry_bbox.csv`: per-frame `frame, visible, x1, y1, x2, y2, cx, cy`

### Whole video (per shot)

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python tracking/track_full.py
```

`track_full.py` splits the video into shots with ffmpeg scene detection and opens the click window once
per shot. Click Jerry, or press Enter with no points to skip a shot he isn't in. You can mark several
frames of the same shot (browse with ← / →); clicks on every marked frame are kept and all are given to
SAM2, which helps when Jerry changes shape or gets partly hidden. After all shots are
annotated, SAM2 tracks each shot separately; long shots are processed in chunks of `--max-chunk` frames
so memory stays bounded. Outputs in `outputs/full/`:

- `jerry_full.mp4`: the full video (at `--fps`, default 8) with Jerry's mask, box, shot id and timestamp
- `jerry_full.csv`: per-frame `frame, time_s, shot, visible, x1, y1, x2, y2, cx, cy, area`

Every stage is cached (`shots.json`, `prompts.json`, `masks/`), so an interrupted run resumes where it
stopped. Press Esc (or close the window) to stop annotating; the shots answered so far are kept.

Saved clicks are matched to shots by their time in the original video, so they are reused even after
changing `--fps`, `--start` / `--end` or `--scene-threshold`, and `--import-clicks outputs/other_run`
reuses clicks from another output folder of the same video.

- `--shots 3 5`: work on these shots only (annotate if needed, track, then render each one to
  `outputs/full/shots/shot_XXX.mp4` + `.csv`); the full video is left as it is.
  `--shots 3 --redo 3` re-clicks one shot and shows its new result.
- `--redo 3 7`: re-click and re-track specific shots (only these shots are asked; other unanswered
  shots wait for a run without `--redo`). The window opens with the shot's existing marks drawn
  (`[` / `]` jump between marked frames); add to them, clear a frame with Backspace, or press Enter to
  keep them. A shot is re-tracked only if its marks changed, and Esc keeps the old answer.
- `--redo-skipped`: re-click every shot currently marked as skip
- `--no-annotate`: open no click windows; track and render only what is annotated so far

Notes:

- SAM2 loads every frame into memory; keep clips ≤ 20 s and use `--fps` to subsample.
- You don't need to mark every frame: a few frames per shot (where Jerry's look changes) is enough.
  `track_full.py` lets each frame use only the 4 closest marked frames (`--max-cond-frames`); with
  SAM2's default of "all marked frames", tracking slows down sharply as marks pile up.
- Tracking can lose Jerry at scene cuts; run one shot at a time.
- On Apple Silicon (MPS), the tiny model runs at roughly 1.3–1.5 s per frame.
- Other options: `--model small|base_plus|large`, `--prompt-frame N`, `--video`, `--out`, `--ckpt-dir`.

## Task 2: Jerry's movement on the stage

These scripts only read the tracking output (`outputs/full/`) and never change it. Each turns Jerry's movement
into a path on a 3 m wide x 2 m deep stage; a simulated Scout Mini (skid steer: drives forwards/backwards and turns in
place; 1 m/s, 1 m/s², 2 rad/s by default) drives every path, and all variants are scored the same way.
Masks that look like Tom or an object instead of Jerry (wrong colour, sudden jumps) are ignored by v2–v5.
While Jerry stands (almost) still, e.g. talking or gesturing, v2–v5 keep the robot still: his sideways position
comes from his lower body (steady while he waves his arms), standing phases are detected from his net
displacement, and small speeds are removed with a soft deadband (`--still-stop`, `--still-start`, `--deadband`,
`--anchor centroid` for the old behaviour).

| Script | Idea |
|---|---|
| `floor_path.py` | original reconstruction in "Jerry sizes" (no stage, no robot) |
| `floor_path_v1_rdp.py` | `floor_path.py` placed on the stage shot by shot (baseline) |
| `floor_path_v2_kalman.py` | Kalman smoother instead of simplification, placed shot by shot |
| `floor_path_v3_motion.py` | copies Jerry's velocity instead of his position (no jumps at cuts), drifts back to the centre when idle |
| `floor_path_v4_keyframes.py` | key poses at Jerry's starts/stops/turns, one smooth curve through them (calmest) |
| `floor_path_v5_washout.py` | motion copy with a washout filter as used by motion simulators (best match in our tests) |

```bash
python tracking/compare_floor_paths.py --start 340 --end 400   # all variants on one minute of the clip
python tracking/floor_path_v5_washout.py --start 340 --end 400 # a single variant, with its own video
```

Outputs go to `outputs/full/floor_variants/`: `comparison_world.md` (score table), `comparison_world.mp4`
(clip next to every variant's simulated robot) and per variant `path_world.csv` (reference and robot pose per
frame), `robot_world.csv` (robot trajectory at 25 Hz), `scores_world.json` and `floor_world.mp4`.
`--mode screen` ignores camera motion; `--v-max`, `--a-max`, `--stage-width`, `--stage-depth` etc. change the robot and the stage;
`--no-slip-filter` uses every mask. The first run computes features and caches them (a few minutes).
