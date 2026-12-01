# Jerry in the Room

Robotics final project: a Scout Mini performs Jerry's movement from a Tom and Jerry clip on a stage.
- **Task 1:** track Jerry in the clip with [SAM 2](https://github.com/facebookresearch/sam2).
- **Task 2:** turn his movement into a path a Scout Mini can drive on the stage.
- **Task 3:** let the robot face the way Jerry runs, and detect events in his movement (startle, sneaking,
  gesturing) that change how the robot moves.

## Layout

```
.
├── proposal.tex                  # project proposal (build with latexmk -xelatex)
├── tracking/
│   ├── track_jerry.py            # Task 1: SAM2 tracking of one short clip
│   ├── track_full.py             # Task 1: SAM2 tracking of a whole video, shot by shot
│   ├── check_sam2.py             # sanity check that SAM2 + checkpoint load
│   ├── floor_path_center.py      # Task 2: robot path, back to the centre between scenes
│   ├── floor_path_planned.py     # Task 2: robot path, planned starting points between scenes
│   ├── compare_floor_paths.py    # Task 2: run both, score tables + comparison video
│   ├── floor_common.py           # Task 2: shared code (measurement, scoring, video)
│   ├── floor_robot.py            # Task 2: shared code (planning, robot trajectory, execution check)
│   ├── robot_events.py           # Task 3: event detection and robot motions
│   ├── robot_facing.py           # Task 3: facing layer (turning around to drive nose first)
│   ├── compare_events.py         # Task 3: run with / without Task 3, report + comparison video
│   └── scout_follower.py         # Task 2: trajectory follower (execution check; reference for the robot side)
├── sam2/                         # git submodule: facebookresearch/sam2 (pinned commit)
├── data/                         # not tracked: put tomAndJerry.mp4 here
└── outputs/                      # not tracked: tracking results and robot paths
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
- The video is matched by file name only, so an output folder made on another computer keeps its frames and clicks.

### Repairing the tracking with YOLO

SAM2 follows Jerry from frame to frame, so once it loses him (fast motion, Jerry leaving and coming back) it stays
wrong or grabs something else. A YOLO detector looks at every frame on its own and gives SAM2 a fresh box there.
No YOLO model knows Jerry, so it is trained on this video, with the SAM2 masks as labels:

All steps from the saved clicks in one go (best on a GPU, e.g. Google Colab; about 30-40 min there):

```bash
pip install ultralytics
python tracking/run_task1.py --fresh              # SAM2 -> YOLO detect -> repair -> outputs/yolo/quality.md
python tracking/run_task1.py --fresh --retrain    # also retrain YOLO on the new SAM2 masks
```

The trained YOLO model is in the repo (`models/jerry_yolo.pt`, 5 MB), so nobody has to retrain it; retraining is
worth it only after many new clicks (its labels, the SAM2 masks, are then better).

The same steps one by one:

```bash
python tracking/track_full.py --no-annotate
python tracking/yolo_jerry.py dataset   # labels from the SAM2 masks -> outputs/yolo/dataset/
python tracking/yolo_jerry.py train     # -> models/jerry_yolo.pt (GPU: ~15 min; CPU: many hours)
python tracking/yolo_jerry.py detect    # -> outputs/full/yolo_boxes.csv
python tracking/track_full.py --no-annotate --yolo
python tracking/tracking_quality.py outputs/yolo/sam2_only/jerry_full.csv outputs/full/jerry_full.csv --names sam2 yolo
```

- `dataset` leaves out frames that look wrong: glitches (jumps, size jumps, flicker) and their neighbours, masks in
  pieces, and stretches without a click (after Jerry was gone, SAM2 sometimes picks up something else, e.g. a
  lamp). Frames of skipped shots are the negatives ("no Jerry"). Shots 10, 13, 22, 29, 36, 44 are kept out of
  training to check the detector on unseen shots.
- `--yolo` compares each clicked shot with the detections, and YOLO only corrects, it never adds a Jerry:
  - inside a stretch of mask that contains a click, where a confident YOLO box (conf >= `--yolo-conf`, confirmed
    by a neighbouring frame) and the mask disagree (SAM2 slid onto something else or grew too big), the box becomes
    a SAM2 prompt and the shot is tracked again (up to `--yolo-rounds` times)
  - mask stretches without a click or prompt that YOLO does not confirm are dropped (SAM2 picked up a lamp, Tom, ...)
  - YOLO detections where the tracking has no Jerry are only listed (its false detections there were motion streaks,
    the sofa and the MGM lion), as are skipped shots where YOLO sees Jerry; check them with `--redo`
  Your clicks always win. The box prompts are saved in `yolo_prompts.json`.
- SAM2 is slow on a CPU (about 8 s per frame); the repair is faster on a GPU (e.g. Google Colab).
- Result on this video (`tracking_quality.py`): glitch frames 294 -> 194, flicker 34 -> 3, about 150 frames of wrong
  masks removed (lamp, table leg, Tom, smoke, sofa), shots 20 and 40 re-tracked where SAM2 had slid off Jerry.
- The output files are the same as before (`masks/`, `jerry_full.csv`, `jerry_full.mp4`), so Tasks 2 and 3 work
  unchanged; delete `outputs/full/floor_variants/cache_*.npz` so they pick up the new tracking.

## Task 2: Jerry's movement on the stage

Reads only the Task 1 output (`outputs/full/`) and turns Jerry's movement into a path for a Scout Mini on a
3 m wide x 2 m deep stage:
1. **Measure:** Jerry's sideways position and distance from his mask; camera pans are compensated (world mode).
   Every Task 1 mask counts as Jerry (wrong masks are removed in Task 1, see the YOLO repair), and standing-still
   phases (talking, gesturing) are detected.
2. **Plan:** the clip is split into movement blocks (at gaps, cuts and standing phases). Within a block the robot
   copies Jerry's movement: no lag, stands still when he does. The plan is made for a real Scout Mini:
   - no crawling at a few cm/s (motors stall or stutter there) and jerk-limited, smooth commands
   - the robot always faces the left/right axis and drives forwards/backwards; depth changes are one straight,
     slight diagonal per sideways run (at most `--depth-angle` 20°), so it barely turns: wheel slip while turning
     is what odometry cannot see
   - quick repositioning moves, return to the centre at the end, braking to a standstill, 15 cm extra distance
     from the stage edge for odometry drift (`--drift-margin`)
3. **Score:** how well the robot matches Jerry, how easy the trajectory is to drive, and an **execution check**:
   the same follower as on the robot drives it on a simulated imperfect Scout Mini (latency, motor lag, deadzone,
   wheel slip, speed error) in 20 random runs.

The two variants differ only in where each block starts:

| Script | While Jerry is out of view |
|---|---|
| `floor_path_center.py` | the robot moves back to the centre of the stage |
| `floor_path_planned.py` | the robot moves to where the next movement fits best, on the side where Jerry appears on screen (also while Jerry stands still, if needed) |

```bash
python tracking/compare_floor_paths.py --start 340 --end 400   # both variants on one minute of the clip
python tracking/floor_path_planned.py --start 340 --end 400    # one variant, with its own video
```

Outputs in `outputs/full/floor_variants/`:
- `comparison_world.md` and `.mp4`: score tables (matching Jerry, driving it) and comparison video
- per variant: `path_world.csv` (per frame), `robot_world.csv` (robot trajectory at 25 Hz), `scores_world.json`, `floor_world.mp4`

Options: `--mode screen` (ignore camera motion), `--stage-width`, `--stage-depth`, `--v-max`, `--a-max`,
`--exec-runs`, `--exec-heading gyro`. The first run caches the features (a few minutes).

### The robot plan: `robot_world.csv`

The result for the robot side, one row every 0.04 s (25 Hz):

| Column | Meaning |
|---|---|
| `time_s` | time in the video (e.g. 340.00 to 400.00), to sync with the clip |
| `x_m`, `y_m` | where the robot's centre should be on the stage (m) |
| `heading_rad` | where its nose points (0 = audience's right, pi/2 = towards the screen) |
| `v_ms` | speed along the nose (negative = backwards, m/s) |
| `w_rads` | turn rate (positive = counter-clockwise seen from above, rad/s) |

Stage coordinates: x from the audience's left (0) to right (3 m), y from the audience (0) to the screen (2 m). The
first row is the start pose at rest (by default the stage centre, nose to the audience's right). `v_ms` / `w_rads`
can be sent as velocity commands (e.g. ROS `/cmd_vel` `linear.x` / `angular.z`), but without corrections the robot
drifts; better track `x_m`, `y_m`, `heading_rad` with the measured pose, as `scout_follower.py` does. The plan stays
within the Scout Mini limits used here (1 m/s, 1.5 m/s^2, 2 rad/s, 8 rad/s^2 for short gestures).

## Task 3: facing and events

Task 3 changes HOW the robot moves, never WHERE: the robot stays on Jerry's path from Task 2.

**Facing** (`robot_facing.py`): Jerry faces the way he runs, so the robot should drive nose first instead of
backwards. It turns around (180°, about 2.2 s) where it can: while standing or slow (the turn may start while it
still brakes and end while it speeds up again) and between scenes, where the repositioning move becomes a curve.
During a turn it covers the same displacement as the plan, so it ends up on Jerry's path (at most a few cm of curve
while Jerry is visible). The turns are planned over the whole clip, per movement run: it turns before a run where
there is a pause long enough (the turn may overlap the slow start and end of the neighbouring movements), early in
the pause so that it already faces the next movement while it waits, choosing the turns that minimise the time it
faces away from where it goes next. On 340–400 s it drives nose first 78–87 % of the time instead of 50 %, on the
whole clip 71–74 % (the rest are quick direction changes without time to turn). The 180° turns need a gyro on the real robot for the heading: wheel odometry misjudges them.

**Events** (`robot_events.py`), detected from the Task 2 measurements and Jerry's mask:

| Event | Detected when | Robot motion |
|---|---|---|
| startle | he stops dead after running or bolts from standing (real displacement, reliable mask) | a big quick twist on the spot (up to ±20°); after a stop followed by a shiver |
| sneaking | slow but steady movement for a second or more | stop-and-go steps over the same distance |
| gesturing | he stands while his body moves (talking, teasing) | fidget: wiggles on the spot for as long as he gestures |

Turns on the spot are symmetric and only happen while the robot stands; the startle twist may use 8 rad/s² and
sneaking steps 1.5 m/s². With a gyro, the simulated real robot stays within 5–7 cm of the
plan and on the stage (1-minute clip and whole clip).

```bash
python tracking/compare_events.py --start 340 --end 400        # back to center / planned, without and with Task 3
python tracking/compare_events.py --events startle sneak       # only some event kinds (--no-facing: events only)
```

Outputs in `outputs/full/floor_variants/`: `events_world.json` (detected events), `events_world.md` (events and
scores), `events_world.mp4` (the clip with the current event and an event timeline, next to the four stage views:
plain Task 2 on top, with Task 3 below) and `center_events/`, `planned_events/` (`robot_world.csv`: the robot plan).
