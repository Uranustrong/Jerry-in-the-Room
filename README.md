# Jerry in the Room

Robotics final project: a Scout Mini performs Jerry's movement from a Tom and Jerry clip on a stage.
- **Task 1:** track Jerry in the clip with [SAM 2](https://github.com/facebookresearch/sam2), checked
  by a YOLO detector trained on this video.
- **Task 2:** turn his movement into a path a Scout Mini can drive on the stage.
- **Task 3:** let the robot face the way Jerry runs, and detect events in his movement (startle, wind-up, slow steps,
  gesturing) that change how the robot moves.

## Layout

```
.
├── proposal.tex                  # project proposal (build with latexmk -xelatex)
├── tracking/
│   ├── track_jerry.py            # Task 1: SAM2 tracking of one short clip
│   ├── track_full.py             # Task 1: SAM2 tracking of a whole video, shot by shot (+ YOLO check: --yolo)
│   ├── yolo_jerry.py             # Task 1: YOLO training set from the SAM2 masks, training, detection
│   ├── run_task1.py              # Task 1: the whole pipeline from the saved clicks in one go
│   ├── jerry_masks.py            # Task 1: shared mask / box / glitch helpers
│   ├── tracking_quality.py       # Task 1: compare tracking results (glitches, agreement with YOLO)
│   ├── check_sam2.py             # sanity check that SAM2 + checkpoint load
│   ├── floor_path_center.py      # Task 2: robot path, back to the centre between scenes
│   ├── floor_path_planned.py     # Task 2: robot path, planned starting points between scenes
│   ├── compare_floor_paths.py    # Task 2: run both, score tables + comparison video
│   ├── floor_common.py           # Task 2: shared code (measurement, scoring, video)
│   ├── floor_robot.py            # Task 2: shared code (planning, robot trajectory, execution check)
│   ├── robot_events.py           # Task 3: event detection and robot motions
│   ├── robot_facing.py           # Task 3: facing layer (turning around to drive nose first)
│   ├── compare_events.py         # Task 3: run with / without Task 3, report + comparison video
│   ├── scout_follower.py         # Task 2: trajectory follower (execution check; reference for the robot side)
│   └── evaluation/
│       ├── label_jerry.py        # Evaluation: hand-label Jerry's box on a random sample of frames
│       ├── eval_tracking.py      # Evaluation: tracking metrics against those labels
│       └── tracking_results.md   # Evaluation: tracking results, setup and limitations (for the paper)
├── models/jerry_yolo.pt          # Task 1: the trained YOLO model (5 MB)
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
pip install opencv-python matplotlib ultralytics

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
- `--annotate-only`: only click and save the clicks, track later (e.g. on a GPU) with `--no-annotate`
- `--yolo`: check the tracking with YOLO (see below)
- A frame with only right clicks means "Jerry is not in this frame" (where SAM2 slid onto Tom or an object).

Notes:

- SAM2 loads every frame into memory; keep clips ≤ 20 s and use `--fps` to subsample.
- You don't need to mark every frame: a few frames per shot (where Jerry's look changes) is enough.
  `track_full.py` lets each frame use only the 4 closest marked frames (`--max-cond-frames`); with
  SAM2's default of "all marked frames", tracking slows down sharply as marks pile up.
- Tracking can lose Jerry at scene cuts; run one shot at a time.
- On Apple Silicon (MPS), the tiny model runs at roughly 1.3–1.5 s per frame.
- Other options: `--model small|base_plus|large`, `--prompt-frame N`, `--video`, `--out`, `--ckpt-dir`.
- The video is matched by file name only, so an output folder made on another computer keeps its frames and clicks.

### YOLO check

A YOLO detector trained on this video (`models/jerry_yolo.pt`) checks the SAM2 tracking: where SAM2 slid onto
something else, it is corrected or the wrong mask is removed. Your clicks always win.

```bash
python tracking/run_task1.py --fresh              # whole Task 1 from the saved clicks (GPU recommended, ~30 min)
python tracking/run_task1.py --fresh --retrain    # also retrain YOLO (only after many new clicks)
```

The output files stay the same (`masks/`, `jerry_full.csv`, `jerry_full.mp4`).

## Task 2: Jerry's movement on the stage

Reads only the Task 1 output (`outputs/full/`) and turns Jerry's movement into a path for a Scout Mini on a
3 m wide x 2 m deep stage:
1. **Measure:** Jerry's sideways position and distance from his mask; camera pans are compensated (world mode),
   also when the camera follows Jerry and what he pushes or carries (a pan does not stop dead while he stays in view).
   The Task 1 masks count as Jerry, except stretches of 2 s or more whose colour is clearly not his (e.g. the mask
   on Tom's ears at 349-353 s); short colour changes (motion blur, shadows) do not count. Standing-still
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
- per variant (`center/`, `planned/`): `path_world.csv` (per frame), `robot_world.csv` (robot trajectory at 25 Hz),
  `scores_world.json`; the single-variant scripts also write `floor_world.mp4`

Options: `--mode screen` (ignore camera motion), `--stage-width`, `--stage-depth`, `--v-max`, `--a-max`,
`--exec-runs`, `--exec-heading gyro`. The first run caches the features (a few minutes).

By default the whole robot body stays on the stage (its centre keeps half the robot's diagonal + `--safety` +
`--drift-margin` from the edge). With `--edge-margin 0.15` only the centre has to stay on the stage (0.15 m +
`--drift-margin` from the edge) and the body may reach over the edge (up to about 12 cm while the robot is turned):
the robot uses much more of the stage. The outputs handed over for the robot were made with
`--v-max 1.5 --a-max 1.5 --edge-margin 0.15` (bigger and faster movements, same timing as the video).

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
backwards. It turns around (180°, about 2.4 s) only when nothing is happening: while Jerry stands still and the robot
stands, or between scenes (Jerry out of view), where the repositioning move becomes a curve. A turn never overlaps a
movement and is over before the next one starts; during it the robot covers the same displacement as the plan, so it
stays on Jerry's path. The turns are planned over the whole clip, per movement run, early in the quiet time so that
the robot already faces the next movement while it waits, choosing the turns that minimise the time it faces away
from where it goes next on screen. On the whole clip it drives nose first about 58 % of the time instead of 50 % (most
direction changes come without a quiet moment to turn). The 180° turns need a gyro on the real robot for the
heading: wheel odometry misjudges them.

**Events** (`robot_events.py`), detected from the Task 2 measurements and Jerry's mask:

| Event | Detected when | Robot motion |
|---|---|---|
| startle | he stops dead after running or bolts from standing (real displacement, reliable mask) | a big quick twist on the spot (up to ±20°); after a stop followed by a shiver |
| slow steps | slow but steady movement for a second or more (sneaking, creeping, pushing something heavy) | stop-and-go steps over the same distance |
| gesturing | he stands upright while his body moves back and forth (talking, teasing); lying down or peeking does not count | fidget: wiggles on the spot for as long as he gestures |
| wind-up | he stands upright with his body moving, then runs off fast within a second | pulls back a few cm against the run direction and comes forward again, ending where and when the run starts |

Turns on the spot are symmetric and only happen while the robot stands; the startle twist may use 8 rad/s² and
slow steps 1.5 m/s². With a gyro, the simulated real robot stays within about 7–8 cm of the
plan and on the stage (whole clip).

```bash
python tracking/compare_events.py --start 340 --end 400        # back to center / planned, without and with Task 3
python tracking/compare_events.py --events startle steps       # only some event kinds (--no-facing: events only)
```

Outputs in `outputs/full/floor_variants/`: `events_world.json` (detected events), `events_world.md` (events and
scores), `events_world.mp4` (the clip with the current event and an event timeline, next to the stage views of
both variants with Task 3) and `center_events/`, `planned_events/` (`robot_world.csv`: the robot plan).

## Evaluation

### Tracking

Single-object tracking protocol (OTB / LaSOT style) on hand-labeled frames:

1. `label_jerry.py` makes a fixed, stratified random sample (seed 2026): 220 frames from the shots with Jerry and 30
   from the shots marked as without him, in proportion to shot length, without the frames that have SAM2 clicks.
   You draw one box per frame, blind (no tracking result shown): everything that is Jerry, tail included, objects he
   holds excluded; N if he is not in the frame. 25 frames come back at the end to measure label consistency.
2. `eval_tracking.py` compares the labels with SAM2 only, SAM2 + YOLO and SAM2 + YOLO with Task 2's colour check:
   mean / median IoU, success@0.5 and success AUC, precision@20px, lost track (no box or IoU < 0.1) and false
   detections, with 95 % confidence intervals from a bootstrap over shots, plus the paired effect of the YOLO repair.

```bash
python tracking/evaluation/label_jerry.py      # label (saves after every frame; run again to continue)
python tracking/evaluation/eval_tracking.py    # -> outputs/eval/tracking_eval.md, tracking_eval_frames.csv, tracking_success.png
```

Results and their interpretation: `tracking/evaluation/tracking_results.md`.
