# Tracking evaluation: results

Evaluation of Task 1 (finding Jerry in every frame) against hand-labeled boxes, following the single-object tracking
protocol of OTB / LaSOT. Code: `label_jerry.py` (labeling), `eval_tracking.py` (metrics). Raw output:
`outputs/eval/tracking_eval.md`, per-frame values in `outputs/eval/tracking_eval_frames.csv`.

## Setup

**Clip.** The full Tom & Jerry clip used in the project: 457.6 s, analysed at 8 fps (3661 frames, 640 × 360), 48 shots.
Jerry appears in 27 shots. The other 21 were marked as "without Jerry" when the SAM2 prompts were placed.

**Trackers compared.** Jerry's box is the bounding box of the tracker's mask. A frame without a mask counts as
"Jerry not found".

| name | what it is |
|---|---|
| SAM2 only | SAM2 video tracking, started from the manual clicks, shot by shot |
| SAM2 + YOLO | final Task 1 output: SAM2 repaired with a YOLO detector trained on the SAM2 masks of this clip |
| + colour check | SAM2 + YOLO without the stretches that Task 2 ignores because their colour is not Jerry's (what the robot follows) |

**Annotation effort of the tracker.** 287 click points on 283 frames in 27 of 48 shots. The tracker is
semi-automatic.

**Sample.** 250 frames, stratified random sample with a fixed seed (2026):
- 220 frames from the 27 shots with Jerry;
- 30 frames from the 21 shots marked as without him, to check that he really does not appear there;
- inside each group, frames spread over the shots in proportion to shot length, random within each shot;
- frames with SAM2 clicks excluded, because SAM2 was given the answer there.

The sample covers 43 of the 48 shots. Jerry is visible in 96 of the 250 frames and absent in 154.

**Labeling.** One annotator. Labeling was blind (no tracking result shown) and in shuffled order. Labeling rules:
- **Box:** the tightest axis-aligned rectangle around all visible parts of Jerry.
- **Included:** head, ears, body, arms, legs, the whole tail, an exaggerated open mouth, and smears or streaks
  of his body drawn in his colour.
- **Excluded:**
  - objects he holds;
  - whiskers and eyelashes;
  - thin dark speed lines, dust and other effects around him.
- **Partly hidden or partly outside the frame:** box the visible part only.
- **Fully hidden or not in the frame:** "no Jerry".

To measure label noise, 25 random frames of the sample were labeled a second time at the end, without seeing the
first label.

**Metrics.**
- **On the 96 frames with Jerry visible** (a missing box counts as IoU 0):
  - **IoU:** mean and median box overlap;
  - **success@0.5:** share of frames with IoU ≥ 0.5;
  - **success AUC:** area under the success curve, thresholds 0, 0.05, …, 1;
  - **precision@20px:** share of frames whose box centre is within 20 px of the labeled centre;
  - **lost:** no box at all, or a box on something else (IoU < 0.1).
- **On the 154 frames without Jerry:**
  - **false detection:** a box although Jerry is not there.

**Confidence intervals.** 95 % intervals from a cluster bootstrap over shots (2000 resamples). Frames from the
same shot are not independent, so shots are resampled as a whole. The effect of the YOLO repair is bootstrapped
paired: the same resampled shots are used for both trackers.

## Results

| metric | SAM2 only | SAM2 + YOLO | + colour check |
|---|---|---|---|
| mean IoU | 0.862 [0.811, 0.898] | 0.871 [0.834, 0.899] | 0.871 [0.835, 0.899] |
| median IoU | 0.929 [0.907, 0.938] | 0.931 [0.908, 0.938] | 0.931 [0.908, 0.938] |
| success@0.5 | 94.8 % (91/96) [87.0, 99.2] | 95.8 % (92/96) [90.1, 99.1] | 95.8 % (92/96) [89.8, 99.1] |
| success AUC | 0.844 [0.792, 0.879] | 0.852 [0.815, 0.883] | 0.852 [0.817, 0.881] |
| precision@20px | 93.8 % (90/96) [87.4, 98.3] | 94.8 % (91/96) [89.9, 98.6] | 94.8 % (91/96) [90.0, 98.6] |
| lost | 0 % (0/96) | 0 % (0/96) | 0 % (0/96) |
| false detection | 10.4 % (16/154) [2.2, 18.9] | 3.9 % (6/154) [0.0, 9.9] | 1.9 % (3/154) [0.0, 3.3] |

![Success plot](figures/tracking_success.png)

The orange curve (SAM2 + YOLO) lies under the green one: on the frames with Jerry visible, the colour check changes
nothing.

**Box accuracy of the final tracker (SAM2 + YOLO), frames with Jerry visible:**
- IoU 5th / 10th / 25th / 50th / 75th percentile: 0.59 / 0.73 / 0.84 / 0.93 / 0.95;
- 88.5 % of the frames reach IoU ≥ 0.75, and 62.5 % reach IoU ≥ 0.9;
- box centre error: median 1.8 px, 90th percentile 9.1 px, maximum 44.5 px. For scale, the labeled boxes are 90 px
  wide (median; range 50–243 px).

**Effect of the YOLO repair** (SAM2 + YOLO minus SAM2 only, paired):

| metric | difference |
|---|---|
| mean IoU | +0.009 [+0.000, +0.033] |
| success@0.5 | +1.0 points [+0.0, +4.1] |
| lost | ±0 |
| false detection | −6.5 points [−11.0, −1.0] |

**Label consistency** (25 frames labeled twice):
- same "Jerry visible / not visible" answer in all 25 frames;
- Jerry is visible in 11 of them; there the two boxes overlap with mean IoU 0.961 (minimum 0.889), and their
  centres differ by 1.0 px on average.

## Interpretation

1. **Jerry is never lost.**
   - In none of the 96 frames with Jerry visible did the tracker miss him or follow something else.
   - With 0 failures in 96 frames, the true lost-track rate is below about 3 % (95 % upper bound, "rule of three":
     3/96).
   - None of the 30 frames from the shots marked "without Jerry" contained him, so the shot-level decisions held up.
2. **The boxes are close to the labeling noise.**
   - The median IoU of 0.93 is not far below the 0.96 that the same annotator reaches against themself.
   - For most frames, the remaining difference is about as large as the uncertainty of the ground truth itself.
3. **The YOLO repair mainly removes false detections.**
   - False detections drop from 10.4 % to 3.9 %. This is the only effect whose confidence interval excludes zero.
   - The gain in box accuracy is small: one frame (203.8 s) goes from IoU 0.12 to 0.95, while most frames were
     already right.
   - This matches what the repair is designed for: stretches where SAM2 kept a mask after Jerry had left.
4. **The colour check of Task 2 halves the false detections again** (3.9 % → 1.9 %) without removing any correct
   frame. It catches Tom's red ears at 349–353 s.
5. **Remaining errors.**
   - 4 frames have a poor box (IoU 0.18–0.47).
     - In 2 of them the mask includes something Jerry holds or touches (balloons at 202.3 s, a red box at 162.8 s).
       The labeling rule excludes such objects.
     - In the other 2 the mask covers only part of him (184.4 s, 286.0 s).
   - The 3 false detections left in the robot's input are red or orange areas after Jerry has left the shot:
     - a red streak at 70.6 s;
     - Tom's mouth at 349.5 s;
     - a red spot in the closing iris-out at 449.3 s, where whether Jerry is visible is debatable.

## Limitations

- **One clip, one annotator.** The annotator also developed the tracker.
  - Blind labeling and the consistency check limit the bias this could cause, but a second annotator would be
    stronger.
  - The results describe how well this clip is tracked, not how well the method generalises.
- **The YOLO detector was trained on SAM2 masks of the same clip.** It is part of a per-clip pipeline, not a
  detector tested on unseen video.
- **Box IoU is a coarse measure for a cartoon character.** Jerry's shape changes a lot and he is often diagonal,
  so the box contains background. Both the labels and the tracker's boxes follow the same rule, so the comparison
  stays fair, but a mask IoU would be stricter.
- **Small number of failures.** With 96 visible frames, the success rates have intervals about ±5 points wide.
  - The few failures (4 poor boxes, 3–16 false detections) dominate the differences between the trackers.
  - The difference in success rate between SAM2 only and SAM2 + YOLO is a single frame.
- **False detections are measured mostly inside the shots with Jerry.** The shots marked without him have no
  masks at all, by construction. Restricted to the 124 frames without Jerry inside the shots with Jerry, the rates
  are 12.9 % / 4.8 % / 2.4 % (16 / 6 / 3 frames).

## Reproduce

```bash
python tracking/evaluation/label_jerry.py      # labels: outputs/eval/tracking_labels.json (sample: tracking_sample.json)
python tracking/evaluation/eval_tracking.py    # metrics, per-frame CSV and success plot in outputs/eval/
```
