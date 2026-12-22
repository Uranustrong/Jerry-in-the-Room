# Tracking evaluation

Hand-labeled frames: 250 (96 with Jerry, 154 without). Stratified random sample (seed 2026): 220 frames from the 27 shots with Jerry, 30 from the 21 shots marked as without him; inside each group in proportion to shot length. Frames with SAM2 clicks excluded.
Annotation effort of the tracker: 287 click points on 283 frames in 27 of 48 shots (the other shots were marked as without Jerry).
95 % confidence intervals in brackets: cluster bootstrap over shots (2000 resamples).

| metric | SAM2 only | SAM2 + YOLO | + colour check (robot input) |
|---|---|---|---|
| mean IoU | 0.862 [0.811, 0.898] | 0.871 [0.834, 0.899] | 0.871 [0.835, 0.899] |
| median IoU | 0.929 [0.907, 0.938] | 0.931 [0.908, 0.938] | 0.931 [0.908, 0.938] |
| success@0.5 % | 94.8 [87.0, 99.2] | 95.8 [90.1, 99.1] | 95.8 [89.8, 99.1] |
| success AUC | 0.844 [0.792, 0.879] | 0.852 [0.815, 0.883] | 0.852 [0.817, 0.881] |
| precision@20px % | 93.8 [87.4, 98.3] | 94.8 [89.9, 98.6] | 94.8 [90.0, 98.6] |
| lost % | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
|   no box % | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
|   wrong object % | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| false detection % | 10.4 [2.2, 18.9] | 3.9 [0.0, 9.9] | 1.9 [0.0, 3.3] |

IoU, success and precision: frames with Jerry visible (a missing box counts as IoU 0). Lost: visible but no box or IoU < 0.1. False detection: frames without Jerry that have a box.

## Effect of the YOLO repair (SAM2 + YOLO minus SAM2 only, paired)

| metric | difference |
|---|---|
| mean IoU | +0.009 [+0.000, +0.033] |
| success@0.5 (points) | +1.0 [+0.0, +4.1] |
| lost (points) | +0.0 [+0.0, +0.0] |
| false detection (points) | -6.5 [-11.0, -1.0] |

## Label consistency (frames labeled twice, without seeing the first label)

- frames: 25; same answer on "Jerry visible": 100.0 %
- boxes of both passes: mean IoU 0.961 (min 0.889), centre difference 1.0 px on average

This is how precisely the ground truth itself is drawn: tracker IoUs close to it are within labeling noise.
