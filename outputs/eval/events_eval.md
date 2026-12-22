# Event detection vs hand labels

Span 0.0-458.0 s, tolerance 0.5 s; labels: outputs/eval/events_gt_jim.csv; detected: outputs/eval/events_world_full.json

| event | labelled | detected | matched | precision | recall | F1 | timing error (s) | abs. timing error (s) |
|---|---|---|---|---|---|---|---|---|
| startle | 13 | 5 | 0 | 0 % | 0 % | - | - | - |
| slow steps | 0 | 4 | 0 | 0 % | - | - | - | - |
| gesture | 3 | 12 | 2 | 17 % | 67 % | 27 % | +2.00 | 2.00 |
| wind-up | 0 | 5 | 0 | 0 % | - | - | - | - |
| all events | 16 | 26 | 2 | 8 % | 12 % | 10 % | +2.00 | 2.00 |

Timing error over all matches: median +2.00 s (positive = detector late)

Found, but as another kind: startle at 318.6 s detected as wind-up; startle at 389.3 s detected as slow steps; startle at 372.7 s detected as wind-up; gesture at 399.6 s detected as wind-up

Missed (labelled, not detected): startle 36.3 s, startle 37.4 s, startle 46.1 s, startle 48.6 s, startle 70.2 s, startle 120.8 s, startle 156.4 s, startle 385.4 s, startle 394.7 s, startle 402.4 s
False alarms (detected, not labelled): startle 66.2 s, wind-up 69.4 s, wind-up 120.0 s, startle 130.8 s, startle 135.1 s, gesture 137.1 s, gesture 146.9 s, slow steps 171.9 s, gesture 172.9 s, slow steps 213.6 s, slow steps 287.0 s, gesture 291.9 s, startle 297.2 s, gesture 314.2 s, gesture 325.6 s, gesture 327.9 s, gesture 353.5 s, gesture 365.6 s, gesture 368.5 s, startle 375.5 s
