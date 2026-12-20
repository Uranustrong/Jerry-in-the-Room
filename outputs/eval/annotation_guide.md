# Event annotation and adjudication guide (Task 3)

## Two stages, two questions

| Stage | Tool | Judged by | Question it answers |
|---|---|---|---|
| 1. Blind labels | `tracking/annotate_events.py` | Human perception, without seeing the detector output | Does the rule capture what a viewer perceives? (validation) |
| 2. Adjudication | `tracking/review_events.py` | The written rules below, applied to motion only | Does the detector carry out the rule correctly? (verification) |

Report both. The gap between them is a finding in its own right: what remains is the difference between motion and meaning.

**Why the rules ignore intent:** the robot reproduces Jerry's motion, not his intentions. A stop, a hold and a dash are the same robot motion whether Jerry was winding up or had just finished talking.

## Ground rules for adjudication

1. **Judge against the written definition, not the detector output.** "The detector said so" is never a reason to answer yes. Check each part of the definition: did he really stop, hold and dash?
2. **Judge motion only.** Ignore intent, story and dialogue.
3. **Do not change the standard part-way through.** If an item feels wrong under the rule, still follow the rule and write a note on the item. Do not switch to judging by feel.
4. **Answer `?` only when you cannot see it.** Use it when Jerry is off-screen, hidden, too small, or the shot cuts in the middle. Do not use `?` because the rule feels unfair.
5. **Apparent motion is not an event.** If the motion comes from a shot cut, a camera move, or a mask glitch rather than from Jerry, it does not count.

## Definitions

Sizes are Jerry's own body size. "Still" means he stays in place on the floor, although his body may still move.

| Event | Counts when | Does not count | Time to mark |
|---|---|---|---|
| **startle** | (a) He runs, then **stops dead**; or (b) he stands **without preparation**, then bolts fast. | Slowing down gradually. A bolt that is preceded by about 1 s of body motion in place: that is a wind-up. | One moment: the stop, or the bolt |
| **steps** | He moves slowly and steadily (walking pace or slower, not running) for **at least about 1 s**: sneaking, creeping, pushing something. | Running. A single step or shuffle. | Start to end |
| **gesture** | He stands **in place and upright** while his body moves back and forth for **at least about 1 s**: talking, waving, teasing. | Lying down, peeking, a single posture change, moving across the floor. | Start to end |
| **wind-up** | He stays **in place with his body moving for about 1 s or more**, then **runs off fast** (about 1.5 body lengths or more within 1 s). **Any body motion counts**, including talking or waving followed by a dash. | Standing frozen, then bolting: that is a startle (b). Moving slowly off: that is steps. | From the start of the hold to the moment he runs off (that moment is compared) |

### Tie-breakers

- **Startle (b) or wind-up?** Look at the second before he runs off. If his body was moving in place, it is a wind-up. If he was frozen, it is a startle. The reason he was moving does not matter.
- **A stop immediately followed by a wind-up** (stop, hold, dash): count it as one wind-up. Do not also count a startle for the stop at the start, if it comes less than about 1.5 s before the dash.
- **A gesture that ends in a dash:** count it as a wind-up. A gesture before that is still a gesture only if it lasts clearly longer than the wind-up hold.
- **Timing:** answer yes for a detection only if the real event is within about 0.5 s of the detector's onset; for a wind-up, compare the run-off moment. If the event is real but clearly at another moment, answer `n`.

## Adjudication verdicts (`review_events.py`)

| Item type | Prompt | Keys |
|---|---|---|
| Detected only | The detector found X; you did not label it. Is X there? | `y` it meets the definition · `n` it does not (false alarm) · `?` cannot see |
| Labelled only | You labelled X; the detector did not find it. Does your label meet the definition? | `y` yes, so the detector missed it · `n` no, so the label was wrong · `?` |
| Other kind | You said X, the detector said Y. Which one fits the definition? | `1` yours · `2` the detector's · `n` neither · `?` |

Scoring after adjudication: a detected-only `y` is a true positive and `n` a false positive. A labelled-only `y` is a miss (false negative); `n` removes the label. For other kind, `2` is a true positive, `1` is both a false positive and a miss, and `n` is a false positive. Items marked `?` are left out and their number is reported.

## Commands

```bash
python tracking/score_events.py outputs/eval/events_gt_jim.csv outputs/eval/events_world_full.json --start 0 --end 458 --md outputs/eval/events_eval.md
python tracking/review_events.py outputs/eval/events_gt_jim.csv outputs/eval/events_world_full.json
python tracking/review_events.py outputs/eval/events_gt_jim.csv outputs/eval/events_world_full.json --summary --md outputs/eval/events_adjudicated.md
```

The first command scores the blind labels (stage 1). The second runs the adjudication (stage 2) and resumes where you stopped. The third prints the summary of both.

## Suggested wording for the paper

> One author labelled the 458 s video blind to the detector output, judging events as a viewer would. The disagreements with the detector were then adjudicated against written motion-only definitions, because the robot reproduces Jerry's motion, not his intent. We report precision and recall before and after adjudication, with a 0.5 s tolerance. The blind-to-adjudicated gap separates semantic disagreements (intent and story, which a motion rule cannot see) from detector errors. Adjudication by one of the labellers can be biased towards the detector, and it cannot reveal events that neither the labeller nor the detector found.
