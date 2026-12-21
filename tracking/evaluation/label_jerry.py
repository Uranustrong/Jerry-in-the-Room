"""
Ground truth for the tracking evaluation (eval_tracking.py): hand-drawn boxes around Jerry on a random sample of frames.

Sample (made once, then fixed; --seed): stratified random frames. --n-jerry frames from the shots with Jerry (the shots
with SAM2 clicks) and --n-other from the shots marked as without him (to test whether he appears there after all),
inside each group spread over the shots in proportion to their length. In the Jerry shots he is visible in about half
of the frames, so most of the sample goes there. Frames with SAM2 clicks are left out, because SAM2 was given the
answer there. The order is shuffled, and --repeat of the frames are shown a
second time at the end (shuffled again) to measure how consistent the labels are.

Labeling is blind: the frame is shown without any tracking result.
Rule: one box around everything that is Jerry, tail included, objects he holds excluded. If he is partly hidden or
partly outside the frame, box the visible part. N if Jerry is not in the frame at all.

Controls:
  drag with the left mouse button   draw the box (drag again to redraw)
  Enter / Space                     accept the box and go to the next frame
  N                                 Jerry is not in this frame, next frame
  U / Backspace                     clear this frame's label
  Left / Right arrow                previous / next frame (to check or fix labels)
  Q / Esc                           save and quit (labels are also saved after every frame; run again to continue)

Usage (from the project root):
  python tracking/evaluation/label_jerry.py              # make the sample if needed, then label
  python tracking/evaluation/label_jerry.py --scale 3    # bigger window
Files: outputs/eval/tracking_sample.json (the sample), outputs/eval/tracking_labels.json (the labels).
"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # tracking/
import jerry_masks as jm

ROOT = Path(__file__).resolve().parent.parent.parent
LEFT_KEYS, RIGHT_KEYS = {2424832, 65361, 63234}, {2555904, 65363, 63235}


def allocate(pools, n):
    """Split n over the pools in proportion to their sizes (largest remainder)."""
    total = sum(len(p) for p in pools)
    quota = [n * len(p) / total for p in pools]
    alloc = [int(q) for q in quota]
    for k in sorted(range(len(pools)), key=lambda k: quota[k] - alloc[k], reverse=True)[:n - sum(alloc)]:
        alloc[k] += 1
    return alloc


def make_sample(inp, n_jerry, n_other, repeat, seed):
    """Stratified random sample: n_jerry frames from the shots with clicks (Jerry in the shot), n_other from the shots
    marked as without Jerry; inside each group in proportion to shot length. Click frames are left out."""
    shots = json.loads((inp / "shots.json").read_text())["shots"]
    prompts = jm.load_json(inp / "prompts.json", {})
    clicked = jm.clicked_frames(prompts)
    jerry_shot = [bool(prompts.get(str(k)) and prompts[str(k)].get("clicks")) for k in range(len(shots))]
    pools = [[f for f in range(a, b) if f not in clicked] for a, b in shots]
    rng = random.Random(seed)
    frames = []
    for want, n in ((True, n_jerry), (False, n_other)):
        group = [k for k in range(len(shots)) if jerry_shot[k] == want]
        for k, m in zip(group, allocate([pools[k] for k in group], n)):
            frames += rng.sample(pools[k], m)
    frames.sort()
    order = frames[:]
    rng.shuffle(order)
    repeats = rng.sample(frames, repeat)
    rng.shuffle(repeats)
    items = [{"frame": f, "pass": 1} for f in order] + [{"frame": f, "pass": 2} for f in repeats]
    return {"seed": seed, "n_jerry_shots": n_jerry, "n_other_shots": n_other, "repeat": repeat,
            "excluded_click_frames": len(clicked), "frames": frames, "items": items}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="inp", default=str(ROOT / "outputs" / "full"), help="output folder of track_full.py")
    p.add_argument("--out", default=str(ROOT / "outputs" / "eval"), help="folder for the sample and the labels")
    p.add_argument("--n-jerry", type=int, default=220, help="sample frames from the shots with Jerry")
    p.add_argument("--n-other", type=int, default=30, help="sample frames from the shots marked as without Jerry")
    p.add_argument("--repeat", type=int, default=25, help="frames shown a second time (label consistency)")
    p.add_argument("--seed", type=int, default=2026, help="random seed of the sample")
    p.add_argument("--scale", type=float, default=2.0, help="display scale of the 640 x 360 frames")
    args = p.parse_args()
    inp, out = Path(args.inp), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sample_path, labels_path = out / "tracking_sample.json", out / "tracking_labels.json"
    if not sample_path.exists():
        sample_path.write_text(json.dumps(make_sample(inp, args.n_jerry, args.n_other, args.repeat, args.seed), indent=1))
        print(f"New sample written to {sample_path}")
    sample = json.loads(sample_path.read_text())
    items = sample["items"]
    labels = jm.load_json(labels_path, {})  # key "pass:frame" -> {"box": [x1, y1, x2, y2]} or {"box": None}
    names = sorted((inp / "frames").glob("*.jpg"))
    key = lambda it: f"{it['pass']}:{it['frame']}"
    idx = next((k for k, it in enumerate(items) if key(it) not in labels), len(items) - 1)
    S = args.scale
    state = {"drag": None, "box": None, "mouse": None}

    def save():
        labels_path.write_text(json.dumps(labels, indent=1))

    def on_mouse(event, x, y, flags, _):
        state["mouse"] = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            state["drag"] = (x, y)
            state["box"] = None
        elif event == cv2.EVENT_MOUSEMOVE and state["drag"]:
            state["box"] = (state["drag"][0], state["drag"][1], x, y)
        elif event == cv2.EVENT_LBUTTONUP and state["drag"]:
            x0, y0 = state["drag"]
            state["drag"] = None
            state["box"] = (min(x0, x), min(y0, y), max(x0, x), max(y0, y)) if abs(x - x0) > 3 and abs(y - y0) > 3 else None

    win = "Label Jerry"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)
    loaded = None
    while True:
        it = items[idx]
        if loaded != idx:
            lab = labels.get(key(it))
            state["box"] = tuple(v * S for v in lab["box"]) if lab and lab["box"] else None
            loaded = idx
            frame = cv2.resize(cv2.imread(str(names[it["frame"]])), None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
        img = frame.copy()
        h, w = img.shape[:2]
        if state["mouse"] and not state["drag"]:
            mx, my = state["mouse"]
            cv2.line(img, (mx, 0), (mx, h), (200, 200, 200), 1)
            cv2.line(img, (0, my), (w, my), (200, 200, 200), 1)
        if state["box"]:
            x1, y1, x2, y2 = (int(round(v)) for v in state["box"])
            cv2.rectangle(img, (min(x1, x2), min(y1, y2)), (max(x1, x2), max(y1, y2)), (0, 255, 255), 2)
        lab = labels.get(key(it))
        status = "not labeled" if lab is None else ("NO JERRY" if lab["box"] is None else "box saved")
        done = sum(1 for i in items if key(i) in labels)
        bar = np.full((64, w, 3), 30, np.uint8)
        cv2.putText(bar, f"{idx + 1}/{len(items)}  ({done} labeled)   this frame: {status}", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bar, "drag: box (tail in, held objects out)  Enter: accept  N: no Jerry  U: clear  "
                         "<-/->: browse  Q: quit", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (190, 190, 190), 1, cv2.LINE_AA)
        cv2.imshow(win, np.vstack([img, bar]))
        k = cv2.waitKeyEx(20)
        if k == -1:
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            continue
        if k in (ord("q"), ord("Q"), 27):
            break
        if k in (13, 32):
            if state["box"]:
                x1, y1, x2, y2 = state["box"]
                box = [max(0.0, min(x1, x2) / S), max(0.0, min(y1, y2) / S), min(w / S, max(x1, x2) / S),
                       min(h / S, max(y1, y2) / S)]
                labels[key(it)] = {"box": [round(v, 1) for v in box]}
                save()
                idx = min(idx + 1, len(items) - 1)
            else:
                print("Draw a box first, or press N if Jerry is not in the frame")
        elif k in (ord("n"), ord("N")):
            labels[key(it)] = {"box": None}
            save()
            idx = min(idx + 1, len(items) - 1)
        elif k in (ord("u"), ord("U"), 8):
            labels.pop(key(it), None)
            state["box"] = None
            save()
        elif k in LEFT_KEYS:
            idx = max(idx - 1, 0)
        elif k in RIGHT_KEYS:
            idx = min(idx + 1, len(items) - 1)
    save()
    cv2.destroyAllWindows()
    done = sum(1 for i in items if key(i) in labels)
    print(f"{done}/{len(items)} frames labeled; labels in {labels_path}")


if __name__ == "__main__":
    main()
