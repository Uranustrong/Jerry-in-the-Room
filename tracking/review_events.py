"""
Adjudicate the disagreements between your blind hand labels and the detected events (second step after
annotate_events.py + score_events.py). Only the places where the two disagree are shown, one by one, as a short
looping clip with both answers on screen; you decide who is right. Your blind labels stay as they are.

  python tracking/review_events.py outputs/eval/events_gt_jim.csv outputs/eval/events_world_full.json
  python tracking/review_events.py ... --summary      # only print the result of the verdicts so far
Verdicts go to outputs/eval/events_review_<labels name>.csv after every key; running again continues.

Three kinds of disagreement (same matching as score_events.py):
  detected only   the detector found an event you did not label:  y = it is there (detector right),
                                                                  n = it is not (false alarm)
  labelled only   you labelled an event the detector did not find: y = your label is right (detector missed it),
                                                                  n = your label is wrong
  other kind      both found something at the same time, with different names:
                  1 = your kind is right, 2 = the detector's kind is right, n = neither is an event
  ? = can't decide (left out of the numbers)

Keys: the verdict keys above, space pause, r replay, , / . one frame (paused), [ / ] speed,
      b back to the previous item, f forward to the next one without a verdict (stops at the last),
      q or Esc save and quit.
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

import score_events as se
from annotate_events import COLOUR, LABEL, fmt

ROOT = Path(__file__).resolve().parent.parent
SPEEDS = [0.25, 0.5, 1.0]
FIELDS = ["type", "label_kind", "label_t0", "label_t1", "det_kind", "det_t0", "det_t1", "verdict"]
QUESTION = {
    "detected": ("Detector found {d}, you did not label it. Is it there?", "y = yes, it is there    n = no, false alarm"),
    "labelled": ("You labelled {l}, the detector did not find it. Is your label right?",
                 "y = yes, detector missed it    n = no, my label is wrong"),
    "kind": ("You: {l}   Detector: {d}   Which name is right?", "1 = mine ({l})    2 = detector's ({d})    n = neither"),
}
VALID = {"detected": "yn?", "labelled": "yn?", "kind": "12n?"}


def disagreements(gt, det, tol):
    """Items (dicts) for every disagreement, sorted by time, with the same matching as score_events.py."""
    pairs = se.match(gt, det, tol)
    left_g = [i for i in range(len(gt)) if i not in {i for i, _ in pairs}]
    left_d = [j for j in range(len(det)) if j not in {j for _, j in pairs}]
    cross = se.match([gt[i] for i in left_g], [det[j] for j in left_d], tol, same_kind=False)
    items = []
    for a, b in cross:
        items.append({"type": "kind", "label": gt[left_g[a]], "det": det[left_d[b]]})
    crossed_g = {left_g[a] for a, _ in cross}
    crossed_d = {left_d[b] for _, b in cross}
    items += [{"type": "labelled", "label": gt[i], "det": None} for i in left_g if i not in crossed_g]
    items += [{"type": "detected", "label": None, "det": det[j]} for j in left_d if j not in crossed_d]
    return sorted(items, key=lambda it: min(e["t0"] for e in (it["label"], it["det"]) if e)), len(pairs)


def key_of(it):
    def part(e):
        return (e["kind"], f"{e['t0']:.3f}", f"{e['t1']:.3f}") if e else ("", "", "")
    return (it["type"],) + part(it["label"]) + part(it["det"])


def load_verdicts(path):
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {tuple(r[k] for k in FIELDS[:-1]): r["verdict"] for r in csv.DictReader(f)}


def save_verdicts(path, items, verdicts):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for it in items:
            k = key_of(it)
            if k in verdicts:
                w.writerow(list(k) + [verdicts[k]])
    tmp.replace(path)


def summary(items, verdicts, n_matched):
    """Counts per disagreement type and verdict, and precision / recall before and after adjudication."""
    tp, fp, fn = n_matched, 0, 0
    counts, open_, unsure = {}, 0, 0
    for it in items:
        v = verdicts.get(key_of(it))
        counts[(it["type"], v)] = counts.get((it["type"], v), 0) + 1
        if v is None:
            open_ += 1
        elif v == "?":
            unsure += 1
        elif it["type"] == "detected":
            tp, fp = tp + (v == "y"), fp + (v == "n")
        elif it["type"] == "labelled":
            fn += v == "y"
        else:  # other kind: 2 = a match; 1 = detector wrong kind and the real one missed; n = no event at all
            tp, fp, fn = tp + (v == "2"), fp + (v in "1n"), fn + (v == "1")
    n_det = n_matched + sum(1 for it in items if it["det"])
    n_lab = n_matched + sum(1 for it in items if it["label"])
    lines = [f"Blind: {n_matched} matched of {n_det} detected and {n_lab} labelled -> precision "
             f"{se.pct(se.ratio(n_matched, n_det))}, recall {se.pct(se.ratio(n_matched, n_lab))}",
             f"Disagreements: {len(items)} ({len(items) - open_} decided, {unsure} unsure, {open_} still open)"]
    names = {"detected": "detected only", "labelled": "labelled only", "kind": "other kind"}
    for t in ("detected", "labelled", "kind"):
        parts = [f"{v}: {c}" for (tt, v), c in sorted(counts.items(), key=lambda x: str(x[0][1])) if tt == t and v]
        total = sum(c for (tt, _), c in counts.items() if tt == t)
        lines.append(f"  {names[t]:14s} {total:3d}   " + ", ".join(parts))
    lines.append(f"After adjudication (unsure and open left out): {tp} correct, {fp} false alarms, {fn} missed -> "
                 f"precision {se.pct(se.ratio(tp, tp + fp))}, recall {se.pct(se.ratio(tp, tp + fn))}"
                 + (f"   NOT FINAL: {open_} disagreement(s) still open" if open_ else ""))
    return "\n".join(lines)


class Reviewer:
    def __init__(self, video, items, verdicts, out_path, scale):
        self.cap = cv2.VideoCapture(str(video))
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot open {video}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 24.0
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.items, self.verdicts, self.out_path, self.scale = items, verdicts, out_path, scale
        self.speed, self.playing, self.k = 2, True, 0
        self.frame, self.pos = None, 0

    def window(self, it):
        es = [e for e in (it["label"], it["det"]) if e]
        a, b = min(e["t0"] for e in es) - 2.0, max(e["t1"] for e in es) + 2.0
        return max(0.0, a), min(b, a + 14.0, self.n / self.fps)

    def seek(self, i):
        self.pos = int(np.clip(i, 0, self.n - 1))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.pos)
        ok, frame = self.cap.read()
        if ok:
            self.frame = frame
        self.t0_wall, self.pos0 = time.monotonic(), self.pos

    def advance(self, end):
        due = min(self.pos0 + int((time.monotonic() - self.t0_wall) * self.fps * SPEEDS[self.speed]), end)
        while self.pos < due:  # the capture always stands right after frame self.pos
            if self.pos < due - 1:
                ok = self.cap.grab()
            else:
                ok, frame = self.cap.read()
                if ok:
                    self.frame = frame
            if not ok:
                break
            self.pos += 1

    def render(self, it, a, b):
        img = cv2.resize(self.frame, None, fx=self.scale, fy=self.scale)
        h, w = img.shape[:2]
        t = self.pos / self.fps
        font = cv2.FONT_HERSHEY_SIMPLEX
        shade = img.copy()  # dark bands behind the text at the top and bottom
        cv2.rectangle(shade, (0, 0), (w, 90), (0, 0, 0), -1)
        cv2.rectangle(shade, (0, h - 92), (w, h), (0, 0, 0), -1)
        img = cv2.addWeighted(shade, 0.6, img, 0.4, 0)

        def text(s, x, y, colour=(255, 255, 255), size=0.6, bold=1):
            cv2.putText(img, s, (x, y), font, size, colour, bold, cv2.LINE_AA)

        def name(e):
            if not e:
                return ""
            span = fmt(e["t0"]) if e["t0"] == e["t1"] else f"{fmt(e['t0'])}-{fmt(e['t1'])}"
            return f"{LABEL[e['kind']]} ({span})"

        q, keys = QUESTION[it["type"]]
        l_kind = LABEL[it["label"]["kind"]] if it["label"] else ""
        d_kind = LABEL[it["det"]["kind"]] if it["det"] else ""
        done = sum(1 for x in self.items if key_of(x) in self.verdicts)
        v = self.verdicts.get(key_of(it))
        text(f"item {self.k + 1}/{len(self.items)}   ({done} decided)   {fmt(t)}   {SPEEDS[self.speed]}x"
             f"{'   PAUSED' if not self.playing else ''}{f'   your verdict: {v}' if v else ''}", 10, 24)
        text(q.format(l=l_kind, d=d_kind), 10, 52, (0, 255, 255), 0.62, 2)
        text(keys.format(l=l_kind, d=d_kind) + "    ? = can't decide    b / f = previous / next", 10, 78, (0, 255, 255), 0.55, 1)
        # what is going on right now, and a timeline of the clip with both answers
        y = h - 70
        for who, e in (("you", it["label"]), ("detector", it["det"])):
            if e:
                active = e["t0"] - 0.15 <= t <= e["t1"] + 0.15
                text(f"{who}: {name(e)}{'   <-- NOW' if active else ''}", 10, y, COLOUR[e["kind"]], 0.6,
                     2 if active else 1)
            y += 28
        bar = np.full((44, w, 3), 40, np.uint8)
        for row, e in ((0, it["label"]), (1, it["det"])):
            if e:
                x0 = int((e["t0"] - a) / (b - a) * w)
                x1 = max(int((e["t1"] - a) / (b - a) * w), x0 + 4)
                cv2.rectangle(bar, (x0, 4 + 20 * row), (x1, 20 + 20 * row), COLOUR[e["kind"]], -1)
        cv2.putText(bar, "you", (4, 17), font, 0.4, (220, 220, 220), 1)
        cv2.putText(bar, "detector", (4, 37), font, 0.4, (220, 220, 220), 1)
        x = int((t - a) / (b - a) * w)
        cv2.line(bar, (x, 0), (x, 44), (255, 255, 255), 2)
        return np.vstack([img, bar])

    def run(self):
        win = "Review event disagreements (q: quit)"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        while 0 <= self.k < len(self.items):
            it = self.items[self.k]
            a, b = self.window(it)
            fa, fb = int(a * self.fps), int(b * self.fps)
            self.seek(fa)
            while True:
                if self.playing:
                    self.advance(fb)
                    if self.pos >= fb:
                        time.sleep(0.4)
                        self.seek(fa)  # loop the clip
                cv2.imshow(win, self.render(it, a, b))
                key = cv2.waitKey(10) & 0xFF
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1 or key in (ord("q"), 27):
                    return
                ch = chr(key) if key < 128 else ""
                if ch and ch in VALID[it["type"]]:
                    self.verdicts[key_of(it)] = ch
                    save_verdicts(self.out_path, self.items, self.verdicts)
                    self.k += 1
                    break
                if ch == "b" and self.k > 0:
                    self.k -= 1
                    break
                if ch == "f" and self.k < len(self.items) - 1:
                    self.k += 1
                    break
                if ch == " ":
                    self.playing = not self.playing
                    self.seek(self.pos)
                elif ch == "r":
                    self.playing = True
                    self.seek(fa)
                elif ch and ch in ",.":
                    self.playing = False
                    self.seek(self.pos + (1 if ch == "." else -1))
                elif ch and ch in "[]":
                    self.speed = int(np.clip(self.speed + (1 if ch == "]" else -1), 0, len(SPEEDS) - 1))
                    self.seek(self.pos)
        cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("labels", help="your blind labels (CSV from annotate_events.py)")
    p.add_argument("detected", help="events_world.json")
    p.add_argument("--video", default=str(ROOT / "data" / "tomAndJerry.mp4"))
    p.add_argument("--tol", type=float, default=0.5, help="time tolerance in seconds (as in score_events.py)")
    p.add_argument("--out", default=None, help="verdicts CSV (default: outputs/eval/events_review_<labels>.csv)")
    p.add_argument("--scale", type=float, default=2.0, help="window size relative to the video")
    p.add_argument("--summary", action="store_true", help="only print the result of the verdicts so far")
    p.add_argument("--md", default=None, help="also write the summary as Markdown to this file")
    p.add_argument("--snapshot", default=None, help=argparse.SUPPRESS)  # render the first item to a file (testing)
    args = p.parse_args()

    gt, det = se.load(args.labels), se.load(args.detected)
    items, n_matched = disagreements(gt, det, args.tol)
    stem = Path(args.labels).stem.replace("events_gt_", "")
    out = Path(args.out) if args.out else ROOT / "outputs" / "eval" / f"events_review_{stem}.csv"
    verdicts = load_verdicts(out)
    if not args.summary:
        tool = Reviewer(args.video, items, verdicts, out, args.scale)
        if args.snapshot:
            it = items[0]
            a, b = tool.window(it)
            tool.seek(int((a + 2.0) * tool.fps))
            cv2.imwrite(args.snapshot, tool.render(it, a, b))
            return
        todo = [k for k, it in enumerate(items) if key_of(it) not in verdicts]
        if not todo:
            print("All disagreements are decided already (b / f inside the tool go back / forward; showing the first one).")
        tool.k = todo[0] if todo else 0
        print(f"{len(items)} disagreements, {len(items) - len(todo)} decided; verdicts go to {out}")
        tool.run()
    text = summary(items, verdicts, n_matched)
    print("\n" + text)
    if args.md:
        Path(args.md).write_text("# Event detection: blind labels and adjudication\n\n```\n" + text + "\n```\n")
        print(f"Wrote {args.md}")


if __name__ == "__main__":
    main()
