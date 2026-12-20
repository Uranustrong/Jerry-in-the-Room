"""
Hand-label Jerry's events in the video, for the Task 3 event evaluation (score with score_events.py).

The tool never reads the detected events, so the labels stay blind to them. Times are seconds in the video file,
the same time base as events_world.json when that was made from the whole video.

  python tracking/annotate_events.py                       # data/tomAndJerry.mp4 -> outputs/eval/events_gt_me.csv
  python tracking/annotate_events.py --annotator artur     # -> outputs/eval/events_gt_artur.csv
Labels are saved after every change; running the same command again continues where you stopped.

Keys (the window must have focus):
  space        play / pause
  a / d        back / forward 1 s          A / D   back / forward 5 s
  , / .        back / forward one frame    [ / ]   slower / faster (0.25x - 1x)
  click        on the timeline at the bottom: jump there
  1            startle  (one moment: press when he stops dead or bolts)
  2 3 4        steps / gesture / wind-up: press once at the start, again at the end
  u            undo the last label (or cancel an unfinished one)
  h            show / hide the event definitions
  q or Esc     save and quit

Event definitions (the same as the detector's, robot_events.py):
  startle  he stops dead after running, or bolts from standing
  steps    he moves slowly but steadily for at least about a second (sneaking, creeping, pushing something heavy)
  gesture  he stands upright while his body moves back and forth (talking, waving, teasing); lying down, peeking
           or a single change of posture does not count
  wind-up  he stands with his body moving, then runs off fast within about a second: mark from the start of the
           wind-up to the moment he runs off
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

KINDS = {  # key: (kind, label, BGR colour, interval?)
    ord("1"): ("startle", "startle", (70, 70, 255), False),
    ord("2"): ("steps", "slow steps", (120, 230, 120), True),
    ord("3"): ("gesture", "gesture", (255, 170, 60), True),
    ord("4"): ("windup", "wind-up", (40, 160, 255), True),
}
COLOUR = {kind: colour for kind, _, colour, _ in KINDS.values()}
LABEL = {kind: label for kind, label, _, _ in KINDS.values()}
HELP = [
    "1 startle  - stops dead after running, or bolts from standing (one moment)",
    "2 steps    - slow but steady movement, about 1 s or more (start, end)",
    "3 gesture  - stands upright, body moves back and forth: talking, waving (start, end)",
    "4 wind-up  - stands with body moving, then runs off fast (start, run-off)",
    "",
    "space play/pause   a/d -/+1 s   A/D -/+5 s   ,/. one frame   [/] speed",
    "u undo   h hide this   q save and quit   click the timeline to jump",
]
SPEEDS = [0.25, 0.5, 1.0]
BAR_H = 40


def load(path):
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return [{"kind": r["kind"], "t0": float(r["t0"]), "t1": float(r["t1"])} for r in csv.DictReader(f)]


def save(path, labels):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "t0", "t1"])
        for r in sorted(labels, key=lambda r: r["t0"]):
            w.writerow([r["kind"], f"{r['t0']:.3f}", f"{r['t1']:.3f}"])
    tmp.replace(path)


def fmt(t):
    return f"{int(t // 60)}:{t % 60:05.2f}"


class Annotator:
    def __init__(self, video, out_path, scale):
        self.cap = cv2.VideoCapture(str(video))
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot open {video}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 24.0
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration = self.n / self.fps
        self.out_path = out_path
        self.labels = load(out_path)
        self.open = {}  # kind -> start time of an unfinished interval
        self.history = []  # ("add", label) / ("open", kind) for undo
        self.scale = scale
        self.playing = False
        self.speed = 2
        self.show_help = True
        self.pos = 0
        self.frame = None
        self.seek(0)

    # ---- video ----
    def seek(self, i):
        self.pos = int(np.clip(i, 0, self.n - 1))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.pos)
        ok, frame = self.cap.read()
        if ok:
            self.frame = frame
        self.play_t0, self.play_pos0 = time.monotonic(), self.pos

    def advance(self):
        """While playing: read up to the frame that is due by the wall clock (skips frames if behind)."""
        due = self.play_pos0 + int((time.monotonic() - self.play_t0) * self.fps * SPEEDS[self.speed])
        if due >= self.n - 1:
            self.playing = False
            return
        while self.pos < due:  # the capture always stands right after frame self.pos
            if self.pos < due - 1:
                ok = self.cap.grab()  # skipped frame: no decoding to an image
            else:
                ok, frame = self.cap.read()
                if ok:
                    self.frame = frame
            if not ok:
                self.playing = False
                return
            self.pos += 1

    @property
    def t(self):
        return self.pos / self.fps

    # ---- labels ----
    def mark(self, key):
        kind, label, _, interval = KINDS[key]
        t = round(self.t, 3)
        if not interval:
            self.labels.append({"kind": kind, "t0": t, "t1": t})
            self.history.append(("add", self.labels[-1]))
            print(f"  {label} at {fmt(t)}")
        elif kind not in self.open:
            self.open[kind] = t
            self.history.append(("open", kind))
            print(f"  {label} starts at {fmt(t)} (press {chr(key)} again at the end)")
        else:
            t0 = self.open.pop(kind)
            t0, t1 = min(t0, t), max(t0, t)
            self.labels.append({"kind": kind, "t0": t0, "t1": t1})
            self.history.append(("add", self.labels[-1]))
            print(f"  {label} {fmt(t0)} - {fmt(t1)}")
        save(self.out_path, self.labels)

    def undo(self):
        if not self.history:
            return
        what, item = self.history.pop()
        if what == "open":
            self.open.pop(item, None)
            print(f"  cancelled the unfinished {LABEL[item]}")
        elif item in self.labels:
            self.labels.remove(item)
            print(f"  removed {LABEL[item['kind']]} at {fmt(item['t0'])}")
        save(self.out_path, self.labels)

    # ---- drawing ----
    def render(self):
        img = cv2.resize(self.frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_LINEAR)
        h, w = img.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX

        def text(s, x, y, colour=(255, 255, 255), size=0.55, bold=1):
            cv2.putText(img, s, (x, y), font, size, (0, 0, 0), bold + 3, cv2.LINE_AA)
            cv2.putText(img, s, (x, y), font, size, colour, bold, cv2.LINE_AA)

        state = "PLAYING" if self.playing else "PAUSED"
        text(f"{fmt(self.t)} / {fmt(self.duration)}   {state}   {SPEEDS[self.speed]}x   "
             f"{len(self.labels)} labels", 10, 24)
        y = 50
        for kind, t0 in self.open.items():
            text(f"{LABEL[kind]} started at {fmt(t0)} - press again at the end", 10, y, COLOUR[kind], 0.6, 2)
            y += 26
        near = [r for r in self.labels if r["t0"] - 0.5 <= self.t <= r["t1"] + 0.5]
        for r in near:
            text(f"{LABEL[r['kind']]}", w - 160, 24 + 24 * near.index(r), COLOUR[r["kind"]], 0.6, 2)
        if self.show_help:
            box_h = 22 * len(HELP) + 16
            overlay = img.copy()
            cv2.rectangle(overlay, (0, h - box_h), (w, h), (0, 0, 0), -1)
            img = cv2.addWeighted(overlay, 0.55, img, 0.45, 0)
            for k, line in enumerate(HELP):
                cv2.putText(img, line, (10, h - box_h + 24 + 22 * k), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        # timeline: your own labels only, never the detected ones
        bar = np.full((BAR_H, w, 3), 40, np.uint8)
        for r in self.labels:
            x0, x1 = int(r["t0"] / self.duration * w), int(r["t1"] / self.duration * w)
            cv2.rectangle(bar, (x0, 8), (max(x1, x0 + 2), BAR_H - 8), COLOUR[r["kind"]], -1)
        for kind, t0 in self.open.items():
            x0 = int(t0 / self.duration * w)
            cv2.rectangle(bar, (x0, 8), (max(int(self.t / self.duration * w), x0 + 2), BAR_H - 8), COLOUR[kind], 1)
        x = int(self.t / self.duration * w)
        cv2.line(bar, (x, 0), (x, BAR_H), (255, 255, 255), 2)
        return np.vstack([img, bar])

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and y >= self.frame.shape[0] * self.scale:
            self.seek(x / (self.frame.shape[1] * self.scale) * self.n)

    # ---- main loop ----
    def run(self):
        win = "Jerry events (h: help, q: quit)"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win, self.on_mouse)
        step = max(1, round(self.fps))
        while True:
            if self.playing:
                self.advance()
            cv2.imshow(win, self.render())
            key = cv2.waitKey(10 if self.playing else 30) & 0xFF
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1 or key in (ord("q"), 27):
                break
            if key == ord(" "):
                self.playing = not self.playing
                self.seek(self.pos)
            elif key in (ord("a"), ord("d"), ord("A"), ord("D")):
                jump = step * (5 if key in (ord("A"), ord("D")) else 1)
                self.seek(self.pos + (jump if key in (ord("d"), ord("D")) else -jump))
            elif key in (ord(","), ord(".")):
                self.playing = False
                self.seek(self.pos + (1 if key == ord(".") else -1))
            elif key in (ord("["), ord("]")):
                self.speed = int(np.clip(self.speed + (1 if key == ord("]") else -1), 0, len(SPEEDS) - 1))
                self.seek(self.pos)
            elif key in KINDS:
                self.mark(key)
            elif key == ord("u"):
                self.undo()
            elif key == ord("h"):
                self.show_help = not self.show_help
        cv2.destroyAllWindows()
        save(self.out_path, self.labels)
        if self.open:
            print(f"Unfinished (not saved): {', '.join(LABEL[k] for k in self.open)}")
        print(f"{len(self.labels)} labels saved to {self.out_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", default=str(ROOT / "data" / "tomAndJerry.mp4"))
    p.add_argument("--annotator", default="me", help="your name: labels go to outputs/eval/events_gt_<name>.csv")
    p.add_argument("--out", default=None, help="labels CSV (default: outputs/eval/events_gt_<annotator>.csv)")
    p.add_argument("--scale", type=float, default=2.0, help="window size relative to the video")
    p.add_argument("--snapshot", default=None, help=argparse.SUPPRESS)  # render one frame to a file (testing)
    args = p.parse_args()
    out = Path(args.out) if args.out else ROOT / "outputs" / "eval" / f"events_gt_{args.annotator}.csv"
    tool = Annotator(args.video, out, args.scale)
    if args.snapshot:
        tool.seek(int(41 * tool.fps))
        tool.open["gesture"] = 39.5
        cv2.imwrite(args.snapshot, tool.render())
        return
    print(f"{len(tool.labels)} labels loaded from {out}" if tool.labels else f"New labels file: {out}")
    tool.run()


if __name__ == "__main__":
    main()
