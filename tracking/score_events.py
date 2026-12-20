"""
Score the detected Jerry events against hand labels (annotate_events.py): precision, recall and timing error per
event kind.

  python tracking/score_events.py outputs/eval/events_gt_me.csv path/to/full/floor_variants/events_world.json
  python tracking/score_events.py gt_me.csv gt_artur.csv     # agreement between two annotators
  ... --md outputs/eval/events_eval.md                          # also write the tables as Markdown

Matching: a detection and a label match if they are the same kind and their times fit, i.e. the intervals
overlap once each is widened by --tol seconds (startle: a moment, so the two moments are at most --tol apart).
Each label matches at most one detection and vice versa; closer onsets are paired first.
Timing error = detected onset - labelled onset (positive = the detector is late); for a wind-up the onset is the
moment he runs off, which is what the robot motion has to meet.
Only labels and detections inside the labelled span (first to last label, or --start / --end) are counted.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

KINDS = ["startle", "steps", "gesture", "windup"]
LABEL = {"startle": "startle", "steps": "slow steps", "gesture": "gesture", "windup": "wind-up"}


def load(path):
    """[{kind, t0, t1}] from an events_world.json or a labels CSV."""
    path = Path(path)
    if path.suffix == ".json":
        rows = json.loads(path.read_text())
        rows = rows["events"] if isinstance(rows, dict) else rows
        return [{"kind": r["kind"], "t0": float(r["t0"]), "t1": float(r["t1"])} for r in rows]
    with open(path, newline="") as f:
        return [{"kind": r["kind"], "t0": float(r["t0"]), "t1": float(r["t1"])} for r in csv.DictReader(f)]


def onset(e):
    return e["t1"] if e["kind"] == "windup" else e["t0"]


def overlap(a, b, tol):
    return a["t0"] - tol <= b["t1"] and b["t0"] - tol <= a["t1"]


def match(gt, det, tol, same_kind=True):
    """Greedy one-to-one matching, closest onsets first. Returns [(gt index, det index)]."""
    pairs = sorted((abs(onset(g) - onset(d)), i, j) for i, g in enumerate(gt) for j, d in enumerate(det)
                   if (not same_kind or g["kind"] == d["kind"]) and overlap(g, d, tol))
    used_g, used_d, out = set(), set(), []
    for _, i, j in pairs:
        if i not in used_g and j not in used_d:
            used_g.add(i)
            used_d.add(j)
            out.append((i, j))
    return out


def ratio(a, b):
    return a / b if b else float("nan")


def pct(x):
    return "-" if np.isnan(x) else f"{100 * x:.0f} %"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("labels", help="hand labels (CSV from annotate_events.py)")
    p.add_argument("detected", help="events_world.json, or a second labels CSV for annotator agreement")
    p.add_argument("--tol", type=float, default=0.5, help="time tolerance in seconds")
    p.add_argument("--start", type=float, default=None, help="only count from this time (s)")
    p.add_argument("--end", type=float, default=None, help="only count up to this time (s)")
    p.add_argument("--md", default=None, help="also write the result as Markdown to this file")
    args = p.parse_args()

    gt, det = load(args.labels), load(args.detected)
    if not gt:
        raise SystemExit(f"No labels in {args.labels}")
    start = args.start if args.start is not None else min(e["t0"] for e in gt) - args.tol
    end = args.end if args.end is not None else max(e["t1"] for e in gt) + args.tol
    gt = [e for e in gt if start <= onset(e) <= end]
    outside = sum(1 for e in det if not start <= onset(e) <= end)
    det = [e for e in det if start <= onset(e) <= end]
    if outside:
        print(f"Note: {outside} detection(s) outside {start:.1f}-{end:.1f} s are not counted; if you labelled the "
              "whole video, pass --start 0 --end <video length>\n")

    pairs = match(gt, det, args.tol)
    rows, errors_all = [], []
    for kind in KINDS + ["all"]:
        g = [i for i, e in enumerate(gt) if kind in ("all", e["kind"])]
        d = [j for j, e in enumerate(det) if kind in ("all", e["kind"])]
        tp = [(i, j) for i, j in pairs if i in g]
        err = [onset(det[j]) - onset(gt[i]) for i, j in tp]
        prec, rec = ratio(len(tp), len(d)), ratio(len(tp), len(g))
        f1 = ratio(2 * prec * rec, prec + rec) if len(tp) else float("nan")
        rows.append([LABEL.get(kind, "all events"), len(g), len(d), len(tp), pct(prec), pct(rec), pct(f1),
                     f"{np.mean(err):+.2f}" if err else "-", f"{np.mean(np.abs(err)):.2f}" if err else "-"])
        if kind == "all":
            errors_all = err

    # Wrong kind: a missed label that a leftover detection of another kind covers
    matched_g, matched_d = {i for i, _ in pairs}, {j for _, j in pairs}
    left_g = [i for i in range(len(gt)) if i not in matched_g]
    left_d = [j for j in range(len(det)) if j not in matched_d]
    cross = match([gt[i] for i in left_g], [det[j] for j in left_d], args.tol, same_kind=False)
    confusions = [(gt[left_g[a]], det[left_d[b]]) for a, b in cross]

    head = ["event", "labelled", "detected", "matched", "precision", "recall", "F1", "timing error (s)",
            "abs. timing error (s)"]
    lines = [f"Span {start:.1f}-{end:.1f} s, tolerance {args.tol} s; labels: {args.labels}; detected: {args.detected}",
             "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    if errors_all:
        lines += ["", f"Timing error over all matches: median {np.median(errors_all):+.2f} s "
                      f"(positive = detector late)"]
    if confusions:
        lines += ["", "Found, but as another kind: " + "; ".join(
            f"{LABEL[g['kind']]} at {onset(g):.1f} s detected as {LABEL[d['kind']]}" for g, d in confusions)]
    missed = [gt[i] for i in left_g if all(gt[i] is not g for g, _ in confusions)]
    false = [det[j] for j in left_d if all(det[j] is not d for _, d in confusions)]
    lines += ["", "Missed (labelled, not detected): " + (", ".join(
        f"{LABEL[e['kind']]} {onset(e):.1f} s" for e in missed) or "none"),
        "False alarms (detected, not labelled): " + (", ".join(
            f"{LABEL[e['kind']]} {onset(e):.1f} s" for e in false) or "none")]
    text = "\n".join(lines)
    print(text)
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text("# Event detection vs hand labels\n\n" + text + "\n")
        print(f"\nWrote {args.md}")


if __name__ == "__main__":
    main()
