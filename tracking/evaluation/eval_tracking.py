"""
Tracking evaluation against the hand-drawn boxes of label_jerry.py (single-object tracking protocol, OTB / LaSOT style).

Compared trackers (Jerry's box = bounding box of the mask in a frame, no mask = "Jerry not found"):
  SAM2 only          outputs/yolo/sam2_only/masks (tracking from the clicks, before the YOLO repair)
  SAM2 + YOLO        outputs/full/masks (final Task 1 output)
  + colour check     SAM2 + YOLO without the stretches that Task 2 ignores because their colour is not Jerry's
                     (floor_common.not_jerry): what the robot actually follows

Metrics (first labeling pass; frames shown twice are only used for the consistency check). The sample is stratified
(label_jerry.py): most frames come from the shots with Jerry, so the false-detection rate describes those shots;
the shots marked as without Jerry have no masks at all.
  on frames where Jerry is visible:
    IoU                mean and median box overlap (a missing box counts as 0)
    success@0.5        share of frames with IoU >= 0.5
    success AUC        area under the success curve (share of frames with IoU > t, t = 0, 0.05, ..., 1)
    precision@20px     share of frames whose box centre is within 20 px of the labeled centre (640 x 360 frames)
    lost               Jerry visible but no box, or a box on something else (IoU < 0.1)
  on frames without Jerry:
    false detection    a box although Jerry is not in the frame
95 % confidence intervals: cluster bootstrap over shots (frames of one shot are not independent), --boot resamples.
The difference SAM2 + YOLO minus SAM2 only is bootstrapped paired (same resampled shots for both).
Label consistency: the frames labeled twice, IoU between the two boxes and agreement on "Jerry visible".

Usage (from the project root, after labeling):
  python tracking/evaluation/eval_tracking.py
Writes outputs/eval/tracking_eval.md, tracking_eval_frames.csv and tracking_success.png.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # tracking/
import jerry_masks as jm

ROOT = HERE.parent.parent
THRESHOLDS = np.linspace(0, 1, 21)
COLOURS = ["#257de0", "#f47230", "#00b894"]  # validated categorical slots 1-3 (dataviz default palette)


def mask_box(m):
    """Box of a mask in pixel-edge coordinates (x1, y1, x2, y2), comparable to the drawn boxes, or None."""
    b = jm.mask_box(m)
    return None if b is None else (b[0], b[1], b[2] + 1, b[3] + 1)


def predicted_boxes(out_dir, shots, frames):
    """{frame: box or None} for the given frames from out_dir/masks (shot not tracked = no box)."""
    out, cache = {}, {}
    for f in frames:
        sid = next(k for k, (a, b) in enumerate(shots) if a <= f < b)
        if sid not in cache:
            cache[sid] = jm.shot_masks(out_dir, sid)
        masks = cache[sid]
        out[f] = mask_box(masks[f - shots[sid][0]]) if masks is not None else None
    return out


def centre(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def frame_scores(gt, pred):
    """Per-frame record: visible, found, iou, centre error (inf if missing)."""
    vis, found = gt is not None, pred is not None
    iou = jm.iou(gt, pred) if vis and found else 0.0
    err = float(np.linalg.norm(centre(gt) - centre(pred))) if vis and found else np.inf
    return {"visible": vis, "found": found, "iou": iou, "err": err}


def metrics(rows):
    """Metrics over a list of per-frame records (see module doc)."""
    vis = [r for r in rows if r["visible"]]
    absent = [r for r in rows if not r["visible"]]
    ious = np.array([r["iou"] for r in vis]) if vis else np.array([np.nan])
    errs = np.array([r["err"] for r in vis]) if vis else np.array([np.nan])
    out = {
        "mean_iou": float(np.mean(ious)),
        "median_iou": float(np.median(ious)),
        "success_05": float(np.mean(ious >= 0.5)),
        "auc": float(np.mean([np.mean(ious > t) for t in THRESHOLDS])),
        "precision_20": float(np.mean(errs <= 20)),
        "lost": float(np.mean([(not r["found"]) or r["iou"] < 0.1 for r in vis])) if vis else np.nan,
        "lost_missing": float(np.mean([not r["found"] for r in vis])) if vis else np.nan,
        "lost_wrong": float(np.mean([r["found"] and r["iou"] < 0.1 for r in vis])) if vis else np.nan,
        "false_detection": float(np.mean([r["found"] for r in absent])) if absent else np.nan,
    }
    return out


def bootstrap(rows_by_shot, fn, boot, rng):
    """Percentile 95 % interval of fn(rows) over shots resampled with replacement."""
    shots = list(rows_by_shot)
    vals = []
    for _ in range(boot):
        pick = rng.choice(len(shots), len(shots), replace=True)
        rows = [r for k in pick for r in rows_by_shot[shots[k]]]
        v = fn(rows)
        if np.isfinite(v):
            vals.append(v)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (np.nan, np.nan)


def fmt(v, ci=None, pct=True):
    s = (lambda x: f"{100 * x:.1f}") if pct else (lambda x: f"{x:.3f}")
    if not np.isfinite(v):
        return "n/a"
    return s(v) + (f" [{s(ci[0])}, {s(ci[1])}]" if ci and np.isfinite(ci[0]) else "")


def success_plot(curves, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Arial", "font.size": 11})
    fig, ax = plt.subplots(figsize=(6, 4))
    for (name, ys, auc), col in zip(curves, COLOURS):
        ax.plot(THRESHOLDS, ys, color=col, lw=2, label=f"{name} (AUC {100 * auc:.1f})")
    ax.set_xlabel("IoU threshold")
    ax.set_ylabel("share of frames with IoU above it")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, loc="lower left")
    ax.set_title("Success plot (frames with Jerry visible)", loc="left", fontweight="bold")
    fig.savefig(path, dpi=200, bbox_inches="tight")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="inp", default=str(ROOT / "outputs" / "full"), help="final Task 1 output")
    p.add_argument("--sam2-only", default=str(ROOT / "outputs" / "yolo" / "sam2_only"), help="SAM2-only output")
    p.add_argument("--eval", default=str(ROOT / "outputs" / "eval"), help="folder with the sample and the labels")
    p.add_argument("--boot", type=int, default=2000, help="bootstrap resamples")
    p.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    args = p.parse_args()
    inp, ev = Path(args.inp), Path(args.eval)
    sample = json.loads((ev / "tracking_sample.json").read_text())
    labels = json.loads((ev / "tracking_labels.json").read_text())
    shots = json.loads((inp / "shots.json").read_text())["shots"]
    prompts = jm.load_json(inp / "prompts.json", {})
    first = {it["frame"]: labels[f"1:{it['frame']}"] for it in sample["items"]
             if it["pass"] == 1 and f"1:{it['frame']}" in labels}
    missing = len([it for it in sample["items"] if it["pass"] == 1]) - len(first)
    frames = sorted(first)
    gt = {f: (tuple(first[f]["box"]) if first[f]["box"] else None) for f in frames}
    shot_of = {f: next(k for k, (a, b) in enumerate(shots) if a <= f < b) for f in frames}

    sam2 = predicted_boxes(Path(args.sam2_only), shots, frames)
    final = predicted_boxes(inp, shots, frames)
    import floor_common as fc  # only for the colour check of Task 2
    ignored = fc.not_jerry(fc.load_features(inp, "world"))
    robot = {f: (None if ignored[f] else final[f]) for f in frames}
    trackers = [("SAM2 only", sam2), ("SAM2 + YOLO", final), ("+ colour check (robot input)", robot)]

    rows = {name: {f: frame_scores(gt[f], pred[f]) for f in frames} for name, pred in trackers}
    by_shot = {name: {} for name, _ in trackers}
    for name, _ in trackers:
        for f in frames:
            by_shot[name].setdefault(shot_of[f], []).append(rows[name][f])
    rng = np.random.default_rng(args.seed)

    keys = [("mean_iou", "mean IoU"), ("median_iou", "median IoU"), ("success_05", "success@0.5 %"),
            ("auc", "success AUC"), ("precision_20", "precision@20px %"), ("lost", "lost %"),
            ("lost_missing", "  no box %"), ("lost_wrong", "  wrong object %"), ("false_detection", "false detection %")]
    table = {}
    for name, _ in trackers:
        m = metrics(list(rows[name].values()))
        table[name] = {k: (m[k], bootstrap(by_shot[name], lambda r, k=k: metrics(r)[k], args.boot, rng)) for k, _ in keys}

    # paired difference final - SAM2 only, same resampled shots for both
    def diff(k):
        def fn_pairs(pick_rows):
            a = metrics([x for x, _ in pick_rows])[k]
            b = metrics([y for _, y in pick_rows])[k]
            return b - a
        paired = {s: list(zip(by_shot["SAM2 only"][s], by_shot["SAM2 + YOLO"][s])) for s in by_shot["SAM2 only"]}
        point = fn_pairs([r for s in paired for r in paired[s]])
        return point, bootstrap(paired, fn_pairs, args.boot, rng)

    # label consistency (frames labeled twice)
    rep = [it["frame"] for it in sample["items"] if it["pass"] == 2]
    pairs = [(labels.get(f"1:{f}"), labels.get(f"2:{f}")) for f in rep]
    pairs = [(a["box"], b["box"]) for a, b in pairs if a is not None and b is not None]
    agree = np.mean([(a is None) == (b is None) for a, b in pairs]) if pairs else np.nan
    both = [(a, b) for a, b in pairs if a and b]
    self_iou = [jm.iou(tuple(a), tuple(b)) for a, b in both]
    self_err = [float(np.linalg.norm(centre(a) - centre(b))) for a, b in both]

    n_click_frames = len(jm.clicked_frames(prompts))
    n_points = sum(len(c["points"]) for pr in prompts.values() if pr for c in pr["clicks"])
    n_clicked_shots = sum(1 for pr in prompts.values() if pr and pr.get("clicks"))

    n_vis = sum(1 for f in frames if gt[f] is not None)
    jerry_shots = {k for k in range(len(shots)) if prompts.get(str(k)) and prompts[str(k)].get("clicks")}
    n_in_jerry = sum(1 for f in frames if shot_of[f] in jerry_shots)
    lines = ["# Tracking evaluation", "",
             f"Hand-labeled frames: {len(frames)} ({n_vis} with Jerry, {len(frames) - n_vis} without). Stratified random "
             f"sample (seed {sample['seed']}): {n_in_jerry} frames from the {len(jerry_shots)} shots with Jerry, "
             f"{len(frames) - n_in_jerry} from the {len(shots) - len(jerry_shots)} shots marked as without him; inside "
             f"each group in proportion to shot length. Frames with SAM2 clicks excluded."
             + (f" {missing} sample frames not labeled yet." if missing else ""),
             f"Annotation effort of the tracker: {n_points} click points on {n_click_frames} frames in {n_clicked_shots} "
             f"of {len(shots)} shots (the other shots were marked as without Jerry).",
             f"95 % confidence intervals in brackets: cluster bootstrap over shots ({args.boot} resamples).", "",
             "| metric | " + " | ".join(n for n, _ in trackers) + " |",
             "|---|" + "---|" * len(trackers)]
    for k, label in keys:
        pct = k not in ("mean_iou", "median_iou", "auc")
        lines.append(f"| {label} | " + " | ".join(fmt(table[n][k][0], table[n][k][1], pct=pct) for n, _ in trackers) + " |")
    lines += ["", "IoU, success and precision: frames with Jerry visible (a missing box counts as IoU 0). "
                  "Lost: visible but no box or IoU < 0.1. False detection: frames without Jerry that have a box.", "",
              "## Effect of the YOLO repair (SAM2 + YOLO minus SAM2 only, paired)", "",
              "| metric | difference |", "|---|---|"]
    for k, label in (("mean_iou", "mean IoU"), ("success_05", "success@0.5 (points)"), ("lost", "lost (points)"),
                     ("false_detection", "false detection (points)")):
        d, ci = diff(k)
        pct = k != "mean_iou"
        sc = 100 if pct else 1
        lines.append(f"| {label} | {d * sc:+.{1 if pct else 3}f} [{ci[0] * sc:+.{1 if pct else 3}f}, "
                     f"{ci[1] * sc:+.{1 if pct else 3}f}] |")
    lines += ["", "## Label consistency (frames labeled twice, without seeing the first label)", "",
              f"- frames: {len(pairs)}; same answer on \"Jerry visible\": {fmt(agree)} %",
              f"- boxes of both passes: mean IoU {np.mean(self_iou):.3f} (min {np.min(self_iou):.3f}), "
              f"centre difference {np.mean(self_err):.1f} px on average" if both else "- no frame with a box in both passes",
              "", "This is how precisely the ground truth itself is drawn: tracker IoUs close to it are within labeling noise."]
    (ev / "tracking_eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    with open(ev / "tracking_eval_frames.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "time_s", "shot", "gt_box"] + [f"{n} {c}" for n, _ in trackers for c in ("box", "iou", "centre_err_px")])
        fps = json.loads((inp / "meta.json").read_text())["fps"]
        for f in frames:
            row = [f, f"{f / fps:.3f}", shot_of[f], gt[f]]
            for n, pred in trackers:
                r = rows[n][f]
                row += [None if pred[f] is None else tuple(round(v, 1) for v in pred[f]), f"{r['iou']:.3f}",
                        "" if not np.isfinite(r["err"]) else f"{r['err']:.1f}"]
            w.writerow(row)

    curves = []
    for n, _ in trackers:
        ious = np.array([r["iou"] for r in rows[n].values() if r["visible"]])
        curves.append((n, [np.mean(ious > t) for t in THRESHOLDS], table[n]["auc"][0]))
    success_plot(curves, ev / "tracking_success.png")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
