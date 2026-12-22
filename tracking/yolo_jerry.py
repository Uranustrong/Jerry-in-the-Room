"""
A YOLO detector for Jerry, trained on the SAM2 tracking of this video. It gives track_full.py --yolo box prompts.

No YOLO model knows Jerry out of the box, so it is trained on this video. The labels come from the SAM2 masks that
already exist (outputs/full/masks/), without the frames that look wrong:
  - glitches (jumps, size jumps, flicker: see jerry_masks.py) and their neighbours
  - masks in several pieces (largest piece under --min-blob of the pixels) or tiny masks
  - stretches without a click: after Jerry was gone, SAM2 sometimes picks up something else on its own (a lamp)
Frames of the shots marked "skip" (Jerry not in the shot) are the negatives: they teach it to say "no Jerry", also
when only Tom is there. A few whole shots are kept out of training (validation) to see how it does on unseen shots.

Steps (from the project root):
  python tracking/yolo_jerry.py dataset     # -> outputs/yolo/dataset/ (images are hard links to the frames)
  python tracking/yolo_jerry.py train       # -> models/jerry_yolo.pt (GPU: ~15 min; CPU: many hours)
  python tracking/yolo_jerry.py detect      # -> outputs/full/yolo_boxes.csv (frame, time_s, shot, conf, box)
The trained model is in the repo (models/jerry_yolo.pt), so dataset / train are only needed to retrain it.
Then: python tracking/track_full.py --no-annotate --yolo
"""
import argparse
import csv
import os
import shutil
from pathlib import Path

import numpy as np

import jerry_masks as jm

ROOT = Path(__file__).resolve().parent.parent


def frame_table(out, shots, prompts):
    """Per-frame arrays over the whole video from the SAM2 masks: shot, visible, cx, cy, area, box, blob share."""
    n = shots[-1][1]
    t = {"shot": np.zeros(n, int), "visible": np.zeros(n, bool), "cx": np.full(n, np.nan), "cy": np.full(n, np.nan),
         "area": np.zeros(n), "blob": np.zeros(n), "box": [None] * n, "tracked": np.zeros(n, bool)}
    for sid, (a, b) in enumerate(shots):
        t["shot"][a:b] = sid
        masks = jm.shot_masks(out, sid) if prompts.get(str(sid)) else None
        if masks is None:
            continue
        t["tracked"][a:b] = True
        for k, m in enumerate(masks):
            box = jm.mask_box(m)
            if box is None:
                continue
            gi = a + k
            t["visible"][gi], t["box"][gi], t["area"][gi] = True, box, float(m.sum())
            t["cx"][gi], t["cy"][gi] = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            t["blob"][gi] = jm.main_blob_share(m)
    return t


def cmd_dataset(args):
    out, ds = Path(args.out), Path(args.dataset)
    shots = jm.load_json(out / "shots.json")["shots"]
    prompts = jm.load_json(out / "prompts.json", {})
    frames = sorted(f for f in os.listdir(out / "frames") if f.endswith(".jpg"))
    import cv2
    h, w = cv2.imread(str(out / "frames" / frames[0])).shape[:2]
    print("Reading the SAM2 masks ...")
    t = frame_table(out, shots, prompts)
    flags = jm.glitches(t["shot"], t["visible"], t["cx"], t["cy"], t["area"])
    bad = flags["jump"] | flags["size"] | flags["flicker"]
    bad[:-1] |= bad[1:].copy()  # and their neighbours
    bad[1:] |= bad[:-1].copy()
    trusted = jm.in_clicked_runs(t["shot"], t["visible"], jm.clicked_frames(prompts))
    good = trusted & ~bad & (t["blob"] >= args.min_blob) & (t["area"] >= args.min_area)
    skipped = [int(s) for s, pr in prompts.items() if pr is None]
    negatives = [gi for s in skipped for gi in range(*shots[s])][::args.neg_step]
    positives = list(np.flatnonzero(good))[::args.pos_step]
    val = set(args.val_shots)
    shutil.rmtree(ds, ignore_errors=True)
    for split in ("train", "val"):
        (ds / "images" / split).mkdir(parents=True)
        (ds / "labels" / split).mkdir(parents=True)
    count = {"train": [0, 0], "val": [0, 0]}
    for gi in positives + negatives:
        split = "val" if t["shot"][gi] in val else "train"
        name = frames[gi]
        src = (out / "frames" / name).resolve()
        dst = ds / "images" / split / name
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)
        label = ""
        if t["visible"][gi] and good[gi]:
            x1, y1, x2, y2 = t["box"][gi]
            label = f"0 {(x1 + x2 + 1) / 2 / w:.6f} {(y1 + y2 + 1) / 2 / h:.6f} {(x2 - x1 + 1) / w:.6f} {(y2 - y1 + 1) / h:.6f}\n"
            count[split][0] += 1
        else:
            count[split][1] += 1
        (ds / "labels" / split / (Path(name).stem + ".txt")).write_text(label)
    (ds / "data.yaml").write_text(f"path: {ds.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
                                  "names:\n  0: jerry\n")
    n_vis = int(t["visible"].sum())
    print(f"Jerry visible (SAM2) in {n_vis} frames; {int(good.sum())} kept as labels, "
          f"{n_vis - int(good.sum())} left out (glitches, pieces, tiny, no click)")
    for split, (pos, neg) in count.items():
        print(f"  {split}: {pos} frames with Jerry, {neg} without")
    print(f"Wrote {ds / 'data.yaml'}")


def cmd_train(args):
    from ultralytics import YOLO
    project = Path(args.dataset).parent
    model = YOLO(args.weights)
    model.train(data=str(Path(args.dataset) / "data.yaml"), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=args.device, workers=args.workers, patience=args.patience, project=str(project),
                name="train", exist_ok=True, seed=0, plots=True, cache="ram")
    best = project / "train" / "weights" / "best.pt"
    Path(args.model).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(best, args.model)
    print(f"Best weights -> {args.model}")


def cmd_detect(args):
    from ultralytics import YOLO
    out = Path(args.out)
    shots = jm.load_json(out / "shots.json")["shots"]
    fps = jm.load_json(out / "meta.json")["fps"]
    frames = sorted(f for f in os.listdir(out / "frames") if f.endswith(".jpg"))
    shot_of = np.zeros(len(frames), int)
    for sid, (a, b) in enumerate(shots):
        shot_of[a:b] = sid
    model = YOLO(args.model)
    path = out / "yolo_boxes.csv"
    n_det = 0
    with open(path, "w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["frame", "time_s", "shot", "conf", "x1", "y1", "x2", "y2"])
        for s in range(0, len(frames), args.batch):
            paths = [str(out / "frames" / name) for name in frames[s:s + args.batch]]
            results = model.predict(paths, conf=args.conf, imgsz=args.imgsz, max_det=3, device=args.device,
                                    verbose=False)
            for k, r in enumerate(results):
                gi = s + k
                for conf, box in zip(r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
                    cw.writerow([gi, round(gi / fps, 3), int(shot_of[gi]), round(conf, 3)] + [round(v, 1) for v in box])
                n_det += 1 if len(r.boxes) else 0
            print(f"\r  {min(s + args.batch, len(frames))}/{len(frames)} frames", end="", flush=True)
    print(f"\nJerry detected in {n_det}/{len(frames)} frames -> {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["dataset", "train", "detect"])
    p.add_argument("--out", default=str(ROOT / "outputs" / "full"), help="track_full.py output folder")
    p.add_argument("--dataset", default=str(ROOT / "outputs" / "yolo" / "dataset"))
    p.add_argument("--model", default=str(ROOT / "models" / "jerry_yolo.pt"),
                   help="trained weights (in the repo; train overwrites them)")
    p.add_argument("--val-shots", type=int, nargs="*", default=[10, 13, 22, 29, 36, 44],
                   help="shots kept out of training to check the detector on unseen shots")
    p.add_argument("--min-blob", type=float, default=0.9, help="min share of the mask in its largest piece")
    p.add_argument("--min-area", type=float, default=30, help="min mask area (pixels)")
    p.add_argument("--pos-step", type=int, default=1,
                   help="use every n-th labelled frame (2 = half the frames: faster training on a CPU)")
    p.add_argument("--neg-step", type=int, default=3, help="use every n-th frame of the skipped shots as negative")
    p.add_argument("--weights", default="yolo11n.pt", help="pretrained weights to start from")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=20, help="stop if validation does not improve for this many epochs")
    p.add_argument("--imgsz", type=int, default=640, help="network input size (frames are 640 x 360)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default=None, help="cpu, or 0 for the first CUDA GPU (default: the GPU if there is one)")
    p.add_argument("--conf", type=float, default=0.1, help="detect: lowest confidence written")
    args = p.parse_args()
    if args.device is None:
        import torch
        args.device = "0" if torch.cuda.is_available() else "cpu"
    {"dataset": cmd_dataset, "train": cmd_train, "detect": cmd_detect}[args.step](args)


if __name__ == "__main__":
    main()
