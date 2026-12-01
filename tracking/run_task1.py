"""
The whole Task 1 tracking from the saved clicks, in one go (best on a GPU, e.g. Google Colab):

  1. SAM2 tracks every clicked shot                       track_full.py --no-annotate
     (copied to outputs/yolo/sam2_only/ as the baseline)
  2. YOLO training set from those SAM2 masks              yolo_jerry.py dataset
  3. YOLO training                                        yolo_jerry.py train
  4. YOLO detections on all frames                        yolo_jerry.py detect
  5. Repair of the SAM2 tracking with the YOLO boxes      track_full.py --no-annotate --yolo
  6. Comparison SAM2 only vs SAM2 + YOLO                  tracking_quality.py -> outputs/yolo/quality.md

The clicks (prompts.json), frames and shots are used as they are; click first with track_full.py (--annotate-only).
--fresh deletes the earlier tracking (masks, YOLO boxes and prompts) so that everything is recomputed; without it,
shots already tracked are kept.

Usage (from the project root):
  python tracking/run_task1.py --fresh
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def run(*cmd):
    print(f"\n=== {' '.join(cmd)}", flush=True)
    subprocess.run([sys.executable, *cmd], cwd=HERE, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fresh", action="store_true", help="delete the earlier tracking and recompute everything")
    p.add_argument("--ckpt-dir", default=str(ROOT / "sam2" / "checkpoints"), help="SAM2 checkpoints")
    args = p.parse_args()
    out, yolo = ROOT / "outputs" / "full", ROOT / "outputs" / "yolo"
    if not (out / "prompts.json").exists():
        raise SystemExit(f"No clicks in {out / 'prompts.json'}; click first with track_full.py")
    if args.fresh:
        shutil.rmtree(out / "masks", ignore_errors=True)
        for name in ("yolo_boxes.csv", "yolo_prompts.json"):
            (out / name).unlink(missing_ok=True)
        print("Earlier tracking deleted (masks, YOLO boxes and prompts)")
    sam2 = ["--ckpt-dir", args.ckpt_dir]
    run("track_full.py", "--no-annotate", *sam2)
    base = yolo / "sam2_only"
    shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True)
    shutil.copytree(out / "masks", base / "masks")
    shutil.copyfile(out / "jerry_full.csv", base / "jerry_full.csv")
    run("yolo_jerry.py", "dataset")
    run("yolo_jerry.py", "train")
    run("yolo_jerry.py", "detect")
    run("track_full.py", "--no-annotate", "--yolo", *sam2)
    run("tracking_quality.py", str(base / "jerry_full.csv"), str(out / "jerry_full.csv"), "--names", "sam2", "yolo",
        "--out", str(out), "--md", str(yolo / "quality.md"))


if __name__ == "__main__":
    main()
