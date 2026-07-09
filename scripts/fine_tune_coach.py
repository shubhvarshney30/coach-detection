"""
Fine-tune YOLO coach detector on merged dataset (videos 5-10 frames).

Prerequisites:
  1. python scripts/extract_frames_for_training.py
  2. Label frames in Roboflow, export YOLOv8 zip to data/ATCR-Indian-Coaches-v2.yolov8.zip
  3. Unzip export to data/ATCR-Indian-Coaches-v2.yolov8/

Usage:
    python scripts/fine_tune_coach.py
    python scripts/fine_tune_coach.py --epochs 50 --device cpu
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V2_ZIP = ROOT / "data" / "ATCR-Indian-Coaches-v2.yolov8.zip"
V2_DIR = ROOT / "data" / "ATCR-Indian-Coaches-v2.yolov8"
MODEL_SRC = ROOT / "models" / "yolo_coach.pt"
MODEL_DST = ROOT / "models" / "yolo_coach.pt"


def _ensure_v2_dataset() -> Path:
    if V2_DIR.exists() and (V2_DIR / "data.yaml").exists():
        return V2_DIR
    if V2_ZIP.exists():
        print(f"Extracting {V2_ZIP}...")
        with zipfile.ZipFile(V2_ZIP, "r") as zf:
            zf.extractall(V2_DIR)
        if (V2_DIR / "data.yaml").exists():
            return V2_DIR
    raise SystemExit(
        "Roboflow export not found.\n"
        "1. Run: python scripts/extract_frames_for_training.py\n"
        "2. Label data/frames_new/ in Roboflow\n"
        "3. Export YOLOv8 zip to data/ATCR-Indian-Coaches-v2.yolov8.zip\n"
        "4. Re-run this script"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune yolo_coach.pt on videos 5-10")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--skip-merge", action="store_true")
    args = parser.parse_args()

    if not MODEL_SRC.exists():
        raise SystemExit(f"Base model missing: {MODEL_SRC}\nRun: python scripts/download_model.py")

    v2_path = _ensure_v2_dataset()

    if not args.skip_merge:
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "merge_datasets.py"),
                "--include",
                str(v2_path),
            ],
            check=True,
            cwd=ROOT,
        )
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "prepare_dataset.py"), "--val-ratio", "0.15"],
            check=True,
            cwd=ROOT,
        )

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "train_detector.py"),
            "--model",
            str(MODEL_SRC),
            "--epochs",
            str(args.epochs),
            "--device",
            args.device,
            "--batch",
            str(args.batch),
        ],
        check=True,
        cwd=ROOT,
    )

    runs = sorted((ROOT / "runs" / "detect").glob("train*/weights/best.pt"))
    if runs:
        best = runs[-1]
        shutil.copy2(best, MODEL_DST)
        print(f"Copied fine-tuned weights to {MODEL_DST}")
    else:
        print("Training finished but no best.pt found in runs/detect/")


if __name__ == "__main__":
    main()
