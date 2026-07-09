"""
Report coach vs coach-label annotation coverage (Priority C helper).

Usage:
    python scripts/label_coverage_report.py
    python scripts/label_coverage_report.py --dataset data/detection_dataset/ATCR-Indian-Coaches.yolov8
"""
from __future__ import annotations

import argparse
import collections
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET_LABEL_IMAGES = 500


def count_classes(label_dir: Path) -> tuple[collections.Counter, collections.Counter]:
    boxes = collections.Counter()
    images = collections.Counter()
    if not label_dir.exists():
        return boxes, images
    for p in label_dir.glob("*.txt"):
        seen = set()
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            cls = int(line.split()[0])
            boxes[cls] += 1
            seen.add(cls)
        for cls in seen:
            images[cls] += 1
    return boxes, images


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default="data/detection_dataset/ATCR-Indian-Coaches.yolov8",
        help="YOLO dataset root with train/valid/test splits",
    )
    args = parser.parse_args()
    ds = ROOT / args.dataset

    print(f"Dataset: {ds}")
    print(f"Target: >= {TARGET_LABEL_IMAGES} images with coach-label (class 1)\n")

    total_label_images = 0
    for split in ("train", "valid", "test", "val"):
        lbl = ds / split / "labels"
        if not lbl.exists():
            continue
        boxes, images = count_classes(lbl)
        total_label_images += images[1]
        print(
            f"{split:6}  images_with_coach={images[0]:4}  "
            f"images_with_label={images[1]:4}  "
            f"boxes_coach={boxes[0]:5}  boxes_label={boxes[1]:5}"
        )

    print()
    gap = max(0, TARGET_LABEL_IMAGES - total_label_images)
    print(f"Images with coach-label: {total_label_images}")
    print(f"Still needed for target: {gap}")
    if gap:
        print(
            "Next: extract frames (scripts/extract_frames.py) and annotate "
            "coach-label in Roboflow/CVAT, then retrain with train_detector.py "
            "(default yolov8s)."
        )
    else:
        print("Label coverage target met. Retrain: python train_detector.py")


if __name__ == "__main__":
    main()
