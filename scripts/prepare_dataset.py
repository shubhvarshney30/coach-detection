"""
Split annotated YOLO dataset into train/val and write data.yaml.

Expects Roboflow/CVAT export layout:
    data/detection_dataset/
        images/   (*.jpg)
        labels/   (*.txt)

Or flat:
    data/detection_dataset/all_images/
    data/detection_dataset/all_labels/

Usage:
    python scripts/prepare_dataset.py
    python scripts/prepare_dataset.py --val-ratio 0.15
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def find_image_label_pairs(src_images: Path, src_labels: Path) -> list[tuple[Path, Path]]:
    pairs = []
    for img in sorted(src_images.glob("*.jpg")) + sorted(src_images.glob("*.png")):
        label = src_labels / f"{img.stem}.txt"
        if label.exists():
            pairs.append((img, label))
    return pairs


def main():
    parser = argparse.ArgumentParser(description="Prepare YOLO train/val split")
    parser.add_argument("--src-images", default="data/detection_dataset/images")
    parser.add_argument("--src-labels", default="data/detection_dataset/labels")
    parser.add_argument("--dest", default="data/detection_dataset")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    src_images = ROOT / args.src_images
    src_labels = ROOT / args.src_labels
    dest = ROOT / args.dest

    pairs = find_image_label_pairs(src_images, src_labels)
    if not pairs:
        raise SystemExit(
            f"No image/label pairs found under {src_images} and {src_labels}.\n"
            "Annotate frames first, then export YOLO format."
        )

    random.seed(args.seed)
    random.shuffle(pairs)
    val_count = max(1, int(len(pairs) * args.val_ratio))
    val_pairs = pairs[:val_count]
    train_pairs = pairs[val_count:]

    for split, split_pairs in [("train", train_pairs), ("val", val_pairs)]:
        img_dir = dest / "images" / split
        lbl_dir = dest / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for img, lbl in split_pairs:
            shutil.copy2(img, img_dir / img.name)
            shutil.copy2(lbl, lbl_dir / lbl.name)

    data_yaml = {
        "path": str(dest.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "coach", 1: "coach-label"},
    }
    yaml_path = dest / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(data_yaml, f, default_flow_style=False)

    print(f"Train: {len(train_pairs)} | Val: {len(val_pairs)}")
    print(f"Wrote {yaml_path}")
    print("Next: python train_detector.py")


if __name__ == "__main__":
    main()
