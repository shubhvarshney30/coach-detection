"""Quick dataset analysis for extracted Roboflow YOLO exports."""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def analyze(dataset_dir: Path) -> None:
    data_yaml = yaml.safe_load((dataset_dir / "data.yaml").read_text(encoding="utf-8"))
    print("=== data.yaml ===")
    print(yaml.dump(data_yaml, default_flow_style=False))

    names = data_yaml.get("names", {})
    if isinstance(names, list):
        names = {i: n for i, n in enumerate(names)}

    splits: dict[str, dict] = {}
    for split in ["train", "valid", "val", "test"]:
        img_dir = dataset_dir / split / "images"
        lbl_dir = dataset_dir / split / "labels"
        if not img_dir.exists():
            continue
        imgs = (
            list(img_dir.glob("*.jpg"))
            + list(img_dir.glob("*.png"))
            + list(img_dir.glob("*.jpeg"))
        )
        labels = list(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []
        splits[split] = {
            "images": len(imgs),
            "labels": len(labels),
            "img_dir": img_dir,
            "lbl_dir": lbl_dir,
        }

    print("=== SPLITS ===")
    for split, info in splits.items():
        print(f"{split}: images={info['images']} labels={info['labels']}")

    class_counts: Counter = Counter()
    boxes_per_image: list[int] = []
    missing_labels = 0
    missing_images = 0
    invalid_lines = 0
    empty_labels = 0
    coords_oob = 0
    sample_sizes: Counter = Counter()

    for info in splits.values():
        img_dir, lbl_dir = info["img_dir"], info["lbl_dir"]
        for img in sorted(img_dir.glob("*")):
            if img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            lbl = lbl_dir / f"{img.stem}.txt"
            if not lbl.exists():
                missing_labels += 1
                continue
            try:
                with Image.open(img) as im:
                    sample_sizes[(im.width, im.height)] += 1
            except Exception:
                pass

            lines = [
                ln.strip()
                for ln in lbl.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            if not lines:
                empty_labels += 1

            for ln in lines:
                parts = ln.split()
                if len(parts) != 5:
                    invalid_lines += 1
                    continue
                cls = int(float(parts[0]))
                vals = list(map(float, parts[1:]))
                class_counts[cls] += 1
                if any(v < 0 or v > 1 for v in vals):
                    coords_oob += 1

            boxes_per_image.append(len(lines))

        for lbl in lbl_dir.glob("*.txt"):
            if not any((img_dir / f"{lbl.stem}{ext}").exists() for ext in (".jpg", ".png", ".jpeg")):
                missing_images += 1

    print("=== ANNOTATIONS ===")
    total_boxes = sum(class_counts.values())
    print(f"Total bounding boxes: {total_boxes}")
    print("Boxes per class:")
    for cls_id, cnt in sorted(class_counts.items()):
        name = names.get(cls_id, f"class_{cls_id}")
        pct = 100 * cnt / total_boxes if total_boxes else 0
        print(f"  {cls_id:2d} {name:16s}: {cnt:5d} ({pct:5.1f}%)")

    if boxes_per_image:
        print(
            f"Boxes per image: min={min(boxes_per_image)} "
            f"max={max(boxes_per_image)} "
            f"avg={sum(boxes_per_image)/len(boxes_per_image):.2f}"
        )
        print(f"Annotated images: {len(boxes_per_image)}")

    print("=== IMAGE SIZES (top 5) ===")
    for sz, cnt in sample_sizes.most_common(5):
        print(f"  {sz[0]}x{sz[1]}: {cnt} images")

    print("=== QUALITY CHECKS ===")
    print(f"Missing label files: {missing_labels}")
    print(f"Missing image files: {missing_images}")
    print(f"Invalid label lines: {invalid_lines}")
    print(f"Out-of-range coords: {coords_oob}")
    print(f"Empty label files: {empty_labels}")

    # ATCR relevance
    print("=== ATCR PROJECT FIT ===")
    coach_like = {
        "passcar", "passengine", "wagon", "electric-railcar",
        "autorack", "boxcar", "flatcar", "gondola", "tanker", "tank",
        "intermodal1", "intermodal2", "container-large", "flatbed-wagon",
    }
    skip_or_low = {"tram", "engine", "locomotive", "semitrailer"}

    coach_boxes = 0
    low_relevance = 0
    for cls_id, cnt in class_counts.items():
        name = names.get(cls_id, "").lower()
        if name in skip_or_low:
            low_relevance += cnt
        else:
            coach_boxes += cnt

    total_images = sum(s["images"] for s in splits.values())
    print(f"Total images: {total_images}")
    print(f"Boxes mappable to 'coach' (class 0): {coach_boxes}")
    print(f"Low-relevance boxes (tram/engine/loco): {low_relevance}")
    print(f"coach-label boxes (class 1): 0 — not in this dataset")
    print("Recommended: remap all wagon/car classes -> coach; annotate coach-label separately")


def main():
    parser = argparse.ArgumentParser(description="Analyze Roboflow YOLOv8 dataset exports")
    parser.add_argument("--dataset", default=None, help="Path relative to project root")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Analyze all extracted datasets under data/detection_dataset/",
    )
    args = parser.parse_args()

    if args.all:
        base = ROOT / "data" / "detection_dataset"
        dirs = sorted(
            p for p in base.iterdir()
            if p.is_dir() and (p / "data.yaml").exists()
        )
        if not dirs:
            sys.exit("No extracted datasets found.")
        for d in dirs:
            print("\n" + "=" * 60)
            print(f"DATASET: {d.name}")
            print("=" * 60)
            analyze(d)
        return

    dataset = args.dataset or "data/detection_dataset/RailCarsV2_3.yolov8"
    analyze(ROOT / Path(dataset))


if __name__ == "__main__":
    main()
