"""
Merge multiple Roboflow YOLO exports into a single ATCR training set.

- Remaps all source classes to ATCR class 0 (coach)
- Converts Indian Railway OBB polygon labels to axis-aligned YOLO bbox
- Prefixes filenames to avoid collisions across datasets

Usage:
    python scripts/merge_datasets.py
    python scripts/merge_datasets.py --dry-run
    python scripts/merge_datasets.py --clean   # wipe dest before merge
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEST_IMAGES = ROOT / "data" / "detection_dataset" / "images"
DEST_LABELS = ROOT / "data" / "detection_dataset" / "labels"

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


@dataclass
class DatasetStats:
    name: str
    images_copied: int = 0
    boxes_kept: int = 0
    boxes_dropped: int = 0
    empty_labels: int = 0
    invalid_obb: int = 0


@dataclass
class DatasetConfig:
    name: str
    prefix: str
    src: str
    splits: list[str]
    label_format: str  # "bbox" | "obb"
    remap: dict[int, int] | str  # "all_to_0" or {src_id: dst_id}
    drop_classes: list[int] = field(default_factory=list)


DATASETS: list[DatasetConfig] = [
    DatasetConfig(
        name="RailCarsV2_3",
        prefix="RC_",
        src="data/detection_dataset/RailCarsV2_3.yolov8",
        splits=["train"],
        label_format="bbox",
        remap="all_to_0",
        drop_classes=[],
    ),
    DatasetConfig(
        name="Train",
        prefix="TR_",
        src="data/detection_dataset/Train.yolov8",
        splits=["train", "valid"],
        label_format="bbox",
        remap={0: 0, 2: 0},
        drop_classes=[1],
    ),
    DatasetConfig(
        name="RailFreight",
        prefix="RF_",
        src="data/detection_dataset/Rail Freight.yolov8",
        splits=["train"],
        label_format="bbox",
        remap="all_to_0",
        drop_classes=[],
    ),
    DatasetConfig(
        name="IndianRailway",
        prefix="IR_",
        src="data/detection_dataset/Indian Railway.yolov8",
        splits=["train", "valid", "test"],
        label_format="obb",
        remap={2: 0},
        drop_classes=[0, 1],
    ),
]


def win_long_path(path: Path) -> str:
    resolved = str(path.resolve())
    if resolved.startswith("\\\\?\\"):
        return resolved
    return "\\\\?\\" + resolved


def safe_dest_name(prefix: str, img_path: Path, max_stem_len: int = 120) -> str:
    """Build a collision-safe dest filename; shorten very long stems for Windows paths."""
    stem = img_path.stem
    if len(stem) > max_stem_len:
        digest = hashlib.md5(stem.encode("utf-8")).hexdigest()[:12]
        stem = f"{stem[:max_stem_len]}_{digest}"
    return f"{prefix}{stem}{img_path.suffix.lower()}"


def safe_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copy2(win_long_path(src), win_long_path(dst))
    except OSError:
        dst.write_bytes(Path(win_long_path(src)).read_bytes())


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def obb_line_to_bbox(line: str) -> str | None:
    """Convert one OBB polygon line to YOLO axis-aligned bbox line (class 0)."""
    parts = line.split()
    if len(parts) < 9:
        return None

    coords = list(map(float, parts[1:]))
    if len(coords) % 2 != 0:
        return None

    xs = coords[0::2]
    ys = coords[1::2]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    w = x_max - x_min
    h = y_max - y_min
    if w <= 0 or h <= 0:
        return None

    cx = (x_min + x_max) / 2
    cy = (y_min + y_max) / 2
    return (
        f"0 {clamp01(cx):.6f} {clamp01(cy):.6f} "
        f"{clamp01(w):.6f} {clamp01(h):.6f}"
    )


def remap_bbox_line(
    line: str,
    remap: dict[int, int] | str,
    drop_classes: list[int],
) -> str | None:
    parts = line.split()
    if len(parts) != 5:
        return None

    cls_id = int(float(parts[0]))
    if cls_id in drop_classes:
        return None

    if remap == "all_to_0":
        new_cls = 0
    else:
        if cls_id not in remap:
            return None
        new_cls = remap[cls_id]

    vals = list(map(float, parts[1:]))
    if any(v < 0 or v > 1 for v in vals):
        vals = [clamp01(v) for v in vals]

    return f"{new_cls} {vals[0]:.6f} {vals[1]:.6f} {vals[2]:.6f} {vals[3]:.6f}"


def process_label_file(
    label_path: Path,
    cfg: DatasetConfig,
    stats: DatasetStats,
) -> list[str]:
    if not label_path.exists():
        return []

    out_lines: list[str] = []
    raw_lines = [
        ln.strip()
        for ln in label_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    for line in raw_lines:
        parts = line.split()
        if not parts:
            continue

        cls_id = int(float(parts[0]))
        if cls_id in cfg.drop_classes:
            stats.boxes_dropped += 1
            continue

        if cfg.label_format == "obb":
            if cls_id not in cfg.remap:  # type: ignore[operator]
                stats.boxes_dropped += 1
                continue
            converted = obb_line_to_bbox(line)
            if converted is None:
                stats.invalid_obb += 1
                continue
            out_lines.append(converted)
            stats.boxes_kept += 1
        else:
            converted = remap_bbox_line(line, cfg.remap, cfg.drop_classes)
            if converted is None:
                if cls_id not in cfg.drop_classes:
                    stats.boxes_dropped += 1
                continue
            out_lines.append(converted)
            stats.boxes_kept += 1

    return out_lines


def iter_image_files(img_dir: Path) -> list[Path]:
    images: list[Path] = []
    for ext in IMAGE_EXTS:
        images.extend(img_dir.glob(f"*{ext}"))
    return sorted(images)


def merge_dataset(cfg: DatasetConfig, dry_run: bool) -> DatasetStats:
    stats = DatasetStats(name=cfg.name)
    src_root = ROOT / cfg.src

    if not src_root.exists():
        print(f"  SKIP {cfg.name}: source not found at {src_root}")
        return stats

    for split in cfg.splits:
        img_dir = src_root / split / "images"
        lbl_dir = src_root / split / "labels"
        if not img_dir.exists():
            print(f"  WARN {cfg.name}/{split}: no images dir")
            continue

        for img_path in iter_image_files(img_dir):
            label_path = lbl_dir / f"{img_path.stem}.txt"
            out_name = safe_dest_name(cfg.prefix, img_path)
            out_img = DEST_IMAGES / out_name
            out_lbl = DEST_LABELS / f"{Path(out_name).stem}.txt"

            out_lines = process_label_file(label_path, cfg, stats)
            if not out_lines:
                stats.empty_labels += 1

            if dry_run:
                stats.images_copied += 1
                continue

            safe_copy(img_path, out_img)
            out_lbl.write_text(
                "\n".join(out_lines) + ("\n" if out_lines else ""),
                encoding="utf-8",
            )
            stats.images_copied += 1

    return stats


def clean_dest() -> None:
    for dest in (DEST_IMAGES, DEST_LABELS):
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True, exist_ok=True)


def print_summary(all_stats: list[DatasetStats], dry_run: bool) -> None:
    total_images = sum(s.images_copied for s in all_stats)
    total_boxes = sum(s.boxes_kept for s in all_stats)
    total_dropped = sum(s.boxes_dropped for s in all_stats)
    total_empty = sum(s.empty_labels for s in all_stats)

    print()
    print("=" * 60)
    mode = "DRY RUN" if dry_run else "MERGE COMPLETE"
    print(f"  {mode}")
    print("=" * 60)
    for s in all_stats:
        extra = ""
        if s.name == "IndianRailway":
            extra = f" | {s.empty_labels} empty labels (People/Train only)"
        if s.invalid_obb:
            extra += f" | {s.invalid_obb} invalid OBB skipped"
        print(
            f"  {s.name:14s}: {s.images_copied:5d} images | "
            f"{s.boxes_kept:5d} boxes -> coach{extra}"
        )
        if s.boxes_dropped:
            print(f"                  {s.boxes_dropped:5d} lines dropped")
    print("-" * 60)
    print(
        f"  TOTAL         : {total_images:5d} images | "
        f"{total_boxes:5d} boxes | {total_empty} empty label files"
    )
    if total_dropped:
        print(f"                  {total_dropped:5d} lines dropped overall")
    print(f"  Destination   : {DEST_IMAGES.parent}")
    if not dry_run:
        print("  Next: python scripts/prepare_dataset.py --val-ratio 0.15")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge Roboflow datasets into unified ATCR coach dataset"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print stats without copying files",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove existing merged images/labels before merge",
    )
    args = parser.parse_args()

    if not args.dry_run:
        if args.clean:
            print("Cleaning destination folders...")
            clean_dest()
        else:
            DEST_IMAGES.mkdir(parents=True, exist_ok=True)
            DEST_LABELS.mkdir(parents=True, exist_ok=True)

    print("Merging datasets into ATCR schema (coach=0)...")
    all_stats: list[DatasetStats] = []
    for cfg in DATASETS:
        print(f"  Processing {cfg.name}...")
        stats = merge_dataset(cfg, dry_run=args.dry_run)
        all_stats.append(stats)

    print_summary(all_stats, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
