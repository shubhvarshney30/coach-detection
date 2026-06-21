"""Convert polygon/OBB label lines to standard YOLO bbox in Indian coaches dataset."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "detection_dataset" / "ATCR-Indian-Coaches.yolov8"


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def polygon_to_bbox(line: str) -> str | None:
    parts = line.split()
    if len(parts) == 5:
        return line

    if len(parts) < 9:
        return None

    cls_id = int(float(parts[0]))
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
        f"{cls_id} {clamp01(cx):.6f} {clamp01(cy):.6f} "
        f"{clamp01(w):.6f} {clamp01(h):.6f}"
    )


def fix_dataset(dataset_dir: Path) -> tuple[int, int, int]:
    converted = 0
    dropped = 0
    files_changed = 0

    for split in ("train", "valid", "test"):
        lbl_dir = dataset_dir / split / "labels"
        if not lbl_dir.exists():
            continue
        for label_path in lbl_dir.glob("*.txt"):
            out_lines: list[str] = []
            changed = False
            for line in label_path.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                parts = stripped.split()
                if len(parts) == 5:
                    out_lines.append(stripped)
                    continue
                converted_line = polygon_to_bbox(stripped)
                if converted_line is None:
                    dropped += 1
                    changed = True
                    continue
                out_lines.append(converted_line)
                converted += 1
                changed = True

            if changed:
                files_changed += 1
                label_path.write_text(
                    "\n".join(out_lines) + ("\n" if out_lines else ""),
                    encoding="utf-8",
                )

    return converted, dropped, files_changed


def main() -> None:
    if not DATASET.exists():
        raise SystemExit(f"Dataset not found: {DATASET}")

    converted, dropped, files_changed = fix_dataset(DATASET)
    print(f"Converted polygon lines: {converted}")
    print(f"Dropped invalid lines: {dropped}")
    print(f"Label files updated: {files_changed}")


if __name__ == "__main__":
    main()
