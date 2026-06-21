"""
Train YOLOv8n on coach + coach-label detection dataset.

Usage:
    python train_detector.py
    python train_detector.py --epochs 50 --batch 8 --device cpu
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Train coach detector (Level 1)")
    parser.add_argument(
        "--data",
        default="data/detection_dataset/data.yaml",
        help="Path to data.yaml",
    )
    parser.add_argument("--model", default="yolov8n.pt", help="Base pretrained weights")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0", help="GPU id or 'cpu'")
    parser.add_argument("--export-onnx", action="store_true", help="Export best weights to ONNX")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset config not found: {data_path}\n"
            "Run: python scripts/prepare_dataset.py --help"
        )

    model = YOLO(args.model)
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        name="coach_detector",
        project="runs",
        patience=20,
        save=True,
    )

    best = Path(results.save_dir) / "weights" / "best.pt"
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    dest = models_dir / "yolo_coach.pt"
    if best.exists():
        dest.write_bytes(best.read_bytes())
        print(f"Copied best weights to {dest}")

    if args.export_onnx and dest.exists():
        export_model = YOLO(str(dest))
        export_model.export(format="onnx")
        print("Exported ONNX to models/")


if __name__ == "__main__":
    main()
