"""
Train YOLOv8s on coach + coach-label detection dataset.

Default model is yolov8s (small) — significantly better than nano for small
coach-label plates at distance, with acceptable CPU inference speed.

Usage:
    python train_detector.py
    python train_detector.py --epochs 150 --batch 16 --device cpu
    python train_detector.py --model yolov8m.pt --epochs 150 --device 0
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
    parser.add_argument("--model", default="yolov8s.pt", help="Base pretrained weights (default: yolov8s)")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0", help="GPU id or 'cpu'")
    parser.add_argument("--patience", type=int, default=30, help="Early stopping patience epochs")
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
        patience=args.patience,
        save=True,
        # --- Augmentations tuned for Indian Railways platform footage ---
        # Horizontal flip — trains pass left OR right through frame
        fliplr=0.5,
        # No vertical flip — coaches never appear upside-down
        flipud=0.0,
        # Brightness/contrast variation — different times of day, platform lighting
        hsv_v=0.5,       # value (brightness) jitter ±50%
        hsv_s=0.3,       # saturation jitter — handles overcast vs sunny
        # Translation & scale — simulates camera at different platform distances
        translate=0.15,
        scale=0.5,
        # Motion blur via degrees — simulates fast-moving train / shaky camera
        degrees=3.0,
        # Mosaic — combines 4 frames; helps with partial coach visibility
        mosaic=1.0,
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
