"""
Demo script — runs the pipeline with YOLOv8n COCO pretrained weights
(no training needed). Uses the generic 'train' class for rough detection.

This verifies the full pipeline (ByteTrack, counter, visualiser) works
before your custom dataset is ready.

Usage:
    python scripts/demo_pretrained.py --video data/raw_videos/train.mp4
    python scripts/demo_pretrained.py --video train.mp4 --save-debug
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.pipeline.pipeline import run_level1_pipeline


def main():
    parser = argparse.ArgumentParser(
        description="Demo: run Level-1 pipeline with COCO pretrained weights"
    )
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument(
        "--model",
        default=None,
        help="YOLO model path. Defaults to YOLOv8n COCO if custom model absent.",
    )
    parser.add_argument("--save-debug", action="store_true")
    parser.add_argument("--output", default="outputs")
    args = parser.parse_args()

    video = Path(args.video)
    if not video.exists():
        sys.exit(f"Video not found: {video}")

    # If no custom model, fall back to COCO pretrained yolov8n.pt
    model_path = args.model
    if model_path is None:
        custom = ROOT / "models" / "yolo_coach.pt"
        coco = ROOT / "models" / "yolov8n.pt"
        if custom.exists():
            model_path = str(custom)
            print(f"Using custom model: {custom.name}")
        elif coco.exists():
            model_path = str(coco)
            print(f"Using COCO pretrained: {coco.name}")
        else:
            # Download COCO yolov8n automatically
            print("Downloading yolov8n.pt (COCO pretrained)...")
            from ultralytics import YOLO
            m = YOLO("yolov8n.pt")
            ROOT.joinpath("models").mkdir(exist_ok=True)
            import shutil
            shutil.copy("yolov8n.pt", str(coco))
            model_path = str(coco)
            print(f"Saved to {coco}")

    result = run_level1_pipeline(
        job_id=f"demo_{video.stem}",
        video_path=video,
        model_path=model_path,
        save_debug_video=args.save_debug,
        debug_output_dir=args.output,
    )

    out_dir = ROOT / args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{video.stem}_result.json"
    out_path.write_text(json.dumps(result.as_dict(), indent=2), encoding="utf-8")

    print("\n--- PIPELINE RESULT ---")
    print(json.dumps(result.as_dict(), indent=2))
    print(f"\nSaved: {out_path}")

    if result.status == "FAILED":
        print(f"\nERROR: {result.error_message}")
        sys.exit(1)


if __name__ == "__main__":
    main()
