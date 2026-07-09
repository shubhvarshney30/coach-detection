"""
Smart frame extraction from videos 5-10 for YOLO fine-tuning.

Samples frames only when the current model detects at least one coach,
avoiding empty platform footage.

Usage:
    python scripts/extract_frames_for_training.py
    python scripts/extract_frames_for_training.py --sample-every 5 --max-per-video 50
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import settings
from app.pipeline.tracker import CoachTracker
from app.pipeline.video_loader import get_video_metadata


DEFAULT_VIDEOS = [
    "data/raw_videos/indian_railways_5.mp4",
    "data/raw_videos/indian_railways_6.mp4",
    "data/raw_videos/indian_railways_7.mp4",
    "data/raw_videos/indian_railways_8.mp4",
    "data/raw_videos/indian_railways_9.mp4",
    "data/raw_videos/indian_railways_10.mp4",
]


def extract_smart_frames(
    video_path: Path,
    out_dir: Path,
    tracker: CoachTracker,
    sample_every: int = 5,
    max_per_video: int = 50,
) -> int:
    meta = get_video_metadata(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  Cannot open: {video_path}")
        return 0

    saved = 0
    frame_idx = 0
    prefix = video_path.stem

    try:
        while saved < max_per_video:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % sample_every == 0:
                result = tracker.detect_frame(frame)
                has_coach = False
                if result.boxes is not None and len(result.boxes) > 0:
                    for cls in result.boxes.cls:
                        if int(cls.item()) == settings.CLASS_COACH:
                            has_coach = True
                            break

                if has_coach:
                    out_path = out_dir / f"{prefix}_f{frame_idx:06d}.jpg"
                    cv2.imwrite(str(out_path), frame)
                    saved += 1

            frame_idx += 1
    finally:
        cap.release()

    print(
        f"  {video_path.name}: scanned {frame_idx} frames, saved {saved} "
        f"({meta.width}x{meta.height} @ {meta.fps:.1f}fps)"
    )
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract training frames from videos 5-10")
    parser.add_argument("--output", default="data/frames_new")
    parser.add_argument("--sample-every", type=int, default=5)
    parser.add_argument("--max-per-video", type=int, default=50)
    parser.add_argument("--video", action="append", help="Override video path (repeatable)")
    args = parser.parse_args()

    out_dir = ROOT / args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    video_paths = [ROOT / v for v in (args.video or DEFAULT_VIDEOS)]
    tracker = CoachTracker()
    total = 0

    print(f"Output: {out_dir}")
    for video in video_paths:
        if not video.exists():
            print(f"  Skip (not found): {video}")
            continue
        total += extract_smart_frames(
            video,
            out_dir,
            tracker,
            sample_every=args.sample_every,
            max_per_video=args.max_per_video,
        )

    print(f"\nDone. Total frames saved: {total}")
    print("Next: upload data/frames_new/ to Roboflow, label coach + coach-label, export YOLOv8 zip.")


if __name__ == "__main__":
    main()
