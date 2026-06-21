"""
Extract frames from videos for annotation (Level 1 dataset prep).

Usage:
    python scripts/extract_frames.py --video data/raw_videos/train1.mp4
    python scripts/extract_frames.py --all --sample-rate 30
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.pipeline.video_loader import extract_frames, get_video_metadata  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Extract frames for YOLO annotation")
    parser.add_argument("--video", type=str, help="Single video path")
    parser.add_argument("--all", action="store_true", help="Process all videos in data/raw_videos/")
    parser.add_argument("--sample-rate", type=int, default=30, help="Save every Nth frame")
    parser.add_argument("--max-frames", type=int, default=50, help="Max frames per video")
    parser.add_argument(
        "--output",
        default="data/frames",
        help="Output directory for extracted frames",
    )
    args = parser.parse_args()

    videos: list[Path] = []
    if args.video:
        videos.append(Path(args.video))
    elif args.all:
        raw = ROOT / "data" / "raw_videos"
        videos = sorted(raw.glob("*.mp4")) + sorted(raw.glob("*.avi")) + sorted(raw.glob("*.mov"))
    else:
        parser.error("Provide --video or --all")

    if not videos:
        print("No videos found. Place files in data/raw_videos/")
        return

    out_dir = ROOT / args.output
    total = 0

    for video in videos:
        if not video.exists():
            print(f"Skip (not found): {video}")
            continue
        meta = get_video_metadata(video)
        print(f"\n{video.name}: {meta.width}x{meta.height} @ {meta.fps:.1f}fps, {meta.duration_seconds:.1f}s")

        count = 0
        for path in extract_frames(
            video,
            out_dir,
            sample_rate=args.sample_rate,
            max_frames=args.max_frames,
        ):
            count += 1
            total += 1
        print(f"  Saved {count} frames -> {out_dir}")

    print(f"\nDone. Total frames: {total}")
    print("Next: upload frames to Roboflow/CVAT and annotate coach + coach-label boxes.")


if __name__ == "__main__":
    main()
