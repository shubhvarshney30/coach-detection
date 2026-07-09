"""
Run coach counting on a video (CLI — no API needed).

Usage:
    python scripts/run_count.py --video data/raw_videos/train1.mp4
    python scripts/run_count.py --video uploads/test.mp4 --save-debug
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.pipeline.tracker import CoachTracker  # noqa: E402
from app.pipeline.video_loader import get_video_metadata  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Count coaches in a video (Level 1)")
    parser.add_argument("--video", required=True, help="Path to video file")
    parser.add_argument("--model", default=None, help="Override YOLO model path")
    parser.add_argument("--min-frames", type=int, default=15, help="Min frames per track")
    parser.add_argument("--save-debug", action="store_true", help="Save tracked video to outputs/")
    parser.add_argument("--output", default="outputs", help="Output directory")
    args = parser.parse_args()

    video = Path(args.video)
    if not video.exists():
        raise SystemExit(f"Video not found: {video}")

    meta = get_video_metadata(video)
    print(f"Video: {video.name}")
    print(f"  {meta.width}x{meta.height} @ {meta.fps:.1f} fps, {meta.duration_seconds:.1f}s")

    tracker = CoachTracker(model_path=args.model)
    result = tracker.count_coaches_in_video(
        video,
        min_track_frames=args.min_frames,
        save_debug_video=args.save_debug,
        debug_output_dir=args.output if args.save_debug else None,
    )

    out = {
        "video": str(video),
        "total_coaches": result.total_coaches,
        "label_track_count": result.label_track_count,
        "coach_track_count": result.coach_track_count,
        "fallback_count": result.fallback_count,
        "unknown_coach_tracks": result.unknown_coach_tracks,
        "deduped_body_count": result.deduped_body_count,
        "line_cross_count": result.line_cross_count,
        "count_confidence": result.count_confidence,
        "count_methods": result.count_methods,
        "loco_filtered_ids": result.loco_filtered_ids,
    }

    out_dir = ROOT / args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{video.stem}_count.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n--- COUNT RESULT ---")
    print(f"  Total coaches:      {result.total_coaches}")
    print(f"  Label ROI tracks:   {result.label_track_count}")
    print(f"  Coach bbox tracks:  {result.coach_track_count}")
    print(f"  Fallback added:     {result.fallback_count}")
    print(f"  Deduped bodies:     {result.deduped_body_count}")
    print(f"  Line crossings:     {result.line_cross_count}")
    print(f"  Confidence:         {result.count_confidence}")
    if result.count_methods:
        print(f"  Methods:            {result.count_methods}")
    if result.loco_filtered_ids:
        print(f"  Loco filtered IDs:  {result.loco_filtered_ids}")
    if result.unknown_coach_tracks:
        print(f"  Unknown tracks:     {result.unknown_coach_tracks}")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
