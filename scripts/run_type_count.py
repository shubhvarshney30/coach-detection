"""
Run coach-type detection on a video (Level 2 + 3 CLI).

Usage:
    python scripts/run_type_count.py --video data/raw_videos/Indian_railways_1.mp4
    python scripts/run_type_count.py --video uploads/test.mp4 --save-debug
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.pipeline.pipeline import run_level2_pipeline  # noqa: E402
from app.pipeline.video_loader import get_video_metadata  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Detect coach types in a video (Level 2+3)")
    parser.add_argument("--video", required=True, help="Path to video file")
    parser.add_argument("--model", default=None, help="Override YOLO model path")
    parser.add_argument("--min-frames", type=int, default=15, help="Min frames per label track")
    parser.add_argument("--save-debug", action="store_true", help="Save tracked video to outputs/")
    parser.add_argument("--output", default="outputs", help="Output directory")
    args = parser.parse_args()

    video = Path(args.video)
    if not video.exists():
        raise SystemExit(f"Video not found: {video}")

    meta = get_video_metadata(video)
    print(f"Video: {video.name}")
    print(f"  {meta.width}x{meta.height} @ {meta.fps:.1f} fps, {meta.duration_seconds:.1f}s")

    result = run_level2_pipeline(
        job_id=f"cli_{video.stem}",
        video_path=video,
        model_path=args.model,
        min_track_frames=args.min_frames,
        save_debug_video=args.save_debug,
        debug_output_dir=args.output if args.save_debug else None,
    )

    if result.status == "FAILED":
        raise SystemExit(f"Pipeline failed: {result.error_message}")

    out = result.as_dict()
    out_dir = ROOT / args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{video.stem}_type_count.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n--- TYPE COUNT RESULT ---")
    print(f"  Total coaches:      {result.total_coaches}")
    print(f"  Composition slots:  {result.composition_coach_count}")
    print(f"  Known / coverage:   {result.composition_known_count} / {result.composition_coverage:.0%}")
    if result.counts_match_total:
        print("  Counts reconcile:   yes (sum(type_counts) == total_coaches)")
    print(f"  Label ROI tracks:   {result.label_track_count}")
    print(f"  Coach bbox tracks:  {result.coach_track_count}")
    print(f"  Fallback added:     {result.fallback_count}")
    print("\n  Type breakdown (from ordered composition):")
    for coach_type, count in result.type_counts.items():
        print(f"    {coach_type:<12} {count}")

    if result.inferred_count:
        print(f"\n  Inferred coaches: {result.inferred_count}")
    if result.template_filled_count:
        print(f"  Template-filled:    {result.template_filled_count}")

    if result.composition:
        print("\n  Composition (rake order):")
        for entry in result.composition[:15]:
            code = entry.get("coach_code") or "—"
            tag = " [inferred]" if entry.get("inferred") else ""
            print(
                f"    {entry['position']:>2}. {entry['coach_type']:<10} ({code}){tag}"
            )
        if len(result.composition) > 15:
            print(f"    ... and {len(result.composition) - 15} more")

    if result.label_reads:
        print("\n  Per-track reads:")
        for read in result.label_reads[:10]:
            code = read.get("coach_code") or "—"
            print(
                f"    track {read['track_id']:>3}: "
                f"{read['coach_type']:<10} ({code}) "
                f"raw='{read['raw_text']}' conf={read['confidence']:.2f}"
            )
        if len(result.label_reads) > 10:
            print(f"    ... and {len(result.label_reads) - 10} more")

    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
