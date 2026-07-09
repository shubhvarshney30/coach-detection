"""CLI: run multi-train detection on a single video."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.pipeline.multi_train_pipeline import run_multi_train_pipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-train coach detection")
    parser.add_argument("--video", required=True, help="Path to video file")
    parser.add_argument("--model", default=None, help="Override YOLO model path")
    parser.add_argument("--save-debug", action="store_true", help="Save multi-train debug MP4")
    parser.add_argument(
        "--skip-type",
        action="store_true",
        help="Skip OCR/type detection (much faster; count + segmentation only)",
    )
    parser.add_argument("--output", default="outputs", help="Output directory")
    args = parser.parse_args()

    video = Path(args.video)
    if not video.exists():
        raise SystemExit(f"Video not found: {video}")

    print(f"Video: {video.name}")
    print(f"  skip_type={args.skip_type} save_debug={args.save_debug}")

    result = run_multi_train_pipeline(
        job_id=f"cli_{video.stem[:40]}",
        video_path=video,
        model_path=args.model,
        save_debug_video=args.save_debug,
        debug_output_dir=args.output,
        skip_type_detection=args.skip_type,
    )

    out_dir = ROOT / args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{video.stem}_multi_train.json"
    out_path.write_text(json.dumps(result.as_dict(), indent=2), encoding="utf-8")

    print(f"\nstatus={result.status} train_count={result.train_count}")
    print(f"total_coaches_all_trains={result.total_coaches_all_trains}")
    for train in result.trains:
        print(
            f"  T{train.train_id} {train.lane} {train.direction}: "
            f"{train.total_coaches} coaches (coverage {train.composition_coverage:.0%})"
        )
    print(f"saved: {out_path}")
    if args.save_debug:
        debug = out_dir / f"{video.stem}_multi_debug.mp4"
        if debug.exists():
            print(f"debug: {debug}")

    if result.status != "COMPLETED":
        raise SystemExit(result.error_message or "Pipeline failed")


if __name__ == "__main__":
    main()
