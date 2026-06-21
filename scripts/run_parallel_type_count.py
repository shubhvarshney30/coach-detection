"""
Run type-count on multiple videos in parallel.

Usage:
    python scripts/run_parallel_type_count.py
    python scripts/run_parallel_type_count.py --videos data/raw_videos/a.mp4 data/raw_videos/b.mp4
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run_one(video: str) -> tuple[str, int]:
    video_path = Path(video)
    if not video_path.is_absolute():
        video_path = ROOT / video_path
    cmd = [
        sys.executable,
        "-u",
        str(ROOT / "scripts" / "run_type_count.py"),
        "--video",
        str(video_path),
    ]
    proc = subprocess.run(cmd, cwd=ROOT)
    return video_path.name, proc.returncode


def main():
    parser = argparse.ArgumentParser(description="Parallel coach type detection")
    parser.add_argument(
        "--videos",
        nargs="+",
        default=[
            "data/raw_videos/Indian_railways_1.mp4",
            "data/raw_videos/indian_railway_2.mp4",
        ],
        help="Video paths to process in parallel",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Max parallel workers (default: number of videos)",
    )
    args = parser.parse_args()

    workers = args.workers or len(args.videos)
    print(f"Running {len(args.videos)} videos with {workers} workers...")

    exit_code = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_run_one, v): v for v in args.videos}
        for fut in as_completed(futures):
            name, code = fut.result()
            status = "OK" if code == 0 else f"FAILED ({code})"
            print(f"  {name}: {status}")
            if code != 0:
                exit_code = code

    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
