"""Regression: single-train videos should report train_count=1 with same coach totals."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.pipeline.multi_train_pipeline import run_multi_train_pipeline  # noqa: E402

EXPECTED = {
    "Indian_railways_1.mp4": 25,
    "indian_railway_2.mp4": 23,
    "indian_railway_4.mp4": 25,
    "Indian_Railways_3.mp4": 8,
}


def main() -> None:
    raw = ROOT / "data" / "raw_videos"
    failed = 0

    for name, expected_count in EXPECTED.items():
        video = raw / name
        if not video.exists():
            print(f"SKIP missing: {name}")
            continue

        print(f"\n=== {name} ===", flush=True)
        result = run_multi_train_pipeline(
            job_id=f"regression_{video.stem}",
            video_path=video,
            save_debug_video=False,
            skip_type_detection=True,
        )

        if result.status != "COMPLETED":
            print(f"  FAIL: {result.error_message}")
            failed += 1
            continue

        if result.train_count != 1:
            print(f"  FAIL train_count={result.train_count} (expected 1)")
            failed += 1
            continue

        actual = result.trains[0].total_coaches if result.trains else result.total_coaches_all_trains
        if actual != expected_count:
            print(f"  FAIL count={actual} (expected {expected_count})")
            failed += 1
            continue

        print(f"  PASS train_count=1 total_coaches={actual}", flush=True)

    print(f"\n--- Regression: {len(EXPECTED) - failed}/{len(EXPECTED)} passed ---", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
