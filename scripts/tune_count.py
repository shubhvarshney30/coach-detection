"""Quick parameter sweep for coach counting on a single video."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.pipeline.tracker import CoachTracker


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep conf + min_frames for one video")
    parser.add_argument("--video", default="data/raw_videos/Indian_railways_1.mp4")
    parser.add_argument("--gt", type=int, default=25)
    args = parser.parse_args()

    video = ROOT / args.video
    gt = args.gt
    best: tuple[int, float, int, object] | None = None

    print(f"Video: {video.name}  Ground truth: {gt}")
    print(f"{'conf':>6} {'min_f':>6} {'total':>6} {'label':>6} {'body':>6} {'fb':>6} {'err':>6}")
    print("-" * 52)

    for conf in (0.50, 0.45, 0.40, 0.35, 0.30, 0.25):
        for min_f in (40, 35, 30, 25, 20, 15):
            tracker = CoachTracker(conf=conf)
            result = tracker.count_coaches_in_video(video, min_track_frames=min_f)
            err = abs(result.total_coaches - gt)
            print(
                f"{conf:6.2f} {min_f:6d} {result.total_coaches:6d} "
                f"{result.label_track_count:6d} {result.coach_track_count:6d} "
                f"{result.fallback_count:6d} {err:6d}"
            )
            if best is None or err < best[0] or (
                err == best[0] and result.total_coaches <= gt
            ):
                best = (err, conf, min_f, result)

    print()
    if best:
        err, conf, min_f, result = best
        print(
            f"BEST: conf={conf}, min_frames={min_f}, "
            f"total={result.total_coaches}, label={result.label_track_count}, "
            f"body={result.coach_track_count}, error={err}"
        )


if __name__ == "__main__":
    main()
