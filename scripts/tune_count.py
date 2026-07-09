"""Parameter sweep for coach counting."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import settings
from app.pipeline.tracker import CoachTracker


def _load_gt_videos(all_videos: bool, video_arg: str) -> list[tuple[Path, int]]:
    if all_videos:
        gt_path = ROOT / "data" / "ground_truth.json"
        if not gt_path.exists():
            raise SystemExit("ground_truth.json required for --all")
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        entries = []
        for entry in gt.get("videos", []):
            if entry.get("train_count") is not None:
                continue
            count = entry.get("coach_count")
            if count is None:
                continue
            entries.append((ROOT / entry["path"], count))
        return entries

    video = ROOT / video_arg
    return [(video, 0)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep conf + min_frames for counting")
    parser.add_argument("--video", default="data/raw_videos/Indian_railways_1.mp4")
    parser.add_argument("--gt", type=int, default=25)
    parser.add_argument("--all", action="store_true", help="Sweep all GT videos in ground_truth.json")
    args = parser.parse_args()

    if args.all:
        videos = _load_gt_videos(True, args.video)
        if not videos:
            raise SystemExit("No evaluable videos in ground_truth.json")
    else:
        videos = [(ROOT / args.video, args.gt)]

    best_global: tuple[float, float, int, int, object] | None = None

    for conf in (0.50, 0.45, 0.40, 0.35, 0.30, 0.25):
        for min_f in (40, 35, 30, 25, 20, 15):
            total_err = 0
            last_result = None
            for video, gt in videos:
                if not video.exists():
                    continue
                gt_val = gt if gt > 0 else args.gt
                tracker = CoachTracker(conf=conf)
                result = tracker.count_coaches_in_video(video, min_track_frames=min_f)
                total_err += abs(result.total_coaches - gt_val)
                last_result = result

            if last_result is None:
                continue

            avg_err = total_err / len(videos)
            print(
                f"conf={conf:.2f} min_f={min_f:2d} avg_err={avg_err:.2f} "
                f"sample_total={last_result.total_coaches} "
                f"dedup={last_result.deduped_body_count} line={last_result.line_cross_count}"
            )
            if best_global is None or avg_err < best_global[0]:
                best_global = (avg_err, conf, min_f, total_err, last_result)

    print()
    if best_global:
        avg_err, conf, min_f, total_err, result = best_global
        print(
            f"BEST: conf={conf}, min_frames={min_f}, avg_err={avg_err:.2f}, "
            f"total_err={total_err}, sample_total={result.total_coaches}, "
            f"dedup={result.deduped_body_count}, line={result.line_cross_count}"
        )

        profiles_path = ROOT / "data" / "camera_profiles.json"
        profiles_path.write_text(
            json.dumps({
                "default": {
                    "conf": conf,
                    "min_track_frames": min_f,
                    "min_track_frames_body": settings.MIN_TRACK_FRAMES_BODY,
                    "line_cross_x": settings.LINE_CROSS_X,
                }
            }, indent=2),
            encoding="utf-8",
        )
        print(f"Wrote best params to {profiles_path}")


if __name__ == "__main__":
    main()
