"""Run coach counting on all videos in data/raw_videos/."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.pipeline.pipeline import run_level1_pipeline


def main() -> None:
    raw = ROOT / "data" / "raw_videos"
    model = str(ROOT / "models" / "yolo_coach.pt")
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    videos = sorted(p for p in raw.glob("*.mp4") if p.stat().st_size > 1000)
    if not videos:
        raise SystemExit(f"No videos found in {raw}")

    results = []
    for video in videos:
        print(f"\n=== Processing {video.name} ===")
        result = run_level1_pipeline(
            job_id=f"raw_{video.stem[:40]}",
            video_path=video,
            model_path=model,
            save_debug_video=False,
            debug_output_dir=str(out_dir),
        )
        data = result.as_dict()
        results.append(data)

        out_path = out_dir / f"{video.stem}_result.json"
        out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"  status={data['status']} total_coaches={data['total_coaches']}")
        print(f"  saved: {out_path}")

    summary = {r["video_path"]: r["total_coaches"] for r in results}
    summary_path = out_dir / "raw_videos_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"\nSummary saved: {summary_path}")


if __name__ == "__main__":
    main()
