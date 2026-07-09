"""Run coach counting (Level 1) or type detection (Level 2+3) on all videos in data/raw_videos/."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.pipeline.pipeline import run_level1_pipeline, run_level2_pipeline
from app.pipeline.multi_train_pipeline import run_multi_train_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Process all videos in data/raw_videos/")
    parser.add_argument(
        "--type",
        action="store_true",
        help="Run Level 2+3 type detection (OCR + per-type counts) instead of count-only",
    )
    parser.add_argument(
        "--multi-train",
        action="store_true",
        help="Run multi-train segmentation with per-train counts and types",
    )
    parser.add_argument(
        "--save-debug",
        action="store_true",
        help="Save annotated debug video to outputs/",
    )
    args = parser.parse_args()

    raw = ROOT / "data" / "raw_videos"
    model = str(ROOT / "models" / "yolo_coach.pt")
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    videos = sorted(p for p in raw.glob("*.mp4") if p.stat().st_size > 1000)
    if not videos:
        raise SystemExit(f"No videos found in {raw}")

    if args.multi_train:
        pipeline_fn = run_multi_train_pipeline
        suffix = "_multi_train"
    else:
        pipeline_fn = run_level2_pipeline if args.type else run_level1_pipeline
        suffix = "_type_count" if args.type else "_count"
    save_debug = args.save_debug or args.type or args.multi_train

    results = []
    for video in videos:
        print(f"\n=== Processing {video.name} ===")
        result = pipeline_fn(
            job_id=f"raw_{video.stem[:40]}",
            video_path=video,
            model_path=model,
            save_debug_video=save_debug,
            debug_output_dir=str(out_dir),
        )
        data = result.as_dict()
        results.append(data)

        out_path = out_dir / f"{video.stem}{suffix}.json"
        out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

        print(f"  status={data['status']} total_coaches={data.get('total_coaches_all_trains', data.get('total_coaches'))}")
        if args.multi_train and data.get("trains"):
            print(f"  train_count={data['train_count']}")
            for t in data["trains"]:
                print(
                    f"    T{t['train_id']} {t['lane']} {t['direction']}: "
                    f"{t['total_coaches']} coaches"
                )
        elif args.type and data.get("type_counts"):
            print("  type_counts:")
            for coach_type, count in data["type_counts"].items():
                print(f"    {coach_type:<12} {count}")
            if data.get("inferred_count"):
                print(f"  inferred:     {data['inferred_count']}")
            if data.get("composition_coverage") is not None:
                print(f"  coverage:     {data['composition_coverage']:.0%} ({data.get('composition_known_count', '?')}/{data['total_coaches']})")
            if data.get("counts_match_total"):
                print("  reconcile:    yes")
            comp = data.get("composition") or []
            if comp:
                preview = ", ".join(
                    f"{e.get('coach_code') or '?'}{'*' if e.get('inferred') else ''}"
                    for e in comp[:8]
                )
                print(f"  composition:  {preview}" + (" ..." if len(comp) > 8 else ""))
        print(f"  saved: {out_path}")
        if save_debug:
            if args.multi_train:
                debug_path = out_dir / f"{video.stem}_multi_debug.mp4"
            else:
                debug_path = out_dir / f"{video.stem}_debug.mp4"
            if debug_path.exists():
                print(f"  debug: {debug_path}")

    if args.multi_train:
        summary = {
            r["video_path"]: {
                "train_count": r["train_count"],
                "total_coaches_all_trains": r["total_coaches_all_trains"],
                "trains": [
                    {
                        "train_id": t["train_id"],
                        "total_coaches": t["total_coaches"],
                        "lane": t["lane"],
                        "direction": t["direction"],
                    }
                    for t in r.get("trains", [])
                ],
            }
            for r in results
        }
        summary_path = out_dir / "raw_videos_multi_train_summary.json"
    elif args.type:
        summary = {
            r["video_path"]: {
                "total_coaches": r["total_coaches"],
                "type_counts": r.get("type_counts", {}),
            }
            for r in results
        }
        summary_path = out_dir / "raw_videos_type_summary.json"
    else:
        summary = {r["video_path"]: r["total_coaches"] for r in results}
        summary_path = out_dir / "raw_videos_summary.json"

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"\nSummary saved: {summary_path}")


if __name__ == "__main__":
    main()
