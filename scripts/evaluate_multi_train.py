"""Evaluate multi-train predictions against ground_truth.json."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.pipeline.multi_train_pipeline import run_multi_train_pipeline  # noqa: E402

GT_PATH = ROOT / "data" / "ground_truth.json"


def _norm_path(p: str) -> str:
    return str(Path(p)).replace("\\", "/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate multi-train vs ground truth")
    parser.add_argument("--tolerance", type=int, default=1, help="Allowed coach count error")
    args = parser.parse_args()

    if not GT_PATH.exists():
        raise SystemExit(f"Ground truth not found: {GT_PATH}")

    gt_data = json.loads(GT_PATH.read_text(encoding="utf-8"))
    multi_entries = [v for v in gt_data.get("videos", []) if "trains" in v]

    if not multi_entries:
        print("No multi-train entries in ground_truth.json")
        return

    passed = 0
    failed = 0

    for entry in multi_entries:
        video_rel = entry["path"]
        video = ROOT / video_rel
        if not video.exists():
            print(f"SKIP (missing video): {video_rel}")
            continue

        print(f"\n=== {_norm_path(video_rel)} ===")
        result = run_multi_train_pipeline(
            job_id=f"eval_{video.stem}",
            video_path=video,
            save_debug_video=False,
        )

        if result.status != "COMPLETED":
            print(f"  FAIL pipeline: {result.error_message}")
            failed += 1
            continue

        ok = True
        expected_trains = entry.get("trains", [])
        if result.train_count != entry.get("train_count", len(expected_trains)):
            print(f"  FAIL train_count: got {result.train_count}, expected {entry.get('train_count')}")
            ok = False

        gt_by_id = {t["train_id"]: t for t in expected_trains}
        for pred in result.trains:
            gt = gt_by_id.get(pred.train_id)
            if not gt:
                print(f"  FAIL unexpected train_id {pred.train_id}")
                ok = False
                continue
            err = abs(pred.total_coaches - gt["coach_count"])
            if err > args.tolerance:
                print(
                    f"  FAIL T{pred.train_id} count: got {pred.total_coaches}, "
                    f"expected {gt['coach_count']} (err {err})"
                )
                ok = False
            if pred.lane != gt.get("lane"):
                print(f"  WARN T{pred.train_id} lane: got {pred.lane}, expected {gt.get('lane')}")
            if pred.direction != gt.get("direction"):
                print(f"  WARN T{pred.train_id} direction: got {pred.direction}, expected {gt.get('direction')}")
            if not pred.counts_match_total:
                print(f"  FAIL T{pred.train_id} counts_match_total is false")
                ok = False

        if ok:
            print("  PASS")
            passed += 1
        else:
            failed += 1

    print(f"\n--- Summary: {passed} passed, {failed} failed ---")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
