"""
Evaluate counting accuracy against manual ground truth.

Ground truth file: data/ground_truth.json

Usage:
    python scripts/evaluate_count.py
    python scripts/evaluate_count.py --clean   # delete stale *_count.json first
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.pipeline.tracker import CoachTracker  # noqa: E402

GT_PATH = ROOT / "data" / "ground_truth.json"
OUT_DIR = ROOT / "outputs"


def _clean_stale_outputs() -> int:
    """Remove stale per-video count JSONs so only fresh eval results remain."""
    removed = 0
    if not OUT_DIR.exists():
        return 0
    for pattern in ("*_count.json", "*_result.json"):
        for path in OUT_DIR.glob(pattern):
            # Keep type_count / multi-train artifacts
            if "type_count" in path.name:
                continue
            path.unlink(missing_ok=True)
            removed += 1
    return removed


def main():
    parser = argparse.ArgumentParser(description="Evaluate Level 1 coach counts")
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete stale outputs/*_count.json before evaluating",
    )
    parser.add_argument(
        "--no-gate",
        action="store_true",
        help="Do not print Level 1 95%% gate (report metrics only)",
    )
    args = parser.parse_args()

    if not GT_PATH.exists():
        raise SystemExit(
            f"Create {GT_PATH} first.\n"
            "Copy data/ground_truth.template.json and fill in manual counts."
        )

    if args.clean:
        n = _clean_stale_outputs()
        print(f"Cleaned {n} stale output file(s) from {OUT_DIR}")

    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    videos = gt.get("videos", [])
    if not videos:
        raise SystemExit("No videos in ground_truth.json")

    count_policy = gt.get("count_policy", {})
    includes_engine = count_policy.get("includes_engine", True)
    print(f"Count policy: includes_engine={includes_engine}")
    print(f"Primary method: line_cross (see app.config.COUNT_PRIMARY)")
    print()

    tracker = CoachTracker()
    correct_exact = 0
    correct_within_one = 0
    total = 0
    rows = []

    print(
        f"{'Video':<35} {'GT':>4} {'Pred':>4} {'±1':>4} "
        f"{'Conf':>6} {'Dedup':>5} {'Line':>5} {'Label':>5}"
    )
    print("-" * 80)

    for entry in videos:
        if entry.get("train_count") is not None:
            continue
        expected = entry.get("coach_count")
        if expected is None:
            print(f"{entry['path']:<35}  N/A  SKIP (no coach_count)")
            continue

        path = ROOT / entry["path"]
        if not path.exists():
            print(f"{entry['path']:<35} {expected:>4}  N/A  SKIP")
            continue

        total += 1
        result = tracker.count_coaches_in_video(path)
        predicted = result.total_coaches
        exact = predicted == expected
        within_one = abs(predicted - expected) <= 1
        if exact:
            correct_exact += 1
        if within_one:
            correct_within_one += 1

        # Persist fresh per-video count alongside eval
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        per_video = {
            "video": entry["path"],
            "total_coaches": predicted,
            "label_track_count": result.label_track_count,
            "coach_track_count": result.coach_track_count,
            "fallback_count": result.fallback_count,
            "deduped_body_count": result.deduped_body_count,
            "line_cross_count": result.line_cross_count,
            "count_confidence": result.count_confidence,
            "count_methods": result.count_methods,
            "loco_filtered_ids": result.loco_filtered_ids,
            "count_includes_engine": includes_engine,
        }
        (OUT_DIR / f"{path.stem}_count.json").write_text(
            json.dumps(per_video, indent=2), encoding="utf-8"
        )

        rows.append({
            "video": entry["path"],
            "expected": expected,
            "predicted": predicted,
            "error": predicted - expected,
            "exact": exact,
            "within_one": within_one,
            "count_confidence": result.count_confidence,
            "count_methods": result.count_methods,
            "deduped_body_count": result.deduped_body_count,
            "line_cross_count": result.line_cross_count,
            "label_track_count": result.label_track_count,
            "coach_track_count": result.coach_track_count,
            "fallback_count": result.fallback_count,
            "loco_filtered_ids": result.loco_filtered_ids,
        })
        mark = "YES" if exact else "NO"
        w1 = "YES" if within_one else "NO"
        print(
            f"{entry['path']:<35} {expected:>4} {predicted:>4} {w1:>4} "
            f"{result.count_confidence:>6} {result.deduped_body_count:>5} "
            f"{result.line_cross_count:>5} {result.label_track_count:>5}  {mark}"
        )

    exact_acc = correct_exact / total if total else 0
    within_one_acc = correct_within_one / total if total else 0
    print("-" * 80)
    print(f"Exact match:   {correct_exact}/{total} = {exact_acc:.1%}")
    print(f"Within ±1:     {correct_within_one}/{total} = {within_one_acc:.1%}")
    if not args.no_gate:
        print(
            f"Level 1 gate (>= 95% within ±1): "
            f"{'PASS' if within_one_acc >= 0.95 else 'FAIL'}"
        )

    report_path = OUT_DIR / "count_evaluation.json"
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(
        json.dumps({
            "exact_accuracy": exact_acc,
            "within_one_accuracy": within_one_acc,
            "correct_exact": correct_exact,
            "correct_within_one": correct_within_one,
            "total": total,
            "count_policy": {"includes_engine": includes_engine},
            "count_primary": "line_cross",
            "rows": rows,
        }, indent=2),
        encoding="utf-8",
    )
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
