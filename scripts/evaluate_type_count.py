"""
Evaluate coach-type counting accuracy against manual ground truth.

Ground truth file: data/ground_truth.json (requires type_breakdown per video)

Usage:
    python scripts/evaluate_type_count.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.pipeline.pipeline import run_level2_pipeline  # noqa: E402

GT_PATH = ROOT / "data" / "ground_truth.json"
GATE_THRESHOLD = 0.80


def _type_accuracy(expected: Dict[str, int], predicted: Dict[str, int]) -> float:
    """Per-type accuracy: 1 - |pred - gt| / gt, averaged over named types."""
    named_types = {k: v for k, v in expected.items() if k != "unknown" and v > 0}
    if not named_types:
        return 0.0

    scores = []
    for coach_type, gt_count in named_types.items():
        pred_count = predicted.get(coach_type, 0)
        if gt_count == 0:
            continue
        error = abs(pred_count - gt_count) / gt_count
        scores.append(max(0.0, 1.0 - error))

    return sum(scores) / len(scores) if scores else 0.0


def main():
    if not GT_PATH.exists():
        raise SystemExit(
            f"Create {GT_PATH} first.\n"
            "Copy data/ground_truth.template.json and fill in type_breakdown."
        )

    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    videos = gt.get("videos", [])
    if not videos:
        raise SystemExit("No videos in ground_truth.json")

    rows = []
    evaluated = 0
    passed = 0

    print(f"{'Video':<35} {'Types OK':>8} {'Accuracy':>10}")
    print("-" * 58)

    for entry in videos:
        path = ROOT / entry["path"]
        expected = entry.get("type_breakdown")

        if not expected:
            print(f"{entry['path']:<35} {'SKIP':>8} {'no GT':>10}")
            continue

        if not path.exists():
            print(f"{entry['path']:<35} {'SKIP':>8} {'missing':>10}")
            continue

        result = run_level2_pipeline(
            job_id=f"eval_{path.stem}",
            video_path=path,
        )

        if result.status == "FAILED":
            print(f"{entry['path']:<35} {'FAIL':>8} {'error':>10}")
            continue

        predicted = result.type_counts
        accuracy = _type_accuracy(expected, predicted)
        ok = accuracy >= GATE_THRESHOLD
        evaluated += 1
        if ok:
            passed += 1

        rows.append({
            "video": entry["path"],
            "expected": expected,
            "predicted": predicted,
            "accuracy": round(accuracy, 4),
            "ok": ok,
        })

        mark = "PASS" if ok else "FAIL"
        print(f"{entry['path']:<35} {mark:>8} {accuracy:>9.1%}")

        # Detail per type
        all_types = sorted(set(expected) | set(predicted))
        for t in all_types:
            if t == "unknown":
                continue
            exp = expected.get(t, 0)
            pred = predicted.get(t, 0)
            if exp > 0 or pred > 0:
                print(f"    {t:<12} GT={exp:>3}  Pred={pred:>3}")

    print("-" * 58)
    if evaluated == 0:
        print("No videos with type_breakdown ground truth. Fill data/ground_truth.json.")
    else:
        pass_rate = passed / evaluated
        print(f"Videos passed: {passed}/{evaluated} = {pass_rate:.1%}")
        print(f"Level 3 gate (>= {GATE_THRESHOLD:.0%} per video): {'PASS' if pass_rate >= GATE_THRESHOLD else 'FAIL'}")

    report_path = ROOT / "outputs" / "type_count_evaluation.json"
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(
        json.dumps(
            {
                "gate_threshold": GATE_THRESHOLD,
                "evaluated": evaluated,
                "passed": passed,
                "rows": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
