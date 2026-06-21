"""
Evaluate counting accuracy against manual ground truth.

Ground truth file: data/ground_truth.json

Usage:
    python scripts/evaluate_count.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.pipeline.tracker import CoachTracker  # noqa: E402

GT_PATH = ROOT / "data" / "ground_truth.json"


def main():
    if not GT_PATH.exists():
        raise SystemExit(
            f"Create {GT_PATH} first.\n"
            "Copy data/ground_truth.template.json and fill in manual counts."
        )

    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    videos = gt.get("videos", [])
    if not videos:
        raise SystemExit("No videos in ground_truth.json")

    tracker = CoachTracker()
    correct = 0
    total = len(videos)
    rows = []

    print(f"{'Video':<30} {'GT':>4} {'Pred':>4} {'OK':>4}")
    print("-" * 48)

    for entry in videos:
        path = ROOT / entry["path"]
        expected = entry["coach_count"]
        if not path.exists():
            print(f"{entry['path']:<30} {expected:>4}  N/A  SKIP")
            continue

        result = tracker.count_coaches_in_video(path)
        predicted = result.total_coaches
        ok = predicted == expected
        if ok:
            correct += 1
        rows.append({"video": entry["path"], "expected": expected, "predicted": predicted, "ok": ok})
        mark = "YES" if ok else "NO"
        print(f"{entry['path']:<30} {expected:>4} {predicted:>4} {mark:>4}")

    accuracy = correct / total if total else 0
    print("-" * 48)
    print(f"Accuracy: {correct}/{total} = {accuracy:.1%}")
    print(f"Level 1 gate (>= 95%): {'PASS' if accuracy >= 0.95 else 'FAIL'}")

    report_path = ROOT / "outputs" / "count_evaluation.json"
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(
        json.dumps({"accuracy": accuracy, "correct": correct, "total": total, "rows": rows}, indent=2),
        encoding="utf-8",
    )
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
