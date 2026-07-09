"""Recompute final totals from stored count_methods (no video re-run)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.pipeline.count_ensemble import ensemble_count  # noqa: E402


def main() -> None:
    report_path = ROOT / "outputs" / "count_evaluation.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    correct_exact = 0
    correct_within_one = 0

    for row in report["rows"]:
        m = row["count_methods"]
        total, conf, methods = ensemble_count(
            m["label_primary"],
            m["deduped_body"],
            m.get("line_cross"),
            primary="line_cross",
        )
        row["predicted"] = total
        row["error"] = total - row["expected"]
        row["exact"] = total == row["expected"]
        row["within_one"] = abs(total - row["expected"]) <= 1
        row["count_confidence"] = conf
        row["count_methods"] = methods
        if row["exact"]:
            correct_exact += 1
        if row["within_one"]:
            correct_within_one += 1

        stem = Path(row["video"]).stem
        per = {
            "video": row["video"],
            "total_coaches": total,
            "label_track_count": row["label_track_count"],
            "coach_track_count": row["coach_track_count"],
            "fallback_count": row["fallback_count"],
            "deduped_body_count": row["deduped_body_count"],
            "line_cross_count": row["line_cross_count"],
            "count_confidence": conf,
            "count_methods": methods,
            "loco_filtered_ids": row.get("loco_filtered_ids", []),
            "note": "total recomputed with updated ensemble; track signals from last full run",
        }
        (ROOT / "outputs" / f"{stem}_count.json").write_text(
            json.dumps(per, indent=2), encoding="utf-8"
        )
        print(
            f"{row['video']}: GT={row['expected']} Pred={total} "
            f"err={row['error']} within_one={row['within_one']}"
        )

    n = len(report["rows"])
    report["correct_exact"] = correct_exact
    report["correct_within_one"] = correct_within_one
    report["exact_accuracy"] = correct_exact / n if n else 0
    report["within_one_accuracy"] = correct_within_one / n if n else 0
    report["ensemble_recomputed"] = True
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Exact: {correct_exact}/{n}  Within±1: {correct_within_one}/{n}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
