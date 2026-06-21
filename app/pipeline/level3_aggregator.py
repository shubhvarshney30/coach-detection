"""
Level 3 — aggregate per-coach-type counts from Level 2 label reads.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from app.pipeline.counter import CountResult
from app.pipeline.level2_reader import LabelReadResult
from app.pipeline.type_normaliser import CoachType


@dataclass
class TypeResult:
    """Level 3 output: count breakdown + per-track label reads."""

    total_coaches: int
    label_track_count: int
    coach_track_count: int
    fallback_count: int
    type_counts: Dict[str, int] = field(default_factory=dict)
    label_reads: List[LabelReadResult] = field(default_factory=list)
    unknown_coach_tracks: List[int] = field(default_factory=list)
    track_summary: Dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "total_coaches": self.total_coaches,
            "label_track_count": self.label_track_count,
            "coach_track_count": self.coach_track_count,
            "fallback_count": self.fallback_count,
            "type_counts": self.type_counts,
            "label_reads": [r.as_dict() for r in self.label_reads],
            "unknown_coach_tracks": self.unknown_coach_tracks,
            "track_summary": self.track_summary,
        }


class TypeAggregator:
    """Group label reads by coach type and produce counts."""

    def aggregate(self, count_result: CountResult, label_reads: List[LabelReadResult]) -> TypeResult:
        type_counts: Dict[str, int] = {}

        for read in label_reads:
            key = read.coach_type.value
            type_counts[key] = type_counts.get(key, 0) + 1

        # Tracks with no readable label contribute to unknown bucket
        unrecognised = sum(1 for r in label_reads if r.coach_type == CoachType.UNKNOWN)
        if unrecognised:
            type_counts[CoachType.UNKNOWN.value] = unrecognised

        # Sort by count descending for stable output
        sorted_counts = dict(sorted(type_counts.items(), key=lambda kv: (-kv[1], kv[0])))

        return TypeResult(
            total_coaches=count_result.total_coaches,
            label_track_count=count_result.label_track_count,
            coach_track_count=count_result.coach_track_count,
            fallback_count=count_result.fallback_count,
            type_counts=sorted_counts,
            label_reads=label_reads,
            unknown_coach_tracks=count_result.unknown_coach_tracks,
            track_summary=count_result.track_summary,
        )
