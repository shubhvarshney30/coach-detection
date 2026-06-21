"""
Level 3 — aggregate per-coach-type counts from Level 2 label reads.

Uses RakeComposer to merge body+label tracks, infer sequence gaps, apply
templates, and build composition where len == total_coaches.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from app.pipeline.counter import CountResult
from app.pipeline.level2_reader import LabelReadResult
from app.pipeline.rake_composer import RakeComposer
from app.pipeline.sequence_infer import CompositionEntry, type_counts_from_composition


@dataclass
class TypeResult:
    """Level 3 output: count breakdown + per-track label reads + ordered composition."""

    total_coaches: int
    label_track_count: int
    coach_track_count: int
    fallback_count: int
    type_counts: Dict[str, int] = field(default_factory=dict)
    label_reads: List[LabelReadResult] = field(default_factory=list)
    composition: List[CompositionEntry] = field(default_factory=list)
    inferred_count: int = 0
    template_filled_count: int = 0
    composition_coverage: float = 0.0
    composition_known_count: int = 0
    counts_match_total: bool = False
    unknown_coach_tracks: List[int] = field(default_factory=list)
    track_summary: Dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "total_coaches": self.total_coaches,
            "label_track_count": self.label_track_count,
            "coach_track_count": self.coach_track_count,
            "fallback_count": self.fallback_count,
            "type_counts": self.type_counts,
            "composition": [c.as_dict() for c in self.composition],
            "composition_coach_count": len(self.composition),
            "composition_known_count": self.composition_known_count,
            "composition_coverage": self.composition_coverage,
            "inferred_count": self.inferred_count,
            "template_filled_count": self.template_filled_count,
            "counts_match_total": self.counts_match_total,
            "label_reads": [r.as_dict() for r in self.label_reads],
            "unknown_coach_tracks": self.unknown_coach_tracks,
            "track_summary": self.track_summary,
        }


class TypeAggregator:
    """Build full rake composition aligned to total_coaches."""

    def __init__(self, composer: RakeComposer | None = None):
        self.composer = composer or RakeComposer()

    def aggregate(self, count_result: CountResult, label_reads: List[LabelReadResult]) -> TypeResult:
        enriched_reads, composition, metrics = self.composer.compose(count_result, label_reads)
        type_counts = type_counts_from_composition(composition)

        return TypeResult(
            total_coaches=count_result.total_coaches,
            label_track_count=count_result.label_track_count,
            coach_track_count=count_result.coach_track_count,
            fallback_count=count_result.fallback_count,
            type_counts=type_counts,
            label_reads=enriched_reads,
            composition=composition,
            inferred_count=metrics["inferred_count"],
            template_filled_count=metrics["template_filled_count"],
            composition_coverage=metrics["composition_coverage"],
            composition_known_count=metrics["composition_known_count"],
            counts_match_total=metrics["counts_match_total"],
            unknown_coach_tracks=count_result.unknown_coach_tracks,
            track_summary=count_result.track_summary,
        )
