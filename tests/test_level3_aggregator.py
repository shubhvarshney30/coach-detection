"""Unit tests for Level 3 type aggregation."""
from app.pipeline.counter import CountResult
from app.pipeline.level2_reader import LabelReadResult
from app.pipeline.level3_aggregator import TypeAggregator
from app.pipeline.type_normaliser import CoachType


def _read(track_id: int, coach_type: CoachType, code: str | None = None) -> LabelReadResult:
    return LabelReadResult(
        track_id=track_id,
        raw_text=code or "",
        coach_type=coach_type,
        coach_code=code,
        confidence=0.9,
    )


def test_aggregate_type_counts():
    count = CountResult(
        total_coaches=5,
        label_track_count=5,
        coach_track_count=5,
        fallback_count=0,
    )
    reads = [
        _read(1, CoachType.SLEEPER, "S1"),
        _read(2, CoachType.SLEEPER, "S2"),
        _read(3, CoachType.AC3, "B1"),
        _read(4, CoachType.GENERAL, "GS"),
        _read(5, CoachType.UNKNOWN),
    ]

    result = TypeAggregator().aggregate(count, reads)

    assert result.type_counts["sleeper"] == 2
    assert result.type_counts["ac_3tier"] == 1
    assert result.type_counts["general"] == 1
    assert result.type_counts["unknown"] == 1
    assert result.total_coaches == 5
