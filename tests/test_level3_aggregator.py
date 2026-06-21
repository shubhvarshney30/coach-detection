"""Unit tests for Level 3 type aggregation."""
from app.pipeline.counter import CountResult
from app.pipeline.level2_reader import LabelReadResult
from app.pipeline.level3_aggregator import TypeAggregator
from app.pipeline.type_normaliser import CoachType


def _read(track_id: int, coach_type: CoachType, code: str | None = None, frame: int = 0) -> LabelReadResult:
    return LabelReadResult(
        track_id=track_id,
        raw_text=code or "",
        coach_type=coach_type,
        coach_code=code,
        confidence=0.9,
        frame_index=frame,
    )


def test_aggregate_type_counts():
    count = CountResult(
        total_coaches=5,
        label_track_count=5,
        coach_track_count=5,
        fallback_count=0,
    )
    reads = [
        _read(1, CoachType.SLEEPER, "S1", 100),
        _read(2, CoachType.SLEEPER, "S2", 200),
        _read(3, CoachType.AC3, "B1", 300),
        _read(4, CoachType.GENERAL, "GS", 400),
        _read(5, CoachType.UNKNOWN, frame=500),
    ]

    result = TypeAggregator().aggregate(count, reads)

    assert result.type_counts["sleeper"] == 2
    assert result.type_counts["ac_3tier"] == 1
    assert result.type_counts["general"] == 2  # GS + unknown filled from neighbor
    assert result.total_coaches == 5
    assert len(result.composition) == 5
    assert result.counts_match_total is True
    assert sum(result.type_counts.values()) == 5


def test_aggregate_infers_missing_s2():
    count = CountResult(total_coaches=3, label_track_count=3, coach_track_count=3, fallback_count=0)
    reads = [
        _read(1, CoachType.SLEEPER, "S1", 100),
        _read(2, CoachType.UNKNOWN, frame=150),
        _read(3, CoachType.SLEEPER, "S3", 200),
    ]
    result = TypeAggregator().aggregate(count, reads)

    assert result.inferred_count >= 1
    assert result.type_counts["sleeper"] == 3
    assert len(result.composition) == 3
    assert result.counts_match_total is True
    codes = [c.coach_code for c in result.composition]
    assert codes == ["S1", "S2", "S3"]
