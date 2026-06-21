"""Unit tests for sequence inference (S1 → S3 gap-fill ⇒ S2)."""
from app.pipeline.level2_reader import LabelReadResult
from app.pipeline.sequence_infer import SequenceInferrer, parse_numbered_code
from app.pipeline.type_normaliser import CoachType


def _read(
    track_id: int,
    frame: int,
    coach_type: CoachType,
    code: str | None = None,
    confidence: float = 0.9,
) -> LabelReadResult:
    return LabelReadResult(
        track_id=track_id,
        raw_text=code or "",
        coach_type=coach_type,
        coach_code=code,
        confidence=confidence,
        frame_index=frame,
    )


def test_parse_numbered_code():
    assert parse_numbered_code("S1").prefix == "S"
    assert parse_numbered_code("S12").number == 12
    assert parse_numbered_code("GS") is None


def test_infer_s2_between_s1_and_s3():
    reads = [
        _read(1, 100, CoachType.SLEEPER, "S1"),
        _read(2, 150, CoachType.UNKNOWN, None, 0.0),
        _read(3, 200, CoachType.SLEEPER, "S3"),
    ]
    enriched, composition = SequenceInferrer().infer(reads)

    inferred = [r for r in enriched if r.inferred]
    assert len(inferred) == 1
    assert inferred[0].coach_code == "S2"
    assert inferred[0].coach_type == CoachType.SLEEPER
    assert inferred[0].inferred_from == ["S1", "S3"]

    codes = [c.coach_code for c in composition]
    assert codes == ["S1", "S2", "S3"]


def test_infer_multi_gap_s1_s4_with_two_unknowns():
    reads = [
        _read(1, 100, CoachType.SLEEPER, "S1"),
        _read(2, 130, CoachType.UNKNOWN, None, 0.0),
        _read(3, 160, CoachType.UNKNOWN, None, 0.0),
        _read(4, 200, CoachType.SLEEPER, "S4"),
    ]
    _, composition = SequenceInferrer().infer(reads)
    codes = [c.coach_code for c in composition]
    assert codes == ["S1", "S2", "S3", "S4"]


def test_no_infer_when_gap_size_mismatch():
    reads = [
        _read(1, 100, CoachType.SLEEPER, "S1"),
        _read(2, 150, CoachType.UNKNOWN, None, 0.0),
        _read(3, 160, CoachType.UNKNOWN, None, 0.0),
        _read(4, 200, CoachType.SLEEPER, "S3"),
    ]
    enriched, _ = SequenceInferrer().infer(reads)
    assert not any(r.inferred for r in enriched)


def test_cross_boundary_infers_s2_between_s1_and_b1():
    reads = [
        _read(1, 100, CoachType.SLEEPER, "S1"),
        _read(2, 150, CoachType.UNKNOWN, None, 0.0),
        _read(3, 200, CoachType.AC3, "B1"),
    ]
    enriched, composition = SequenceInferrer().infer(reads)
    assert any(r.inferred and r.coach_code == "S2" for r in enriched)
    codes = [c.coach_code for c in composition]
    assert "S2" in codes
