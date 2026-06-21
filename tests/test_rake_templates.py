"""Unit tests for rake template alignment."""
from app.pipeline.rake_templates import TemplateAligner
from app.pipeline.sequence_infer import CompositionEntry
from app.pipeline.type_normaliser import CoachType


def _entry(coach_type: str, code: str | None = None) -> CompositionEntry:
    return CompositionEntry(
        position=0,
        track_id=1,
        coach_code=code,
        coach_type=coach_type,
        confidence=0.0,
        frame_index=0,
    )


def test_template_fills_unknown_between_same_neighbors():
    composition = [
        _entry(CoachType.SLEEPER.value, "S1"),
        _entry(CoachType.UNKNOWN.value),
        _entry(CoachType.SLEEPER.value, "S3"),
    ]
    filled = TemplateAligner().apply(composition)
    assert filled >= 1
    assert composition[1].coach_type == CoachType.SLEEPER.value
    assert composition[1].source == "template"
