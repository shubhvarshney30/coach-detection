"""Unit tests for Sprint 2 coach number registry signal."""
from pathlib import Path

import pytest

from app.coach_type import CoachTypeClassifier
from app.coach_type.registry import CoachRegistry
from app.coach_type.signals import SignalExtractor
from app.coach_type.voting import VotingEngine
from app.pipeline.type_normaliser import CoachType


@pytest.fixture
def tmp_registry(tmp_path: Path) -> CoachRegistry:
    reg_path = tmp_path / "coach_registry.json"
    reg = CoachRegistry(
        path=reg_path,
        data={
            "194321": "sleeper",
            "194350": "ac_3tier",
        },
    )
    return reg


def test_signal_extractor_coach_numbers():
    ext = SignalExtractor()
    sig = ext.extract("194321 SLEEPER 72 BERTH")
    assert "194321" in sig.coach_numbers
    assert 72 in sig.capacities


def test_signal_extractor_excludes_berth_false_positive():
    ext = SignalExtractor()
    sig = ext.extract("72108 BERTH")
    assert "72108" not in sig.coach_numbers


def test_registry_lookup_hit(tmp_registry: CoachRegistry):
    assert tmp_registry.lookup("194321") == "sleeper"
    assert tmp_registry.lookup("194350") == "ac_3tier"


def test_registry_lookup_miss(tmp_registry: CoachRegistry):
    assert tmp_registry.lookup("999999") is None


def test_registry_register_skips_existing(tmp_registry: CoachRegistry):
    assert tmp_registry.register("194321", "general", overwrite=False) is False
    assert tmp_registry.lookup("194321") == "sleeper"


def test_registry_register_new(tmp_registry: CoachRegistry):
    assert tmp_registry.register("174551", "sleeper", overwrite=False) is True
    assert tmp_registry.lookup("174551") == "sleeper"


def test_voting_coach_number_resolves_unknown_code(tmp_registry: CoachRegistry):
    """Registry should classify when coach code OCR fails."""
    voter = VotingEngine(registry=tmp_registry)
    sig = SignalExtractor().extract("194321")
    label, evidence = voter.vote_with_evidence(sig, ocr_confidence=0.85)

    assert label.coach_type == CoachType.SLEEPER
    assert any(e.source == "coach_number" for e in evidence)
    assert any(e.coach_type == "sleeper" and e.confidence == 0.98 for e in evidence)


def test_voting_coach_number_beats_wrong_code(tmp_registry: CoachRegistry):
    """High-weight registry signal should win over garbled coach code."""
    voter = VotingEngine(registry=tmp_registry)
    # B9 is not a valid mapping but 194321 maps to sleeper
    sig = SignalExtractor().extract("B9 194321")
    label, evidence = voter.vote_with_evidence(sig, ocr_confidence=0.9)

    assert label.coach_type == CoachType.SLEEPER
    assert any(e.source == "coach_number" for e in evidence)


def test_classifier_uses_registry_by_default():
    clf = CoachTypeClassifier(
        registry=CoachRegistry(data={"194321": "sleeper"}),
    )
    label = clf.normalise("194321", ocr_confidence=0.9)
    assert label.coach_type == CoachType.SLEEPER


def test_voting_without_registry_skips_coach_number():
    voter = VotingEngine(registry=None)
    sig = SignalExtractor().extract("194321")
    _, evidence = voter.vote_with_evidence(sig, ocr_confidence=0.9)
    assert not any(e.source == "coach_number" for e in evidence)
