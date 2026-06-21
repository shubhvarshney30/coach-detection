"""Unit tests for multi-signal coach-type voting (Sprint 1)."""
from app.coach_type import CoachTypeClassifier
from app.coach_type.signals import SignalExtractor
from app.coach_type.voting import VotingEngine
from app.pipeline.type_normaliser import CoachType


def test_signal_extractor_coach_codes():
    ext = SignalExtractor()
    sig = ext.extract("S8 B3 coach")
    assert "S8" in sig.coach_codes
    assert "B3" in sig.coach_codes


def test_signal_extractor_class_text():
    ext = SignalExtractor()
    sig = ext.extract("SLEEPER 72 BERTH")
    assert "SLEEPER" in sig.class_texts
    assert 72 in sig.capacities


def test_signal_extractor_ac_class_text():
    ext = SignalExtractor()
    sig = ext.extract("AC THREE TIER 46 BERTH")
    assert "AC THREE TIER" in sig.class_texts
    assert 46 in sig.capacities


def test_voting_coach_code_only():
    voter = VotingEngine()
    sig = SignalExtractor().extract("S8")
    label, evidence = voter.vote_with_evidence(sig, ocr_confidence=0.9)
    assert label.coach_type == CoachType.SLEEPER
    assert label.coach_code == "S8"
    assert any(e.source == "coach_code" for e in evidence)


def test_voting_multi_signal_sleeper():
    """S8 + SLEEPER + 72 BERTH should strongly vote sleeper."""
    clf = CoachTypeClassifier()
    label = clf.normalise("S8 SLEEPER 72 BERTH", ocr_confidence=0.95)
    assert label.coach_type == CoachType.SLEEPER
    assert label.coach_code == "S8"
    assert label.confidence > 0.5


def test_voting_multi_signal_ac3():
    clf = CoachTypeClassifier()
    label = clf.normalise("B1 AC THREE TIER 46 BERTH", ocr_confidence=0.9)
    assert label.coach_type == CoachType.AC3
    assert label.coach_code == "B1"


def test_voting_class_text_wins_when_code_missing():
    clf = CoachTypeClassifier()
    label = clf.normalise("SLEEPER 72 BERTH", ocr_confidence=0.85)
    assert label.coach_type == CoachType.SLEEPER


def test_voting_capacity_supports_type():
    voter = VotingEngine()
    sig = SignalExtractor().extract("108 SEAT GENERAL")
    label = voter.vote(sig, ocr_confidence=0.8)
    assert label.coach_type == CoachType.GENERAL


def test_voting_power_pantry():
    clf = CoachTypeClassifier()
    label = clf.normalise("PC PANTRY CAR", ocr_confidence=0.9)
    assert label.coach_type == CoachType.POWER


def test_voting_engine_locomotive():
    clf = CoachTypeClassifier()
    label = clf.normalise("WAP7", ocr_confidence=0.9)
    assert label.coach_type == CoachType.ENGINE


def test_voting_unknown_empty():
    clf = CoachTypeClassifier()
    label = clf.normalise("", ocr_confidence=0.0)
    assert label.coach_type == CoachType.UNKNOWN
    assert label.confidence == 0.0


def test_voting_unknown_gibberish():
    clf = CoachTypeClassifier()
    label = clf.normalise("XYZ123", ocr_confidence=0.3)
    assert label.coach_type == CoachType.UNKNOWN


def test_classifier_drop_in_batch():
    clf = CoachTypeClassifier()
    results = clf.normalise_batch([("S1", 0.9), ("B2", 0.85)])
    assert results[0].coach_type == CoachType.SLEEPER
    assert results[1].coach_type == CoachType.AC3
