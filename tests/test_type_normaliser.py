"""Unit tests for coach-type normalisation (no OCR/model required)."""
from app.pipeline.type_normaliser import CoachType, CoachTypeNormaliser


def test_sleeper_codes():
    n = CoachTypeNormaliser()
    assert n.normalise("S1").coach_type == CoachType.SLEEPER
    assert n.normalise("s12").coach_code == "S12"
    assert n.normalise("SL coach").coach_type == CoachType.SLEEPER


def test_ac_tiers():
    n = CoachTypeNormaliser()
    assert n.normalise("B3").coach_type == CoachType.AC3
    assert n.normalise("3A").coach_type == CoachType.AC3
    assert n.normalise("A2").coach_type == CoachType.AC2
    assert n.normalise("2A").coach_type == CoachType.AC2
    assert n.normalise("H1").coach_type == CoachType.AC1
    assert n.normalise("1A").coach_type == CoachType.AC1


def test_general_and_power():
    n = CoachTypeNormaliser()
    assert n.normalise("GS").coach_type == CoachType.GENERAL
    assert n.normalise("GEN").coach_type == CoachType.GENERAL
    assert n.normalise("EOG").coach_type == CoachType.POWER
    assert n.normalise("SLR").coach_type == CoachType.POWER


def test_engine():
    n = CoachTypeNormaliser()
    assert n.normalise("WAP7").coach_type == CoachType.ENGINE
    assert n.normalise("WAG9 locomotive").coach_type == CoachType.ENGINE


def test_unknown():
    n = CoachTypeNormaliser()
    assert n.normalise("").coach_type == CoachType.UNKNOWN
    assert n.normalise("XYZ123").coach_type == CoachType.UNKNOWN
