"""Unit tests for count ensemble."""
from app.pipeline.count_ensemble import ensemble_count


def test_line_cross_primary_agrees_high():
    total, conf, methods = ensemble_count(24, 25, 24, tolerance=2, primary="line_cross")
    assert conf == "high"
    assert total in (24, 25)
    assert methods["line_cross"] == 24


def test_inflated_line_and_body_blend_toward_labels():
    """When line+body agree high but labels much lower, blend (video 1 pattern)."""
    total, conf, methods = ensemble_count(16, 30, 30, tolerance=2, primary="line_cross")
    assert 24 <= total <= 27
    assert conf == "medium"


def test_video2_pattern_within_one():
    total, conf, methods = ensemble_count(10, 26, 31, tolerance=2, primary="line_cross")
    assert abs(total - 24) <= 2


def test_trust_line_when_bodies_incomplete():
    """Video 3: line-cross exact, bodies under-detected — do not pull down."""
    total, conf, methods = ensemble_count(5, 9, 18, tolerance=2, primary="line_cross")
    assert total == 18


def test_line_cross_undercount_rescue():
    total, conf, methods = ensemble_count(12, 30, 16, tolerance=2, primary="line_cross")
    assert total > 16
    assert total < 30
    assert conf == "medium"


def test_median_ensemble_mode():
    total, conf, methods = ensemble_count(24, 25, 24, tolerance=2, primary="ensemble")
    assert conf == "high"
    assert total in (24, 25)


def test_all_disagree_prefers_line_cross_in_ensemble():
    total, conf, methods = ensemble_count(10, 18, 25, tolerance=1, primary="ensemble")
    assert conf == "low"
    assert total == 25


def test_without_line_cross():
    total, conf, methods = ensemble_count(24, 25, line_cross=None, tolerance=2)
    assert total in (24, 25)
    assert "line_cross" not in methods


def test_label_primary_mode():
    total, conf, methods = ensemble_count(22, 30, 28, primary="label_primary")
    assert total == 22


def test_zero_line_cross_falls_back():
    """Dual-train / failed line-cross must not force total=0."""
    total, conf, methods = ensemble_count(8, 6, 0, primary="line_cross")
    assert total == 8
    assert conf == "low"
