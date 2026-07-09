"""
Unit tests for CoachCounter (no video / model needed).
Tests the counting logic in isolation.
"""
import pytest
from app.pipeline.counter import CoachCounter


CLASS_COACH = 0
CLASS_LABEL = 1


def feed(counter, track_id, class_id, frames):
    """Simulate a track being seen for N consecutive frames."""
    for f in range(frames):
        counter.update(track_id, class_id, f)


# ── Label-primary counting ────────────────────────────────────────────────────

def test_label_primary_count():
    c = CoachCounter(min_track_frames=5)
    # 3 coaches, each with a visible label
    for tid in [1, 2, 3]:
        feed(c, tid, CLASS_LABEL, 20)      # label track
        feed(c, tid + 10, CLASS_COACH, 20) # coach track (same physical coach)
    result = c.finalize()
    assert result.total_coaches == 3
    assert result.label_track_count == 3


def test_noise_tracks_ignored():
    """Tracks seen fewer than min_track_frames must not be counted."""
    c = CoachCounter(min_track_frames=10)
    feed(c, 1, CLASS_LABEL, 15)  # valid
    feed(c, 2, CLASS_LABEL, 3)   # noise — too short
    result = c.finalize()
    assert result.total_coaches == 1
    assert result.label_track_count == 1


def test_no_double_count_same_id():
    """Updating the same track ID many times must count as 1 coach."""
    c = CoachCounter(min_track_frames=5)
    for _ in range(100):
        c.update(1, CLASS_LABEL, 0)
    result = c.finalize()
    assert result.total_coaches == 1


# ── Fallback counting (no label plates) ──────────────────────────────────────

def test_fallback_to_coach_when_no_labels():
    """If no labels are detected, count via coach body tracks."""
    c = CoachCounter(min_track_frames=5, min_track_frames_body=5)
    for tid in [1, 2, 3, 4]:
        feed(c, tid, CLASS_COACH, 20)
    result = c.finalize()
    assert result.total_coaches == 4
    assert result.fallback_count == 4
    assert 1 in result.unknown_coach_tracks or result.fallback_count == 4


def test_fallback_partial_labels():
    """When labels are sparse, unpaired-body fallback is capped (~30% of labels)."""
    c = CoachCounter(min_track_frames=5, min_track_frames_body=5)
    for tid in range(1, 6):
        feed(c, tid, CLASS_COACH, 20)
    for tid in [10, 11]:
        feed(c, tid, CLASS_LABEL, 20)
    result = c.finalize()
    assert result.label_track_count == 2
    assert result.coach_track_count == 5
    # 2 labels + capped fallback (max 1 = 30% of 2) => <= 3, not 2+3=5
    assert result.total_coaches <= 3
    assert result.fallback_count <= 1


def test_label_and_coach_same_count():
    """When all coaches have labels, label count is authoritative."""
    c = CoachCounter(min_track_frames=5)
    for tid in range(1, 23):              # 22 coaches
        feed(c, tid, CLASS_LABEL, 30)
        feed(c, tid + 100, CLASS_COACH, 30)
    result = c.finalize()
    assert result.total_coaches == 22


# ── Zero coaches ─────────────────────────────────────────────────────────────

def test_empty_video():
    c = CoachCounter(min_track_frames=5)
    result = c.finalize()
    assert result.total_coaches == 0
    assert result.label_track_count == 0
    assert result.coach_track_count == 0
