"""
Unit tests for TrackStateManager.
"""
from app.pipeline.track_state import TrackStateManager, TrackStatus


def test_new_track_created():
    mgr = TrackStateManager(min_frames=5)
    mgr.update(1, 1, 0, 10, 20, 50, 40, 0.9)
    assert 1 in [s.track_id for s in mgr.get_all()]


def test_frames_seen_increments():
    mgr = TrackStateManager(min_frames=5)
    for f in range(10):
        mgr.update(1, 1, f, 10, 20, 50, 40, 0.9)
    state = mgr.get_all()[0]
    assert state.frames_seen == 10


def test_valid_tracks_threshold():
    mgr = TrackStateManager(min_frames=10)
    for f in range(15):
        mgr.update(1, 1, f, 0, 0, 10, 10, 0.9)
    for f in range(5):
        mgr.update(2, 1, f, 0, 0, 10, 10, 0.9)
    valid = mgr.valid_tracks(class_id=1)
    assert len(valid) == 1
    assert valid[0].track_id == 1


def test_best_bbox_is_highest_confidence():
    mgr = TrackStateManager(min_frames=1)
    mgr.update(1, 0, 0, 0, 0, 10, 10, 0.5)
    mgr.update(1, 0, 1, 0, 0, 10, 10, 0.95)
    mgr.update(1, 0, 2, 0, 0, 10, 10, 0.3)
    state = mgr.get_all()[0]
    assert abs(state.best_bbox.confidence - 0.95) < 1e-6


def test_coach_label_separation():
    mgr = TrackStateManager(min_frames=5)
    for f in range(10):
        mgr.update(1, 0, f, 0, 0, 10, 10, 0.9)   # coach
        mgr.update(2, 1, f, 0, 0, 5, 5, 0.85)    # label
    assert len(mgr.coach_body_tracks()) == 1
    assert len(mgr.coach_label_tracks()) == 1
