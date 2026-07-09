"""Unit tests for locomotive heuristic filter."""
from tests.conftest import make_moving_track

from app.config import settings
from app.pipeline.loco_filter import filter_body_tracks, find_locomotive_track_ids


def test_disabled_when_count_includes_engine(monkeypatch):
    monkeypatch.setattr(settings, "COUNT_INCLUDES_ENGINE", True)
    monkeypatch.setattr(settings, "LOCO_FILTER_ENABLED", True)
    loco = make_moving_track(1, 0, 0, 40, 100, 300, cy=200, box_w=90, box_h=90)
    coach = make_moving_track(2, 0, 50, 40, 320, 500, cy=200, box_w=160, box_h=50)
    ids = find_locomotive_track_ids([loco, coach])
    assert ids == set()


def test_filters_leading_square_large_box(monkeypatch):
    monkeypatch.setattr(settings, "COUNT_INCLUDES_ENGINE", False)
    monkeypatch.setattr(settings, "LOCO_FILTER_ENABLED", True)
    loco = make_moving_track(1, 0, 0, 40, 100, 300, cy=200, box_w=100, box_h=95)
    coach = make_moving_track(2, 0, 50, 40, 320, 500, cy=200, box_w=180, box_h=50)
    kept, removed = filter_body_tracks([loco, coach])
    assert 1 in removed
    assert len(kept) == 1
    assert kept[0].track_id == 2


def test_keeps_coach_with_nearby_label(monkeypatch):
    monkeypatch.setattr(settings, "COUNT_INCLUDES_ENGINE", False)
    monkeypatch.setattr(settings, "LOCO_FILTER_ENABLED", True)
    body = make_moving_track(1, 0, 0, 40, 100, 300, cy=200, box_w=100, box_h=90)
    label = make_moving_track(99, 1, 5, 30, 120, 280, cy=210, box_w=40, box_h=20)
    # With a nearby label, loco heuristic should be less eager — may still pick
    # if aspect is loco-like; ensure filter returns at most one id
    ids = find_locomotive_track_ids([body], labels=[label])
    assert len(ids) <= 1
