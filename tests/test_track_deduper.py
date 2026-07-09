"""Unit tests for geometric track deduplication."""
from tests.conftest import make_moving_track

from app.config import settings
from app.pipeline.track_deduper import dedupe_body_tracks


def test_merge_two_fragments_same_coach():
    """Two sequential fragments same y-band should merge to 1."""
    a = make_moving_track(1, settings.CLASS_COACH, 0, 40, 100, 300, cy=200)
    b = make_moving_track(2, settings.CLASS_COACH, 50, 40, 320, 500, cy=205)
    result = dedupe_body_tracks([a, b], gap_frames=60, cy_band_px=80)
    assert len(result) == 1


def test_keep_separate_when_large_gap():
    """Tracks far apart in time should stay separate."""
    a = make_moving_track(1, settings.CLASS_COACH, 0, 40, 100, 300, cy=200)
    b = make_moving_track(2, settings.CLASS_COACH, 200, 40, 320, 500, cy=200)
    result = dedupe_body_tracks([a, b], gap_frames=60, cy_band_px=80)
    assert len(result) == 2


def test_keep_separate_different_y_band():
    """Tracks on different vertical bands should not merge."""
    a = make_moving_track(1, settings.CLASS_COACH, 0, 40, 100, 300, cy=150)
    b = make_moving_track(2, settings.CLASS_COACH, 50, 40, 320, 500, cy=400)
    result = dedupe_body_tracks([a, b], gap_frames=60, cy_band_px=80)
    assert len(result) == 2


def test_keep_separate_different_cx():
    """Sequential coaches with a spatial gap at the seam should not merge."""
    a = make_moving_track(1, settings.CLASS_COACH, 0, 40, 100, 300, cy=200)
    b = make_moving_track(2, settings.CLASS_COACH, 50, 40, 500, 700, cy=200)
    result = dedupe_body_tracks(
        [a, b],
        gap_frames=60,
        cy_band_px=80,
        cx_band_px=120,
        predict_cx_px=40,  # tight: predicted continuity must not merge next coach
    )
    assert len(result) == 2


def test_keep_separate_when_overlapping_in_time():
    """Simultaneous tracks must not merge even if cy is similar."""
    a = make_moving_track(1, settings.CLASS_COACH, 0, 60, 100, 300, cy=200)
    b = make_moving_track(2, settings.CLASS_COACH, 30, 60, 400, 600, cy=205)
    result = dedupe_body_tracks([a, b], gap_frames=60, cy_band_px=80)
    assert len(result) == 2


def test_picks_longest_track_as_representative():
    a = make_moving_track(1, settings.CLASS_COACH, 0, 20, 100, 200, cy=200)
    b = make_moving_track(2, settings.CLASS_COACH, 25, 50, 220, 400, cy=200)
    result = dedupe_body_tracks([a, b], gap_frames=60, cy_band_px=80)
    assert len(result) == 1
    assert result[0].track_id == 2


def test_merge_via_predicted_cx():
    """Fragments with a spatial jump but continuous velocity should merge."""
    # Moving right at ~5 px/frame; gap of 20 frames → predict +100 cx
    a = make_moving_track(1, settings.CLASS_COACH, 0, 40, 100, 300, cy=200)
    b = make_moving_track(2, settings.CLASS_COACH, 60, 40, 400, 600, cy=205)
    result = dedupe_body_tracks(
        [a, b], gap_frames=100, cy_band_px=80, cx_band_px=50, predict_cx_px=220
    )
    assert len(result) == 1
