"""Unit tests for TrainSegmenter."""
from tests.conftest import make_moving_track, make_stationary_track

from app.config import settings
from app.pipeline.train_segmenter import TrainSegmenter


def _body_passage(
    train_idx: int,
    n_coaches: int,
    cx_start: float,
    cx_end: float,
    cy: float,
    start_frame: int,
    direction_offset: int = 0,
) -> list:
    tracks = []
    for i in range(n_coaches):
        tid = train_idx * 1000 + i
        tracks.append(
            make_moving_track(
                track_id=tid,
                class_id=settings.CLASS_COACH,
                start_frame=start_frame + i * 20 + direction_offset,
                n_frames=55,
                cx_start=cx_start,
                cx_end=cx_end,
                cy=cy,
            )
        )
    return tracks


def test_dual_platform_simultaneous():
    left = _body_passage(1, 22, 100, 600, cy=200, start_frame=100)
    right = _body_passage(2, 18, 1000, 700, cy=500, start_frame=100)
    passages = TrainSegmenter().segment(left + right, fps=25.0, frame_width=1280, frame_height=720)
    assert len(passages) == 2
    lanes = {p.lane for p in passages}
    assert lanes == {"left_platform", "right_platform"}


def test_sequential_same_lane():
    train_a = _body_passage(1, 10, 100, 600, cy=200, start_frame=0)
    train_b = _body_passage(2, 10, 100, 600, cy=200, start_frame=1200)
    passages = TrainSegmenter().segment(train_a + train_b, fps=25.0, frame_width=1280)
    assert len(passages) == 2
    assert all(p.lane == "left_platform" for p in passages)


def test_single_train_regression():
    tracks = _body_passage(1, 25, 150, 700, cy=250, start_frame=50)
    passages = TrainSegmenter().segment(tracks, fps=25.0, frame_width=1280)
    assert len(passages) == 1
    assert len(passages[0].body_track_ids) == 25


def test_stationary_excluded_from_split():
    moving = _body_passage(1, 8, 100, 500, cy=200, start_frame=0)
    parked = [
        make_stationary_track(
            track_id=9999,
            class_id=settings.CLASS_COACH,
            start_frame=0,
            n_frames=60,
            cx=300,
            cy=200,
        )
    ]
    passages = TrainSegmenter().segment(moving + parked, fps=25.0, frame_width=1280)
    assert len(passages) == 1
    assert 9999 not in passages[0].body_track_ids


def test_min_tracks_filter():
    tracks = _body_passage(1, 2, 100, 400, cy=200, start_frame=0)
    passages = TrainSegmenter().segment(tracks, fps=25.0, frame_width=1280)
    assert len(passages) == 1
    assert passages[0].confidence == "low"
