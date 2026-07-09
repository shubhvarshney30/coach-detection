"""Unit tests for TrainFeatureExtractor."""
from tests.conftest import make_moving_track, make_stationary_track

from app.config import settings
from app.pipeline.train_features import TrainFeatureExtractor


def test_velocity_left_to_right():
    track = make_moving_track(
        track_id=1,
        class_id=settings.CLASS_COACH,
        start_frame=0,
        n_frames=60,
        cx_start=100,
        cx_end=500,
        cy=200,
    )
    feats = TrainFeatureExtractor().extract([track], frame_width=1280, fps=25.0)
    assert len(feats) == 1
    assert feats[0].direction == "left_to_right"
    assert feats[0].velocity_x > 0


def test_velocity_right_to_left():
    track = make_moving_track(
        track_id=2,
        class_id=settings.CLASS_COACH,
        start_frame=0,
        n_frames=60,
        cx_start=900,
        cx_end=200,
        cy=200,
    )
    feats = TrainFeatureExtractor().extract([track], frame_width=1280, fps=25.0)
    assert feats[0].direction == "right_to_left"
    assert feats[0].velocity_x < 0


def test_stationary_filtered():
    track = make_stationary_track(
        track_id=3,
        class_id=settings.CLASS_COACH,
        start_frame=0,
        n_frames=60,
        cx=640,
        cy=300,
    )
    feats = TrainFeatureExtractor().extract([track], frame_width=1280, fps=25.0)
    assert feats[0].direction == "stationary"
    assert not TrainFeatureExtractor().is_moving(feats[0])


def test_lane_left_right():
    left = make_stationary_track(1, settings.CLASS_COACH, 0, 60, cx=640, cy=200)
    right = make_stationary_track(2, settings.CLASS_COACH, 0, 60, cx=640, cy=500)
    extractor = TrainFeatureExtractor()
    left_feat = extractor.extract([left], frame_width=1280, fps=25.0, frame_height=720)[0]
    right_feat = extractor.extract([right], frame_width=1280, fps=25.0, frame_height=720)[0]
    assert left_feat.lane == "left_platform"
    assert right_feat.lane == "right_platform"
