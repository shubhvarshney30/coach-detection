"""Integration tests for multi-train pipeline with mocked tracker."""
from unittest.mock import MagicMock, patch

from tests.conftest import make_moving_track

from app.config import settings
from app.pipeline.counter import CoachCounter, CountResult
from app.pipeline.multi_train_pipeline import run_multi_train_pipeline
from app.pipeline.track_state import TrackState


def _build_synthetic_tracks() -> tuple[list[TrackState], CoachCounter]:
    left = [
        make_moving_track(
            track_id=i,
            class_id=settings.CLASS_COACH,
            start_frame=100 + i * 20,
            n_frames=55,
            cx_start=100,
            cx_end=600,
            cy=200,
        )
        for i in range(1, 9)
    ]
    right = [
        make_moving_track(
            track_id=1000 + i,
            class_id=settings.CLASS_COACH,
            start_frame=100 + i * 20,
            n_frames=55,
            cx_start=900,
            cx_end=300,
            cy=500,
        )
        for i in range(1, 7)
    ]
    all_tracks = left + right

    counter = CoachCounter(min_track_frames=5, min_track_frames_body=5)
    for track in all_tracks:
        for bbox in track.bbox_history:
            counter.update(track.track_id, track.class_id, bbox.frame_idx)

    global_count = counter.finalize()
    global_count.all_track_states = all_tracks
    global_count.label_track_details = []
    global_count.coach_track_details = all_tracks
    global_count.ocr_label_track_details = []

    return all_tracks, counter


@patch("app.pipeline.multi_train_pipeline.CoachTracker")
@patch("app.pipeline.multi_train_pipeline.get_video_metadata")
@patch("app.pipeline.multi_train_pipeline.Level2LabelReader")
def test_multi_train_pipeline_two_passages(mock_reader_cls, mock_meta, mock_tracker_cls, tmp_path):
    video = tmp_path / "dual.mp4"
    video.write_bytes(b"\x00" * 200)

    mock_meta.return_value = MagicMock(
        path=str(video),
        fps=25.0,
        width=1280,
        height=720,
        total_frames=2000,
        duration_seconds=80.0,
    )

    all_tracks, counter = _build_synthetic_tracks()
    global_count = counter.finalize()
    global_count.all_track_states = all_tracks
    global_count.coach_track_details = all_tracks

    tracker = MagicMock()
    tracker.count_coaches_in_video.return_value = global_count
    tracker._last_counter = counter
    mock_tracker_cls.return_value = tracker

    mock_reader_cls.return_value.read_labels_from_tracks.return_value = []

    result = run_multi_train_pipeline(
        job_id="test_dual",
        video_path=video,
        save_debug_video=False,
    )

    assert result.status == "COMPLETED"
    assert result.train_count == 2
    assert result.total_coaches_all_trains == sum(t.total_coaches for t in result.trains)
    for train in result.trains:
        assert train.counts_match_total is True
