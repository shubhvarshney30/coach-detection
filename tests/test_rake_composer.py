"""Unit tests for rake composition (body+label merge, N-slot alignment)."""
from app.pipeline.counter import CountResult
from app.pipeline.level2_reader import LabelReadResult
from app.pipeline.rake_composer import RakeComposer
from app.pipeline.track_state import BBox, TrackState
from app.pipeline.type_normaliser import CoachType


def _track(
    track_id: int,
    first_frame: int,
    last_frame: int,
    class_id: int = 1,
    cx: float = 100.0,
) -> TrackState:
    t = TrackState(track_id=track_id, class_id=class_id, first_frame=first_frame)
    t.last_frame = last_frame
    t.frames_seen = max(1, last_frame - first_frame + 1)
    bbox = BBox(cx, 0, cx + 10, 10, first_frame, 0.9)
    t.bbox_history = [bbox]
    t.best_bbox = bbox
    return t


def _read(
    track_id: int,
    frame: int,
    coach_type: CoachType,
    code: str | None = None,
) -> LabelReadResult:
    return LabelReadResult(
        track_id=track_id,
        raw_text=code or "",
        coach_type=coach_type,
        coach_code=code,
        confidence=0.9,
        frame_index=frame,
    )


def test_composition_length_matches_total_coaches():
    count = CountResult(
        total_coaches=4,
        label_track_count=3,
        coach_track_count=5,
        fallback_count=1,
        label_track_details=[
            _track(1, 100, 120, class_id=1, cx=50),
            _track(2, 200, 220, class_id=1, cx=150),
            _track(3, 300, 320, class_id=1, cx=250),
        ],
        coach_track_details=[
            _track(10, 95, 125, class_id=0, cx=52),
            _track(11, 195, 225, class_id=0, cx=152),
            _track(12, 295, 325, class_id=0, cx=252),
            _track(13, 400, 430, class_id=0, cx=350),  # unpaired fallback body
        ],
    )
    reads = [
        _read(1, 100, CoachType.SLEEPER, "S1"),
        _read(2, 200, CoachType.UNKNOWN),
        _read(3, 300, CoachType.SLEEPER, "S3"),
    ]
    _, composition, metrics = RakeComposer().compose(count, reads)

    assert len(composition) == 4
    assert metrics["counts_match_total"] is True
    assert sum(metrics["type_counts_sum"] for _ in [0]) or metrics["type_counts_sum"] == 4
    assert metrics["type_counts_sum"] == 4
    codes = [c.coach_code for c in composition]
    assert codes[0] == "S1"
    assert codes[1] == "S2"  # gap inferred on label track 2
    assert codes[2] == "S3"


def test_trims_excess_body_fallback_slots():
    count = CountResult(
        total_coaches=2,
        label_track_count=2,
        coach_track_count=6,
        fallback_count=0,
        label_track_details=[
            _track(1, 100, 120, cx=50),
            _track(2, 300, 320, cx=250),
        ],
        coach_track_details=[
            _track(10, 95, 125, class_id=0, cx=52),
            _track(11, 195, 215, class_id=0, cx=152),
            _track(12, 295, 325, class_id=0, cx=252),
            _track(13, 400, 420, class_id=0, cx=352),
        ],
    )
    reads = [
        _read(1, 100, CoachType.SLEEPER, "S1"),
        _read(2, 300, CoachType.SLEEPER, "S2"),
    ]
    _, composition, metrics = RakeComposer().compose(count, reads)

    assert len(composition) == 2
    assert metrics["counts_match_total"] is True


def test_pads_when_fewer_slots_than_total():
    count = CountResult(
        total_coaches=5,
        label_track_count=3,
        coach_track_count=3,
        fallback_count=2,
        label_track_details=[
            _track(1, 100, 120),
            _track(2, 200, 220),
            _track(3, 300, 320),
        ],
        coach_track_details=[
            _track(10, 95, 125, class_id=0),
            _track(11, 195, 225, class_id=0),
            _track(12, 295, 325, class_id=0),
        ],
    )
    reads = [
        _read(1, 100, CoachType.SLEEPER, "S1"),
        _read(2, 200, CoachType.SLEEPER, "S2"),
        _read(3, 300, CoachType.SLEEPER, "S3"),
    ]
    _, composition, metrics = RakeComposer().compose(count, reads)

    assert len(composition) == 5
    assert metrics["counts_match_total"] is True
    assert sum(1 for c in composition if c.coach_type == CoachType.UNKNOWN.value) >= 2
