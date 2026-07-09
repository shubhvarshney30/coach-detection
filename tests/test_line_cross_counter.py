"""Unit tests for line-crossing counter."""
from app.config import settings
from app.pipeline.line_cross_counter import LineCrossCounter


def _det(tid: int, cx: float, cy: float = 200.0, cls: int = settings.CLASS_COACH):
    half_w, half_h = 40.0, 20.0
    return {
        "track_id": tid,
        "class_id": cls,
        "x1": cx - half_w,
        "y1": cy - half_h,
        "x2": cx + half_w,
        "y2": cy + half_h,
        "confidence": 0.9,
    }


def _walk_across(lc: LineCrossCounter, tid: int, start_frame: int, n: int = 12):
    """Mature a track then cross the midline (x=500 on 1000px frame)."""
    for i in range(n):
        # approach from left then cross
        cx = 400 + i * 20  # 400..620
        lc.update_frame(start_frame + i, [_det(tid, cx)])


def test_single_crossing_left_to_right():
    lc = LineCrossCounter(
        frame_width=1000, fps=25.0, line_x_ratio=0.5, min_track_frames=3
    )
    _walk_across(lc, 1, 0, n=12)
    assert lc.finalize().crossings == 1


def test_no_double_count_on_straddle():
    lc = LineCrossCounter(
        frame_width=1000, fps=25.0, debounce_sec=1.0, min_track_frames=3
    )
    for f, cx in enumerate([480, 490, 500, 510, 520, 530, 540, 550]):
        lc.update_frame(f, [_det(1, cx)])
    assert lc.finalize().crossings == 1


def test_global_debounce_merges_fragmented_ids():
    """Two track IDs crossing close in time should count as one coach."""
    lc = LineCrossCounter(
        frame_width=1000,
        fps=25.0,
        debounce_sec=1.0,
        global_debounce=True,
        min_track_frames=3,
    )
    _walk_across(lc, 1, 0, n=12)
    # Fragment crosses soon after (within debounce)
    _walk_across(lc, 2, 5, n=12)
    assert lc.finalize().crossings == 1


def test_two_coaches_two_crossings_with_gap():
    lc = LineCrossCounter(
        frame_width=1000,
        fps=25.0,
        debounce_sec=0.4,
        global_debounce=True,
        min_track_frames=3,
    )
    _walk_across(lc, 1, 0, n=12)
    _walk_across(lc, 2, 30, n=12)  # well past debounce
    assert lc.finalize().crossings == 2


def test_ignores_label_class():
    lc = LineCrossCounter(frame_width=1000, fps=25.0, min_track_frames=1)
    lc.update_frame(0, [_det(1, 300, cls=settings.CLASS_COACH_LABEL)])
    lc.update_frame(1, [_det(1, 600, cls=settings.CLASS_COACH_LABEL)])
    assert lc.finalize().crossings == 0


def test_ignore_track_ids():
    lc = LineCrossCounter(
        frame_width=1000, fps=25.0, ignore_track_ids={1}, min_track_frames=1
    )
    lc.update_frame(0, [_det(1, 300)])
    lc.update_frame(1, [_det(1, 600)])
    assert lc.finalize().crossings == 0
