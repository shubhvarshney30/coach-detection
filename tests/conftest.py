"""Shared synthetic track builders for multi-train tests."""
from __future__ import annotations

from app.pipeline.track_state import BBox, TrackState


def make_moving_track(
    track_id: int,
    class_id: int,
    start_frame: int,
    n_frames: int,
    cx_start: float,
    cx_end: float,
    cy: float,
    box_w: float = 80.0,
    box_h: float = 40.0,
    confidence: float = 0.9,
) -> TrackState:
    """Build a TrackState whose centroid moves linearly across frames."""
    state = TrackState(
        track_id=track_id,
        class_id=class_id,
        first_frame=start_frame,
    )
    if n_frames <= 1:
        cx_vals = [cx_start]
    else:
        step = (cx_end - cx_start) / (n_frames - 1)
        cx_vals = [cx_start + step * i for i in range(n_frames)]

    for i, cx in enumerate(cx_vals):
        frame_idx = start_frame + i
        x1 = cx - box_w / 2
        x2 = cx + box_w / 2
        y1 = cy - box_h / 2
        y2 = cy + box_h / 2
        bbox = BBox(x1, y1, x2, y2, frame_idx, confidence)
        state.update(bbox)

    return state


def make_stationary_track(
    track_id: int,
    class_id: int,
    start_frame: int,
    n_frames: int,
    cx: float,
    cy: float,
    box_w: float = 80.0,
    box_h: float = 40.0,
) -> TrackState:
    return make_moving_track(
        track_id=track_id,
        class_id=class_id,
        start_frame=start_frame,
        n_frames=n_frames,
        cx_start=cx,
        cx_end=cx,
        cy=cy,
        box_w=box_w,
        box_h=box_h,
    )
