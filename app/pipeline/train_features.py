"""
Per-track motion and spatial features for multi-train segmentation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal

from app.config import settings
from app.pipeline.track_state import TrackState

Direction = Literal["left_to_right", "right_to_left", "stationary"]
Lane = Literal["left_platform", "right_platform", "unknown"]


@dataclass
class TrackMotionFeatures:
    track_id: int
    class_id: int
    first_frame: int
    last_frame: int
    avg_cx: float
    avg_cy: float
    velocity_x: float
    velocity_y: float
    direction: Direction
    lane: Lane
    speed_px_per_sec: float


def _linear_slope(xs: List[float], ys: List[float]) -> float:
    """Least-squares slope of y vs x."""
    n = len(xs)
    if n < 2:
        return 0.0
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den = sum((x - mean_x) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return num / den


def _classify_direction(velocity_x: float) -> Direction:
    thresh = settings.DIRECTION_VELOCITY_THRESH
    if velocity_x > thresh:
        return "left_to_right"
    if velocity_x < -thresh:
        return "right_to_left"
    return "stationary"


def _classify_lane(avg_cx: float, avg_cy: float, frame_width: int, frame_height: int) -> Lane:
    """Platform lane from vertical position (cy) — stable for between-platform cameras."""
    if frame_height <= 0:
        return "unknown"
    split_y = frame_height * settings.PLATFORM_SPLIT_Y
    return "left_platform" if avg_cy < split_y else "right_platform"


class TrainFeatureExtractor:
    """Build motion features from track bbox histories."""

    def __init__(
        self,
        min_label_frames: int | None = None,
        min_body_frames: int | None = None,
    ):
        self.min_label_frames = min_label_frames or settings.MIN_TRACK_FRAMES
        self.min_body_frames = min_body_frames or settings.MIN_TRACK_FRAMES_BODY

    def extract(
        self,
        tracks: List[TrackState],
        frame_width: int,
        fps: float,
        frame_height: int = 720,
    ) -> List[TrackMotionFeatures]:
        features: List[TrackMotionFeatures] = []
        for track in tracks:
            min_frames = (
                self.min_label_frames
                if track.class_id == settings.CLASS_COACH_LABEL
                else self.min_body_frames
            )
            if track.frames_seen < min_frames or not track.bbox_history:
                continue

            frames = [float(b.frame_idx) for b in track.bbox_history]
            cx_vals = [b.cx for b in track.bbox_history]
            cy_vals = [b.cy for b in track.bbox_history]

            velocity_x = _linear_slope(frames, cx_vals)
            velocity_y = _linear_slope(frames, cy_vals)
            avg_cx = sum(cx_vals) / len(cx_vals)
            avg_cy = sum(cy_vals) / len(cy_vals)
            direction = _classify_direction(velocity_x)
            lane = _classify_lane(avg_cx, avg_cy, frame_width, frame_height)
            speed_px_per_sec = abs(velocity_x) * fps

            features.append(
                TrackMotionFeatures(
                    track_id=track.track_id,
                    class_id=track.class_id,
                    first_frame=track.first_frame,
                    last_frame=track.last_frame,
                    avg_cx=avg_cx,
                    avg_cy=avg_cy,
                    velocity_x=velocity_x,
                    velocity_y=velocity_y,
                    direction=direction,
                    lane=lane,
                    speed_px_per_sec=speed_px_per_sec,
                )
            )
        return features

    def is_moving(self, feature: TrackMotionFeatures) -> bool:
        return abs(feature.velocity_x) >= settings.STATIONARY_VELOCITY_THRESH
