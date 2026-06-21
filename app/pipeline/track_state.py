"""
Track state machine for each detected object.

States:
    NEW       → first detection this frame
    ACTIVE    → seen for >= MIN_FRAMES, being tracked
    LOST      → not seen for <= LOST_THRESHOLD frames (ByteTrack buffer)
    REMOVED   → not seen for > REMOVE_THRESHOLD frames → finalised

One TrackState per unique ByteTrack ID.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class TrackStatus(str, Enum):
    NEW = "NEW"
    ACTIVE = "ACTIVE"
    LOST = "LOST"
    REMOVED = "REMOVED"


@dataclass
class BBox:
    x1: float
    y1: float
    x2: float
    y2: float
    frame_idx: int
    confidence: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2

    def as_tuple(self) -> Tuple[float, float, float, float]:
        return self.x1, self.y1, self.x2, self.y2


@dataclass
class TrackState:
    track_id: int
    class_id: int           # 0=coach, 1=coach-label
    first_frame: int
    last_frame: int = 0
    frames_seen: int = 0
    status: TrackStatus = TrackStatus.NEW
    bbox_history: List[BBox] = field(default_factory=list)
    best_bbox: Optional[BBox] = None   # highest-confidence bbox seen so far

    def update(self, bbox: BBox) -> None:
        self.last_frame = bbox.frame_idx
        self.frames_seen += 1
        self.bbox_history.append(bbox)
        if self.best_bbox is None or bbox.confidence > self.best_bbox.confidence:
            self.best_bbox = bbox
        if self.status == TrackStatus.NEW:
            self.status = TrackStatus.ACTIVE

    def mark_lost(self) -> None:
        if self.status == TrackStatus.ACTIVE:
            self.status = TrackStatus.LOST

    def mark_removed(self) -> None:
        self.status = TrackStatus.REMOVED

    def reactivate(self, bbox: BBox) -> None:
        self.status = TrackStatus.ACTIVE
        self.update(bbox)

    @property
    def duration_frames(self) -> int:
        return self.last_frame - self.first_frame + 1

    @property
    def avg_cx(self) -> float:
        if not self.bbox_history:
            return 0.0
        return sum(b.cx for b in self.bbox_history) / len(self.bbox_history)


class TrackStateManager:
    """
    Manages all track states across the video.
    Updated every frame by the tracker output.
    """

    CLASS_COACH = 0
    CLASS_LABEL = 1

    def __init__(self, min_frames: int = 15):
        self.min_frames = min_frames
        self._states: Dict[int, TrackState] = {}

    def update(
        self,
        track_id: int,
        class_id: int,
        frame_idx: int,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        confidence: float,
    ) -> TrackState:
        bbox = BBox(x1, y1, x2, y2, frame_idx, confidence)

        if track_id not in self._states:
            self._states[track_id] = TrackState(
                track_id=track_id,
                class_id=class_id,
                first_frame=frame_idx,
            )

        state = self._states[track_id]
        if state.status == TrackStatus.LOST:
            state.reactivate(bbox)
        else:
            state.update(bbox)

        return state

    def get_all(self) -> List[TrackState]:
        return list(self._states.values())

    def get_by_class(self, class_id: int) -> List[TrackState]:
        return [s for s in self._states.values() if s.class_id == class_id]

    def valid_tracks(self, class_id: Optional[int] = None) -> List[TrackState]:
        """Tracks seen for at least min_frames."""
        tracks = self._states.values()
        if class_id is not None:
            tracks = [t for t in tracks if t.class_id == class_id]
        return [t for t in tracks if t.frames_seen >= self.min_frames]

    def coach_label_tracks(self) -> List[TrackState]:
        return self.valid_tracks(class_id=self.CLASS_LABEL)

    def coach_body_tracks(self) -> List[TrackState]:
        return self.valid_tracks(class_id=self.CLASS_COACH)

    def label_tracks_for_ocr(self, min_frames: int = 5) -> List[TrackState]:
        """Label tracks for type OCR — lower frame threshold than counting."""
        tracks = [t for t in self._states.values() if t.class_id == self.CLASS_LABEL]
        return [t for t in tracks if t.frames_seen >= min_frames]

    def summary(self) -> Dict[str, int]:
        return {
            "total_track_ids": len(self._states),
            "valid_label_tracks": len(self.coach_label_tracks()),
            "valid_coach_tracks": len(self.coach_body_tracks()),
        }
