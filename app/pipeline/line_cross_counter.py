"""
Virtual line-crossing counter for coach bodies.

Counts each time a coach centroid crosses a vertical line in the frame.
Uses GLOBAL temporal debounce so ByteTrack ID fragmentation does not
inflate the count (multiple track IDs for one physical coach).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from app.config import settings


@dataclass
class LineCrossResult:
    crossings: int
    line_x: float
    debounce_frames: int


@dataclass
class LineCrossCounter:
    frame_width: int
    fps: float
    line_x_ratio: float = settings.LINE_CROSS_X
    debounce_sec: float = settings.LINE_CROSS_DEBOUNCE_SEC
    class_coach: int = settings.CLASS_COACH
    min_track_frames: int = settings.LINE_CROSS_MIN_TRACK_FRAMES
    # When True, debounce is global across all track IDs (recommended).
    global_debounce: bool = True
    # Optional set of track IDs to ignore (e.g. filtered locomotives).
    ignore_track_ids: Optional[Set[int]] = None

    line_x: float = field(init=False)
    debounce_frames: int = field(init=False)
    _last_cx: Dict[int, float] = field(default_factory=dict, init=False)
    _frames_seen: Dict[int, int] = field(default_factory=dict, init=False)
    _last_cross_frame: Dict[int, int] = field(default_factory=dict, init=False)
    _last_global_cross_frame: int = field(default=-10_000, init=False)
    _crossings: int = field(default=0, init=False)
    _seen_tracks: set[int] = field(default_factory=set, init=False)

    def __post_init__(self) -> None:
        self.line_x = self.frame_width * self.line_x_ratio
        self.debounce_frames = max(1, int(self.fps * self.debounce_sec))
        if self.ignore_track_ids is None:
            self.ignore_track_ids = set()

    def update_frame(
        self,
        frame_idx: int,
        detections: List[dict],
    ) -> None:
        """Process one frame of detections (dicts with track_id, class_id, x1..y2)."""
        for det in detections:
            tid = det.get("track_id")
            if tid is None or det.get("class_id") != self.class_coach:
                continue
            if tid in self.ignore_track_ids:
                continue

            cx = (det["x1"] + det["x2"]) / 2.0
            prev_cx = self._last_cx.get(tid)
            self._frames_seen[tid] = self._frames_seen.get(tid, 0) + 1

            if prev_cx is not None:
                crossed = (prev_cx < self.line_x <= cx) or (prev_cx > self.line_x >= cx)
                mature = self._frames_seen[tid] >= self.min_track_frames
                if crossed and mature and self._accept_crossing(tid, frame_idx):
                    self._crossings += 1
                    self._last_cross_frame[tid] = frame_idx
                    self._last_global_cross_frame = frame_idx

            self._last_cx[tid] = cx
            self._seen_tracks.add(tid)

    def _accept_crossing(self, tid: int, frame_idx: int) -> bool:
        if self.global_debounce:
            return frame_idx - self._last_global_cross_frame >= self.debounce_frames

        last_cross = self._last_cross_frame.get(tid, -self.debounce_frames * 2)
        return frame_idx - last_cross >= self.debounce_frames

    def finalize(self) -> LineCrossResult:
        return LineCrossResult(
            crossings=self._crossings,
            line_x=self.line_x,
            debounce_frames=self.debounce_frames,
        )

    @property
    def count(self) -> int:
        return self._crossings
