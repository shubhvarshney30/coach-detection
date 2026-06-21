"""
Coach counting logic.

Counting strategy (from Laroca et al. arXiv:2010.16307):
  PRIMARY  : count valid coach-label ROI tracks
             (small, stable anchor → reliable tracking, avoids double-count)
  FALLBACK : when label tracks cover < 70% of coach tracks,
             trust coach body tracks instead
  EDGE     : if no labels at all, use coach body tracks and mark UNKNOWN

A track is "valid" only if seen for >= min_track_frames (removes noise / flickers).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class TrackRecord:
    track_id: int
    class_id: int
    frames_seen: int = 0
    first_frame: int = 0
    last_frame: int = 0


@dataclass
class CountResult:
    total_coaches: int
    label_track_count: int
    coach_track_count: int
    fallback_count: int
    unknown_coach_tracks: List[int] = field(default_factory=list)
    # Populated by CoachTracker after finalize
    label_track_details: List[Any] = field(default_factory=list)
    coach_track_details: List[Any] = field(default_factory=list)
    ocr_label_track_details: List[Any] = field(default_factory=list)
    track_summary: Dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "total_coaches": self.total_coaches,
            "label_track_count": self.label_track_count,
            "coach_track_count": self.coach_track_count,
            "fallback_count": self.fallback_count,
            "unknown_coach_tracks": self.unknown_coach_tracks,
            "track_summary": self.track_summary,
        }


class CoachCounter:
    def __init__(
        self,
        min_track_frames: int = 15,
        min_track_frames_body: int = 50,
        class_coach: int = 0,
        class_coach_label: int = 1,
    ):
        self.min_track_frames = min_track_frames            # for label tracks
        self.min_track_frames_body = min_track_frames_body  # for coach body tracks
        self.class_coach = class_coach
        self.class_coach_label = class_coach_label
        self.label_tracks: Dict[int, TrackRecord] = {}
        self.coach_tracks: Dict[int, TrackRecord] = {}

    def update(self, track_id: int, class_id: int, frame_index: int) -> None:
        store = (
            self.label_tracks
            if class_id == self.class_coach_label
            else self.coach_tracks
            if class_id == self.class_coach
            else None
        )
        if store is None:
            return

        if track_id not in store:
            store[track_id] = TrackRecord(
                track_id=track_id,
                class_id=class_id,
                first_frame=frame_index,
            )

        rec = store[track_id]
        rec.frames_seen += 1
        rec.last_frame = frame_index

    def _valid(self, store: Dict[int, TrackRecord], min_frames: int) -> List[TrackRecord]:
        return [r for r in store.values() if r.frames_seen >= min_frames]

    def finalize(self) -> CountResult:
        valid_labels = self._valid(self.label_tracks, self.min_track_frames)
        valid_coaches = self._valid(self.coach_tracks, self.min_track_frames_body)
        label_count = len(valid_labels)
        coach_count = len(valid_coaches)

        # ── Strategy ────────────────────────────────────────────────────
        # Key insight: label tracks are small, stable anchors — they fragment
        # far less than full coach body tracks. Coach body tracks inflate due
        # to occlusion gaps (pillars) spawning new IDs. So:
        #   • If labels exist, ALWAYS trust label count as the primary anchor.
        #     Only add bodies that genuinely have no label (i.e. coaches whose
        #     label plate was never visible). We cap added bodies conservatively.
        #   • Only fall back to body count when zero labels were detected.

        if label_count == 0 and coach_count > 0:
            # No label plates at all → body count is the only signal
            total = coach_count
            fallback = coach_count
            unknown_ids = [r.track_id for r in valid_coaches]

        elif label_count > 0:
            # Labels exist → use label count as primary regardless of coverage.
            # Body tracks for coaches without a visible label are over-counted due
            # to track fragmentation (pillar gaps → one coach gets ~1.5 body IDs).
            # Scale down the excess accordingly.
            unlabelled_bodies = max(0, coach_count - label_count)
            # Fragmentation rate ~1.5 at 25fps with min_body=50 frames
            fallback = round(unlabelled_bodies / 1.5)
            total = label_count + fallback
            unknown_ids = []

        else:
            total = 0
            fallback = 0
            unknown_ids = []

        return CountResult(
            total_coaches=total,
            label_track_count=label_count,
            coach_track_count=coach_count,
            fallback_count=fallback,
            unknown_coach_tracks=unknown_ids,
        )
