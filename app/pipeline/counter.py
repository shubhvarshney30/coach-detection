"""
Coach counting logic.

Counting strategy:
  PRIMARY  : line-crossing (via ensemble COUNT_PRIMARY=line_cross)
  SECONDARY: deduped coach body tracks
  TERTIARY : label tracks (only when not inflated by unpaired-body fallback)
  DEDUP    : geometric merge of fragmented coach body tracks
  LOCO     : optional heuristic engine exclusion when COUNT_INCLUDES_ENGINE=False
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from app.config import settings
from app.pipeline.count_ensemble import ensemble_count
from app.pipeline.loco_filter import filter_body_tracks
from app.pipeline.track_deduper import dedupe_body_tracks
from app.pipeline.track_state import TrackState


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
    deduped_body_count: int = 0
    line_cross_count: int = 0
    count_confidence: str = "high"
    count_methods: Dict[str, int] = field(default_factory=dict)
    loco_filtered_ids: List[int] = field(default_factory=list)
    label_track_details: List[Any] = field(default_factory=list)
    coach_track_details: List[Any] = field(default_factory=list)
    ocr_label_track_details: List[Any] = field(default_factory=list)
    track_summary: Dict[str, int] = field(default_factory=dict)
    all_track_states: List[Any] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "total_coaches": self.total_coaches,
            "label_track_count": self.label_track_count,
            "coach_track_count": self.coach_track_count,
            "fallback_count": self.fallback_count,
            "unknown_coach_tracks": self.unknown_coach_tracks,
            "deduped_body_count": self.deduped_body_count,
            "line_cross_count": self.line_cross_count,
            "count_confidence": self.count_confidence,
            "count_methods": self.count_methods,
            "loco_filtered_ids": self.loco_filtered_ids,
            "track_summary": self.track_summary,
            "count_includes_engine": settings.COUNT_INCLUDES_ENGINE,
        }


class CoachCounter:
    def __init__(
        self,
        min_track_frames: int = 15,
        min_track_frames_body: int = 50,
        class_coach: int = 0,
        class_coach_label: int = 1,
    ):
        self.min_track_frames = min_track_frames
        self.min_track_frames_body = min_track_frames_body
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

    @staticmethod
    def _nearest_body(
        label: TrackState,
        bodies: List[TrackState],
        used: Set[int],
    ) -> Optional[TrackState]:
        best: Optional[TrackState] = None
        best_dist = float("inf")
        for body in bodies:
            if body.track_id in used:
                continue
            overlap_end = min(label.last_frame, body.last_frame)
            overlap_start = max(label.first_frame, body.first_frame)
            if overlap_end < overlap_start - 40:
                continue
            dist = abs(label.avg_cx - body.avg_cx)
            if dist < best_dist:
                best_dist = dist
                best = body
        return best

    def _compute_primary(
        self,
        label_states: List[TrackState],
        deduped_bodies: List[TrackState],
    ) -> tuple[int, int, List[int]]:
        """
        Label-primary signal for the ensemble.

        When labels are sparse (<70% of bodies), do NOT add all unpaired bodies
        (that was the main over-count path). Cap fallback to a small fraction.
        """
        label_count = len(label_states)
        deduped_count = len(deduped_bodies)

        if label_count == 0 and deduped_count > 0:
            return deduped_count, deduped_count, [b.track_id for b in deduped_bodies]

        if label_count == 0:
            return 0, 0, []

        # Strong label coverage → trust labels alone
        if label_count >= deduped_count * 0.70:
            return label_count, 0, []

        used_bodies: Set[int] = set()
        for label in label_states:
            body = self._nearest_body(label, deduped_bodies, used_bodies)
            if body is not None:
                used_bodies.add(body.track_id)

        unpaired = max(0, deduped_count - len(used_bodies))
        # Cap: at most 30% of label count as unpaired fallback (prevents 11+23=34)
        max_fallback = max(1, int(round(label_count * 0.30))) if unpaired else 0
        fallback = min(unpaired, max_fallback)
        return label_count + fallback, fallback, []

    def _compute_count(
        self,
        valid_labels: List[TrackRecord],
        valid_coaches: List[TrackRecord],
        body_states: Optional[List[TrackState]] = None,
        label_states: Optional[List[TrackState]] = None,
        line_cross_count: Optional[int] = None,
    ) -> CountResult:
        label_count = len(valid_labels)
        coach_count = len(valid_coaches)
        loco_ids: Set[int] = set()

        if body_states is not None:
            filtered_bodies, loco_ids = filter_body_tracks(
                body_states, labels=label_states
            )
            deduped_bodies = dedupe_body_tracks(filtered_bodies)
            deduped_count = len(deduped_bodies)
            # If loco was filtered and GT policy excludes engine, also reduce line-cross
            if loco_ids and line_cross_count is not None and line_cross_count > 0:
                if not settings.COUNT_INCLUDES_ENGINE:
                    line_cross_count = max(0, line_cross_count - len(loco_ids))
        else:
            deduped_bodies = []
            deduped_count = coach_count

        if label_states is not None:
            primary, fallback, unknown_ids = self._compute_primary(
                label_states, deduped_bodies
            )
        elif label_count == 0 and coach_count > 0:
            primary, fallback, unknown_ids = coach_count, coach_count, []
        elif label_count > 0:
            if label_count >= deduped_count * 0.70:
                primary, fallback, unknown_ids = label_count, 0, []
            else:
                unpaired = max(0, deduped_count - label_count)
                max_fallback = max(1, int(round(label_count * 0.30))) if unpaired else 0
                fallback = min(unpaired, max_fallback)
                primary, unknown_ids = label_count + fallback, []
        else:
            primary, fallback, unknown_ids = 0, 0, []

        if body_states is not None or label_states is not None:
            total, confidence, methods = ensemble_count(
                label_primary=primary,
                deduped_body=deduped_count,
                line_cross=line_cross_count,
            )
        else:
            total = primary
            confidence = "medium"
            methods = {
                "label_primary": primary,
                "deduped_body": deduped_count,
            }
            if line_cross_count is not None:
                methods["line_cross"] = line_cross_count

        return CountResult(
            total_coaches=total,
            label_track_count=label_count,
            coach_track_count=coach_count,
            fallback_count=fallback,
            unknown_coach_tracks=unknown_ids,
            deduped_body_count=deduped_count,
            line_cross_count=line_cross_count or 0,
            count_confidence=confidence,
            count_methods=methods,
            loco_filtered_ids=sorted(loco_ids),
        )

    def finalize(
        self,
        body_track_states: Optional[List[TrackState]] = None,
        label_track_states: Optional[List[TrackState]] = None,
        line_cross_count: Optional[int] = None,
    ) -> CountResult:
        valid_labels = self._valid(self.label_tracks, self.min_track_frames)
        valid_coaches = self._valid(self.coach_tracks, self.min_track_frames_body)
        return self._compute_count(
            valid_labels,
            valid_coaches,
            body_states=body_track_states,
            label_states=label_track_states,
            line_cross_count=line_cross_count,
        )

    def finalize_for_tracks(
        self,
        label_track_ids: set[int],
        body_track_ids: set[int],
        body_track_states: Optional[List[TrackState]] = None,
        label_track_states: Optional[List[TrackState]] = None,
        line_cross_count: Optional[int] = None,
    ) -> CountResult:
        """Count only tracks belonging to one train passage."""
        valid_labels = [
            r
            for r in self._valid(self.label_tracks, self.min_track_frames)
            if r.track_id in label_track_ids
        ]
        valid_coaches = [
            r
            for r in self._valid(self.coach_tracks, self.min_track_frames_body)
            if r.track_id in body_track_ids
        ]
        if body_track_states is not None:
            body_track_states = [
                b for b in body_track_states if b.track_id in body_track_ids
            ]
        if label_track_states is not None:
            label_track_states = [
                l for l in label_track_states if l.track_id in label_track_ids
            ]
        return self._compute_count(
            valid_labels,
            valid_coaches,
            body_states=body_track_states,
            label_states=label_track_states,
            line_cross_count=line_cross_count,
        )
