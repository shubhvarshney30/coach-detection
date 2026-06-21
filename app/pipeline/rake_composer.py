"""
Build a full rake composition aligned to total_coaches.

Merges label OCR reads with coach body tracks, applies sequence + template
inference, and guarantees len(composition) == total_coaches.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from app.pipeline.counter import CountResult
from app.pipeline.level2_reader import LabelReadResult
from app.pipeline.rake_templates import TemplateAligner
from app.pipeline.sequence_infer import (
    CompositionEntry,
    SequenceInferrer,
    type_counts_from_composition,
)
from app.pipeline.track_state import TrackState
from app.pipeline.type_normaliser import CoachType

# Max frame gap to treat two body tracks as the same physical coach
_BODY_DEDUP_FRAMES = 80
# Frame tolerance when pairing label plate to coach body
_PAIR_FRAME_TOLERANCE = 40


@dataclass
class _CoachSlot:
    frame_index: int
    label_track_id: Optional[int]
    body_track_id: Optional[int]
    read: LabelReadResult
    source: str = "ocr"


class RakeComposer:
    """Produce ordered N-coach composition matching Level-1 total_coaches."""

    def __init__(
        self,
        inferrer: SequenceInferrer | None = None,
        template_aligner: TemplateAligner | None = None,
    ):
        self.inferrer = inferrer or SequenceInferrer()
        self.template_aligner = template_aligner or TemplateAligner()

    def compose(
        self,
        count_result: CountResult,
        label_reads: List[LabelReadResult],
    ) -> Tuple[List[LabelReadResult], List[CompositionEntry], Dict[str, Any]]:
        enriched_reads, _ = self.inferrer.infer(label_reads)
        reads_by_tid = {r.track_id: r for r in enriched_reads}

        label_tracks: List[TrackState] = list(count_result.label_track_details or [])
        body_tracks: List[TrackState] = list(count_result.coach_track_details or [])

        if label_tracks:
            slots = self._build_slots_from_tracks(label_tracks, body_tracks, reads_by_tid)
        else:
            slots = self._build_slots_from_reads_only(enriched_reads)

        slots = sorted(slots, key=lambda s: s.frame_index)
        slots = self._resize_slots(slots, count_result.total_coaches)

        composition = self._slots_to_composition(slots)
        template_filled = self.template_aligner.apply(composition)

        # Re-number positions
        for i, entry in enumerate(composition, start=1):
            entry.position = i

        metrics = self._compute_metrics(composition, count_result.total_coaches, template_filled)
        return enriched_reads, composition, metrics

    def _build_slots_from_tracks(
        self,
        label_tracks: List[TrackState],
        body_tracks: List[TrackState],
        reads_by_tid: Dict[int, LabelReadResult],
    ) -> List[_CoachSlot]:
        label_tracks = sorted(label_tracks, key=lambda t: t.first_frame)
        used_bodies: set[int] = set()
        slots: List[_CoachSlot] = []

        for lt in label_tracks:
            read = reads_by_tid.get(lt.track_id)
            if read is None:
                read = LabelReadResult(
                    track_id=lt.track_id,
                    raw_text="",
                    coach_type=CoachType.UNKNOWN,
                    coach_code=None,
                    confidence=0.0,
                    frame_index=lt.first_frame,
                )
            body = self._find_paired_body(lt, body_tracks, used_bodies)
            if body is not None:
                used_bodies.add(body.track_id)
            slots.append(
                _CoachSlot(
                    frame_index=lt.first_frame,
                    label_track_id=lt.track_id,
                    body_track_id=body.track_id if body else None,
                    read=read,
                    source="gap_infer" if read.inferred else "ocr",
                )
            )

        unpaired = [b for b in body_tracks if b.track_id not in used_bodies]
        fallback_bodies = self._dedupe_body_tracks(unpaired)
        fallback_bodies = sorted(fallback_bodies, key=lambda t: t.first_frame)

        for body in fallback_bodies:
            slots.append(
                _CoachSlot(
                    frame_index=body.first_frame,
                    label_track_id=None,
                    body_track_id=body.track_id,
                    read=LabelReadResult(
                        track_id=body.track_id,
                        raw_text="",
                        coach_type=CoachType.UNKNOWN,
                        coach_code=None,
                        confidence=0.0,
                        frame_index=body.first_frame,
                    ),
                    source="body_fallback",
                )
            )

        return slots

    def _build_slots_from_reads_only(
        self,
        enriched_reads: List[LabelReadResult],
    ) -> List[_CoachSlot]:
        """Fallback when track details are unavailable (unit tests)."""
        sorted_reads = sorted(enriched_reads, key=lambda r: r.frame_index)
        slots: List[_CoachSlot] = []
        last_code: Optional[str] = None
        last_frame = -9999

        for read in sorted_reads:
            if (
                read.coach_code
                and read.coach_code == last_code
                and read.frame_index - last_frame < 60
            ):
                continue
            if (
                not read.coach_code
                and read.coach_type == CoachType.UNKNOWN
                and not read.inferred
                and read.frame_index - last_frame < 25
            ):
                continue
            slots.append(
                _CoachSlot(
                    frame_index=read.frame_index,
                    label_track_id=read.track_id,
                    body_track_id=None,
                    read=read,
                    source="gap_infer" if read.inferred else "ocr",
                )
            )
            last_code = read.coach_code
            last_frame = read.frame_index
        return slots

    def _find_paired_body(
        self,
        label: TrackState,
        bodies: List[TrackState],
        used: set[int],
    ) -> Optional[TrackState]:
        best: Optional[TrackState] = None
        best_score = float("inf")
        for body in bodies:
            if body.track_id in used:
                continue
            overlap_end = min(label.last_frame, body.last_frame)
            overlap_start = max(label.first_frame, body.first_frame)
            if overlap_end < overlap_start - _PAIR_FRAME_TOLERANCE:
                continue
            cx_dist = abs(label.avg_cx - body.avg_cx)
            frame_penalty = max(0, overlap_start - overlap_end) * 2
            score = cx_dist + frame_penalty
            if score < best_score:
                best_score = score
                best = body
        return best

    def _dedupe_body_tracks(self, bodies: List[TrackState]) -> List[TrackState]:
        if not bodies:
            return []
        sorted_bodies = sorted(bodies, key=lambda t: t.first_frame)
        clusters: List[List[TrackState]] = []
        for body in sorted_bodies:
            if not clusters or body.first_frame - clusters[-1][0].first_frame > _BODY_DEDUP_FRAMES:
                clusters.append([body])
            else:
                clusters[-1].append(body)
        return [max(cluster, key=lambda t: t.frames_seen) for cluster in clusters]

    def _resize_slots(self, slots: List[_CoachSlot], target: int) -> List[_CoachSlot]:
        if target <= 0:
            return []

        slots = sorted(slots, key=lambda s: s.frame_index)

        if len(slots) > target:
            # Drop lowest-value slots: body_fallback unknowns first, then duplicate unknowns
            def drop_priority(s: _CoachSlot) -> Tuple[int, float]:
                if s.source == "body_fallback":
                    return (0, s.frame_index)
                if s.read.coach_type == CoachType.UNKNOWN and not s.read.inferred:
                    return (1, s.frame_index)
                return (2, -s.read.confidence)

            while len(slots) > target:
                slots.sort(key=drop_priority)
                slots.pop(0)
            slots.sort(key=lambda s: s.frame_index)

        while len(slots) < target:
            # Pad with unknown slots at largest temporal gap (or end)
            if len(slots) == 0:
                insert_frame = 0
            elif len(slots) == 1:
                insert_frame = slots[0].frame_index + 30
            else:
                max_gap = 0
                insert_frame = slots[-1].frame_index + 30
                for i in range(len(slots) - 1):
                    gap = slots[i + 1].frame_index - slots[i].frame_index
                    if gap > max_gap:
                        max_gap = gap
                        insert_frame = slots[i].frame_index + gap // 2

            pad_read = LabelReadResult(
                track_id=-1,
                raw_text="",
                coach_type=CoachType.UNKNOWN,
                coach_code=None,
                confidence=0.0,
                frame_index=insert_frame,
            )
            slots.append(
                _CoachSlot(
                    frame_index=insert_frame,
                    label_track_id=None,
                    body_track_id=None,
                    read=pad_read,
                    source="unknown",
                )
            )
            slots.sort(key=lambda s: s.frame_index)

        return slots[:target]

    def _slots_to_composition(self, slots: List[_CoachSlot]) -> List[CompositionEntry]:
        composition: List[CompositionEntry] = []
        for slot in sorted(slots, key=lambda s: s.frame_index):
            read = slot.read
            source = slot.source
            if read.inferred and source == "ocr":
                source = "gap_infer"
            composition.append(
                CompositionEntry(
                    position=len(composition) + 1,
                    track_id=read.track_id,
                    coach_code=read.coach_code,
                    coach_type=read.coach_type.value,
                    confidence=read.confidence,
                    frame_index=slot.frame_index,
                    inferred=read.inferred,
                    inferred_from=list(read.inferred_from or []),
                    source=source,
                )
            )
        return composition

    def _compute_metrics(
        self,
        composition: List[CompositionEntry],
        total_coaches: int,
        template_filled: int,
    ) -> Dict[str, Any]:
        known = sum(1 for c in composition if c.coach_type != CoachType.UNKNOWN.value)
        inferred = sum(1 for c in composition if c.inferred)
        type_counts = type_counts_from_composition(composition)
        type_sum = sum(type_counts.values())

        return {
            "composition_coach_count": len(composition),
            "composition_known_count": known,
            "composition_coverage": round(known / total_coaches, 4) if total_coaches else 0.0,
            "inferred_count": inferred,
            "template_filled_count": template_filled,
            "type_counts_sum": type_sum,
            "counts_match_total": type_sum == len(composition) == total_coaches,
        }
