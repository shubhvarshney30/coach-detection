"""
Level 3 — sequence inference for coach-label reads.

When OCR reads S1 then S3 with unknown tracks between them, infer S2 (sleeper).
Builds an ordered composition aligned to train passage order (frame_index).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from app.coach_type.voting import _code_to_type
from app.pipeline.level2_reader import LabelReadResult
from app.pipeline.type_normaliser import CoachType

# Prefix + numeric suffix (S1, B3, A2, H1, …)
_NUMBERED_CODE = re.compile(r"^([SBAH])(\d+)$", re.I)

# Frames within which duplicate reads of the same plate are treated as one coach
_DEDUP_FRAME_WINDOW = 60
# Close unknown tracks without a code are likely duplicate detections
_UNKNOWN_DEDUP_WINDOW = 25

_INFERENCE_CONFIDENCE = 0.75


@dataclass
class ParsedCode:
    prefix: str
    number: int
    full: str


@dataclass
class CompositionEntry:
    """One coach slot in rake order."""

    position: int
    track_id: Optional[int]
    coach_code: Optional[str]
    coach_type: str
    confidence: float
    frame_index: int
    inferred: bool = False
    inferred_from: List[str] = field(default_factory=list)
    source: str = "ocr"  # ocr | gap_infer | template | body_fallback | unknown

    def as_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "position": self.position,
            "track_id": self.track_id,
            "coach_code": self.coach_code,
            "coach_type": self.coach_type,
            "confidence": round(self.confidence, 4),
            "frame_index": self.frame_index,
            "source": self.source,
        }
        if self.inferred:
            out["inferred"] = True
            out["inferred_from"] = self.inferred_from
        return out


def parse_numbered_code(code: Optional[str]) -> Optional[ParsedCode]:
    if not code:
        return None
    normalized = code.upper().strip()
    match = _NUMBERED_CODE.match(normalized)
    if not match:
        return None
    prefix = match.group(1).upper()
    number = int(match.group(2))
    return ParsedCode(prefix=prefix, number=number, full=f"{prefix}{number}")


def _coach_type_for_code(code: str) -> CoachType:
    mapped = _code_to_type(code.upper())
    return mapped if mapped is not None else CoachType.UNKNOWN


class SequenceInferrer:
    """Fill gaps in numbered coach-code sequences and build ordered composition."""

    def infer(self, label_reads: List[LabelReadResult]) -> Tuple[List[LabelReadResult], List[CompositionEntry]]:
        if not label_reads:
            return [], []

        working = [self._copy_read(r) for r in label_reads]
        sorted_reads = sorted(working, key=lambda r: r.frame_index)

        anchors = [r for r in sorted_reads if parse_numbered_code(r.coach_code) is not None]
        self._fill_gaps_between_anchors(sorted_reads, anchors)

        composition = self._build_composition(sorted_reads)
        return sorted_reads, composition

    def _copy_read(self, read: LabelReadResult) -> LabelReadResult:
        return LabelReadResult(
            track_id=read.track_id,
            raw_text=read.raw_text,
            coach_type=read.coach_type,
            coach_code=read.coach_code,
            confidence=read.confidence,
            frame_index=read.frame_index,
            inferred=getattr(read, "inferred", False),
            inferred_from=list(getattr(read, "inferred_from", []) or []),
        )

    def _fill_gaps_between_anchors(
        self,
        sorted_reads: List[LabelReadResult],
        anchors: List[LabelReadResult],
    ) -> None:
        for i in range(len(anchors) - 1):
            left = anchors[i]
            right = anchors[i + 1]
            left_parsed = parse_numbered_code(left.coach_code)
            right_parsed = parse_numbered_code(right.coach_code)
            if left_parsed is None or right_parsed is None:
                continue
            if left_parsed.prefix != right_parsed.prefix:
                continue
            if right_parsed.number <= left_parsed.number:
                continue

            gap_size = right_parsed.number - left_parsed.number - 1
            if gap_size <= 0:
                continue

            unknowns = [
                r
                for r in sorted_reads
                if r.coach_type == CoachType.UNKNOWN
                and not r.inferred
                and left.frame_index < r.frame_index < right.frame_index
            ]
            if len(unknowns) != gap_size:
                continue

            inferred_from = [left_parsed.full, right_parsed.full]
            for offset, unknown in enumerate(unknowns, start=1):
                inferred_num = left_parsed.number + offset
                inferred_code = f"{left_parsed.prefix}{inferred_num}"
                coach_type = _coach_type_for_code(inferred_code)
                unknown.coach_code = inferred_code
                unknown.coach_type = coach_type
                unknown.confidence = _INFERENCE_CONFIDENCE
                unknown.inferred = True
                unknown.inferred_from = inferred_from
                unknown.raw_text = unknown.raw_text or f"[inferred:{inferred_code}]"

        self._fill_cross_boundary_gaps(sorted_reads, anchors)

    def _fill_cross_boundary_gaps(
        self,
        sorted_reads: List[LabelReadResult],
        anchors: List[LabelReadResult],
    ) -> None:
        """Infer e.g. S12 when S11 is followed by B1 with one unknown between."""
        prefix_max: Dict[str, int] = {"S": 12, "B": 6, "A": 4, "H": 2}

        for i in range(len(anchors) - 1):
            left = anchors[i]
            right = anchors[i + 1]
            left_parsed = parse_numbered_code(left.coach_code)
            right_parsed = parse_numbered_code(right.coach_code)
            if left_parsed is None or right_parsed is None:
                continue
            if left_parsed.prefix == right_parsed.prefix:
                continue

            unknowns = [
                r
                for r in sorted_reads
                if r.coach_type == CoachType.UNKNOWN
                and not r.inferred
                and left.frame_index < r.frame_index < right.frame_index
            ]
            if len(unknowns) != 1:
                continue

            next_num = left_parsed.number + 1
            max_num = prefix_max.get(left_parsed.prefix, 99)
            if next_num > max_num:
                continue

            inferred_code = f"{left_parsed.prefix}{next_num}"
            coach_type = _coach_type_for_code(inferred_code)
            unknown = unknowns[0]
            unknown.coach_code = inferred_code
            unknown.coach_type = coach_type
            unknown.confidence = _INFERENCE_CONFIDENCE * 0.95
            unknown.inferred = True
            unknown.inferred_from = [left_parsed.full, right_parsed.full]
            unknown.raw_text = unknown.raw_text or f"[inferred:{inferred_code}]"

    def _build_composition(self, sorted_reads: List[LabelReadResult]) -> List[CompositionEntry]:
        composition: List[CompositionEntry] = []
        last_kept_frame = -9999
        last_kept_code: Optional[str] = None

        for read in sorted_reads:
            code = read.coach_code
            if code and code == last_kept_code and read.frame_index - last_kept_frame < _DEDUP_FRAME_WINDOW:
                continue
            if (
                not code
                and read.coach_type == CoachType.UNKNOWN
                and not read.inferred
                and read.frame_index - last_kept_frame < _UNKNOWN_DEDUP_WINDOW
            ):
                continue

            composition.append(
                CompositionEntry(
                    position=len(composition) + 1,
                    track_id=read.track_id,
                    coach_code=read.coach_code,
                    coach_type=read.coach_type.value,
                    confidence=read.confidence,
                    frame_index=read.frame_index,
                    inferred=read.inferred,
                    inferred_from=list(read.inferred_from or []),
                    source="gap_infer" if read.inferred else "ocr",
                )
            )
            last_kept_frame = read.frame_index
            last_kept_code = code

        return composition


def type_counts_from_composition(composition: List[CompositionEntry]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for entry in composition:
        counts[entry.coach_type] = counts.get(entry.coach_type, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
