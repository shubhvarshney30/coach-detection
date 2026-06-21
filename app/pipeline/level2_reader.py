"""
Level 2 orchestrator — OCR all coach-label tracks in a video.

Uses a lower frame threshold than counting, multi-frame OCR sampling,
and multi-signal type classification.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.coach_type import CoachTypeClassifier
from app.coach_type.blocklist import should_block_type_read
from app.config import settings
from app.pipeline.label_reader import LabelReader, OCRResult
from app.pipeline.track_state import BBox, TrackState
from app.pipeline.type_normaliser import CoachType, NormalisedLabel
from app.pipeline.video_loader import read_frame_at


@dataclass
class LabelReadResult:
    track_id: int
    raw_text: str
    coach_type: CoachType
    coach_code: Optional[str]
    confidence: float
    frame_index: int = 0
    inferred: bool = False
    inferred_from: List[str] | None = None

    def as_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "track_id": self.track_id,
            "raw_text": self.raw_text,
            "coach_type": self.coach_type.value,
            "coach_code": self.coach_code,
            "confidence": round(self.confidence, 4),
            "frame_index": self.frame_index,
        }
        if self.inferred:
            out["inferred"] = True
            out["inferred_from"] = self.inferred_from or []
        return out


def _top_bboxes(track: TrackState, n: int) -> List[BBox]:
    """Pick up to N highest-confidence bboxes on distinct frames."""
    if not track.bbox_history:
        return [track.best_bbox] if track.best_bbox else []

    ranked = sorted(track.bbox_history, key=lambda b: b.confidence, reverse=True)
    picks: List[BBox] = []
    seen_frames: set[int] = set()
    for bbox in ranked:
        if bbox.frame_idx in seen_frames:
            continue
        seen_frames.add(bbox.frame_idx)
        picks.append(bbox)
        if len(picks) >= n:
            break
    return picks


def _ocr_score(ocr: OCRResult, normalised: NormalisedLabel, blocked: bool) -> float:
    if blocked:
        return 0.0
    if normalised.coach_type != CoachType.UNKNOWN:
        return 2.0 + normalised.confidence
    if ocr.raw_text.strip():
        return 1.0 + ocr.confidence
    return ocr.confidence


class Level2LabelReader:
    """Run OCR on all coach-label tracks from Level 1 tracking output."""

    def __init__(
        self,
        label_reader: Optional[LabelReader] = None,
        normaliser: Optional[CoachTypeClassifier] = None,
        frame_samples: int | None = None,
    ):
        self.label_reader = label_reader or LabelReader()
        self.normaliser = normaliser or CoachTypeClassifier()
        self.frame_samples = frame_samples or settings.OCR_FRAME_SAMPLES

    def read_labels_from_tracks(
        self,
        video_path: str | Path,
        label_tracks: List[TrackState],
    ) -> List[LabelReadResult]:
        video_path = Path(video_path)
        results: List[LabelReadResult] = []
        frame_cache: Dict[int, Any] = {}

        for track in label_tracks:
            bboxes = _top_bboxes(track, self.frame_samples)
            if not bboxes:
                results.append(
                    LabelReadResult(
                        track_id=track.track_id,
                        raw_text="",
                        coach_type=CoachType.UNKNOWN,
                        coach_code=None,
                        confidence=0.0,
                        frame_index=track.last_frame,
                    )
                )
                continue

            best_ocr = OCRResult("", 0.0)
            best_normalised = NormalisedLabel(CoachType.UNKNOWN, None, 0.0)
            best_frame_idx = bboxes[0].frame_idx
            best_score = -1.0

            for bbox in bboxes:
                frame_idx = bbox.frame_idx
                if frame_idx not in frame_cache:
                    frame_cache[frame_idx] = read_frame_at(video_path, frame_idx)

                frame = frame_cache[frame_idx]
                if frame is None:
                    continue

                ocr = self.label_reader.read_from_frame(
                    frame, bbox.x1, bbox.y1, bbox.x2, bbox.y2
                )
                blocked = should_block_type_read(ocr.raw_text)
                if blocked:
                    normalised = NormalisedLabel(CoachType.UNKNOWN, None, 0.0)
                else:
                    normalised = self.normaliser.normalise(ocr.raw_text, ocr.confidence)

                score = _ocr_score(ocr, normalised, blocked)
                if score > best_score:
                    best_score = score
                    best_ocr = ocr
                    best_normalised = normalised
                    best_frame_idx = frame_idx

            results.append(
                LabelReadResult(
                    track_id=track.track_id,
                    raw_text=best_ocr.raw_text,
                    coach_type=best_normalised.coach_type,
                    coach_code=best_normalised.coach_code,
                    confidence=best_normalised.confidence,
                    frame_index=best_frame_idx,
                )
            )

        return results
