"""
Full pipeline orchestrator (Level 1 count + Level 2/3 type detection).

Level 1:
  1. Load video metadata
  2. YOLO + ByteTrack (detection + tracking)
  3. Count (label-primary, coach-fallback)

Level 2/3:
  4. OCR coach-label crops per track
  5. Aggregate per-type counts
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

from app.config import settings
from app.pipeline.counter import CountResult
from app.pipeline.level2_reader import Level2LabelReader
from app.pipeline.level3_aggregator import TypeAggregator, TypeResult
from app.pipeline.tracker import CoachTracker
from app.pipeline.video_loader import VideoMetadata, get_video_metadata


@dataclass
class PipelineResult:
    job_id: str
    video_path: str
    status: str                         # COMPLETED | FAILED
    total_coaches: int = 0
    label_track_count: int = 0
    coach_track_count: int = 0
    fallback_count: int = 0
    unknown_coach_tracks: list = field(default_factory=list)
    track_summary: Dict[str, int] = field(default_factory=dict)
    video_metadata: Dict[str, Any] = field(default_factory=dict)
    processing_time_seconds: float = 0.0
    error_message: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TypePipelineResult:
    job_id: str
    video_path: str
    status: str
    total_coaches: int = 0
    label_track_count: int = 0
    coach_track_count: int = 0
    fallback_count: int = 0
    type_counts: Dict[str, int] = field(default_factory=dict)
    composition: list = field(default_factory=list)
    composition_coach_count: int = 0
    composition_known_count: int = 0
    composition_coverage: float = 0.0
    inferred_count: int = 0
    template_filled_count: int = 0
    counts_match_total: bool = False
    label_reads: list = field(default_factory=list)
    unknown_coach_tracks: list = field(default_factory=list)
    track_summary: Dict[str, int] = field(default_factory=dict)
    video_metadata: Dict[str, Any] = field(default_factory=dict)
    processing_time_seconds: float = 0.0
    error_message: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _meta_dict(meta: VideoMetadata) -> Dict[str, Any]:
    return {
        "filename": meta.path,
        "fps": meta.fps,
        "width": meta.width,
        "height": meta.height,
        "total_frames": meta.total_frames,
        "duration_seconds": round(meta.duration_seconds, 2),
    }


def run_level1_pipeline(
    job_id: str,
    video_path: str | Path,
    model_path: Optional[str] = None,
    min_track_frames: int = settings.MIN_TRACK_FRAMES,
    save_debug_video: bool = False,
    debug_output_dir: Optional[str] = None,
) -> PipelineResult:
    """Execute Level-1 COUNT pipeline on a video file."""
    video_path = Path(video_path)
    start = time.time()

    try:
        meta: VideoMetadata = get_video_metadata(video_path)
    except FileNotFoundError as exc:
        return PipelineResult(
            job_id=job_id,
            video_path=str(video_path),
            status="FAILED",
            error_message=str(exc),
        )

    meta_dict = _meta_dict(meta)

    try:
        tracker = CoachTracker(model_path=model_path)
        count: CountResult = tracker.count_coaches_in_video(
            video_path,
            min_track_frames=min_track_frames,
            save_debug_video=save_debug_video,
            debug_output_dir=debug_output_dir or settings.OUTPUT_DIR,
        )
    except Exception as exc:
        return PipelineResult(
            job_id=job_id,
            video_path=str(video_path),
            status="FAILED",
            video_metadata=meta_dict,
            processing_time_seconds=round(time.time() - start, 2),
            error_message=str(exc),
        )

    return PipelineResult(
        job_id=job_id,
        video_path=str(video_path),
        status="COMPLETED",
        total_coaches=count.total_coaches,
        label_track_count=count.label_track_count,
        coach_track_count=count.coach_track_count,
        fallback_count=count.fallback_count,
        unknown_coach_tracks=count.unknown_coach_tracks,
        track_summary=count.track_summary,
        video_metadata=meta_dict,
        processing_time_seconds=round(time.time() - start, 2),
    )


def run_level2_pipeline(
    job_id: str,
    video_path: str | Path,
    model_path: Optional[str] = None,
    min_track_frames: int = settings.MIN_TRACK_FRAMES,
    save_debug_video: bool = False,
    debug_output_dir: Optional[str] = None,
) -> TypePipelineResult:
    """
    Execute Level 2 + 3 pipeline: count coaches and classify each label track.

    Runs Level 1 tracking/counting, then OCR on coach-label crops, then
    aggregates per-type counts.
    """
    video_path = Path(video_path)
    start = time.time()

    try:
        meta: VideoMetadata = get_video_metadata(video_path)
    except FileNotFoundError as exc:
        return TypePipelineResult(
            job_id=job_id,
            video_path=str(video_path),
            status="FAILED",
            error_message=str(exc),
        )

    meta_dict = _meta_dict(meta)

    try:
        tracker = CoachTracker(model_path=model_path)
        count: CountResult = tracker.count_coaches_in_video(
            video_path,
            min_track_frames=min_track_frames,
            save_debug_video=save_debug_video,
            debug_output_dir=debug_output_dir or settings.OUTPUT_DIR,
        )

        label_reader = Level2LabelReader()
        ocr_tracks = count.ocr_label_track_details or count.label_track_details
        label_reads = label_reader.read_labels_from_tracks(
            video_path,
            ocr_tracks,
        )

        type_result: TypeResult = TypeAggregator().aggregate(count, label_reads)

    except Exception as exc:
        return TypePipelineResult(
            job_id=job_id,
            video_path=str(video_path),
            status="FAILED",
            video_metadata=meta_dict,
            processing_time_seconds=round(time.time() - start, 2),
            error_message=str(exc),
        )

    return TypePipelineResult(
        job_id=job_id,
        video_path=str(video_path),
        status="COMPLETED",
        total_coaches=type_result.total_coaches,
        label_track_count=type_result.label_track_count,
        coach_track_count=type_result.coach_track_count,
        fallback_count=type_result.fallback_count,
        type_counts=type_result.type_counts,
        composition=[c.as_dict() for c in type_result.composition],
        composition_coach_count=len(type_result.composition),
        composition_known_count=type_result.composition_known_count,
        composition_coverage=type_result.composition_coverage,
        inferred_count=type_result.inferred_count,
        template_filled_count=type_result.template_filled_count,
        counts_match_total=type_result.counts_match_total,
        label_reads=[r.as_dict() for r in type_result.label_reads],
        unknown_coach_tracks=type_result.unknown_coach_tracks,
        track_summary=type_result.track_summary,
        video_metadata=meta_dict,
        processing_time_seconds=round(time.time() - start, 2),
    )
