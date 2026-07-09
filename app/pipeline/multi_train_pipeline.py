"""
Multi-train pipeline: segment tracks into passages, count and classify per train.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import settings
from app.pipeline.counter import CoachCounter, CountResult
from app.pipeline.level2_reader import Level2LabelReader
from app.pipeline.level3_aggregator import TypeAggregator
from app.pipeline.track_state import TrackState
from app.pipeline.train_segmenter import TrainPassage, TrainSegmenter
from app.pipeline.tracker import CoachTracker
from app.pipeline.video_loader import VideoMetadata, get_video_metadata


@dataclass
class TrainPipelineResult:
    train_id: int
    lane: str
    direction: str
    passage_start_frame: int
    passage_end_frame: int
    passage_duration_seconds: float
    avg_speed_px_per_sec: float
    label_coverage: float
    segmentation_confidence: str
    total_coaches: int
    label_track_count: int
    coach_track_count: int
    fallback_count: int
    type_counts: Dict[str, int] = field(default_factory=dict)
    composition: list = field(default_factory=list)
    composition_coverage: float = 0.0
    composition_known_count: int = 0
    inferred_count: int = 0
    template_filled_count: int = 0
    counts_match_total: bool = False
    label_reads: list = field(default_factory=list)
    unknown_coach_tracks: List[int] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MultiTrainPipelineResult:
    job_id: str
    video_path: str
    status: str
    train_count: int = 0
    total_coaches_all_trains: int = 0
    trains: List[TrainPipelineResult] = field(default_factory=list)
    video_metadata: Dict[str, Any] = field(default_factory=dict)
    processing_time_seconds: float = 0.0
    error_message: Optional[str] = None
    # Backward-compat aggregate fields
    total_coaches: int = 0
    label_track_count: int = 0
    coach_track_count: int = 0
    fallback_count: int = 0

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


def _filter_tracks(tracks: List[TrackState], ids: set[int]) -> List[TrackState]:
    return [t for t in tracks if t.track_id in ids]


def _build_train_result(
    passage: TrainPassage,
    count: CountResult,
    type_result,
    fps: float,
) -> TrainPipelineResult:
    duration = (passage.end_frame - passage.start_frame + 1) / fps if fps > 0 else 0.0
    label_coverage = (
        count.label_track_count / count.total_coaches if count.total_coaches > 0 else 0.0
    )
    return TrainPipelineResult(
        train_id=passage.train_id,
        lane=passage.lane,
        direction=passage.direction,
        passage_start_frame=passage.start_frame,
        passage_end_frame=passage.end_frame,
        passage_duration_seconds=round(duration, 2),
        avg_speed_px_per_sec=round(passage.avg_speed_px_per_sec, 2),
        label_coverage=round(label_coverage, 4),
        segmentation_confidence=passage.confidence,
        total_coaches=count.total_coaches,
        label_track_count=count.label_track_count,
        coach_track_count=count.coach_track_count,
        fallback_count=count.fallback_count,
        type_counts=type_result.type_counts,
        composition=[c.as_dict() for c in type_result.composition],
        composition_coverage=type_result.composition_coverage,
        composition_known_count=type_result.composition_known_count,
        inferred_count=type_result.inferred_count,
        template_filled_count=type_result.template_filled_count,
        counts_match_total=type_result.counts_match_total,
        label_reads=[r.as_dict() for r in type_result.label_reads],
        unknown_coach_tracks=count.unknown_coach_tracks,
    )


def _passages_overlap(a: TrainPassage, b: TrainPassage) -> bool:
    return a.start_frame <= b.end_frame and a.end_frame >= b.start_frame


def _is_clear_dual_platform(passages: List[TrainPassage]) -> bool:
    if len(passages) != 2:
        return False
    a, b = passages
    if a.direction == "stationary" or b.direction == "stationary":
        return False
    return (
        a.lane != b.lane
        and a.lane != "unknown"
        and b.lane != "unknown"
        and _passages_overlap(a, b)
    )


def _maybe_collapse_passages(
    passages: List[TrainPassage],
    counter: CoachCounter,
    global_count: CountResult,
) -> List[TrainPassage]:
    """Merge over-segmented passages for single-train backward compatibility."""
    if len(passages) <= 1 or _is_clear_dual_platform(passages):
        return passages

    split_total = sum(
        counter.finalize_for_tracks(p.label_track_ids, p.body_track_ids).total_coaches
        for p in passages
    )
    directions = {p.direction for p in passages}

    # Overlapping same-direction passages are usually one train split by lane noise
    if len(directions) == 1 and any(
        _passages_overlap(passages[i], passages[j])
        for i in range(len(passages))
        for j in range(i + 1, len(passages))
    ):
        return _fallback_single_passage(global_count)

    # Split under-counts relative to global tally
    if split_total < global_count.total_coaches - 2:
        return _fallback_single_passage(global_count)

    return passages


def run_multi_train_pipeline(
    job_id: str,
    video_path: str | Path,
    model_path: Optional[str] = None,
    min_track_frames: int = settings.MIN_TRACK_FRAMES,
    save_debug_video: bool = False,
    debug_output_dir: Optional[str] = None,
    skip_type_detection: bool = False,
) -> MultiTrainPipelineResult:
    """Execute multi-train segmentation + per-train Level 1-3 pipeline."""
    video_path = Path(video_path)
    start = time.time()

    try:
        meta = get_video_metadata(video_path)
    except FileNotFoundError as exc:
        return MultiTrainPipelineResult(
            job_id=job_id,
            video_path=str(video_path),
            status="FAILED",
            error_message=str(exc),
        )

    meta_dict = _meta_dict(meta)

    try:
        tracker = CoachTracker(model_path=model_path)
        global_count = tracker.count_coaches_in_video(
            video_path,
            min_track_frames=min_track_frames,
            save_debug_video=False,
            debug_output_dir=debug_output_dir,
        )
        counter: CoachCounter | None = tracker._last_counter
        if counter is None:
            raise RuntimeError("Tracker did not retain counter state")

        passages = TrainSegmenter().segment(
            global_count.all_track_states,
            fps=meta.fps,
            frame_width=meta.width,
            frame_height=meta.height,
        )

        if not passages:
            passages = _fallback_single_passage(global_count)
        else:
            passages = _maybe_collapse_passages(passages, counter, global_count)

        label_reader = Level2LabelReader()
        aggregator = TypeAggregator()
        train_results: List[TrainPipelineResult] = []

        all_label_details = global_count.label_track_details or []
        all_body_details = global_count.coach_track_details or []
        all_ocr_details = global_count.ocr_label_track_details or all_label_details

        for passage in passages:
            if len(passages) == 1:
                # Backward compat: single passage uses global count (all tracks)
                train_count = CountResult(
                    total_coaches=global_count.total_coaches,
                    label_track_count=global_count.label_track_count,
                    coach_track_count=global_count.coach_track_count,
                    fallback_count=global_count.fallback_count,
                    unknown_coach_tracks=list(global_count.unknown_coach_tracks),
                    deduped_body_count=global_count.deduped_body_count,
                    line_cross_count=global_count.line_cross_count,
                    count_confidence=global_count.count_confidence,
                    count_methods=dict(global_count.count_methods),
                )
                train_count.label_track_details = list(all_label_details)
                train_count.coach_track_details = list(all_body_details)
                train_count.ocr_label_track_details = list(all_ocr_details)
            else:
                train_count = counter.finalize_for_tracks(
                    passage.label_track_ids,
                    passage.body_track_ids,
                    body_track_states=all_body_details,
                    label_track_states=all_label_details,
                )
                train_count.label_track_details = _filter_tracks(
                    all_label_details, passage.label_track_ids
                )
                train_count.coach_track_details = _filter_tracks(
                    all_body_details, passage.body_track_ids
                )
                ocr_ids = passage.label_track_ids or {t.track_id for t in all_ocr_details}
                train_count.ocr_label_track_details = _filter_tracks(all_ocr_details, ocr_ids)

            label_reads = []
            if not skip_type_detection:
                label_reads = label_reader.read_labels_from_tracks(
                    video_path,
                    train_count.ocr_label_track_details or train_count.label_track_details,
                )
            type_result = aggregator.aggregate(train_count, label_reads)
            train_results.append(
                _build_train_result(passage, train_count, type_result, meta.fps)
            )

        if save_debug_video:
            from app.pipeline.multi_train_debug import write_multi_train_debug_video

            write_multi_train_debug_video(
                video_path=video_path,
                passages=passages,
                meta=meta,
                output_dir=debug_output_dir or settings.OUTPUT_DIR,
            )

        total_all = sum(t.total_coaches for t in train_results)

        return MultiTrainPipelineResult(
            job_id=job_id,
            video_path=str(video_path),
            status="COMPLETED",
            train_count=len(train_results),
            total_coaches_all_trains=total_all,
            trains=train_results,
            video_metadata=meta_dict,
            processing_time_seconds=round(time.time() - start, 2),
            total_coaches=total_all,
            label_track_count=global_count.label_track_count,
            coach_track_count=global_count.coach_track_count,
            fallback_count=global_count.fallback_count,
        )

    except Exception as exc:
        return MultiTrainPipelineResult(
            job_id=job_id,
            video_path=str(video_path),
            status="FAILED",
            video_metadata=meta_dict,
            processing_time_seconds=round(time.time() - start, 2),
            error_message=str(exc),
        )


def _fallback_single_passage(global_count: CountResult) -> List[TrainPassage]:
    """Single passage covering all valid tracks when segmenter finds none."""
    label_ids = {t.track_id for t in (global_count.label_track_details or [])}
    body_ids = {t.track_id for t in (global_count.coach_track_details or [])}
    all_tracks = global_count.all_track_states or []
    start = min((t.first_frame for t in all_tracks), default=0)
    end = max((t.last_frame for t in all_tracks), default=0)
    return [
        TrainPassage(
            train_id=1,
            direction="unknown",
            lane="unknown",
            start_frame=start,
            end_frame=end,
            label_track_ids=label_ids,
            body_track_ids=body_ids,
            confidence="low",
        )
    ]
