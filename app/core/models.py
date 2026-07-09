from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class VideoMetadataResponse(BaseModel):
    filename: str
    fps: float
    width: int
    height: int
    total_frames: int
    duration_seconds: float


class CountResponse(BaseModel):
    job_id: str
    total_coaches: int
    label_track_count: int
    coach_track_count: int
    fallback_count: int
    unknown_coach_tracks: List[int] = []
    deduped_body_count: int = 0
    line_cross_count: int = 0
    count_confidence: str = "high"
    count_methods: Dict[str, int] = {}


class TrainPassageResponse(BaseModel):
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
    type_counts: Dict[str, int] = {}
    composition_coverage: float = 0.0
    composition_known_count: int = 0
    counts_match_total: bool = False


class MultiTrainCountResponse(BaseModel):
    job_id: str
    train_count: int
    total_coaches_all_trains: int
    trains: List[TrainPassageResponse]
    total_coaches: int
    label_track_count: int = 0
    coach_track_count: int = 0
    fallback_count: int = 0


class LabelReadResponse(BaseModel):
    track_id: int
    raw_text: str
    coach_type: str
    coach_code: Optional[str] = None
    confidence: float
    frame_index: int = 0


class CompositionEntryResponse(BaseModel):
    position: int
    track_id: Optional[int] = None
    coach_code: Optional[str] = None
    coach_type: str
    confidence: float = 0.0
    frame_index: int = 0
    source: str = "unknown"
    inferred: bool = False
    inferred_from: List[str] = []


class TypeCountResponse(BaseModel):
    job_id: str
    total_coaches: int
    label_track_count: int
    coach_track_count: int
    fallback_count: int
    type_counts: Dict[str, int]
    label_reads: List[LabelReadResponse] = []
    unknown_coach_tracks: List[int] = []
    composition: List[CompositionEntryResponse] = []
    composition_coverage: float = 0.0
    composition_known_count: int = 0
    composition_coach_count: int = 0
    counts_match_total: bool = False


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    filename: str
    error_message: Optional[str] = None
