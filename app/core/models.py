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


class LabelReadResponse(BaseModel):
    track_id: int
    raw_text: str
    coach_type: str
    coach_code: Optional[str] = None
    confidence: float
    frame_index: int = 0


class TypeCountResponse(BaseModel):
    job_id: str
    total_coaches: int
    label_track_count: int
    coach_track_count: int
    fallback_count: int
    type_counts: Dict[str, int]
    label_reads: List[LabelReadResponse] = []
    unknown_coach_tracks: List[int] = []


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    filename: str
    error_message: Optional[str] = None
