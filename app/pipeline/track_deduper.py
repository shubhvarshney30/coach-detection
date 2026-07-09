"""
Geometric deduplication of fragmented coach body tracks.

Merges ByteTrack IDs that likely belong to the same physical coach when:
  - tracks do not overlap in time (sequential fragments)
  - temporal gap between prev end and curr start is small
  - centroid is continuous at the seam (cx/cy) OR predicted cx matches
  - horizontal motion direction is consistent
"""
from __future__ import annotations

from typing import List

from app.config import settings
from app.pipeline.track_state import TrackState


def _velocity_x(track: TrackState) -> float:
    if len(track.bbox_history) < 2:
        return 0.0
    first = track.bbox_history[0]
    last = track.bbox_history[-1]
    dt = last.frame_idx - first.frame_idx
    if dt == 0:
        return 0.0
    return (last.cx - first.cx) / dt


def _same_direction(v_a: float, v_b: float) -> bool:
    if abs(v_a) < 0.1 and abs(v_b) < 0.1:
        return True
    return (v_a >= 0) == (v_b >= 0)


def _tracks_overlap(a: TrackState, b: TrackState) -> bool:
    overlap_start = max(a.first_frame, b.first_frame)
    overlap_end = min(a.last_frame, b.last_frame)
    return overlap_end >= overlap_start


def _can_merge(
    prev: TrackState,
    curr: TrackState,
    gap_frames: int,
    cy_band_px: float,
    cx_band_px: float,
    predict_cx_px: float,
) -> bool:
    if _tracks_overlap(prev, curr):
        return False

    frame_gap = curr.first_frame - prev.last_frame
    if frame_gap < 0 or frame_gap > gap_frames:
        return False

    prev_end = prev.bbox_history[-1]
    curr_start = curr.bbox_history[0]
    if abs(prev_end.cy - curr_start.cy) > cy_band_px:
        return False

    v_prev = _velocity_x(prev)
    v_curr = _velocity_x(curr)
    if not _same_direction(v_prev, v_curr):
        return False

    # Direct seam continuity
    if abs(prev_end.cx - curr_start.cx) <= cx_band_px:
        return True

    # Predicted continuity: extrapolate prev motion across the gap
    predicted_cx = prev_end.cx + v_prev * frame_gap
    if abs(predicted_cx - curr_start.cx) <= predict_cx_px:
        return True

    return False


def dedupe_body_tracks(
    bodies: List[TrackState],
    gap_frames: int | None = None,
    cy_band_px: float | None = None,
    cx_band_px: float | None = None,
    predict_cx_px: float | None = None,
) -> List[TrackState]:
    """
    Cluster fragmented body tracks and return one representative per physical coach.
    Representative = track with the most frames_seen in each cluster.
    """
    if not bodies:
        return []

    gap = gap_frames if gap_frames is not None else settings.DEDUP_GAP_FRAMES
    cy_band = cy_band_px if cy_band_px is not None else settings.DEDUP_CY_BAND_PX
    cx_band = cx_band_px if cx_band_px is not None else settings.DEDUP_CX_BAND_PX
    predict_band = (
        predict_cx_px if predict_cx_px is not None else settings.DEDUP_PREDICT_CX_PX
    )

    sorted_bodies = sorted(bodies, key=lambda t: t.first_frame)
    clusters: List[List[TrackState]] = [[sorted_bodies[0]]]

    for body in sorted_bodies[1:]:
        # Try merge with the last track of the latest cluster, then any recent cluster tip
        merged = False
        for cluster in reversed(clusters[-3:]):  # check a few recent clusters
            prev = cluster[-1]
            if _can_merge(prev, body, gap, cy_band, cx_band, predict_band):
                cluster.append(body)
                merged = True
                break
        if not merged:
            clusters.append([body])

    return [max(cluster, key=lambda t: t.frames_seen) for cluster in clusters]
