"""
Heuristic locomotive filter for Level 1 counting.

The detector has no dedicated `engine` class. When COUNT_INCLUDES_ENGINE is
False, we try to drop the leading locomotive so only coaches are counted.

Heuristics (conservative — only drop a clear early candidate):
  - among the earliest body tracks (first ~15% of passage)
  - prefer large area + relatively square aspect ratio (loco vs long coach)
  - prefer tracks with no overlapping coach-label nearby
"""
from __future__ import annotations

from typing import List, Optional, Set

from app.config import settings
from app.pipeline.track_state import TrackState


def _mean_area(track: TrackState) -> float:
    if not track.bbox_history:
        return 0.0
    return sum(b.width * b.height for b in track.bbox_history) / len(track.bbox_history)


def _mean_aspect(track: TrackState) -> float:
    """width / height — coaches are typically wider (higher ratio)."""
    if not track.bbox_history:
        return 1.0
    ratios = []
    for b in track.bbox_history:
        if b.height > 1:
            ratios.append(b.width / b.height)
    return sum(ratios) / len(ratios) if ratios else 1.0


def _has_nearby_label(
    body: TrackState,
    labels: List[TrackState],
    cx_band: float = 200.0,
    frame_slack: int = 40,
) -> bool:
    for label in labels:
        overlap_end = min(body.last_frame, label.last_frame)
        overlap_start = max(body.first_frame, label.first_frame)
        if overlap_end < overlap_start - frame_slack:
            continue
        if abs(body.avg_cx - label.avg_cx) <= cx_band:
            return True
    return False


def find_locomotive_track_ids(
    bodies: List[TrackState],
    labels: Optional[List[TrackState]] = None,
    enabled: bool | None = None,
    aspect_max: float | None = None,
) -> Set[int]:
    """
    Return track IDs that look like locomotives and should be excluded
    when COUNT_INCLUDES_ENGINE is False.
    """
    if enabled is None:
        enabled = settings.LOCO_FILTER_ENABLED and not settings.COUNT_INCLUDES_ENGINE
    if not enabled or not bodies:
        return set()

    aspect_max = aspect_max if aspect_max is not None else settings.LOCO_ASPECT_RATIO_MAX
    labels = labels or []

    ordered = sorted(bodies, key=lambda t: t.first_frame)
    # Only consider the leading portion of the rake
    early_n = max(1, int(len(ordered) * 0.2))
    early = ordered[:early_n]

    areas = [_mean_area(t) for t in early]
    if not areas:
        return set()
    max_area = max(areas)
    if max_area <= 0:
        return set()

    candidates: List[TrackState] = []
    for track, area in zip(early, areas):
        aspect = _mean_aspect(track)
        area_ok = area >= max_area * settings.LOCO_MIN_AREA_RATIO
        aspect_ok = aspect <= aspect_max
        no_label = not _has_nearby_label(track, labels)
        # Need at least area + (aspect or no_label)
        if area_ok and (aspect_ok or no_label):
            candidates.append(track)

    if not candidates:
        return set()

    # Drop at most one leading loco (first in time among candidates)
    loco = min(candidates, key=lambda t: t.first_frame)
    return {loco.track_id}


def filter_body_tracks(
    bodies: List[TrackState],
    labels: Optional[List[TrackState]] = None,
) -> tuple[List[TrackState], Set[int]]:
    """Return (kept_bodies, removed_loco_ids)."""
    loco_ids = find_locomotive_track_ids(bodies, labels)
    if not loco_ids:
        return bodies, set()
    kept = [b for b in bodies if b.track_id not in loco_ids]
    return kept, loco_ids
