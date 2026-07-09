"""
Cluster tracked coaches into separate train passages by lane, direction, and time.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Set

from app.config import settings
from app.pipeline.track_state import TrackState
from app.pipeline.train_features import (
    Lane,
    TrackMotionFeatures,
    TrainFeatureExtractor,
)

Confidence = Literal["high", "low"]


@dataclass
class TrainPassage:
    train_id: int
    direction: str
    lane: Lane
    start_frame: int
    end_frame: int
    label_track_ids: Set[int] = field(default_factory=set)
    body_track_ids: Set[int] = field(default_factory=set)
    avg_speed_px_per_sec: float = 0.0
    confidence: Confidence = "high"

    @property
    def track_count(self) -> int:
        return len(self.label_track_ids) + len(self.body_track_ids)


class TrainSegmenter:
    """Group track features into disjoint train passages."""

    def __init__(self, feature_extractor: TrainFeatureExtractor | None = None):
        self.feature_extractor = feature_extractor or TrainFeatureExtractor()

    def segment(
        self,
        all_tracks: List[TrackState],
        fps: float,
        frame_width: int,
        frame_height: int = 720,
    ) -> List[TrainPassage]:
        features = self.feature_extractor.extract(
            all_tracks, frame_width, fps, frame_height
        )
        if not features:
            return []

        body_features = [f for f in features if f.class_id == settings.CLASS_COACH]
        label_features = [f for f in features if f.class_id == settings.CLASS_COACH_LABEL]

        moving_bodies = [
            f for f in body_features if self.feature_extractor.is_moving(f)
        ]
        if not moving_bodies:
            moving_bodies = body_features

        gap_frames = int(settings.TRAIN_GAP_SECONDS * fps)
        raw_passages: List[TrainPassage] = []

        by_direction: Dict[str, List[TrackMotionFeatures]] = {}
        for feat in moving_bodies:
            by_direction.setdefault(feat.direction, []).append(feat)

        for direction, dir_feats in by_direction.items():
            if direction == "stationary":
                continue
            dir_feats.sort(key=lambda f: f.first_frame)
            time_clusters = self._split_by_time_gap(dir_feats, gap_frames)
            for cluster in time_clusters:
                split = self._split_dual_lane_if_simultaneous(cluster, direction)
                raw_passages.extend(split)

        raw_passages = [
            p for p in raw_passages if len(p.body_track_ids) >= settings.MIN_TRAIN_TRACKS
        ]
        raw_passages.sort(key=lambda p: p.start_frame)

        passages: List[TrainPassage] = []
        for idx, passage in enumerate(raw_passages, start=1):
            passage.train_id = idx
            self._attach_label_tracks(passage, label_features)
            passages.append(passage)

        if not passages and body_features:
            return self._single_passage_fallback(body_features, label_features)

        return passages

    def _split_dual_lane_if_simultaneous(
        self,
        cluster: List[TrackMotionFeatures],
        direction: str,
    ) -> List[TrainPassage]:
        """Split only when two platforms are active at the same time (different cy bands)."""
        left = [f for f in cluster if f.lane == "left_platform"]
        right = [f for f in cluster if f.lane == "right_platform"]

        if (
            len(left) >= settings.MIN_TRAIN_TRACKS
            and len(right) >= settings.MIN_TRAIN_TRACKS
            and self._groups_overlap_in_time(left, right)
        ):
            return [
                self._passage_from_cluster(left, direction, "left_platform"),
                self._passage_from_cluster(right, direction, "right_platform"),
            ]
        return [self._passage_from_cluster(cluster, direction, self._dominant_lane(cluster))]

    def _passage_from_cluster(
        self,
        cluster: List[TrackMotionFeatures],
        direction: str,
        lane: Lane,
    ) -> TrainPassage:
        speeds = [f.speed_px_per_sec for f in cluster if f.speed_px_per_sec > 0]
        return TrainPassage(
            train_id=0,
            direction=direction,
            lane=lane,
            start_frame=min(f.first_frame for f in cluster),
            end_frame=max(f.last_frame for f in cluster),
            body_track_ids={f.track_id for f in cluster},
            avg_speed_px_per_sec=sum(speeds) / len(speeds) if speeds else 0.0,
            confidence=self._passage_confidence(cluster),
        )

    @staticmethod
    def _dominant_lane(cluster: List[TrackMotionFeatures]) -> Lane:
        counts: Dict[str, int] = {}
        for f in cluster:
            counts[f.lane] = counts.get(f.lane, 0) + 1
        return max(counts, key=counts.get)  # type: ignore[return-value]

    @staticmethod
    def _groups_overlap_in_time(
        a: List[TrackMotionFeatures],
        b: List[TrackMotionFeatures],
    ) -> bool:
        a_start, a_end = min(f.first_frame for f in a), max(f.last_frame for f in a)
        b_start, b_end = min(f.first_frame for f in b), max(f.last_frame for f in b)
        overlap_start = max(a_start, b_start)
        overlap_end = min(a_end, b_end)
        if overlap_end <= overlap_start:
            return False
        overlap = overlap_end - overlap_start
        shorter = min(a_end - a_start, b_end - b_start)
        return overlap >= shorter * 0.25

    def _split_by_time_gap(
        self,
        features: List[TrackMotionFeatures],
        gap_frames: int,
    ) -> List[List[TrackMotionFeatures]]:
        if not features:
            return []
        clusters: List[List[TrackMotionFeatures]] = [[features[0]]]
        for feat in features[1:]:
            prev = clusters[-1][-1]
            if feat.first_frame - prev.last_frame > gap_frames:
                clusters.append([feat])
            else:
                clusters[-1].append(feat)
        return clusters

    def _attach_label_tracks(
        self,
        passage: TrainPassage,
        label_features: List[TrackMotionFeatures],
    ) -> None:
        for label in label_features:
            if not self._temporal_overlap(
                label.first_frame,
                label.last_frame,
                passage.start_frame,
                passage.end_frame,
            ):
                continue
            if label.lane == passage.lane or passage.lane == "unknown":
                passage.label_track_ids.add(label.track_id)

    @staticmethod
    def _temporal_overlap(
        a_start: int,
        a_end: int,
        b_start: int,
        b_end: int,
    ) -> bool:
        return a_start <= b_end and a_end >= b_start

    def _passage_confidence(self, cluster: List[TrackMotionFeatures]) -> Confidence:
        if len(cluster) < settings.MIN_TRAIN_TRACKS:
            return "low"
        directions = {f.direction for f in cluster}
        if len(directions) > 1:
            return "low"
        return "high"

    def _single_passage_fallback(
        self,
        body_features: List[TrackMotionFeatures],
        label_features: List[TrackMotionFeatures],
    ) -> List[TrainPassage]:
        direction = body_features[0].direction if body_features else "stationary"
        lane = self._dominant_lane(body_features) if body_features else "unknown"
        speeds = [f.speed_px_per_sec for f in body_features if f.speed_px_per_sec > 0]
        passage = TrainPassage(
            train_id=1,
            direction=direction,
            lane=lane,
            start_frame=min(f.first_frame for f in body_features),
            end_frame=max(f.last_frame for f in body_features),
            body_track_ids={f.track_id for f in body_features},
            avg_speed_px_per_sec=sum(speeds) / len(speeds) if speeds else 0.0,
            confidence="low",
        )
        self._attach_label_tracks(passage, label_features)
        for label in label_features:
            if label.track_id not in passage.label_track_ids:
                passage.label_track_ids.add(label.track_id)
        return [passage]
