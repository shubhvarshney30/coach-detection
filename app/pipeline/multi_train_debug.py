"""
Write annotated multi-train debug video with per-train colours.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Set

from ultralytics import YOLO

from app.config import settings
from app.pipeline.tracker import BYTETRACK_CFG, _parse_detections
from app.pipeline.train_segmenter import TrainPassage
from app.pipeline.video_loader import VideoMetadata
from app.pipeline.visualiser import (
    DebugVideoWriter,
    draw_multi_train_banner,
    draw_multi_train_detections,
)


def _build_track_to_train_map(passages: List[TrainPassage]) -> Dict[int, int]:
    mapping: Dict[int, int] = {}
    for passage in passages:
        for tid in passage.label_track_ids:
            mapping[tid] = passage.train_id
        for tid in passage.body_track_ids:
            mapping[tid] = passage.train_id
    return mapping


def write_multi_train_debug_video(
    video_path: Path,
    passages: List[TrainPassage],
    meta: VideoMetadata,
    output_dir: str | Path,
    model_path: str | None = None,
) -> Path:
    path = Path(model_path or settings.YOLO_MODEL_PATH)
    model = YOLO(str(path))
    track_to_train = _build_track_to_train_map(passages)
    class_names = dict(model.names)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{video_path.stem}_multi_debug.mp4"

    writer = DebugVideoWriter(out_path, meta.fps, meta.width, meta.height)
    results = model.track(
        source=str(video_path),
        tracker=BYTETRACK_CFG,
        persist=True,
        conf=settings.YOLO_CONF,
        iou=settings.YOLO_IOU,
        stream=True,
        verbose=False,
    )

    trains_summary = [
        {
            "train_id": p.train_id,
            "total_coaches": len(p.body_track_ids),
            "direction": p.direction,
        }
        for p in passages
    ]

    frame_idx = 0
    try:
        for result in results:
            detections = _parse_detections(result)
            if result.orig_img is None:
                frame_idx += 1
                continue
            vis = draw_multi_train_detections(
                result.orig_img,
                detections,
                track_to_train,
                class_names,
            )
            vis = draw_multi_train_banner(vis, frame_idx, trains_summary)
            writer.write(vis)
            frame_idx += 1
    finally:
        writer.close()

    return out_path
