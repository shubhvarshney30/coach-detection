"""
Debug visualiser — draws track IDs, class boxes, and a live count banner
on each frame and saves an annotated video.

Used by:
    python scripts/run_count.py --video ... --save-debug
    python scripts/debug_video.py --video ...
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Colour palette per class
COLOURS = {
    0: (0, 200, 0),    # coach body → green
    1: (0, 120, 255),  # coach-label → orange
}
DEFAULT_COLOUR = (180, 180, 180)

TRAIN_COLOURS = {
    1: (0, 200, 0),
    2: (255, 120, 0),
    3: (200, 0, 200),
    4: (0, 180, 255),
}
TRAIN_DEFAULT_COLOUR = (120, 120, 120)

DIRECTION_ARROWS = {
    "left_to_right": "->",
    "right_to_left": "<-",
    "stationary": "||",
    "unknown": "?",
}

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.55
THICKNESS = 2


def _colour(class_id: int) -> Tuple[int, int, int]:
    return COLOURS.get(class_id, DEFAULT_COLOUR)


def draw_detections(
    frame: np.ndarray,
    detections: List[Dict[str, Any]],
    class_names: Optional[Dict[int, str]] = None,
) -> np.ndarray:
    """
    Draw bounding boxes + class + confidence on a single frame.
    detections: list of dicts with keys x1,y1,x2,y2,class_id,confidence,track_id
    """
    vis = frame.copy()
    for det in detections:
        x1, y1 = int(det["x1"]), int(det["y1"])
        x2, y2 = int(det["x2"]), int(det["y2"])
        cls = det.get("class_id", 0)
        conf = det.get("confidence", 0.0)
        tid = det.get("track_id")
        colour = _colour(cls)
        name = (class_names or {}).get(cls, f"cls{cls}")

        cv2.rectangle(vis, (x1, y1), (x2, y2), colour, THICKNESS)

        label = f"ID:{tid} {name} {conf:.2f}" if tid is not None else f"{name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, FONT, FONT_SCALE, 1)
        cv2.rectangle(vis, (x1, y1 - th - 6), (x1 + tw + 4, y1), colour, -1)
        cv2.putText(vis, label, (x1 + 2, y1 - 3), FONT, FONT_SCALE, (255, 255, 255), 1)

    return vis


def draw_count_banner(
    frame: np.ndarray,
    frame_idx: int,
    label_tracks: int,
    coach_tracks: int,
) -> np.ndarray:
    """Overlay a dark banner at top of frame showing live counts."""
    vis = frame.copy()
    banner_h = 36
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (vis.shape[1], banner_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, vis, 0.35, 0, vis)

    text = (
        f"Frame: {frame_idx:>5}   "
        f"Label tracks: {label_tracks}   "
        f"Coach tracks: {coach_tracks}"
    )
    cv2.putText(vis, text, (10, 24), FONT, 0.6, (220, 220, 220), 1)
    return vis


def _train_colour(train_id: int | None) -> Tuple[int, int, int]:
    if train_id is None:
        return TRAIN_DEFAULT_COLOUR
    return TRAIN_COLOURS.get(train_id, TRAIN_DEFAULT_COLOUR)


def draw_multi_train_detections(
    frame: np.ndarray,
    detections: List[Dict[str, Any]],
    track_to_train: Dict[int, int],
    class_names: Optional[Dict[int, str]] = None,
) -> np.ndarray:
    """Draw boxes coloured by train passage ID."""
    vis = frame.copy()
    for det in detections:
        x1, y1 = int(det["x1"]), int(det["y1"])
        x2, y2 = int(det["x2"]), int(det["y2"])
        cls = det.get("class_id", 0)
        conf = det.get("confidence", 0.0)
        tid = det.get("track_id")
        train_id = track_to_train.get(tid) if tid is not None else None
        colour = _train_colour(train_id)
        name = (class_names or {}).get(cls, f"cls{cls}")

        cv2.rectangle(vis, (x1, y1), (x2, y2), colour, THICKNESS)

        prefix = f"T{train_id} " if train_id is not None else ""
        label = (
            f"{prefix}ID:{tid} {name} {conf:.2f}"
            if tid is not None
            else f"{prefix}{name} {conf:.2f}"
        )
        (tw, th), _ = cv2.getTextSize(label, FONT, FONT_SCALE, 1)
        cv2.rectangle(vis, (x1, y1 - th - 6), (x1 + tw + 4, y1), colour, -1)
        cv2.putText(vis, label, (x1 + 2, y1 - 3), FONT, FONT_SCALE, (255, 255, 255), 1)

    return vis


def draw_multi_train_banner(
    frame: np.ndarray,
    frame_idx: int,
    trains_summary: List[Dict[str, Any]],
) -> np.ndarray:
    """Banner showing per-train counts and directions."""
    vis = frame.copy()
    banner_h = 40
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (vis.shape[1], banner_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, vis, 0.35, 0, vis)

    parts = [f"Frame:{frame_idx:>5}"]
    for t in trains_summary:
        arrow = DIRECTION_ARROWS.get(t.get("direction", "unknown"), "?")
        parts.append(f"T{t['train_id']}: {t.get('total_coaches', 0)} {arrow}")
    text = "   ".join(parts)
    cv2.putText(vis, text, (10, 26), FONT, 0.55, (220, 220, 220), 1)
    return vis


class DebugVideoWriter:
    """
    Wraps cv2.VideoWriter.
    Open once, call write() per frame, close at end.
    """

    def __init__(self, output_path: str | Path, fps: float, width: int, height: int):
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(
            str(self.output_path), fourcc, fps, (width, height)
        )

    def write(self, frame: np.ndarray) -> None:
        self._writer.write(frame)

    def close(self) -> None:
        self._writer.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
