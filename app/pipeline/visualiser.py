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
