"""
YOLO detection wrapper.
Separates detection (single frame) from tracking (full video).
Used in tests and in the debug visualiser.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from ultralytics import YOLO

from app.config import settings
from app.gpu import resolve_yolo_device


class DetectionResult:
    def __init__(self, boxes: List[Dict[str, Any]], frame_shape: tuple):
        self.boxes = boxes                # list of dicts
        self.frame_shape = frame_shape    # (H, W, C)

    def filter_class(self, class_id: int) -> "DetectionResult":
        return DetectionResult(
            [b for b in self.boxes if b["class_id"] == class_id],
            self.frame_shape,
        )

    def __len__(self):
        return len(self.boxes)

    def __repr__(self):
        return f"DetectionResult({len(self.boxes)} boxes)"


class CoachDetector:
    """
    Wraps YOLO for single-frame detection.
    Use CoachTracker (tracker.py) for full-video detection + ByteTrack.
    """

    def __init__(self, model_path: Optional[str] = None):
        path = model_path or settings.YOLO_MODEL_PATH
        if not Path(path).exists():
            raise FileNotFoundError(
                f"YOLO model not found: {path}\n"
                "Run: python train_detector.py"
            )
        self.model = YOLO(path)
        self.device = resolve_yolo_device(settings.YOLO_DEVICE)

    def detect(
        self,
        frame: np.ndarray,
        conf: float = settings.YOLO_CONF,
        iou: float = settings.YOLO_IOU,
    ) -> DetectionResult:
        results = self.model(
            frame, conf=conf, iou=iou, device=self.device, verbose=False
        )
        boxes = []
        for r in results:
            if r.boxes is None:
                continue
            for i in range(len(r.boxes)):
                xyxy = r.boxes.xyxy[i].tolist()
                boxes.append(
                    {
                        "class_id": int(r.boxes.cls[i].item()),
                        "confidence": float(r.boxes.conf[i].item()),
                        "x1": xyxy[0],
                        "y1": xyxy[1],
                        "x2": xyxy[2],
                        "y2": xyxy[3],
                        "class_name": self.model.names.get(
                            int(r.boxes.cls[i].item()), str(int(r.boxes.cls[i].item()))
                        ),
                    }
                )
        return DetectionResult(boxes, frame.shape)

    @property
    def class_names(self) -> Dict[int, str]:
        return dict(self.model.names)
