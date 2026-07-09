"""
Level 1 — Coach tracking and counting.

Pipeline per video:
  1. YOLO detects coach + coach-label boxes every frame
  2. ByteTrack assigns persistent track IDs
  3. TrackStateManager records each ID's lifecycle
  4. LineCrossCounter counts centroid crossings (primary signal)
  5. CoachCounter ensembles line-cross + deduped bodies + labels

ByteTrack config: cfg/bytetrack_coach.yaml (tuned for side-view station footage)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from ultralytics import YOLO

from app.config import settings
from app.gpu import resolve_yolo_device
from app.pipeline.counter import CoachCounter, CountResult
from app.pipeline.line_cross_counter import LineCrossCounter
from app.pipeline.track_state import TrackStateManager
from app.pipeline.video_loader import get_video_metadata
from app.pipeline.visualiser import (
    DebugVideoWriter,
    draw_count_banner,
    draw_detections,
)


# Absolute path to our tuned ByteTrack config
_CFG_DIR = Path(__file__).resolve().parent.parent.parent / "cfg"
BYTETRACK_CFG = str(_CFG_DIR / "bytetrack_coach.yaml")


def _parse_detections(result: Any) -> List[Dict[str, Any]]:
    """
    Extract per-box data from one YOLO result frame.
    Returns list of dicts: track_id, class_id, confidence, x1/y1/x2/y2.
    track_id is None when ByteTrack has not yet assigned an ID.
    """
    detections: List[Dict[str, Any]] = []
    if result.boxes is None or len(result.boxes) == 0:
        return detections

    boxes = result.boxes
    ids = boxes.id  # None if no tracking IDs

    for i in range(len(boxes)):
        track_id = int(ids[i].item()) if ids is not None else None
        cls_id = int(boxes.cls[i].item())
        conf = float(boxes.conf[i].item())
        x1, y1, x2, y2 = boxes.xyxy[i].tolist()

        detections.append(
            {
                "track_id": track_id,
                "class_id": cls_id,
                "confidence": conf,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
            }
        )
    return detections


class CoachTracker:
    """
    Runs YOLO + ByteTrack on a video and returns coach count + track details.

    Primary counting signal: virtual line-crossing (global debounce).
    Secondary: geometrically deduped coach body tracks.
    Tertiary: coach-label tracks (capped unpaired-body fallback).
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        tracker_cfg: Optional[str] = None,
        conf: float = settings.YOLO_CONF,
        iou: float = settings.YOLO_IOU,
    ):
        path = model_path or settings.YOLO_MODEL_PATH
        if not Path(path).exists():
            raise FileNotFoundError(
                f"YOLO model not found: {path}\n"
                "Run:  python scripts/download_model.py\n"
                "Or:   python train_detector.py\n"
                "Or place pretrained weights in models/yolo_coach.pt"
            )
        self.model = YOLO(path)
        self.device = resolve_yolo_device(settings.YOLO_DEVICE)
        self.tracker_cfg = tracker_cfg or (
            BYTETRACK_CFG if Path(BYTETRACK_CFG).exists() else "bytetrack.yaml"
        )
        self.conf = conf
        self.iou = iou
        self._last_counter: Optional[CoachCounter] = None
        self._last_state_mgr: Optional[TrackStateManager] = None

    # ------------------------------------------------------------------
    # Main method
    # ------------------------------------------------------------------

    def count_coaches_in_video(
        self,
        video_path: str | Path,
        min_track_frames: int = settings.MIN_TRACK_FRAMES,
        save_debug_video: bool = False,
        debug_output_dir: Optional[str] = None,
    ) -> CountResult:
        """
        Run full detection + tracking on a video.

        Parameters
        ----------
        video_path : path to MP4/AVI/MOV file
        min_track_frames : minimum frames a track must be seen to count
        save_debug_video : save annotated video with track IDs drawn
        debug_output_dir : where to write the debug video

        Returns
        -------
        CountResult with total_coaches, per-class track counts, and per-track details
        """
        video_path = Path(video_path)
        meta = get_video_metadata(video_path)

        # ── State machine tracks every ID's lifecycle ──────────────────
        state_mgr = TrackStateManager(min_frames=min_track_frames)

        # ── Counter aggregates label + coach tracks into a final count ──
        counter = CoachCounter(
            min_track_frames=min_track_frames,
            min_track_frames_body=settings.MIN_TRACK_FRAMES_BODY,
            class_coach=settings.CLASS_COACH,
            class_coach_label=settings.CLASS_COACH_LABEL,
        )

        line_counter = LineCrossCounter(
            frame_width=meta.width,
            fps=meta.fps,
        )

        # ── stream=True: process one frame at a time (memory-efficient) ─
        results = self.model.track(
            source=str(video_path),
            tracker=self.tracker_cfg,
            persist=True,       # keep track IDs between frames
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            stream=True,
            verbose=False,
        )

        class_names = dict(self.model.names)
        debug_writer: Optional[DebugVideoWriter] = None
        if save_debug_video:
            out_dir = Path(debug_output_dir or settings.OUTPUT_DIR)
            out_dir.mkdir(parents=True, exist_ok=True)
            debug_writer = DebugVideoWriter(
                out_dir / f"{video_path.stem}_debug.mp4",
                meta.fps,
                meta.width,
                meta.height,
            )

        frame_idx = 0
        try:
            for result in results:
                detections = _parse_detections(result)

                for det in detections:
                    tid = det["track_id"]
                    if tid is None:
                        continue

                    # Update state machine
                    state_mgr.update(
                        track_id=tid,
                        class_id=det["class_id"],
                        frame_idx=frame_idx,
                        x1=det["x1"],
                        y1=det["y1"],
                        x2=det["x2"],
                        y2=det["y2"],
                        confidence=det["confidence"],
                    )

                    # Update counter
                    counter.update(
                        track_id=tid,
                        class_id=det["class_id"],
                        frame_index=frame_idx,
                    )

                line_counter.update_frame(frame_idx, detections)

                if debug_writer is not None and result.orig_img is not None:
                    vis = draw_detections(result.orig_img, detections, class_names)
                    vis = draw_count_banner(
                        vis,
                        frame_idx,
                        label_tracks=len(state_mgr.coach_label_tracks()),
                        coach_tracks=len(state_mgr.coach_body_tracks()),
                    )
                    debug_writer.write(vis)

                frame_idx += 1
        finally:
            if debug_writer is not None:
                debug_writer.close()

        # ── Finalise ────────────────────────────────────────────────────
        line_cross_result = line_counter.finalize()
        body_states = [
            t
            for t in state_mgr.get_by_class(settings.CLASS_COACH)
            if t.frames_seen >= settings.MIN_TRACK_FRAMES_BODY
        ]
        label_states = state_mgr.coach_label_tracks()
        count_result = counter.finalize(
            body_track_states=body_states,
            label_track_states=label_states,
            line_cross_count=line_cross_result.crossings,
        )

        # Attach full track details for downstream use (Level 2/3 will need them)
        count_result.label_track_details = label_states
        count_result.ocr_label_track_details = state_mgr.label_tracks_for_ocr(
            min_frames=settings.MIN_OCR_TRACK_FRAMES,
        )
        count_result.coach_track_details = body_states
        count_result.track_summary = state_mgr.summary()
        count_result.all_track_states = state_mgr.get_all()

        self._last_counter = counter
        self._last_state_mgr = state_mgr

        return count_result

    # ------------------------------------------------------------------
    # Convenience: detect a single frame (no tracking)
    # ------------------------------------------------------------------

    def detect_frame(self, frame, conf: Optional[float] = None):
        """Detect coach + coach-label in one frame. Returns raw YOLO result."""
        return self.model(frame, conf=conf or self.conf, verbose=False)[0]
