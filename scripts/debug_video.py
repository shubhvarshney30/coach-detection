"""
Debug visualiser script — saves an annotated video showing:
  - Bounding boxes with track IDs
  - Class labels (coach / coach-label)
  - Confidence scores
  - Live count banner at top

Usage:
    python scripts/debug_video.py --video data/raw_videos/train.mp4
    python scripts/debug_video.py --video train.mp4 --conf 0.3 --show
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import settings
from app.pipeline.counter import CoachCounter
from app.pipeline.track_state import TrackStateManager
from app.pipeline.video_loader import get_video_metadata
from app.pipeline.visualiser import (
    DebugVideoWriter,
    draw_count_banner,
    draw_detections,
)

try:
    from app.pipeline.tracker import _parse_detections, BYTETRACK_CFG
    from ultralytics import YOLO
except ImportError as e:
    sys.exit(f"Import error: {e}")


def main():
    parser = argparse.ArgumentParser(description="Visualise YOLO + ByteTrack on a video")
    parser.add_argument("--video", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--conf", type=float, default=settings.YOLO_CONF)
    parser.add_argument("--min-frames", type=int, default=settings.MIN_TRACK_FRAMES)
    parser.add_argument("--output", default="outputs")
    parser.add_argument(
        "--show", action="store_true", help="Show live window (requires display)"
    )
    args = parser.parse_args()

    video = Path(args.video)
    if not video.exists():
        sys.exit(f"Video not found: {video}")

    model_path = args.model or settings.YOLO_MODEL_PATH
    if not Path(model_path).exists():
        sys.exit(
            f"Model not found: {model_path}\n"
            "Run: python train_detector.py\n"
            "Or: python scripts/demo_pretrained.py --video ..."
        )

    meta = get_video_metadata(video)
    print(f"Video : {video.name}")
    print(f"Size  : {meta.width}x{meta.height} @ {meta.fps:.1f}fps, {meta.duration_seconds:.1f}s")

    model = YOLO(model_path)
    class_names = dict(model.names)

    out_dir = ROOT / args.output
    out_path = out_dir / f"{video.stem}_debug.mp4"
    out_dir.mkdir(parents=True, exist_ok=True)

    state_mgr = TrackStateManager(min_frames=args.min_frames)
    counter = CoachCounter(min_track_frames=args.min_frames)

    tracker_cfg = BYTETRACK_CFG if Path(BYTETRACK_CFG).exists() else "bytetrack.yaml"

    results = model.track(
        source=str(video),
        tracker=tracker_cfg,
        persist=True,
        conf=args.conf,
        stream=True,
        verbose=False,
    )

    frame_idx = 0
    with DebugVideoWriter(out_path, meta.fps, meta.width, meta.height) as writer:
        for result in results:
            frame = result.orig_img
            dets = _parse_detections(result)

            for det in dets:
                tid = det["track_id"]
                if tid is None:
                    continue
                counter.update(tid, det["class_id"], frame_idx)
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

            vis = draw_detections(frame, dets, class_names)
            vis = draw_count_banner(
                vis,
                frame_idx,
                label_tracks=len(state_mgr.coach_label_tracks()),
                coach_tracks=len(state_mgr.coach_body_tracks()),
            )
            writer.write(vis)

            if args.show:
                cv2.imshow("ATCR Debug", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_idx += 1

    if args.show:
        cv2.destroyAllWindows()

    count = counter.finalize()
    print(f"\n--- RESULT ---")
    print(f"  Total coaches  : {count.total_coaches}")
    print(f"  Label tracks   : {count.label_track_count}")
    print(f"  Coach tracks   : {count.coach_track_count}")
    print(f"\nDebug video saved: {out_path}")


if __name__ == "__main__":
    main()
