"""
Diagnostic: extract and save label crops from type_count JSON + video.

Usage:
    python scripts/diag_label_crops.py --json outputs/Indian_railways_1_type_count.json ^
                                        --video data/raw_videos/Indian_railways_1.mp4
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.pipeline.tracker import CoachTracker
from app.pipeline.video_loader import read_frame_at
from app.pipeline.label_reader import _preprocess_crop, crop_bbox


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--json", required=True)
    parser.add_argument("--out", default="outputs/diag_crops")
    args = parser.parse_args()

    data = json.loads(Path(args.json).read_text())
    reads = data["label_reads"]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tracker = CoachTracker()
    # Run tracking to get bbox details
    from app.pipeline.track_state import TrackStateManager
    from app.pipeline.tracker import _parse_detections
    video_path = Path(args.video)

    state_mgr = TrackStateManager(min_frames=15)
    results = tracker.model.track(
        source=str(video_path), tracker="bytetrack.yaml",
        persist=True, conf=0.25, iou=0.45, stream=True, verbose=False,
    )
    frame_idx = 0
    for result in results:
        for det in _parse_detections(result):
            tid = det["track_id"]
            if tid is None:
                continue
            state_mgr.update(
                tid, det["class_id"], frame_idx,
                det["x1"], det["y1"], det["x2"], det["y2"], det["confidence"],
            )
        frame_idx += 1

    label_tracks = state_mgr.coach_label_tracks()
    print(f"Label tracks found: {len(label_tracks)}")

    for track in label_tracks:
        if track.best_bbox is None:
            continue
        bbox = track.best_bbox
        frame = read_frame_at(video_path, bbox.frame_idx)
        if frame is None:
            continue

        # Raw crop (10% pad)
        raw = crop_bbox(frame, bbox.x1, bbox.y1, bbox.x2, bbox.y2, pad=0.1)
        # Wide crop (40% pad)
        wide = crop_bbox(frame, bbox.x1, bbox.y1, bbox.x2, bbox.y2, pad=0.4)

        if raw.size == 0:
            continue

        stem = f"track{track.track_id:03d}_fr{bbox.frame_idx}"
        cv2.imwrite(str(out_dir / f"{stem}_raw.jpg"), raw)
        cv2.imwrite(str(out_dir / f"{stem}_wide.jpg"), wide)

        # Preprocessed version
        proc = _preprocess_crop(raw)
        proc_wide = _preprocess_crop(wide)
        cv2.imwrite(str(out_dir / f"{stem}_proc.jpg"), proc)
        cv2.imwrite(str(out_dir / f"{stem}_proc_wide.jpg"), proc_wide)

        # Bbox size info
        h, w = raw.shape[:2]
        print(f"  track {track.track_id:3d} | frame {bbox.frame_idx:4d} | "
              f"raw {w}x{h}px | conf {bbox.confidence:.2f}")

    print(f"\nCrops saved to: {out_dir}/")


if __name__ == "__main__":
    main()
