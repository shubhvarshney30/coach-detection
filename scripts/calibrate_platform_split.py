"""Click two platform center points on a video frame to calibrate PLATFORM_SPLIT_X."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate platform split line")
    parser.add_argument("--video", required=True, help="Path to video file")
    parser.add_argument("--frame", type=int, default=0, help="Frame index to display")
    parser.add_argument(
        "--output",
        default="data/camera_calibration.json",
        help="Where to save PLATFORM_SPLIT_X",
    )
    args = parser.parse_args()

    video = Path(args.video)
    if not video.exists():
        raise SystemExit(f"Video not found: {video}")

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {video}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Cannot read frame {args.frame}")

    clicks: list[tuple[int, int]] = []
    window = "Calibrate PLATFORM_SPLIT_X — click LEFT platform center, then RIGHT"

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 2:
            clicks.append((x, y))
            cv2.circle(display, (x, y), 8, (0, 255, 0), -1)
            cv2.imshow(window, display)

    display = frame.copy()
    cv2.putText(
        display,
        "Click LEFT platform center, then RIGHT platform center",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
    )
    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse)
    cv2.imshow(window, display)
    print("Click left platform center, then right platform center. Press any key when done.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    if len(clicks) < 2:
        raise SystemExit("Need two clicks (left platform, then right platform)")

    left_x, _ = clicks[0]
    right_x, _ = clicks[1]
    split_x = (left_x + right_x) / 2.0
    frame_width = frame.shape[1]
    platform_split_x = round(split_x / frame_width, 4)

    out = {
        "video": str(video),
        "frame": args.frame,
        "left_click_x": left_x,
        "right_click_x": right_x,
        "frame_width": frame_width,
        "PLATFORM_SPLIT_X": platform_split_x,
    }

    out_path = ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"PLATFORM_SPLIT_X = {platform_split_x}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
