"""Extract preview frames from debug videos and write summary JSON."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"


def main() -> None:
    summary = {}
    for jf in sorted(OUT.glob("*_count.json")):
        data = json.loads(jf.read_text(encoding="utf-8"))
        video_path = Path(data["video"])
        summary[str(video_path)] = data["total_coaches"]

        dbg = OUT / f"{video_path.stem}_debug.mp4"
        if not dbg.exists():
            continue
        cap = cv2.VideoCapture(str(dbg))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(total * 0.4)))
        ok, frame = cap.read()
        cap.release()
        if ok:
            preview = OUT / f"{video_path.stem}_preview.jpg"
            cv2.imwrite(str(preview), frame)
            print(f"Preview: {preview.name}")

    summary_path = OUT / "raw_videos_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Summary: {summary_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
