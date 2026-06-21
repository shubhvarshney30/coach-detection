from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Generator, Iterator, Tuple

import cv2


@dataclass
class VideoMetadata:
    path: str
    fps: float
    width: int
    height: int
    total_frames: int
    duration_seconds: float


def get_video_metadata(path: str | Path) -> VideoMetadata:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    return VideoMetadata(
        path=str(path),
        fps=fps,
        width=width,
        height=height,
        total_frames=total_frames,
        duration_seconds=total_frames / fps if fps else 0.0,
    )


def read_frame_at(path: str | Path, frame_index: int) -> "cv2.Mat | None":
    """Read a single frame by index. Returns None if out of range."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None

def frame_generator(
    path: str | Path,
    sample_rate: int = 1,
) -> Generator[Tuple[int, float, "cv2.Mat"], None, None]:
    """Yield (frame_index, timestamp_seconds, frame_bgr)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % sample_rate == 0:
            yield idx, idx / fps, frame
        idx += 1

    cap.release()


def extract_frames(
    path: str | Path,
    output_dir: str | Path,
    sample_rate: int = 30,
    max_frames: int | None = None,
) -> Iterator[Path]:
    """Save sampled frames to disk for annotation. Returns saved paths."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    video_name = Path(path).stem
    saved = 0

    for idx, _ts, frame in frame_generator(path, sample_rate=sample_rate):
        out_path = output_dir / f"{video_name}_frame_{idx:06d}.jpg"
        cv2.imwrite(str(out_path), frame)
        yield out_path
        saved += 1
        if max_frames and saved >= max_frames:
            break
