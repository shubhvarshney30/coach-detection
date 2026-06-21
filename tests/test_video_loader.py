"""
Unit tests for video_loader.
Uses a synthetic tiny video (10 frames) created with OpenCV — no real video needed.
"""
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.pipeline.video_loader import frame_generator, get_video_metadata


def _make_synthetic_video(path: str, n_frames: int = 20, fps: float = 30.0):
    writer = cv2.VideoWriter(
        path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (320, 240),
    )
    for _ in range(n_frames):
        frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_metadata_reads_fps_and_resolution():
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        _make_synthetic_video(tmp.name, n_frames=30, fps=30.0)
        meta = get_video_metadata(tmp.name)
    assert meta.fps == pytest.approx(30.0, abs=1.0)
    assert meta.width == 320
    assert meta.height == 240
    assert meta.total_frames == 30


def test_frame_generator_yields_correct_count():
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        _make_synthetic_video(tmp.name, n_frames=30)
        frames = list(frame_generator(tmp.name, sample_rate=1))
    assert len(frames) == 30


def test_sample_rate_reduces_frames():
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        _make_synthetic_video(tmp.name, n_frames=30)
        frames = list(frame_generator(tmp.name, sample_rate=3))
    # 30 / 3 = 10
    assert len(frames) == 10


def test_generator_yields_bgr_frames():
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        _make_synthetic_video(tmp.name, n_frames=5)
        for idx, ts, frame in frame_generator(tmp.name, sample_rate=1):
            assert frame.ndim == 3
            assert frame.shape[2] == 3
            assert isinstance(ts, float)
            break


def test_file_not_found_raises():
    with pytest.raises(FileNotFoundError):
        get_video_metadata("does_not_exist.mp4")
