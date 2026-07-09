"""
API tests using FastAPI TestClient.
Does not require a video or trained model — mocks the pipeline.
"""
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint():
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["level"] == 1


def test_upload_rejects_wrong_format():
    r = client.post(
        "/jobs/upload",
        files={"file": ("test.pdf", b"fake", "application/pdf")},
    )
    assert r.status_code == 400
    assert "Unsupported" in r.json()["detail"]


def test_upload_accepts_mp4(tmp_path):
    fake_video = tmp_path / "test.mp4"
    fake_video.write_bytes(b"\x00" * 100)

    with patch("app.api.jobs.process_video_count"):
        r = client.post(
            "/jobs/upload",
            files={"file": ("test.mp4", fake_video.read_bytes(), "video/mp4")},
        )
    assert r.status_code == 200
    data = r.json()
    assert "job_id" in data
    assert data["status"] == "PENDING"


def test_get_unknown_job_returns_404():
    r = client.get("/jobs/nonexistent_job_id_xyz/count")
    assert r.status_code == 404


def test_get_multi_train_unknown_job_returns_404():
    r = client.get("/jobs/nonexistent_job_id_xyz/multi_train")
    assert r.status_code == 404


def test_multi_train_endpoint_completed_job(tmp_path):
    from app.tasks.process_video import JobStore

    store = JobStore(output_dir=str(tmp_path))
    job_id = store.create_job("dual.mp4", str(tmp_path / "dual.mp4"))
    store.update(
        job_id,
        status="COMPLETED",
        result={
            "train_count": 2,
            "total_coaches_all_trains": 40,
            "total_coaches": 40,
            "label_track_count": 30,
            "coach_track_count": 42,
            "fallback_count": 10,
            "trains": [
                {
                    "train_id": 1,
                    "lane": "left_platform",
                    "direction": "left_to_right",
                    "passage_start_frame": 0,
                    "passage_end_frame": 1000,
                    "passage_duration_seconds": 40.0,
                    "avg_speed_px_per_sec": 12.0,
                    "label_coverage": 0.8,
                    "segmentation_confidence": "high",
                    "total_coaches": 22,
                    "label_track_count": 18,
                    "coach_track_count": 24,
                    "fallback_count": 4,
                    "type_counts": {"sleeper": 20, "unknown": 2},
                    "composition_coverage": 0.9,
                    "composition_known_count": 20,
                    "counts_match_total": True,
                },
                {
                    "train_id": 2,
                    "lane": "right_platform",
                    "direction": "right_to_left",
                    "passage_start_frame": 0,
                    "passage_end_frame": 900,
                    "passage_duration_seconds": 36.0,
                    "avg_speed_px_per_sec": 11.0,
                    "label_coverage": 0.7,
                    "segmentation_confidence": "high",
                    "total_coaches": 18,
                    "label_track_count": 12,
                    "coach_track_count": 18,
                    "fallback_count": 6,
                    "type_counts": {"unknown": 18},
                    "composition_coverage": 0.0,
                    "composition_known_count": 0,
                    "counts_match_total": True,
                },
            ],
        },
    )

    with patch("app.api.results.store", store):
        r = client.get(f"/jobs/{job_id}/multi_train")

    assert r.status_code == 200
    data = r.json()
    assert data["train_count"] == 2
    assert data["total_coaches_all_trains"] == 40
    assert len(data["trains"]) == 2


def test_job_status_endpoint(tmp_path):
    fake_video = tmp_path / "v.mp4"
    fake_video.write_bytes(b"\x00" * 100)

    with patch("app.api.jobs.process_video_count"):
        upload = client.post(
            "/jobs/upload",
            files={"file": ("v.mp4", fake_video.read_bytes(), "video/mp4")},
        )
    job_id = upload.json()["job_id"]
    r = client.get(f"/jobs/{job_id}")
    assert r.status_code == 200
    assert r.json()["job_id"] == job_id
