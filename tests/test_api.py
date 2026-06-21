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
