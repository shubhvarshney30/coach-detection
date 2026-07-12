from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from app.config import settings
from app.pipeline.multi_train_pipeline import run_multi_train_pipeline
from app.pipeline.pipeline import run_level2_pipeline
from app.storage.blob import blob_enabled, upload_bytes, upload_file


class JobStore:
    """File-backed job store (JSON). Replaced by SQLAlchemy in Level 3."""

    def __init__(self, output_dir: Optional[str] = None):
        self.output_dir = Path(output_dir or settings.OUTPUT_DIR)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_file = self.output_dir / "jobs.json"
        self._jobs: Dict[str, Dict[str, Any]] = self._load()

    def _load(self) -> Dict[str, Dict[str, Any]]:
        if self.jobs_file.exists():
            try:
                return json.loads(self.jobs_file.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save(self) -> None:
        self.jobs_file.write_text(
            json.dumps(self._jobs, indent=2, default=str),
            encoding="utf-8",
        )

    def create_job(self, filename: str, video_path: str) -> str:
        ts = datetime.now(timezone.utc)
        job_id = f"job_{ts.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self._jobs[job_id] = {
            "job_id": job_id,
            "status": "PENDING",
            "filename": filename,
            "video_path": video_path,
            "created_at": ts.isoformat(),
            "result": None,
            "error_message": None,
        }
        self._save()
        return job_id

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        # Reload so API routers sharing separate instances still see updates.
        self._jobs = self._load()
        return self._jobs.get(job_id)

    def update(self, job_id: str, **fields: Any) -> None:
        if job_id not in self._jobs:
            raise KeyError(f"Job not found: {job_id}")
        self._jobs[job_id].update(fields)
        self._save()


def process_video_count(job_id: str, video_path: str, store: JobStore) -> None:
    """
    Background task: run Level 2+3 pipeline (includes count + type breakdown).
    Called by FastAPI BackgroundTasks.
    """
    store.update(job_id, status="PROCESSING")

    if settings.MULTI_TRAIN_ENABLED:
        result = run_multi_train_pipeline(
            job_id=job_id,
            video_path=video_path,
            save_debug_video=False,
        )
        suffix = "multi_train"
    else:
        result = run_level2_pipeline(
            job_id=job_id,
            video_path=video_path,
            save_debug_video=False,
        )
        suffix = "type_count"

    out_path = store.output_dir / f"{job_id}_{suffix}.json"
    payload = result.as_dict()
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if settings.BLOB_PERSIST_JOB_RESULTS and blob_enabled():
        upload_bytes(
            f"jobs/{job_id}/result.json",
            json.dumps(payload, indent=2, default=str).encode("utf-8"),
        )
        upload_file(f"jobs/{job_id}/input{Path(video_path).suffix}", Path(video_path))

    if result.status == "COMPLETED":
        store.update(job_id, status="COMPLETED", result=payload)
    else:
        store.update(
            job_id,
            status="FAILED",
            error_message=result.error_message,
        )


def save_upload(filename: str, file_bytes: bytes) -> tuple[str, str]:
    upload_dir = Path(settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name
    dest = upload_dir / safe_name
    if dest.exists():
        dest = upload_dir / f"{dest.stem}_{uuid.uuid4().hex[:6]}{dest.suffix}"
    dest.write_bytes(file_bytes)
    return safe_name, str(dest)
