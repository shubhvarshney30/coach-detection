from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile

from app.core.models import JobStatusResponse
from app.tasks.process_video import JobStore, process_video_count, save_upload

router = APIRouter(prefix="/jobs", tags=["jobs"])
store = JobStore()


@router.post("/upload")
async def upload_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    allowed = {".mp4", ".avi", ".mov", ".mkv"}
    suffix = "." + file.filename.rsplit(".", 1)[-1].lower() if file.filename else ""
    if suffix not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format. Allowed: {', '.join(sorted(allowed))}",
        )

    content = await file.read()
    filename, video_path = save_upload(file.filename or "video.mp4", content)
    job_id = store.create_job(filename, video_path)

    background_tasks.add_task(process_video_count, job_id, video_path, store)

    return {
        "job_id": job_id,
        "status": "PENDING",
        "filename": filename,
        "message": "Processing started. Poll GET /jobs/{job_id} or /jobs/{job_id}/count",
    }


@router.get("/{job_id}")
def get_job_status(job_id: str):
    job = store.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatusResponse(
        job_id=job_id,
        status=job["status"],
        filename=job["filename"],
        error_message=job.get("error_message"),
    )
