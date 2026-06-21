from fastapi import APIRouter, HTTPException

from app.core.models import CountResponse, TypeCountResponse
from app.tasks.process_video import JobStore

router = APIRouter(prefix="/jobs", tags=["results"])
store = JobStore()


@router.get("/{job_id}/count")
def get_count(job_id: str):
    job = store.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    if job["status"] == "FAILED":
        raise HTTPException(status_code=500, detail=job.get("error_message", "Processing failed"))

    if job["status"] != "COMPLETED" or not job.get("result"):
        return {
            "job_id": job_id,
            "status": job["status"],
            "message": "Still processing. Try again shortly.",
        }

    r = job["result"]
    return CountResponse(
        job_id=job_id,
        total_coaches=r["total_coaches"],
        label_track_count=r["label_track_count"],
        coach_track_count=r["coach_track_count"],
        fallback_count=r["fallback_count"],
        unknown_coach_tracks=r.get("unknown_coach_tracks", []),
    )


@router.get("/{job_id}/type_count")
def get_type_count(job_id: str):
    job = store.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    if job["status"] == "FAILED":
        raise HTTPException(status_code=500, detail=job.get("error_message", "Processing failed"))

    if job["status"] != "COMPLETED" or not job.get("result"):
        return {
            "job_id": job_id,
            "status": job["status"],
            "message": "Still processing. Try again shortly.",
        }

    r = job["result"]
    if "type_counts" not in r:
        raise HTTPException(
            status_code=404,
            detail="Type breakdown not available for this job. Re-process with Level 2 pipeline.",
        )

    return TypeCountResponse(
        job_id=job_id,
        total_coaches=r["total_coaches"],
        label_track_count=r["label_track_count"],
        coach_track_count=r["coach_track_count"],
        fallback_count=r["fallback_count"],
        type_counts=r["type_counts"],
        label_reads=r.get("label_reads", []),
        unknown_coach_tracks=r.get("unknown_coach_tracks", []),
    )
