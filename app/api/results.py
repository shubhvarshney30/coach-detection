from fastapi import APIRouter, HTTPException

from app.core.models import CountResponse, MultiTrainCountResponse, TrainPassageResponse, TypeCountResponse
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
        deduped_body_count=r.get("deduped_body_count", 0),
        line_cross_count=r.get("line_cross_count", 0),
        count_confidence=r.get("count_confidence", "high"),
        count_methods=r.get("count_methods", {}),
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
        composition=r.get("composition", []),
        composition_coverage=r.get("composition_coverage", 0.0),
        composition_known_count=r.get("composition_known_count", 0),
        composition_coach_count=r.get("composition_coach_count", len(r.get("composition", []))),
        counts_match_total=r.get("counts_match_total", False),
    )


@router.get("/{job_id}/multi_train")
def get_multi_train(job_id: str):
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
    if "trains" not in r:
        raise HTTPException(
            status_code=404,
            detail="Multi-train breakdown not available. Re-process with multi-train pipeline.",
        )

    trains = [
        TrainPassageResponse(
            train_id=t["train_id"],
            lane=t["lane"],
            direction=t["direction"],
            passage_start_frame=t["passage_start_frame"],
            passage_end_frame=t["passage_end_frame"],
            passage_duration_seconds=t["passage_duration_seconds"],
            avg_speed_px_per_sec=t["avg_speed_px_per_sec"],
            label_coverage=t["label_coverage"],
            segmentation_confidence=t["segmentation_confidence"],
            total_coaches=t["total_coaches"],
            label_track_count=t["label_track_count"],
            coach_track_count=t["coach_track_count"],
            fallback_count=t["fallback_count"],
            type_counts=t.get("type_counts", {}),
            composition_coverage=t.get("composition_coverage", 0.0),
            composition_known_count=t.get("composition_known_count", 0),
            counts_match_total=t.get("counts_match_total", False),
        )
        for t in r["trains"]
    ]

    return MultiTrainCountResponse(
        job_id=job_id,
        train_count=r["train_count"],
        total_coaches_all_trains=r["total_coaches_all_trains"],
        trains=trains,
        total_coaches=r.get("total_coaches", r["total_coaches_all_trains"]),
        label_track_count=r.get("label_track_count", 0),
        coach_track_count=r.get("coach_track_count", 0),
        fallback_count=r.get("fallback_count", 0),
    )
