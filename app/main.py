from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import jobs, results
from app.config import settings
from app.gpu import gpu_status
from app.storage.blob import sync_model_from_blob

logger = logging.getLogger(__name__)


def _cors_origins() -> list[str]:
    raw = (settings.CORS_ORIGINS or "").strip()
    if not raw or raw == "*":
        return ["*"]
    return [o.strip() for o in raw.split(",") if o.strip()]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if settings.BLOB_SYNC_MODEL_ON_STARTUP:
        ok = sync_model_from_blob()
        if not ok:
            logger.warning(
                "Model sync skipped or failed; ensure %s exists or Blob is configured",
                settings.YOLO_MODEL_PATH,
            )
    yield


app = FastAPI(
    title="ATCR System — Level 1 (COUNT)",
    description="Automatic Train Composition Recognition — coach counting MVP",
    version="0.1.0",
    lifespan=lifespan,
)

_origins = _cors_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(jobs.router)
app.include_router(results.router)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "level": 1,
        "capability": "COUNT",
        "gpu": gpu_status(),
        "model_path": settings.YOLO_MODEL_PATH,
        "blob_configured": bool(
            settings.AZURE_STORAGE_CONNECTION_STRING
            or settings.AZURE_STORAGE_ACCOUNT_URL
        ),
    }
