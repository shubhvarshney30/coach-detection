from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import jobs, results
from app.gpu import gpu_status

app = FastAPI(
    title="ATCR System — Level 1 (COUNT)",
    description="Automatic Train Composition Recognition — coach counting MVP",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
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
    }
