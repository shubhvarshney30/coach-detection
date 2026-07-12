from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    UPLOAD_DIR: str = "./uploads"
    OUTPUT_DIR: str = "./outputs"
    YOLO_MODEL_PATH: str = "./models/yolo_coach.pt"
    # auto | cpu | 0 | cuda — auto picks GPU when torch.cuda.is_available()
    YOLO_DEVICE: str = "auto"
    OCR_GPU: bool = True
    FRAME_SAMPLE_RATE: int = 3
    YOLO_CONF: float = 0.25        # keep low — label plates are small, need lower conf
    YOLO_IOU: float = 0.45
    TRACK_BUFFER: int = 30
    MIN_TRACK_FRAMES: int = 15     # label plates: 15f is fine (small but stable anchor)
    MIN_TRACK_FRAMES_BODY: int = 50  # coach bodies: ~2s @ 25fps — filters short ghosts
    DEDUP_GAP_FRAMES: int = 100    # merge fragments across longer pillar occlusions
    DEDUP_CY_BAND_PX: float = 100.0
    DEDUP_CX_BAND_PX: float = 180.0
    DEDUP_PREDICT_CX_PX: float = 220.0  # allow merge if predicted cx is near next start
    LINE_CROSS_X: float = 0.5
    # Global debounce: coaches often pass every ~0.5–1.2s; 0.55s blocks ID-switch
    # doubles without skipping consecutive coaches on faster trains.
    LINE_CROSS_DEBOUNCE_SEC: float = 0.55
    LINE_CROSS_MIN_TRACK_FRAMES: int = 8  # ignore crossings from brand-new ghost IDs
    COUNT_AGREEMENT_TOLERANCE: int = 2
    COUNT_PRIMARY: str = "line_cross"  # line_cross | ensemble | label_primary
    # Count policy: GT currently includes engine. Set False to exclude loco heuristically.
    COUNT_INCLUDES_ENGINE: bool = True
    LOCO_FILTER_ENABLED: bool = True
    LOCO_ASPECT_RATIO_MAX: float = 1.35  # loco boxes often squarer / taller than coaches
    LOCO_MIN_AREA_RATIO: float = 0.85    # among early tracks, keep largest as loco candidate
    SHARP_FRAME_COUNT: int = 5
    DATABASE_URL: str = "sqlite:///./atcr.db"

    # Azure Blob (optional locally; required on Container Apps for model sync)
    AZURE_STORAGE_CONNECTION_STRING: str = ""
    AZURE_STORAGE_ACCOUNT_URL: str = ""  # e.g. https://atcrstore.blob.core.windows.net
    BLOB_CONTAINER: str = "atcr"
    MODEL_BLOB_PATH: str = "models/yolo_coach.pt"
    BLOB_SYNC_MODEL_ON_STARTUP: bool = True
    BLOB_PERSIST_JOB_RESULTS: bool = True

    # Comma-separated origins; empty = allow all (local dev). Production: Vercel URL.
    CORS_ORIGINS: str = "https://coach-frontend-eta.vercel.app,http://localhost:3000"

    # Type detection (OCR) — independent from counting thresholds
    MIN_OCR_TRACK_FRAMES: int = 5
    OCR_FRAME_SAMPLES: int = 5
    OCR_CROP_PAD: float = 0.25
    OCR_LANGUAGES: str = "en,hi"

    # Class IDs in trained model (must match data.yaml)
    CLASS_COACH: int = 0
    CLASS_COACH_LABEL: int = 1

    # Multi-train segmentation (post-tracking)
    MULTI_TRAIN_ENABLED: bool = True
    TRAIN_GAP_SECONDS: float = 20.0
    DIRECTION_VELOCITY_THRESH: float = 0.5
    PLATFORM_SPLIT_X: float = 0.5
    PLATFORM_SPLIT_Y: float = 0.5
    MIN_TRAIN_TRACKS: int = 3
    STATIONARY_VELOCITY_THRESH: float = 0.3

    @property
    def project_root(self) -> Path:
        return Path(__file__).resolve().parent.parent


settings = Settings()
