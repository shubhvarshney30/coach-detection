from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    UPLOAD_DIR: str = "./uploads"
    OUTPUT_DIR: str = "./outputs"
    YOLO_MODEL_PATH: str = "./models/yolo_coach.pt"
    FRAME_SAMPLE_RATE: int = 3
    YOLO_CONF: float = 0.25        # keep low — label plates are small, need lower conf
    YOLO_IOU: float = 0.45
    TRACK_BUFFER: int = 30
    MIN_TRACK_FRAMES: int = 15     # label plates: 15f is fine (small but stable anchor)
    MIN_TRACK_FRAMES_BODY: int = 50  # coach bodies: need 50f (~2s) to filter fragments
    SHARP_FRAME_COUNT: int = 5
    DATABASE_URL: str = "sqlite:///./atcr.db"

    # Type detection (OCR) — independent from counting thresholds
    MIN_OCR_TRACK_FRAMES: int = 5
    OCR_FRAME_SAMPLES: int = 5
    OCR_CROP_PAD: float = 0.25
    OCR_LANGUAGES: str = "en,hi"

    # Class IDs in trained model (must match data.yaml)
    CLASS_COACH: int = 0
    CLASS_COACH_LABEL: int = 1

    @property
    def project_root(self) -> Path:
        return Path(__file__).resolve().parent.parent


settings = Settings()
