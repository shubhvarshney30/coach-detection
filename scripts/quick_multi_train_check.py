"""Quick single-video multi-train check."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.pipeline.multi_train_pipeline import run_multi_train_pipeline  # noqa: E402

video = ROOT / "data/raw_videos/Indian_railways_1.mp4"
result = run_multi_train_pipeline(
    job_id="quick_check",
    video_path=video,
    skip_type_detection=True,
)
print(f"status={result.status} train_count={result.train_count} total={result.total_coaches_all_trains}")
for t in result.trains:
    print(f"  T{t.train_id} {t.lane} {t.direction}: {t.total_coaches}")
