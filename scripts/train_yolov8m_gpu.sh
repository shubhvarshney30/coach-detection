#!/usr/bin/env bash
# Train YOLOv8m on Azure T4 — tuned for coach + coach-label detection.
# Run from atcr-system/ with venv activated.
set -euo pipefail

cd "$(dirname "$0")/.."
source venv/bin/activate

echo "=== YOLOv8m training (T4) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python train_detector.py \
  --model yolov8m.pt \
  --device 0 \
  --imgsz 960 \
  --batch 8 \
  --epochs 150 \
  --patience 30

echo "=== Training complete ==="
ls -lh models/yolo_coach.pt
python - <<'PY'
from ultralytics import YOLO
from pathlib import Path
m = YOLO("models/yolo_coach.pt")
print("Classes:", m.names)
PY
