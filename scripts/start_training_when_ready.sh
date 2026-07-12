#!/bin/bash
set -euo pipefail
cd ~/coach-detection/atcr-system
source venv/bin/activate

echo "[$(date)] Waiting for training dataset..."
while [ "$(find data/detection_dataset/images/train -type f 2>/dev/null | wc -l)" -lt 100 ]; do
  sleep 30
done

echo "[$(date)] Dataset ready — starting YOLOv8m training"
bash scripts/train_yolov8m_gpu.sh 2>&1 | tee ~/train.log

echo "[$(date)] Training done — restarting API"
sudo systemctl restart atcr-api
curl -s http://localhost:8000/health || true
