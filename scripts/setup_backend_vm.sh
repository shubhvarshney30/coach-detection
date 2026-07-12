#!/usr/bin/env bash
# Full backend setup on Azure VM: venv, CUDA torch, models, API service.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "=== ATCR backend setup ==="

sudo apt-get update -qq
sudo apt-get install -y -qq python3 python3-venv python3-pip git libgl1 libglib2.0-0 ffmpeg

python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip wheel

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-l1.txt
pip install -r requirements-l2.txt

python scripts/download_model.py
python scripts/download_ocr_models.py --rapidocr-only || true

cat > .env <<'EOF'
YOLO_DEVICE=auto
OCR_GPU=true
EOF

chmod +x scripts/train_yolov8m_gpu.sh scripts/install_api_service.sh

echo "=== GPU ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python - <<'PY'
import torch
print("cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
PY

echo "=== Install API service ==="
bash scripts/install_api_service.sh

echo "=== Backend ready ==="
curl -s http://localhost:8000/health
echo ""
