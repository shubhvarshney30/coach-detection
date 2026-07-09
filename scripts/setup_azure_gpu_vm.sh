#!/usr/bin/env bash
# Setup ATCR on an Azure NC-series GPU VM (T4 / CUDA).
# Run on the VM after SSH is reachable:
#   bash scripts/setup_azure_gpu_vm.sh
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/brainRottedCoder/coach-detection.git}"
INSTALL_DIR="${INSTALL_DIR:-$HOME/coach-detection}"
PYTHON="${PYTHON:-python3}"

echo "=== ATCR GPU VM setup ==="
echo "Install dir: $INSTALL_DIR"

# --- System packages ---
if command -v apt-get >/dev/null 2>&1; then
  sudo apt-get update -qq
  sudo apt-get install -y -qq \
    python3 python3-pip python3-venv git \
    libgl1 libglib2.0-0 ffmpeg \
    nvidia-driver-535 2>/dev/null || true
fi

# --- Clone or update repo ---
if [ -d "$INSTALL_DIR/.git" ]; then
  echo "Updating existing repo..."
  git -C "$INSTALL_DIR" pull --ff-only || true
else
  echo "Cloning repo..."
  git clone "$REPO_URL" "$INSTALL_DIR"
fi

cd "$INSTALL_DIR/atcr-system"

# --- Python venv ---
if [ ! -d venv ]; then
  $PYTHON -m venv venv
fi
# shellcheck disable=SC1091
source venv/bin/activate

pip install --upgrade pip wheel

# --- CUDA-enabled PyTorch (CUDA 12.1 wheels; works on T4) ---
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements-l1.txt
pip install -r requirements-l2.txt

# --- Models ---
python scripts/download_model.py
python scripts/download_ocr_models.py --rapidocr-only || true

# --- Verify GPU ---
echo ""
echo "=== GPU check ==="
nvidia-smi || echo "WARN: nvidia-smi not found — install NVIDIA drivers on the VM"
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
PY

# --- Env file for GPU ---
cat > .env <<'EOF'
YOLO_DEVICE=auto
OCR_GPU=true
EOF
echo "Wrote atcr-system/.env (YOLO_DEVICE=auto, OCR_GPU=true)"

echo ""
echo "=== Done ==="
echo "Start API:"
echo "  cd $INSTALL_DIR/atcr-system && source venv/bin/activate"
echo "  uvicorn app.main:app --host 0.0.0.0 --port 8000"
echo ""
echo "Retrain detector on GPU (optional):"
echo "  python train_detector.py --model yolov8s.pt --device 0 --imgsz 960 --epochs 150"
echo ""
echo "Health check: curl http://localhost:8000/health"
