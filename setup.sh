#!/usr/bin/env bash
# One-command setup for macOS / Linux
# Usage: bash setup.sh
#        bash setup.sh --with-type-detection

set -euo pipefail
cd "$(dirname "$0")"

WITH_TYPE=0
if [[ "${1:-}" == "--with-type-detection" ]]; then
  WITH_TYPE=1
fi

echo ""
echo "=== ATCR Coach Detection — Setup ==="

if ! command -v python3 &>/dev/null && ! command -v python &>/dev/null; then
  echo "ERROR: Python 3.10+ required." >&2
  exit 1
fi

PYTHON=$(command -v python3 || command -v python)

if [[ ! -d venv ]]; then
  echo "Creating virtual environment..."
  "$PYTHON" -m venv venv
fi

# shellcheck disable=SC1091
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-l1.txt

if [[ "$WITH_TYPE" -eq 1 ]]; then
  echo "Installing Level 2+3 (OCR) dependencies..."
  pip install -r requirements-l2.txt
  python scripts/download_ocr_models.py --rapidocr-only
fi

if [[ ! -f models/yolo_coach.pt ]]; then
  echo "Downloading pre-trained model..."
  python scripts/download_model.py
else
  SIZE=$(du -h models/yolo_coach.pt | cut -f1)
  echo "Model found: models/yolo_coach.pt ($SIZE)"
fi

mkdir -p data/raw_videos outputs uploads

echo ""
echo "=== Setup complete ==="
cat <<'EOF'

Next steps:
  1. Copy a video to data/raw_videos/
  2. Run:
       source venv/bin/activate
       python scripts/run_count.py --video data/raw_videos/YOUR_VIDEO.mp4 --save-debug

Optional — coach type detection:
  bash setup.sh --with-type-detection
  python scripts/run_type_count.py --video data/raw_videos/YOUR_VIDEO.mp4

EOF
