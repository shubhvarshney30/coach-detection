# One-command setup for Windows PowerShell
# Usage: .\setup.ps1
#        .\setup.ps1 -WithTypeDetection   # also installs OCR for Level 2+3

param(
    [switch]$WithTypeDetection
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "`n=== ATCR Coach Detection — Setup ===" -ForegroundColor Cyan

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Error "Python not found. Install Python 3.10+ from https://python.org"
}

if (-not (Test-Path "venv")) {
    Write-Host "Creating virtual environment..." -ForegroundColor Yellow
    python -m venv venv
}

Write-Host "Activating venv and installing dependencies..." -ForegroundColor Yellow
& ".\venv\Scripts\Activate.ps1"
python -m pip install --upgrade pip
pip install -r requirements-l1.txt

if ($WithTypeDetection) {
    Write-Host "Installing Level 2+3 (OCR) dependencies..." -ForegroundColor Yellow
    pip install -r requirements-l2.txt
    python scripts/download_ocr_models.py --rapidocr-only
}

if (-not (Test-Path "models\yolo_coach.pt")) {
    Write-Host "Downloading pre-trained model..." -ForegroundColor Yellow
    python scripts/download_model.py
} else {
    $size = (Get-Item "models\yolo_coach.pt").Length / 1MB
    Write-Host "Model found: models\yolo_coach.pt ($([math]::Round($size, 1)) MB)" -ForegroundColor Green
}

@("data\raw_videos", "outputs", "uploads") | ForEach-Object {
    if (-not (Test-Path $_)) { New-Item -ItemType Directory -Path $_ -Force | Out-Null }
}

Write-Host "`n=== Setup complete ===" -ForegroundColor Green
Write-Host @"

Next steps:
  1. Copy a video to data\raw_videos\
  2. Run:
       .\venv\Scripts\Activate.ps1
       python scripts/run_count.py --video data\raw_videos\YOUR_VIDEO.mp4 --save-debug

Optional — coach type detection:
  .\setup.ps1 -WithTypeDetection
  python scripts/run_type_count.py --video data\raw_videos\YOUR_VIDEO.mp4

"@
