# Coach Detection — Indian Railways ATCR System

Automatic **Train Composition Recognition (ATCR)** for side-view station footage: detect coaches, count them, and classify types (Sleeper, AC tiers, etc.) using YOLOv8 + ByteTrack + OCR.

**Repository:** [github.com/brainRottedCoder/coach-detection](https://github.com/brainRottedCoder/coach-detection)

---

## Features

| Level | Capability | CLI |
|-------|------------|-----|
| **Level 1 — COUNT** | Detect & count coaches in a passing train | `scripts/run_count.py` |
| **Level 2+3 — TYPE** | Read label plates (OCR) + classify coach types | `scripts/run_type_count.py` |
| **API** | Upload video, poll for results | `uvicorn app.main:app` |

**Model:** YOLOv8n fine-tuned on 2 classes — `coach` (body) and `coach-label` (number plate ROI).

---

## Quick start (3 commands)

Works on **Windows**, **macOS**, and **Linux**. Requires **Python 3.10+**.

```powershell
git clone https://github.com/brainRottedCoder/coach-detection.git
cd coach-detection
.\setup.ps1 -WithTypeDetection    # Windows — or: bash setup.sh --with-type-detection
```

Place your video in `data/raw_videos/`, then run:

```powershell
.\venv\Scripts\Activate.ps1       # macOS/Linux: source venv/bin/activate
python scripts/run_count.py --video data/raw_videos/YOUR_VIDEO.mp4 --save-debug
```

Results are saved to `outputs/YOUR_VIDEO_count.json`. With `--save-debug`, an annotated video is written to `outputs/YOUR_VIDEO_debug.mp4`.

---

## Client guide — full commands

Copy-paste workflow from clone to debug video + JSON output.

### One-time setup (first run only)

**Windows (PowerShell):**

```powershell
git clone https://github.com/brainRottedCoder/coach-detection.git
cd coach-detection
.\setup.ps1 -WithTypeDetection
```

**macOS / Linux:**

```bash
git clone https://github.com/brainRottedCoder/coach-detection.git
cd coach-detection
bash setup.sh --with-type-detection
```

**Manual setup** (if skipping the setup script):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1          # macOS/Linux: source venv/bin/activate
pip install -r requirements-l1.txt
pip install -r requirements-l2.txt
python scripts/download_model.py
python scripts/download_ocr_models.py --rapidocr-only
```

### Before each run

1. Copy your video into `data/raw_videos/`
2. Activate the virtual environment:

```powershell
cd coach-detection
.\venv\Scripts\Activate.ps1          # macOS/Linux: source venv/bin/activate
```

### Option A — Count coaches + debug video

```powershell
python scripts/run_count.py --video data/raw_videos/YOUR_VIDEO.mp4 --save-debug
```

**Outputs:**

| File | Description |
|------|-------------|
| `outputs/YOUR_VIDEO_count.json` | Coach count result |
| `outputs/YOUR_VIDEO_debug.mp4` | Annotated video (boxes, track IDs, live count) |

### Option B — Count + coach types (Sleeper, AC, etc.) + debug video

```powershell
python scripts/run_type_count.py --video data/raw_videos/YOUR_VIDEO.mp4 --save-debug
```

**Outputs:**

| File | Description |
|------|-------------|
| `outputs/YOUR_VIDEO_type_count.json` | Total count + `type_counts` (sleeper, ac_3tier, ac_2tier, ac_1tier, power, unknown) |
| `outputs/YOUR_VIDEO_debug.mp4` | Annotated video |

### Option C — Process all videos in `data/raw_videos/` at once

**Count only:**

```powershell
python scripts/run_raw_videos.py --save-debug
```

**Count + types** (also saves debug videos automatically):

```powershell
python scripts/run_raw_videos.py --type
```

**Outputs:**

| File | Description |
|------|-------------|
| `outputs/<video>_count.json` or `*_type_count.json` | One JSON per video |
| `outputs/<video>_debug.mp4` | One annotated video per video |
| `outputs/raw_videos_summary.json` or `raw_videos_type_summary.json` | Combined summary |

### Open results after a run

```powershell
explorer outputs
start outputs\YOUR_VIDEO_debug.mp4
```

### Quick reference

| Goal | Command |
|------|---------|
| Setup (once) | `.\setup.ps1 -WithTypeDetection` |
| Single video — count + debug | `python scripts/run_count.py --video data/raw_videos/VIDEO.mp4 --save-debug` |
| Single video — types + debug | `python scripts/run_type_count.py --video data/raw_videos/VIDEO.mp4 --save-debug` |
| All videos — count + debug | `python scripts/run_raw_videos.py --save-debug` |
| All videos — types + debug | `python scripts/run_raw_videos.py --type` |

---

## One-time setup (manual)

If you prefer not to use the setup script:

```powershell
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements-l1.txt
python scripts/download_model.py
```

**GPU (optional, faster inference):**

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

**Coach type detection (Level 2+3)** — install OCR dependencies:

```powershell
pip install -r requirements-l2.txt
python scripts/download_ocr_models.py --rapidocr-only
```

---

## Usage

All commands run from the **repository root** with the virtual environment activated.

### Count coaches (Level 1)

```powershell
python scripts/run_count.py --video data/raw_videos/Indian_railways_1.mp4
python scripts/run_count.py --video data/raw_videos/Indian_railways_1.mp4 --save-debug
```

**Output example** (`outputs/Indian_railways_1_count.json`):

```json
{
  "video": "data/raw_videos/Indian_railways_1.mp4",
  "total_coaches": 25,
  "label_track_count": 10,
  "coach_track_count": 32,
  "fallback_count": 15
}
```

### Detect coach types (Level 2+3)

```powershell
python scripts/run_type_count.py --video data/raw_videos/Indian_railways_1.mp4 --save-debug
```

Writes `outputs/<video>_type_count.json` with per-type breakdown and OCR reads.

### Process all videos in a folder

```powershell
python scripts/run_raw_videos.py --save-debug          # count only
python scripts/run_raw_videos.py --type                # count + types + debug videos
```

See [Client guide — full commands](#client-guide--full-commands) above for setup and output details.

### Debug visualisation

```powershell
python scripts/debug_video.py --video data/raw_videos/YOUR_VIDEO.mp4
```

### REST API

```powershell
uvicorn app.main:app --reload --port 8000
```

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/jobs/upload` | POST | Upload `.mp4` / `.avi` / `.mov` / `.mkv` |
| `/jobs/{job_id}` | GET | Job status |
| `/jobs/{job_id}/count` | GET | Count result |

**Example (PowerShell):**

```powershell
curl.exe -X POST "http://localhost:8000/jobs/upload" -F "file=@data/raw_videos/test.mp4"
curl.exe "http://localhost:8000/jobs/<job_id>/count"
```

---

## Pre-trained model

The trained weights live at `models/yolo_coach.pt` (~6 MB).

| Method | When to use |
|--------|-------------|
| **Included in repo** | Default after clone (if committed) |
| **Download script** | Weights missing locally |

```powershell
python scripts/download_model.py
python scripts/download_model.py --tag v1.0.0
```

The script pulls `yolo_coach.pt` from [GitHub Releases](https://github.com/brainRottedCoder/coach-detection/releases).

### Updating the model (maintainers)

After training or updating weights:

```powershell
# 1. Copy best weights (train_detector.py does this automatically)
copy runs\detect\coach_detector\weights\best.pt models\yolo_coach.pt

# 2. Commit the model (tracked via .gitignore exception)
git add models/yolo_coach.pt
git commit -m "Update yolo_coach.pt weights"
git push

# 3. Optional: attach to a GitHub Release for download_model.py fallback
gh release create v1.0.0 models/yolo_coach.pt --title "YOLO coach detector v1.0.0"
```

---

## Project structure

```
coach-detection/              ← repo root (this folder)
├── README.md
├── app/
│   ├── pipeline/             # YOLO, ByteTrack, OCR, counting
│   ├── api/                  # FastAPI routes
│   └── coach_type/           # Type classification & registry
├── scripts/                  # CLI tools (run_count, run_type_count, …)
├── models/
│   └── yolo_coach.pt         # pre-trained detector (download or train)
├── data/
│   ├── raw_videos/           # drop your .mp4 files here (gitignored)
│   ├── coach_registry.json
│   └── detection_dataset/    # YOLO training data (gitignored)
├── cfg/bytetrack_coach.yaml
├── requirements-l1.txt         # core deps (counting)
├── requirements-l2.txt         # + OCR (type detection)
├── setup.ps1 / setup.sh        # one-command local setup
└── train_detector.py           # retrain YOLO
```

Large files (videos, datasets, training runs) are excluded by `.gitignore`. Source code, config, and `models/yolo_coach.pt` are tracked.

---

## Training your own model (optional)

Only needed if you want to retrain or fine-tune. See [LEVEL1_DATASET_GUIDE.md](LEVEL1_DATASET_GUIDE.md) and [DATASETS.md](DATASETS.md).

```powershell
# Extract frames → annotate (Roboflow/CVAT) → prepare split → train
python scripts/extract_frames.py --all --sample-rate 30 --max-frames 50
python scripts/prepare_dataset.py
python train_detector.py --epochs 100 --batch 16
# CPU: python train_detector.py --device cpu --batch 4
```

Evaluate counting accuracy (≥ 95% gate):

```powershell
# Fill data/ground_truth.json from data/ground_truth.template.json
python scripts/evaluate_count.py
```

---

## Requirements

| Component | Version |
|-----------|---------|
| Python | 3.10 – 3.13 |
| PyTorch | ≥ 2.2 |
| Ultralytics (YOLOv8) | ≥ 8.3 |
| OpenCV | ≥ 4.10 |

**Input video:** side-view station footage, 1080p+, ~30 FPS recommended.

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `YOLO model not found` | Run `python scripts/download_model.py` or train with `train_detector.py` |
| OCR fails / no type reads | Run `python scripts/download_ocr_models.py --rapidocr-only` |
| Slow on CPU | Normal for long videos; use GPU PyTorch or reduce video resolution |
| Wrong count | Try `--save-debug`, inspect `outputs/*_debug.mp4`, tune thresholds in `app/config.py` |

---

## Documentation

| File | Description |
|------|-------------|
| [LEVEL1_DATASET_GUIDE.md](LEVEL1_DATASET_GUIDE.md) | Dataset & annotation guide |
| [DATASETS.md](DATASETS.md) | External dataset inventory |
| [scripts/download_model.py](scripts/download_model.py) | Fetch `yolo_coach.pt` from GitHub Releases |

---

## License

See repository license. Model weights and code are provided for research and railway composition analysis use.

---

## Citation

Detection pipeline inspired by Laroca et al., *Automatic License Plate Recognition using YOLO, CRNN and RANSAC* ([arXiv:2010.16307](https://arxiv.org/abs/2010.16307)) — bottom-up detect → track → read → classify strategy adapted for Indian Railways coaches.
