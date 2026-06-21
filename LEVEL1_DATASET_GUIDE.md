# Level 1 — Dataset & Results Guide

Step-by-step instructions to build the dataset and get counting results.

---

## Part A: Get videos (Day 1)

### Where to find footage

| Source | Search terms | What to pick |
|--------|--------------|--------------|
| YouTube | `Indian train departure side view`, `LHB train passing station`, `Rajdhani departure platform` | 1080p+, side/perpendicular camera |
| Railfan channels | 4K station departure uploads | Best label visibility |
| Self-recorded | Platform side, perpendicular to track | Best ground-truth control |

### Video selection checklist

- [ ] Camera is **side view** (not front/rear angle)
- [ ] Coach **label plate visible** on coach side at least once per coach
- [ ] Resolution **≥ 1080p**
- [ ] Frame rate **≥ 30 FPS**
- [ ] Train moves in **one direction** through frame
- [ ] Duration **30–120 seconds** (enough coaches, not too long)

### Save videos

```text
atcr-system/data/raw_videos/
  train_departure_01.mp4
  train_departure_02.mp4
  ...
```

---

## Part B: Manual ground truth (Day 1)

You cannot measure 95% accuracy without knowing the true count.

1. Open each test video in a player.
2. Pause and count every coach (including EOG/loco if in frame — be consistent).
3. Create `data/ground_truth.json`:

```json
{
  "videos": [
    { "path": "data/raw_videos/train_departure_01.mp4", "coach_count": 22 },
    { "path": "data/raw_videos/train_departure_02.mp4", "coach_count": 18 }
  ]
}
```

---

## Part C: Build annotation dataset (Days 2–5)

### C.1 Extract frames

```powershell
cd atcr-system
venv\Scripts\activate
python scripts/extract_frames.py --all --sample-rate 30 --max-frames 50
```

- `--sample-rate 30` = 1 frame per second at 30 FPS
- `--max-frames 50` = cap per video (adjust up to reach 300–500 total)

Output: `data/frames/*.jpg`

### C.2 Annotate with Roboflow (recommended)

1. Go to [roboflow.com](https://roboflow.com) → create free project.
2. Project type: **Object Detection**.
3. Upload images from `data/frames/`.
4. Create **2 classes**:
   - `coach`
   - `coach-label`
5. Draw boxes:
   - **coach**: tight box around entire coach body (side panel)
   - **coach-label**: tight box around the small text plate (S1, B2, EOG area)

#### Annotation tips

| Class | Box should cover | Common mistake |
|-------|------------------|----------------|
| `coach` | Full coach side from buffer to buffer | Box too small / includes platform |
| `coach-label` | Only the painted code plate | Box includes whole coach |

6. Annotate until you have **300–500 images** with at least one box each.
7. Generate dataset → Export → **YOLOv8** format.
8. Download and unzip into:

```text
data/detection_dataset/images/   (*.jpg)
data/detection_dataset/labels/   (*.txt, one per image)
```

### C.2 Alternative: CVAT

1. [cvat.ai](https://www.cvat.ai) → create project → add labels `coach`, `coach-label`.
2. Upload frames, annotate, export **YOLO 1.1**.
3. Place images/labels in same folders as above.

### C.3 YOLO label format (reference)

Each `labels/frame_000123.txt` line:
```text
<class_id> <x_center> <y_center> <width> <height>
```
All values normalized 0–1. Class 0 = coach, 1 = coach-label.

### C.4 Train/val split

```powershell
python scripts/prepare_dataset.py --val-ratio 0.15
```

Creates:
```text
data/detection_dataset/images/train/
data/detection_dataset/images/val/
data/detection_dataset/labels/train/
data/detection_dataset/labels/val/
data/detection_dataset/data.yaml
```

---

## Part D: Train detector (Days 5–7)

```powershell
python train_detector.py --epochs 100 --batch 16 --device 0
```

| Flag | CPU/no GPU | With GPU |
|------|------------|----------|
| `--device` | `cpu` | `0` |
| `--batch` | `4` | `16` |
| `--epochs` | `50` (faster test) | `100` |

After training:
- Weights: `models/yolo_coach.pt`
- Metrics: `runs/detect/coach_detector/`

**Target metrics before counting:**
- `coach` recall ≥ 85%
- `coach-label` recall ≥ 80%

---

## Part E: Get counting results (Day 7+)

### E.1 Single video (CLI)

```powershell
python scripts/run_count.py --video data/raw_videos/train_departure_01.mp4
```

Output:
```text
--- COUNT RESULT ---
  Total coaches:      22
  Label ROI tracks:   21
  Coach bbox tracks:  22
  Fallback added:     1
```

JSON saved: `outputs/train_departure_01_count.json`

### E.2 Debug video with boxes

```powershell
python scripts/run_count.py --video data/raw_videos/train_departure_01.mp4 --save-debug
```
Tracked video saved under `outputs/tracked/`.

### E.3 Evaluate all ground-truth videos

```powershell
python scripts/evaluate_count.py
```

Example output:
```text
Video                              GT Pred   OK
------------------------------------------------
data/raw_videos/video1.mp4         22   22  YES
data/raw_videos/video2.mp4         18   17   NO
------------------------------------------------
Accuracy: 1/2 = 50.0%
Level 1 gate (>= 95%): FAIL
```

**Pass gate:** accuracy ≥ 95% → proceed to Level 2.

### E.4 API workflow

```powershell
uvicorn app.main:app --reload --port 8000
```

1. Upload: `POST http://localhost:8000/jobs/upload` (multipart file)
2. Poll: `GET http://localhost:8000/jobs/{job_id}`
3. Result: `GET http://localhost:8000/jobs/{job_id}/count`

---

## Part F: If counting is wrong — tune these

| Symptom | Fix |
|---------|-----|
| Double count | Increase `--min-frames` (e.g. 20–25) |
| Missed coaches | Lower `YOLO_CONF` in `app/config.py` (e.g. 0.15) |
| Label tracks sparse | Annotate more `coach-label` examples; retrain |
| Short false tracks | Increase `MIN_TRACK_FRAMES` |
| Blurry video | Use sharper source footage; higher FPS |

---

## Level 1 completion checklist

- [ ] 5+ videos in `data/raw_videos/`
- [ ] `data/ground_truth.json` filled for 3+ videos
- [ ] 300–500 frames annotated (coach + coach-label)
- [ ] `models/yolo_coach.pt` trained
- [ ] `python scripts/evaluate_count.py` → **≥ 95% accuracy**
- [ ] Ready for Level 2 (READ)
  