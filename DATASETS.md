# Downloaded Datasets — Inventory & Usage

This document describes every external dataset currently available in the project, how each maps to the ATCR Level 1 classes (`coach`, `coach-label`), and the recommended training workflow.

Run analysis anytime:

```powershell
python scripts/analyze_dataset.py --dataset data/detection_dataset/RailCarsV2_3.yolov8
python scripts/analyze_dataset.py --dataset data/detection_dataset/Train.yolov8
python scripts/analyze_dataset.py --all
```

---

## Summary

| Dataset | Images | Boxes | Classes | Val split | ATCR `coach` | ATCR `coach-label` |
|---------|-------:|------:|--------:|:---------:|:------------:|:------------------:|
| **RailCarsV2_3** | 2,376 | 6,699 | 18 | No (train only) | Remap all → `coach` | None |
| **Train** | 60 | 163 | 3 | Yes (12 val) | `Wagon`, `Electric-Railcar` → `coach` | None |
| **Rail Freight** | 81 | 316 | 7 freight types | No | Remap all → `coach` | None |
| **Indian Railway** | 1,502 | 320 bbox + 1,690 poly | 3 | Yes (142 val, 83 test) | `Train`, `Train_Side_View` → `coach` | None |
| **Combined (available now)** | **~4,019** | **~8,498+ boxes** | — | Mixed | Pre-train + **Indian fine-tune** | **Still 0 — must annotate** |

**Critical gap:** None of these datasets include `coach-label` (the small ID plate). Label-primary counting from the Laroca paper requires you to annotate that class on Indian Railways footage.

---

## 1. RailCarsV2_3 (primary pre-training dataset)

| Property | Value |
|----------|-------|
| **Zip** | `data/detection_dataset/RailCarsV2_3.yolov8.zip` (1.14 GB) |
| **Extracted** | `data/detection_dataset/RailCarsV2_3.yolov8/` |
| **Format** | YOLOv8 (standard axis-aligned boxes) |
| **License** | CC BY 4.0 |
| **Source** | [Roboflow — railcarsv2_3](https://universe.roboflow.com/battlegroundzone/railcarsv2_3-vqpra) |

### Splits

| Split | Images |
|-------|-------:|
| train | 2,376 |
| valid | — |
| test | — |

Roboflow `data.yaml` references `valid/` and `test/` but only `train/` is present. Use `prepare_dataset.py` to create a val split.

### Classes (18)

| Class | Boxes | Map to ATCR |
|-------|------:|-------------|
| `coveredhopper` | 965 | `coach` |
| `boxcar` | 886 | `coach` |
| `tanker` | 798 | `coach` |
| `engine` | 582 | `coach` (exclude from count at inference if needed) |
| `autorack` | 447 | `coach` |
| `wlumber` | 429 | `coach` |
| `intermodal2` | 436 | `coach` |
| `uwlumber` | 296 | `coach` |
| `semitrailer` | 294 | `coach` |
| `centerbeam` | 299 | `coach` |
| `opentophopper` | 283 | `coach` |
| **`passcar`** | **272** | **`coach` (closest to passenger coaches)** |
| `gondola` | 209 | `coach` |
| `intermodal1` | 204 | `coach` |
| `referbox` | 155 | `coach` |
| `flatcar` | 56 | `coach` |
| **`passengine`** | **53** | **`coach` (loco — filter at count time)** |
| `flatweqmnt` | 35 | `coach` |

### Image properties

- Resolution: **1920×1080** (all images)
- Avg boxes/image: **2.82** (max 12)
- Quality: clean labels, 1 empty label file, no format errors

### Usefulness for ATCR

| Helps | Does not help |
|-------|---------------|
| Large-scale `coach` body pre-training (exceeds 300–500 target) | `coach-label` detection |
| Better than COCO generic `train` class | Direct accuracy on Indian LHB/ICF coaches |
| Standard YOLOv8 — works with existing `train_detector.py` | Distinguishing locomotive vs coach at count time (needs post-filter) |

**Best role:** Foundation weights for `models/yolo_coach.pt` before fine-tuning on Indian data.

---

## 2. Train (supplementary dataset)

| Property | Value |
|----------|-------|
| **Zip** | `data/detection_dataset/Train.yolov8.zip` (74 MB) |
| **Extracted** | `data/detection_dataset/Train.yolov8/` |
| **Format** | YOLOv8 |
| **License** | CC BY 4.0 |
| **Source** | [Roboflow — train-pp3z6](https://universe.roboflow.com/battlegroundzone/train-pp3z6-2oypr) |

### Splits

| Split | Images |
|-------|-------:|
| train | 48 |
| valid | 12 |
| test | — |

Comes with a built-in **80/20 train/val split**.

### Classes (3)

| Class | Boxes | Map to ATCR |
|-------|------:|-------------|
| `Electric-Railcar` | 79 | `coach` |
| `Wagon` | 73 | `coach` |
| `Tram` | 11 | skip or `coach` (low relevance for mainline trains) |

### Image properties

- Mixed resolutions: 2048×1536 (52), 2592×1944 (3), 640×480 (2), others
- Avg boxes/image: **2.72** (max 9)
- Quality: clean labels, no errors

### Usefulness for ATCR

| Helps | Does not help |
|-------|---------------|
| Adds diversity (different camera angles / resolutions) | Large-scale training (only 60 images) |
| `Wagon` class is semantically close to `coach` | `coach-label` annotations |
| Ready val split for quick experiments | Indian Railways-specific appearance |

**Best role:** Merge into combined pre-training set; useful for fine-tuning experiments, not sufficient alone.

---

## 3. Rail Freight (YOLOv8 — ready to merge)

| Property | Value |
|----------|-------|
| **Zip** | `data/detection_dataset/Rail Freight.yolov8.zip` (39.5 MB) |
| **Extracted** | `data/detection_dataset/Rail Freight.yolov8/` |
| **Format** | YOLOv8 (standard axis-aligned boxes — compatible with YOLOv5 label layout) |
| **License** | CC BY 4.0 |
| **Source** | [Roboflow — rail-freight-7r5h4](https://universe.roboflow.com/battlegroundzone/rail-freight-7r5h4-pnuab) |

> **Note:** Old COCO export at `data/frames/Rail Freight.v1i.coco/` has been removed.
> This YOLOv8 version replaces it — no conversion step needed.

### Splits

| Split | Images |
|-------|-------:|
| train | 81 |
| valid | — |
| test | — |

### Classes (7)

| Class | Boxes | Map to ATCR |
|-------|------:|-------------|
| `flatbed-wagon` | 144 | `coach` |
| `container-large` | 134 | `coach` |
| `container-small` | 12 | `coach` |
| `locomotive` | 11 | `coach` (filter at count time) |
| `tank` | 8 | `coach` |
| `box-wagon` | 6 | `coach` |
| `bulk` | 1 | `coach` |

### Image properties

- Resolution: **1920×1080** (all 81 images)
- Avg boxes/image: **3.90** (max 7)
- Quality: clean labels, no errors
- Footage: Australian Aurizon container/freight trains (video frame extracts)

### Usefulness for ATCR

| Helps | Does not help |
|-------|---------------|
| Side-view moving train sequences — good for tracking-style frames | Indian passenger coach appearance |
| Ready YOLOv8 format — merge directly with RailCarsV2_3 | `coach-label` plate detection |
| Higher boxes/image (3.9 avg) than RailCarsV2_3 (2.8 avg) | Passenger coach counting accuracy |

**Best role:** Supplementary merge dataset — adds contiguous video-frame diversity for ByteTrack-style training data.

---

## 4. Indian Railway (domain-specific — highest value for ATCR)

| Property | Value |
|----------|-------|
| **Zip** | `data/detection_dataset/Indian Railway.yolov8.zip` (4.28 GB) |
| **Extracted** | `data/detection_dataset/Indian Railway.yolov8/` |
| **Format** | YOLOv8 — **mixed bbox + polygon labels** |
| **License** | CC BY 4.0 |
| **Source** | [Roboflow — indian-railway-lko7f](https://universe.roboflow.com/battlegroundzone/indian-railway-lko7f) |

> **Extraction note:** Use `python scripts/extract_zip.py` on Windows — PowerShell `Expand-Archive` fails on long filenames in this zip.

### Splits

| Split | Images | Labels |
|-------|-------:|-------:|
| train | 1,277 | 1,287 |
| valid | 142 | 143 |
| test | 83 | 84 |
| **Total** | **1,502** | **1,514** |

Comes with built-in **train / valid / test** splits. Small image/label count mismatches (56 missing labels, 68 orphan labels).

### Classes (3)

| Class | Bbox count | Polygon count | Map to ATCR |
|-------|----------:|-------------:|-------------|
| **`Train_Side_View`** | 40 | **1,002** | **`coach` (best class for counting)** |
| `Train` | 178 | 665 | `coach` |
| `People` | 102 | 23 | **Skip** (not a rail car) |

### Label format warning

Most annotations (1,327 images) use **polygon format** (9+ values per line), not standard 5-value bboxes:

```text
# Standard bbox (224 images, 320 boxes):
1 0.489 0.485 0.021 0.050

# Polygon (1,327 images, 1,690 segments):
1 0.401 0.369 0.398 0.385 0.394 0.452 ... (many x,y pairs)
```

**Before training:** convert polygons → axis-aligned bboxes (min/max of polygon points), or use only the 224 bbox-annotated images.

### Image properties

- Mixed resolutions: 4032×3024 (557), 4032×1816 (244), 2296×4080 (130), 640×640 (51), etc.
- Avg bbox/image: **1.39** (sparse bbox annotations)
- Includes phone photos (`IMG_20250308_*`), video frames (`videoplayback`, `Vande Bharat Express`)

### Usefulness for ATCR

| Helps | Does not help |
|-------|---------------|
| **Indian Railways domain** — best match for your test videos | `coach-label` ID plate detection |
| `Train_Side_View` — directly aligned with side-view counting camera | Per-coach counting (whole-train boxes, not individual coaches) |
| Large image count (1,502) with val/test splits | Ready-to-train without polygon→bbox conversion |
| Video frame extracts from Indian train footage | Dense per-coach bbox labels |

**Best role:** Fine-tune after RailCarsV2_3 pre-training. Convert polygons to bboxes to unlock 1,690 extra `Train` / `Train_Side_View` annotations.

---

## Recommended training strategy

### Phase 1 — Pre-train `coach` body detection (can do now)

```text
RailCarsV2_3 (2,376)  ─┐
Train (60)            ─┼→  remap all classes → coach (class 0)
Rail Freight (81)     ─┘
        ↓
  train_detector.py   → base weights
        ↓
Indian Railway (1,502) → convert polygons → bboxes, map Train_Side_View/Train → coach
        ↓
  fine-tune           → models/yolo_coach.pt (Indian-aware)
```

### Phase 2 — Add `coach-label` (required for counting gate)

1. Extract frames from your Indian Railways videos (`Indian_railways_1.mp4`, etc.)
2. Annotate in Roboflow:
   - `coach` — full coach body
   - `coach-label` — small ID plate (S1, B2, EOG area)
3. Export YOLOv8 and **fine-tune** on top of Phase 1 weights
4. Target: `coach-label` recall ≥ 80%

### Phase 3 — Evaluate counting

```powershell
python scripts/run_count.py --video uploads/Indian_railways_1.mp4 --save-debug
python scripts/evaluate_count.py
```

Gate: ≥ 95% counting accuracy on ground-truth videos.

---

## Class remapping reference

ATCR `data.yaml` target:

```yaml
names:
  0: coach
  1: coach-label
```

| Source class | → ATCR class |
|--------------|-------------|
| Any rail car / wagon / passcar / wagon body | `coach` (0) |
| Coach ID plate / label text area | `coach-label` (1) — **not in any downloaded dataset** |
| `Tram` (Train dataset) | Skip or map to `coach` (optional) |
| `engine` / `passengine` / `locomotive` | Map to `coach` for detection; exclude from coach count at inference |

---

## What you still need to provide

| Item | Status | Priority |
|------|--------|----------|
| Indian coach images with `coach-label` boxes | Missing | **Critical** |
| Indian coach `coach` body boxes | Partial (`passcar` only) | High |
| Ground-truth video counts | Template exists | High |
| More video test footage | 2 videos present | Medium |

---

## File layout after extraction

```text
data/detection_dataset/
  RailCarsV2_3.yolov8.zip          # 1.14 GB archive
  RailCarsV2_3.yolov8/
    data.yaml
    train/images/   (2376 jpg)
    train/labels/   (2376 txt)
  Train.yolov8.zip                 # 74 MB archive
  Train.yolov8/
    data.yaml
    train/images/   (48)
    train/labels/   (48)
    valid/images/   (12)
    valid/labels/   (12)
  Rail Freight.yolov8.zip          # 39.5 MB archive
  Rail Freight.yolov8/
    data.yaml
    train/images/   (81)
    train/labels/   (81)
  data.yaml                        # ATCR target schema (coach + coach-label)
```
