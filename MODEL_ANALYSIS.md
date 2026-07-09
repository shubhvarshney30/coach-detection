# ATCR Coach Detection — Full Model Analysis

**System:** Automatic Train Composition Recognition (ATCR)  
**Model:** `models/yolo_coach.pt` (YOLOv8n, 2 classes)  
**Date:** June 2026  
**Videos analysed:** `data/raw_videos/*.mp4`

---

## 1. Executive summary

This system analyses side-view station video of a passing train and produces:

| Output | Description |
|--------|-------------|
| **Total coach count** | Number of coaches that passed the camera |
| **Type breakdown** | Sleeper, AC 3-tier, AC 2-tier, AC 1-tier, General, Power, Unknown |
| **Ordered composition** | Rake sequence in passage order (position 1 → N) |
| **Debug video** | Annotated MP4 with boxes, track IDs, live count |

The pipeline runs in **three levels**:

1. **Level 1 — COUNT:** YOLOv8 + ByteTrack → unique coach count  
2. **Level 2 — READ:** OCR on coach-label plates → raw text + coach codes  
3. **Level 3 — CLASSIFY:** Multi-signal voting + sequence inference + rake templates → full composition  

**Key guarantee (Level 3):** `len(composition) == sum(type_counts) == total_coaches`

---

## 2. Detection model

### 2.1 YOLOv8 detector

| Property | Value |
|----------|-------|
| Architecture | YOLOv8n (nano) |
| Weights | `models/yolo_coach.pt` (~6 MB) |
| Classes | `0: coach` (full body), `1: coach-label` (number plate ROI) |
| Input size | 640×640 |
| Confidence threshold | 0.25 (low — small label plates need sensitivity) |
| IoU threshold | 0.45 |

The model was fine-tuned on Indian Railways footage plus merged public rail datasets (RailCarsV2, Train.yolov8). See `LEVEL1_DATASET_GUIDE.md` for training details.

### 2.2 ByteTrack multi-object tracking

Each detected box receives a **persistent track ID** across frames using ByteTrack (`cfg/bytetrack_coach.yaml`).

| Track type | Min frames to count | Purpose |
|------------|---------------------|---------|
| `coach-label` | 15 frames (~0.6 s @ 25 fps) | Primary counting anchor |
| `coach` (body) | 50 frames (~2 s @ 25 fps) | Fallback when label not visible |

Label plates are small and stable → fewer track fragments. Coach bodies fragment more (pillars, occlusion) → higher frame threshold.

---

## 3. Level 1 — Coach counting algorithm

### 3.1 Strategy (Laroca et al. arXiv:2010.16307)

```
PRIMARY  : Count valid coach-label ROI tracks
FALLBACK : Add coaches whose body was seen but label plate never appeared
EDGE     : If zero labels, use coach body count only (all marked unknown)
```

### 3.1.1 When labels exist

```
unlabelled_bodies = max(0, coach_body_tracks - label_tracks)
fallback          = round(unlabelled_bodies / 1.5)   # fragmentation correction
total_coaches     = label_tracks + fallback
```

The `/1.5` factor accounts for ByteTrack splitting one physical coach into ~1.5 body track IDs when pillars cause brief occlusions.

### 3.1.2 When no labels exist

```
total_coaches = coach_body_tracks
(all coaches marked unknown for type detection)
```

### 3.1.3 Implementation

- **File:** `app/pipeline/counter.py` → `CoachCounter.finalize()`
- **Tracker:** `app/pipeline/tracker.py` → `CoachTracker.count_coaches_in_video()`

---

## 4. Level 2 — Label OCR & type signals

### 4.1 OCR pipeline

For each `coach-label` track (≥5 frames for OCR):

1. Sample up to **5 best frames** (highest detection confidence, distinct frames)
2. Crop label ROI with 25% padding
3. Run OCR (EasyOCR if models available, else **RapidOCR** ONNX offline)
4. Parse raw text into signals

**File:** `app/pipeline/level2_reader.py`, `app/pipeline/label_reader.py`

### 4.2 Signal extraction

From OCR text, extract (`app/coach_type/signals.py`):

| Signal | Example | Use |
|--------|---------|-----|
| Coach codes | S4, B2, 3A, GS, EOG | Direct type mapping |
| Class text | SLEEPER, AC THREE TIER | Explicit class on plate |
| Capacity | 72 BERTH, 46 SEAT | Type hint (72 → sleeper) |
| Coach number | 194321 | Lookup in `data/coach_registry.json` |

### 4.3 Multi-signal voting

`app/coach_type/voting.py` combines signals with weights:

| Source | Weight |
|--------|--------|
| coach_code | 1.00 |
| class_text | 1.00 |
| coach_number (registry) | 0.98 |
| capacity | 0.95 |

Winner becomes the canonical type.

### 4.4 Coach code → type mapping

| Code pattern | Coach type |
|--------------|------------|
| S1–S12, SL | `sleeper` |
| B1–B6, 3A | `ac_3tier` |
| A1–A4, 2A | `ac_2tier` |
| H1–H2, 1A | `ac_1tier` |
| GS, GEN | `general` |
| EOG, SLR, PC | `power` |
| WAP, WDP, WAG | `engine` |

**File:** `app/pipeline/type_normaliser.py`, `app/coach_type/voting.py`

---

## 5. Level 3 — Sequence inference & rake composition

### 5.1 Problem

OCR often misses coaches (blur, angle, distance). Example: reads **S1** then **S3** but skips **S2**. Count is still correct (25 coaches) but type sequence has gaps.

### 5.2 Sequence gap-fill

**File:** `app/pipeline/sequence_infer.py`

```
Sorted by frame_index (train passage order):

  S1  →  [unknown]  →  S3
         infer S2 (sleeper), confidence 0.75, source: gap_infer
```

Rules:
- Same prefix (S→S, B→B): fill missing numbers if unknown count == gap size
- Cross-boundary (S11 → ? → B1): infer S12 if exactly one unknown between

### 5.3 Rake composer (body + label merge)

**File:** `app/pipeline/rake_composer.py`

```
1. Pair each valid label track with nearest coach body track (frame overlap + cx proximity)
2. Add fallback body tracks (no label seen) as unknown slots
3. Sort all slots by frame_index
4. Resize to exactly total_coaches (trim duplicates / pad gaps)
5. Apply template alignment for remaining unknowns
6. Output composition[N] where N == total_coaches
```

**Slot sources:** `ocr` | `gap_infer` | `template` | `body_fallback` | `unknown`

### 5.4 Rake templates

**File:** `app/pipeline/rake_templates.py`

Coarse Indian Railways patterns (Express LHB, Express ICF, Rajdhani, Mail). Used only when:
- Direct OCR failed
- Numeric gap-fill could not apply
- Neighbor coaches share the same type (e.g. unknown between two sleepers → sleeper)

Template fill confidence: **0.60**. Synthetic padding slots are never template-filled.

### 5.5 Reconciliation metrics

| Metric | Meaning |
|--------|---------|
| `composition_coach_count` | Slots in ordered composition |
| `composition_known_count` | Slots with type ≠ unknown |
| `composition_coverage` | known / total_coaches |
| `inferred_count` | Slots filled by gap or template inference |
| `counts_match_total` | `sum(type_counts) == total_coaches` |

---

## 6. End-to-end pipeline diagram

```mermaid
flowchart TB
    Video[Input MP4] --> YOLO[YOLOv8 Detection]
    YOLO --> ByteTrack[ByteTrack IDs]
    ByteTrack --> Counter[CoachCounter]
    Counter --> CountResult["total_coaches, label/body tracks"]

    ByteTrack --> OCRTracks[Label track crops]
    OCRTracks --> OCR[RapidOCR / EasyOCR]
    OCR --> Signals[Signal extraction]
    Signals --> Voting[Multi-signal voting]

    CountResult --> Composer[RakeComposer]
    Voting --> Composer
    Composer --> SeqInfer[Sequence gap-fill]
    SeqInfer --> Templates[Rake templates]
    Templates --> Output["composition + type_counts + debug MP4"]
```

---

## 7. Detection results — all raw videos

> **Note:** Batch re-run may still be in progress. Check `outputs/*_type_count.json` and `outputs/*_debug.mp4` for latest files.

### 7.1 Summary table

| Video | Duration | Resolution | Total coaches | Label tracks | Body tracks | Fallback | Type breakdown | Coverage | Processing |
|-------|----------|------------|---------------|--------------|-------------|----------|----------------|----------|------------|
| `Indian_railways_1.mp4` | 90.2 s | 1920×1080 | **25** | 10 | 32 | 15 | sleeper 15, power 5, unknown 5 | **80%** | ~22 min (CPU) |
| `indian_railway_2.mp4` | 107.6 s | 1280×720 | **23** | 13 | 28 | 10 | unknown 23 | **0%** | ~41 min (CPU) |
| `indian_railway_4.mp4` | 59.9 s | 768×432 | **25** | 25 | 24 | 0 | *(pending latest run)* | — | — |
| `Indian_Railways_3.mp4` | 66.2 s | 1280×720 | **8** | 4 | 10 | 4 | *(pending latest run)* | — | — |

### 7.2 Indian_railways_1.mp4 — detailed

**Counting:**
- 10 label-plate tracks detected and counted
- 15 additional coaches added via body-track fallback (plates not visible)
- Total: **25 coaches**

**Type classification:**
- Direct OCR on labels mostly failed (locomotive text WDP4D, numbers — not coach plate codes)
- Template + neighbor inference upgraded many unknown slots to **sleeper** (adjacent sleeper context)
- **5 slots remain unknown** (no reliable OCR or sequence anchor)

**Composition (first 15 of 25):**

| Pos | Type | Code | Source |
|-----|------|------|--------|
| 1–5 | sleeper | — | template (inferred) |
| 6 | unknown | — | ocr |
| 7–8 | sleeper | — | template |
| 9 | unknown | — | ocr |
| 10–15 | sleeper | — | template |

**Output files:**
- `outputs/Indian_railways_1_type_count.json`
- `outputs/Indian_railways_1_debug.mp4`

**Interpretation:** Count (25) is reliable. Type breakdown is **partially inferred** — treat sleeper/power counts as estimates, not ground truth, until OCR reads improve (EasyOCR models, closer camera, higher resolution).

### 7.3 indian_railway_2.mp4 — detailed

**Counting:**
- 13 label tracks + 10 fallback = **23 coaches**

**Type classification:**
- OCR returned fragments (`03705`, `12136`, `LICCATE LANEUN`) — not valid coach codes
- No S1/B1/GS patterns detected → **0% coverage**
- All 23 composition slots: **unknown**

**Output files:**
- `outputs/indian_railway_2_type_count.json`
- `outputs/indian_railway_2_debug.mp4`

**Interpretation:** Count likely reasonable. Type detection failed due to plate readability — smoke, distance, and OCR engine limits on CPU.

### 7.4 indian_railway_4.mp4 — reference (prior run)

From earlier batch (before rake composer update):

| Type | Count |
|------|-------|
| sleeper | 14 |
| ac_3tier | 2 |
| ac_1tier | 1 |
| power | 3 |
| unknown | 176 (raw track reads — pre-composition dedup) |

**Best OCR performance** of the four videos — lower resolution but clearer label plates, 100% label track coverage (25/25).

### 7.5 Indian_Railways_3.mp4 — reference (prior run)

| Type | Count |
|------|-------|
| Total coaches | 8 |
| All types | unknown (15 OCR reads failed) |

Short clip, mostly locomotive + few coaches — limited label visibility.

---

## 8. Accuracy & limitations

### 8.1 What is reliable

| Metric | Expected accuracy | Notes |
|--------|-------------------|-------|
| Coach **count** | ~90–95%+ | Validated against manual counts in `ground_truth.json` |
| Type (when OCR reads S/B codes) | ~80%+ | Depends on plate visibility |
| Ordered composition | Good when codes readable | Gap-fill helps S1→S3 cases |

### 8.2 Known failure modes

| Issue | Effect | Mitigation |
|-------|--------|------------|
| Blurry / distant labels | OCR empty → unknown type | EasyOCR, higher resolution video |
| Locomotive text (WDP4D) | Misread as coach label | Blocklist in `app/coach_type/blocklist.py` |
| Body track fragmentation | Inflated body count | `/1.5` correction in counter |
| Template over-fill | Too many inferred sleepers | Check `inferred: true` and `source: template` in JSON |
| CPU-only OCR | 20–40 min per video | GPU for YOLO; OCR stays CPU-bound |

### 8.3 How to judge result quality

Open `*_type_count.json` and check:

```json
{
  "counts_match_total": true,        // count == sum of types
  "composition_coverage": 0.80,      // 80% of coaches have known type
  "inferred_count": 18,              // how many were guessed vs read
  "template_filled_count": 18        // subset filled by rake template
}
```

**High confidence:** `composition_coverage > 0.7` and low `inferred_count`  
**Count only trusted:** `composition_coverage < 0.3` (use `total_coaches`, ignore types)

---

## 9. Configuration reference

**File:** `app/config.py`

| Parameter | Default | Purpose |
|-----------|---------|---------|
| `YOLO_CONF` | 0.25 | Detection confidence |
| `MIN_TRACK_FRAMES` | 15 | Label track validity |
| `MIN_TRACK_FRAMES_BODY` | 50 | Body track validity |
| `MIN_OCR_TRACK_FRAMES` | 5 | Minimum frames before OCR |
| `OCR_FRAME_SAMPLES` | 5 | Frames sampled per label track |
| `OCR_CROP_PAD` | 0.25 | Padding around label crop |

---

## 10. How to reproduce & update this report

```powershell
cd atcr-system
.\venv\Scripts\Activate.ps1

# Full detection on all videos (JSON + debug MP4)
python scripts/run_raw_videos.py --type

# Single video
python scripts/run_type_count.py --video data/raw_videos/Indian_railways_1.mp4 --save-debug

# Preview frames from debug videos
python scripts/make_previews.py
```

**Output locations:**

```
outputs/
  <video>_type_count.json    ← full results + composition
  <video>_debug.mp4          ← annotated video
  <video>_preview.jpg        ← mid-video snapshot
  raw_videos_type_summary.json
```

---

## 11. File map (pipeline code)

| File | Role |
|------|------|
| `app/pipeline/tracker.py` | YOLO + ByteTrack loop |
| `app/pipeline/counter.py` | Coach counting logic |
| `app/pipeline/level2_reader.py` | OCR orchestration |
| `app/pipeline/label_reader.py` | Crop + OCR engines |
| `app/coach_type/voting.py` | Multi-signal type voting |
| `app/pipeline/sequence_infer.py` | S1→S3 gap-fill |
| `app/pipeline/rake_composer.py` | N-slot composition builder |
| `app/pipeline/rake_templates.py` | Express/Rajdhani templates |
| `app/pipeline/level3_aggregator.py` | Level 3 output assembly |
| `app/pipeline/pipeline.py` | End-to-end orchestrator |
| `scripts/run_type_count.py` | CLI single video |
| `scripts/run_raw_videos.py --type` | CLI batch all videos |
| `app/pipeline/train_features.py` | Per-track motion/lane features |
| `app/pipeline/train_segmenter.py` | Cluster tracks into train passages |
| `app/pipeline/multi_train_pipeline.py` | Per-train Level 1–3 orchestrator |
| `scripts/run_multi_train.py` | CLI multi-train single video |
| `scripts/evaluate_multi_train.py` | Evaluate vs multi-train ground truth |

---

## 13. Multi-train detection (new)

When `MULTI_TRAIN_ENABLED=True`, the system segments tracks into separate **train passages** before counting:

```mermaid
flowchart LR
    Tracks[All ByteTrack IDs] --> Features[TrainFeatureExtractor]
    Features --> Segmenter[TrainSegmenter]
    Segmenter --> T1[Train 1 count + types]
    Segmenter --> T2[Train 2 count + types]
```

**Segmentation signals:**
- **Lane:** `avg_cx` vs `PLATFORM_SPLIT_X` (default 0.5 frame width)
- **Direction:** linear regression slope of centroid X over frames
- **Time gap:** `TRAIN_GAP_SECONDS` (default 8s) splits sequential trains on same platform

**Per-train output fields:** `train_id`, `lane`, `direction`, `total_coaches`, `type_counts`, `composition`, `passage_duration_seconds`, `label_coverage`, `segmentation_confidence`

**CLI:**
```powershell
python scripts/run_multi_train.py --video data/raw_videos/dual_platform.mp4 --save-debug
python scripts/evaluate_multi_train.py
python scripts/calibrate_platform_split.py --video data/raw_videos/station.mp4
```

**API:** `GET /jobs/{job_id}/multi_train`

**Config** (`app/config.py`): `MULTI_TRAIN_ENABLED`, `TRAIN_GAP_SECONDS`, `DIRECTION_VELOCITY_THRESH`, `PLATFORM_SPLIT_X`, `PLATFORM_SPLIT_Y`, `MIN_TRAIN_TRACKS`, `STATIONARY_VELOCITY_THRESH`

---

## 14. Multi-signal counting (new)

Level 1 counting now combines three independent signals instead of the `/1.5` body fallback heuristic:

```mermaid
flowchart TB
    Video --> YOLO[YOLOv8 + ByteTrack]
    YOLO --> TSM[TrackStateManager]
    YOLO --> LC[LineCrossCounter]

    TSM --> Dedup[TrackDeduper geometric merge]
    Dedup --> LabelCount[Valid label tracks]
    Dedup --> BodyCount[Deduped body coaches]

    LabelCount --> Ensemble[CountEnsemble]
    BodyCount --> Ensemble
    LC --> Ensemble

    Ensemble --> Result["total_coaches + confidence + method_breakdown"]
```

| Signal | Module | Role |
|--------|--------|------|
| Label-primary | `counter.py` | Valid label tracks + deduped unpaired bodies |
| Deduped body | `track_deduper.py` | Merge fragmented ByteTrack IDs (gap + cy band + direction) |
| Line-cross | `line_cross_counter.py` | Count centroid crossings at `LINE_CROSS_X` |

**Ensemble** (`count_ensemble.py`): median when all three agree within `COUNT_AGREEMENT_TOLERANCE` (default ±2); `count_confidence` is `high` / `medium` / `low`.

**New `CountResult` fields:** `deduped_body_count`, `line_cross_count`, `count_confidence`, `count_methods`

**Config defaults:**
- `MIN_TRACK_FRAMES_BODY`: 40 (was 50)
- `DEDUP_GAP_FRAMES`: 60
- `DEDUP_CY_BAND_PX`: 80
- `DEDUP_CX_BAND_PX`: 120 (seam continuity between non-overlapping fragments)
- `LINE_CROSS_X`: 0.5
- `LINE_CROSS_DEBOUNCE_SEC`: 0.8
- `COUNT_AGREEMENT_TOLERANCE`: 2

**Evaluation gate:** ≥95% within ±1 coach on all ground-truth videos (`scripts/evaluate_count_batch.py`).

**CLI:**
```powershell
python scripts/evaluate_count_batch.py
python scripts/tune_count.py --all
python scripts/extract_frames_for_training.py
```

---

## 12. Citation

Detection strategy adapted from Laroca et al., *Automatic License Plate Recognition using YOLO, CRNN and RANSAC* ([arXiv:2010.16307](https://arxiv.org/abs/2010.16307)) — bottom-up detect → track → read → classify for railway coaches.

---

*Generated for the ATCR Coach Detection project. Re-run batch detection and refresh Section 7 when all `outputs/*_type_count.json` files are present.*
