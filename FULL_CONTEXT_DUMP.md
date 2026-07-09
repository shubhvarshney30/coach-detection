# Coach Detection Project — Full Context Dump

**Generated:** 2026-07-08  
**Project:** Automatic Train Composition Recognition (ATCR) — `atcr-system/`  
**Author (PRD):** Shubh Varshney  
**Purpose of this document:** Complete handoff context for debugging counting accuracy (especially videos 1 & 2 regression after multi-signal counting refactor).

---

## 1. Project Goal & Constraints

### What is the system used for?
- **Primary use:** Automatic Train Composition Recognition (ATCR) from fixed station-side video of passing/departing Indian Railways trains.
- **Stages:** Three-level pipeline inspired by Laroca et al. (arXiv:2010.16307):
  1. **Level 1 — COUNT:** total coaches that passed the camera
  2. **Level 2 — READ:** OCR on coach-label plates → coach codes
  3. **Level 3 — CLASSIFY:** ordered rake composition + type breakdown (sleeper, AC tiers, etc.)
- **Current focus:** Level 1 counting accuracy; Levels 2–3 implemented but gated on Level 1 passing.
- **Not yet production-deployed:** MVP / research / evaluation codebase with CLI + FastAPI job API.

### Required accuracy target
| Level | Gate (from PRD) | Definition |
|-------|-----------------|------------|
| Level 1 | **≥ 95% counting accuracy** | PRD says "counting accuracy >= 95%" without specifying exact vs ±1 |
| Current eval scripts | **≥ 95% within ±1 coach** | `evaluate_count.py` / `evaluate_count_batch.py` gate on `within_one_accuracy` |
| Stretch goal (recent plan) | **≥ 95% within ±1 on all 10 videos** | After GT filled for videos 5–10 + optional YOLO fine-tune |

### Latency / throughput
- **Not real-time today.** Full-video inference runs sequentially frame-by-frame via Ultralytics `model.track(stream=True)`.
- **Observed CPU inference budget (Windows, no CUDA):**
  - ~90 s video (Indian_railways_1): **~3–4 minutes** per full count pass
  - ~66 s video (Indian_Railways_3): similar order
  - Videos 5–10 are **5–23 minutes** long — batch eval is very slow on CPU
- **No explicit SLA** in code; PRD mentions batch/overnight processing as acceptable for MVP.
- **FRAME_SAMPLE_RATE** config exists (default 3) but **not used** in main tracker loop (every frame processed).

### Deployment target
- **Target (PRD):** Server with GPU for inference; edge deployment mentioned as future.
- **Current dev environment:** Windows 10/11, **CPU-only** (`torch 2.12.0+cpu`, `cuda False`).
- **API:** FastAPI + uvicorn (`app/main.py`), file-backed job store (`outputs/jobs.json`).

### Who consumes output and format
| Consumer | Format | Endpoint / path |
|----------|--------|-----------------|
| CLI scripts | JSON files | `outputs/{video_stem}_count.json`, `*_type_count.json`, `*_multi_train.json` |
| FastAPI | JSON response | `GET /jobs/{job_id}/count`, `/type_count`, `/multi_train` |
| Evaluation | JSON report | `outputs/count_evaluation.json` |
| Human reviewer | Debug MP4 | `outputs/{video_stem}_debug.mp4` (optional `--save-debug`) |

### Human review of low-confidence results
- **Acceptable in design:** `count_confidence` field (`high` / `medium` / `low`) added in multi-signal counting refactor.
- **Not implemented:** No UI workflow to flag low-confidence jobs for human recount.
- **PRD:** Staged gates imply manual GT verification before trusting metrics.

---

## 2. Repo & Environment

### Repo structure (depth ~2)

```
coach-detection/
├── .gitignore
├── ATCR_Dataset_Research_Report.md
├── MVP_Implementation_Guide.md
├── PRD_Train_Coach_Detection_System.md
├── README.md
└── atcr-system/
    ├── app/
    │   ├── api/           # FastAPI routes (jobs, results)
    │   ├── coach_type/    # OCR signals, voting, registry lookup
    │   ├── core/          # Pydantic response models
    │   ├── pipeline/      # YOLO+track+count+OCR+composition
    │   ├── tasks/         # Background video processing
    │   ├── config.py
    │   └── main.py
    ├── cfg/
    │   └── bytetrack_coach.yaml
    ├── data/
    │   ├── raw_videos/    # 10 MP4s (videos 1–4 original + 5–10 from zip)
    │   ├── detection_dataset/
    │   ├── frames/        # extracted frames for annotation
    │   ├── frames_new/    # smart-extracted from videos 5–10 (60 frames sample run)
    │   ├── ground_truth.json
    │   └── coach_registry.json
    ├── models/
    │   └── yolo_coach.pt  # ~5.9 MB trained weights
    ├── outputs/           # count JSON, debug videos, eval reports
    ├── scripts/           # CLI entry points
    ├── tests/             # 96 pytest tests
    ├── train_detector.py
    ├── requirements-l1.txt
    ├── requirements-l2.txt
    ├── MODEL_ANALYSIS.md
    ├── DATASETS.md
    └── FULL_CONTEXT_DUMP.md  # this file
```

### Key files (one-line purpose)

| File | Purpose |
|------|---------|
| `app/pipeline/tracker.py` | YOLO + ByteTrack per-frame loop; wires counter, line-cross, finalize |
| `app/pipeline/counter.py` | Coach counting logic (`CoachCounter`, `CountResult`) |
| `app/pipeline/track_deduper.py` | Geometric merge of fragmented body tracks |
| `app/pipeline/line_cross_counter.py` | Virtual vertical line crossing counter |
| `app/pipeline/count_ensemble.py` | Median/agreement of 3 counting signals + confidence |
| `app/pipeline/track_state.py` | Per-track lifecycle (`TrackState`, `TrackStateManager`) |
| `app/pipeline/multi_train_pipeline.py` | Segment multiple trains; per-train L1–L3 |
| `app/pipeline/train_segmenter.py` | Cluster tracks into train passages |
| `app/pipeline/rake_composer.py` | Build ordered composition == total_coaches |
| `app/config.py` | All thresholds (YOLO, tracking, dedup, line-cross, multi-train) |
| `cfg/bytetrack_coach.yaml` | ByteTrack tuned for station side-view |
| `scripts/run_count.py` | CLI: count one video |
| `scripts/evaluate_count_batch.py` | Batch eval vs ground_truth.json |
| `scripts/tune_count.py` | Sweep conf + min_frames; optional `--all` |
| `scripts/extract_frames_for_training.py` | Coach-aware frame extraction from videos 5–10 |
| `scripts/fine_tune_coach.py` | Merge Roboflow v2 export + fine-tune (blocked until export exists) |
| `train_detector.py` | YOLOv8 training script |
| `data/ground_truth.json` | Manual coach counts + multi-train entries |

### Python & library versions (current dev machine)

| Component | Version |
|-----------|---------|
| Python | **3.13.2** |
| ultralytics | **8.4.90** |
| torch | **2.12.0+cpu** |
| opencv-python | **4.13.0** |
| CUDA | **Not available** (CPU inference only) |
| ByteTrack | **Via Ultralytics** built-in tracker (`tracker_type: bytetrack` in yaml) — not standalone repo |
| pytest | 9.0.3 (96 tests passing as of 2026-07-08) |

`requirements-l1.txt` pins: `ultralytics>=8.3.0`, `torch>=2.2.0`, `opencv-python>=4.10.0`, `fastapi`, `pydantic-settings`, etc.

### Hardware
| Task | Hardware |
|------|----------|
| Inference (current) | Windows PC, CPU only, unknown RAM |
| Inference (intended) | GPU server (PRD); not configured in this environment |
| Training | `train_detector.py` supports `--device 0` or `cpu`; logs in `runs/` suggest CPU training runs occurred |
| VRAM | N/A (no CUDA) |

### How pipeline is invoked today

```powershell
cd atcr-system

# Level 1 count only
python scripts/run_count.py --video data/raw_videos/Indian_railways_1.mp4
python scripts/run_count.py --video data/raw_videos/Indian_railways_1.mp4 --save-debug

# Batch evaluation
python scripts/evaluate_count_batch.py

# Parameter sweep
python scripts/tune_count.py --video data/raw_videos/Indian_railways_1.mp4 --gt 25
python scripts/tune_count.py --all

# Level 2+3 (count + OCR + composition)
python scripts/run_type_count.py --video data/raw_videos/Indian_railways_1.mp4

# Multi-train mode
python scripts/run_multi_train.py --video data/raw_videos/Indian_Railways_3.mp4

# API server
uvicorn app.main:app --reload
# POST upload → background process → GET /jobs/{id}/count
```

---

## 3. Detection Model (YOLO)

### Model variant / size
| Property | Value | Notes |
|----------|-------|-------|
| Documented in MODEL_ANALYSIS.md | **YOLOv8n (nano)** | May be outdated |
| `train_detector.py` default base | **yolov8s.pt (small)** | Comment says better for small label plates |
| Deployed weights | `models/yolo_coach.pt` | **~5.9 MB** on disk |
| Download script | `scripts/download_model.py` | GitHub release `brainRottedCoder/coach-detection` tag v1.0.0 |

**Discrepancy:** MODEL_ANALYSIS says nano; training script defaults to small. Actual architecture of `yolo_coach.pt` not verified in this dump (run `YOLO('models/yolo_coach.pt').model` to confirm).

### Classes
| Class ID | Name | Role |
|----------|------|------|
| 0 | `coach` | Full coach body bounding box |
| 1 | `coach-label` | Small ID plate / label ROI on coach side |

**Class balance in training:** `coach-label` is **critically under-represented** — see DATASETS.md: merged public datasets have **zero** `coach-label` boxes; label class must be manually annotated on Indian footage.

### Training dataset
| Source | Images | Notes |
|--------|-------:|-------|
| RailCarsV2_3 | 2,376 | All mapped → `coach` |
| Train.yolov8 | 60 | Wagon/Electric-Railcar → `coach` |
| Rail Freight | 81 | → `coach` |
| Indian Railway Roboflow | 1,502 | Train/Train_Side_View → `coach` |
| **Combined** | **~4,019** | See `DATASETS.md` |
| `coach-label` annotations | **Unknown count** | Required for label-primary counting; gap acknowledged in docs |

**Annotation tool:** Roboflow (recommended in LEVEL1_DATASET_GUIDE.md).

**Train/val split:** `scripts/prepare_dataset.py --val-ratio 0.15` on merged dataset. Indian Railway set has built-in val (142) + test (83).

### Training hyperparameters (`train_detector.py` defaults)
| Parameter | Default |
|-----------|---------|
| Base model | `yolov8s.pt` |
| Epochs | 150 |
| Image size | 640 |
| Batch | 16 |
| Device | `0` (GPU) or `cpu` |
| Patience (early stop) | 30 |
| Augmentation | fliplr=0.5, flipud=0.0, hsv_v=0.5, hsv_s=0.3, translate=0.15, scale=0.5, degrees=3.0, mosaic=1.0 |

**Fine-tune plan (not yet executed):** 50 epochs from `models/yolo_coach.pt` on videos 5–10 frames after Roboflow labeling → `data/ATCR-Indian-Coaches-v2.yolov8.zip`.

### Current mAP / precision / recall
- **Not found** in `runs/` logs via grep for mAP/precision/recall in this dump.
- **Per-class eval on held-out test set:** unknown / not recorded in repo outputs.
- **Operational proxy:** coach count vs manual GT on 4 videos (see Section 6).

### YOLO_CONF
| Setting | Value |
|---------|-------|
| Global default | **0.25** (`app/config.py`) |
| Per-video override | **Not implemented** in code; `tune_count.py` sweeps conf at runtime only |
| `tune_count.py` sweep range | 0.50, 0.45, 0.40, 0.35, 0.30, 0.25 |
| Rationale for 0.25 | Small label plates need lower conf threshold |

### Weights path & last trained
| Item | Value |
|------|-------|
| Path | `atcr-system/models/yolo_coach.pt` |
| Size | ~5.9 MB |
| Last trained date | **Unknown** (training logs exist: `runs/train_phase1.log`, `runs/train_phase2_indian.log` but not parsed here) |
| Download fallback | `python scripts/download_model.py` |

### Known failure modes (observed / documented)
| Mode | Evidence |
|------|----------|
| **Label plate not detected** | Videos 1–2: only 11–12 valid label tracks vs ~25 GT coaches |
| **ByteTrack fragmentation** | 32 body track IDs for ~25 coaches (video 1); `/1.5` heuristic existed specifically for this |
| **Pillar / occlusion gaps** | ByteTrack `track_buffer: 120` tuned for this; still fragments |
| **Sparse labels on some cameras** | Video 3: only 4 valid label tracks; video 4: 29 label tracks (good) |
| **Edge-of-frame coaches** | Unknown quantified |
| **Night / smoke** | Not tested / unknown |
| **Very long videos (5–10)** | 6–23 min; not yet evaluated (no GT) |
| **dual_platform.mp4** | Referenced in GT but **file not present** in `data/raw_videos/` at dump time |

---

## 4. Tracking (ByteTrack)

### Implementation
- **Ultralytics integrated ByteTrack** via `model.track(tracker='cfg/bytetrack_coach.yaml')`
- Not a separate ByteTrack pip package

### Current parameter values

**`app/config.py` (application-level track validity):**
```python
TRACK_BUFFER: int = 30          # defined but ByteTrack uses yaml value instead
MIN_TRACK_FRAMES: int = 15      # label tracks — min frames to count
MIN_TRACK_FRAMES_BODY: int = 40 # body tracks — was 50 before 2026-07-08 refactor
```

**`cfg/bytetrack_coach.yaml` (ByteTrack proper):**
```yaml
tracker_type: bytetrack
track_high_thresh: 0.50
track_low_thresh: 0.20
new_track_thresh: 0.50
track_buffer: 120
match_thresh: 0.70
fuse_score: true
```

**Multi-signal counting (new):**
```python
DEDUP_GAP_FRAMES: int = 60
DEDUP_CY_BAND_PX: float = 80.0
DEDUP_CX_BAND_PX: float = 120.0
LINE_CROSS_X: float = 0.5
LINE_CROSS_DEBOUNCE_SEC: float = 0.8
COUNT_AGREEMENT_TOLERANCE: int = 2
```

### Global vs per-video
- **All global** via `app/config.py` + single ByteTrack yaml
- `tune_count.py --all` can write best conf/min_frames to `data/camera_profiles.json` but **tracker does not read camera_profiles.json automatically** at inference time (file may not exist yet)

### Fragmentation behavior (rough, from eval data)

| Video | Body tracks (≥40f) | Deduped bodies | GT | Ratio body/GT |
|-------|-------------------:|---------------:|---:|--------------:|
| 1 | 32 | 31 | 25 | ~1.28 |
| 2 | 34 | 34 | 24 | ~1.42 |
| 3 | 19 | 18 | 18 | ~1.06 |
| 4 | 24 | 24 | 24 | ~1.00 |

**Rule of thumb:** Videos 1–2 see **~1.3–1.4× body track IDs per physical coach** after dedup. Old `/1.5` divisor was meant to correct exactly this. Video 4 has near-perfect 1:1 alignment.

---

## 5. Counting Logic

### Historical formula (REMOVED as of 2026-07-08)

```
# OLD — no longer in counter.py
unlabelled_bodies = max(0, coach_body_tracks - label_tracks)
fallback          = round(unlabelled_bodies / 1.5)
total_coaches     = label_tracks + fallback
```

### Current formula (multi-signal)

**Step 1 — Primary count (`_compute_primary`):**
```
if label_count == 0 and deduped_count > 0:
    primary = deduped_count
elif label_count >= deduped_count * 0.70:
    primary = label_count
else:
    pair each label to nearest body (cx + frame overlap)
    unpaired = deduped_count - len(used_bodies)
    primary = label_count + unpaired
```

**Step 2 — Dedup:** `dedupe_body_tracks()` on body `TrackState` list (≥40 frames).

**Step 3 — Line cross:** count centroid crossings at `frame_width * 0.5` per body track ID, debounce `fps * 0.8` frames.

**Step 4 — Ensemble (`ensemble_count`):**
- If all signals within tolerance ±2 → median, confidence `high`
- If 2 of 3 agree → median of pair, confidence `medium`
- If line_cross outlier (>2× tolerance from both others) → drop line_cross
- If all disagree → max(label_primary, deduped_body), confidence `low`

**No `/1.5` anywhere in current code.**

### Post-processing
- `int(median(...))` in ensemble — no other smoothing
- No temporal sliding window on final count
- Multi-train: per-passage counts summed when multiple trains detected

---

### Full current `app/pipeline/counter.py` (verbatim)

```python
"""

Coach counting logic.



Counting strategy:

  PRIMARY  : valid coach-label tracks, augmented by deduped unpaired bodies

  DEDUP    : geometric merge of fragmented coach body tracks

  ENSEMBLE : median of label-primary, deduped-body, and line-cross signals

"""

from __future__ import annotations



from dataclasses import dataclass, field

from typing import Any, Dict, List, Optional, Set



from app.pipeline.count_ensemble import ensemble_count

from app.pipeline.track_deduper import dedupe_body_tracks

from app.pipeline.track_state import TrackState





@dataclass

class TrackRecord:

    track_id: int

    class_id: int

    frames_seen: int = 0

    first_frame: int = 0

    last_frame: int = 0





@dataclass

class CountResult:

    total_coaches: int

    label_track_count: int

    coach_track_count: int

    fallback_count: int

    unknown_coach_tracks: List[int] = field(default_factory=list)

    deduped_body_count: int = 0

    line_cross_count: int = 0

    count_confidence: str = "high"

    count_methods: Dict[str, int] = field(default_factory=dict)

    label_track_details: List[Any] = field(default_factory=list)

    coach_track_details: List[Any] = field(default_factory=list)

    ocr_label_track_details: List[Any] = field(default_factory=list)

    track_summary: Dict[str, int] = field(default_factory=dict)

    all_track_states: List[Any] = field(default_factory=list)



    def as_dict(self) -> Dict[str, Any]:

        return {

            "total_coaches": self.total_coaches,

            "label_track_count": self.label_track_count,

            "coach_track_count": self.coach_track_count,

            "fallback_count": self.fallback_count,

            "unknown_coach_tracks": self.unknown_coach_tracks,

            "deduped_body_count": self.deduped_body_count,

            "line_cross_count": self.line_cross_count,

            "count_confidence": self.count_confidence,

            "count_methods": self.count_methods,

            "track_summary": self.track_summary,

        }





class CoachCounter:

    def __init__(

        self,

        min_track_frames: int = 15,

        min_track_frames_body: int = 40,

        class_coach: int = 0,

        class_coach_label: int = 1,

    ):

        self.min_track_frames = min_track_frames

        self.min_track_frames_body = min_track_frames_body

        self.class_coach = class_coach

        self.class_coach_label = class_coach_label

        self.label_tracks: Dict[int, TrackRecord] = {}

        self.coach_tracks: Dict[int, TrackRecord] = {}



    def update(self, track_id: int, class_id: int, frame_index: int) -> None:

        store = (

            self.label_tracks

            if class_id == self.class_coach_label

            else self.coach_tracks

            if class_id == self.class_coach

            else None

        )

        if store is None:

            return



        if track_id not in store:

            store[track_id] = TrackRecord(

                track_id=track_id,

                class_id=class_id,

                first_frame=frame_index,

            )



        rec = store[track_id]

        rec.frames_seen += 1

        rec.last_frame = frame_index



    def _valid(self, store: Dict[int, TrackRecord], min_frames: int) -> List[TrackRecord]:

        return [r for r in store.values() if r.frames_seen >= min_frames]



    @staticmethod

    def _nearest_body(

        label: TrackState,

        bodies: List[TrackState],

        used: Set[int],

    ) -> Optional[TrackState]:

        best: Optional[TrackState] = None

        best_dist = float("inf")

        for body in bodies:

            if body.track_id in used:

                continue

            overlap_end = min(label.last_frame, body.last_frame)

            overlap_start = max(label.first_frame, body.first_frame)

            if overlap_end < overlap_start - 40:

                continue

            dist = abs(label.avg_cx - body.avg_cx)

            if dist < best_dist:

                best_dist = dist

                best = body

        return best



    def _compute_primary(

        self,

        label_states: List[TrackState],

        deduped_bodies: List[TrackState],

    ) -> tuple[int, int, List[int]]:

        label_count = len(label_states)

        deduped_count = len(deduped_bodies)



        if label_count == 0 and deduped_count > 0:

            return deduped_count, deduped_count, [b.track_id for b in deduped_bodies]



        if label_count == 0:

            return 0, 0, []



        if label_count >= deduped_count * 0.70:

            return label_count, 0, []



        used_bodies: Set[int] = set()

        for label in label_states:

            body = self._nearest_body(label, deduped_bodies, used_bodies)

            if body is not None:

                used_bodies.add(body.track_id)



        unpaired = max(0, deduped_count - len(used_bodies))

        fallback = unpaired

        return label_count + unpaired, fallback, []



    def _compute_count(

        self,

        valid_labels: List[TrackRecord],

        valid_coaches: List[TrackRecord],

        body_states: Optional[List[TrackState]] = None,

        label_states: Optional[List[TrackState]] = None,

        line_cross_count: Optional[int] = None,

    ) -> CountResult:

        label_count = len(valid_labels)

        coach_count = len(valid_coaches)



        if body_states is not None:

            deduped_bodies = dedupe_body_tracks(body_states)

            deduped_count = len(deduped_bodies)

        else:

            deduped_bodies = []

            deduped_count = coach_count



        if label_states is not None:

            primary, fallback, unknown_ids = self._compute_primary(

                label_states, deduped_bodies

            )

        elif label_count == 0 and coach_count > 0:

            primary, fallback, unknown_ids = coach_count, coach_count, []

        elif label_count > 0:

            if label_count >= deduped_count * 0.70:

                primary, fallback, unknown_ids = label_count, 0, []

            else:

                unpaired = max(0, deduped_count - label_count)

                primary, fallback, unknown_ids = label_count + unpaired, unpaired, []

        else:

            primary, fallback, unknown_ids = 0, 0, []



        if body_states is not None or label_states is not None:

            total, confidence, methods = ensemble_count(

                label_primary=primary,

                deduped_body=deduped_count,

                line_cross=line_cross_count,

            )

        else:

            total = primary

            confidence = "medium"

            methods = {

                "label_primary": primary,

                "deduped_body": deduped_count,

            }

            if line_cross_count is not None:

                methods["line_cross"] = line_cross_count



        return CountResult(

            total_coaches=total,

            label_track_count=label_count,

            coach_track_count=coach_count,

            fallback_count=fallback,

            unknown_coach_tracks=unknown_ids,

            deduped_body_count=deduped_count,

            line_cross_count=line_cross_count or 0,

            count_confidence=confidence,

            count_methods=methods,

        )



    def finalize(

        self,

        body_track_states: Optional[List[TrackState]] = None,

        label_track_states: Optional[List[TrackState]] = None,

        line_cross_count: Optional[int] = None,

    ) -> CountResult:

        valid_labels = self._valid(self.label_tracks, self.min_track_frames)

        valid_coaches = self._valid(self.coach_tracks, self.min_track_frames_body)

        return self._compute_count(

            valid_labels,

            valid_coaches,

            body_states=body_track_states,

            label_states=label_track_states,

            line_cross_count=line_cross_count,

        )



    def finalize_for_tracks(

        self,

        label_track_ids: set[int],

        body_track_ids: set[int],

        body_track_states: Optional[List[TrackState]] = None,

        label_track_states: Optional[List[TrackState]] = None,

        line_cross_count: Optional[int] = None,

    ) -> CountResult:

        """Count only tracks belonging to one train passage."""

        valid_labels = [

            r

            for r in self._valid(self.label_tracks, self.min_track_frames)

            if r.track_id in label_track_ids

        ]

        valid_coaches = [

            r

            for r in self._valid(self.coach_tracks, self.min_track_frames_body)

            if r.track_id in body_track_ids

        ]

        if body_track_states is not None:

            body_track_states = [

                b for b in body_track_states if b.track_id in body_track_ids

            ]

        if label_track_states is not None:

            label_track_states = [

                l for l in label_track_states if l.track_id in label_track_ids

            ]

        return self._compute_count(

            valid_labels,

            valid_coaches,

            body_states=body_track_states,

            label_states=label_track_states,

            line_cross_count=line_cross_count,

        )

```

---

### Full `app/pipeline/track_deduper.py` (verbatim)

```python
"""

Geometric deduplication of fragmented coach body tracks.



Merges ByteTrack IDs that likely belong to the same physical coach when:

  - tracks do not overlap in time (sequential fragments)

  - temporal gap between prev end and curr start is small

  - centroid is continuous at the seam (cx/cy)

  - horizontal motion direction is consistent

"""

from __future__ import annotations



from typing import List



from app.config import settings

from app.pipeline.track_state import TrackState





def _velocity_x(track: TrackState) -> float:

    if len(track.bbox_history) < 2:

        return 0.0

    first = track.bbox_history[0]

    last = track.bbox_history[-1]

    dt = last.frame_idx - first.frame_idx

    if dt == 0:

        return 0.0

    return (last.cx - first.cx) / dt





def _same_direction(v_a: float, v_b: float) -> bool:

    if abs(v_a) < 0.1 and abs(v_b) < 0.1:

        return True

    return (v_a >= 0) == (v_b >= 0)





def _tracks_overlap(a: TrackState, b: TrackState) -> bool:

    overlap_start = max(a.first_frame, b.first_frame)

    overlap_end = min(a.last_frame, b.last_frame)

    return overlap_end >= overlap_start





def _can_merge(

    prev: TrackState,

    curr: TrackState,

    gap_frames: int,

    cy_band_px: float,

    cx_band_px: float,

) -> bool:

    if _tracks_overlap(prev, curr):

        return False



    frame_gap = curr.first_frame - prev.last_frame

    if frame_gap > gap_frames:

        return False



    prev_end = prev.bbox_history[-1]

    curr_start = curr.bbox_history[0]

    if abs(prev_end.cy - curr_start.cy) > cy_band_px:

        return False

    if abs(prev_end.cx - curr_start.cx) > cx_band_px:

        return False

    if not _same_direction(_velocity_x(prev), _velocity_x(curr)):

        return False

    return True





def dedupe_body_tracks(

    bodies: List[TrackState],

    gap_frames: int | None = None,

    cy_band_px: float | None = None,

    cx_band_px: float | None = None,

) -> List[TrackState]:

    """

    Cluster fragmented body tracks and return one representative per physical coach.

    Representative = track with the most frames_seen in each cluster.

    """

    if not bodies:

        return []



    gap = gap_frames if gap_frames is not None else settings.DEDUP_GAP_FRAMES

    cy_band = cy_band_px if cy_band_px is not None else settings.DEDUP_CY_BAND_PX

    cx_band = cx_band_px if cx_band_px is not None else settings.DEDUP_CX_BAND_PX



    sorted_bodies = sorted(bodies, key=lambda t: t.first_frame)

    clusters: List[List[TrackState]] = [[sorted_bodies[0]]]



    for body in sorted_bodies[1:]:

        prev = clusters[-1][-1]

        if _can_merge(prev, body, gap, cy_band, cx_band):

            clusters[-1].append(body)

        else:

            clusters.append([body])



    return [max(cluster, key=lambda t: t.frames_seen) for cluster in clusters]

```

---

### Full `app/pipeline/line_cross_counter.py` (verbatim)

```python
"""

Virtual line-crossing counter for coach bodies.



Counts each time a coach centroid crosses a vertical line in the frame.

Robust to ByteTrack ID fragmentation when debounce is configured.

"""

from __future__ import annotations



from dataclasses import dataclass, field

from typing import Dict, List, Optional



from app.config import settings





@dataclass

class LineCrossResult:

    crossings: int

    line_x: float

    debounce_frames: int





@dataclass

class LineCrossCounter:

    frame_width: int

    fps: float

    line_x_ratio: float = settings.LINE_CROSS_X

    debounce_sec: float = settings.LINE_CROSS_DEBOUNCE_SEC

    class_coach: int = settings.CLASS_COACH



    line_x: float = field(init=False)

    debounce_frames: int = field(init=False)

    _last_cx: Dict[int, float] = field(default_factory=dict, init=False)

    _last_cross_frame: Dict[int, int] = field(default_factory=dict, init=False)

    _crossings: int = field(default=0, init=False)

    _seen_tracks: set[int] = field(default_factory=set, init=False)



    def __post_init__(self) -> None:

        self.line_x = self.frame_width * self.line_x_ratio

        self.debounce_frames = max(1, int(self.fps * self.debounce_sec))



    def update_frame(

        self,

        frame_idx: int,

        detections: List[dict],

    ) -> None:

        """Process one frame of detections (dicts with track_id, class_id, x1..y2)."""

        for det in detections:

            tid = det.get("track_id")

            if tid is None or det.get("class_id") != self.class_coach:

                continue



            cx = (det["x1"] + det["x2"]) / 2.0

            prev_cx = self._last_cx.get(tid)



            if prev_cx is not None:

                crossed = (prev_cx < self.line_x <= cx) or (prev_cx > self.line_x >= cx)

                if crossed:

                    last_cross = self._last_cross_frame.get(tid, -self.debounce_frames * 2)

                    if frame_idx - last_cross >= self.debounce_frames:

                        self._crossings += 1

                        self._last_cross_frame[tid] = frame_idx



            self._last_cx[tid] = cx

            self._seen_tracks.add(tid)



    def finalize(self) -> LineCrossResult:

        return LineCrossResult(

            crossings=self._crossings,

            line_x=self.line_x,

            debounce_frames=self.debounce_frames,

        )



    @property

    def count(self) -> int:

        return self._crossings

```

---

### Full `app/pipeline/count_ensemble.py` (verbatim)

```python
"""

Combine multiple counting signals into a final total with confidence.

"""

from __future__ import annotations



from statistics import median

from typing import Dict, List, Optional, Tuple



from app.config import settings





def _pairs_within_tolerance(values: List[int], tolerance: int) -> List[Tuple[int, int]]:

    pairs: List[Tuple[int, int]] = []

    for i in range(len(values)):

        for j in range(i + 1, len(values)):

            if abs(values[i] - values[j]) <= tolerance:

                pairs.append((i, j))

    return pairs





def ensemble_count(

    label_primary: int,

    deduped_body: int,

    line_cross: Optional[int] = None,

    tolerance: int | None = None,

) -> Tuple[int, str, Dict[str, int]]:

    """

    Combine counting methods into final total + confidence.



    Returns (total, confidence, methods_dict).

    """

    tol = tolerance if tolerance is not None else settings.COUNT_AGREEMENT_TOLERANCE



    methods: Dict[str, int] = {

        "label_primary": label_primary,

        "deduped_body": deduped_body,

    }

    if line_cross is not None:

        methods["line_cross"] = line_cross



    values = list(methods.values())

    names = list(methods.keys())



    if len(values) == 1:

        return values[0], "medium", methods



    # Drop line_cross outlier when it disagrees strongly with both other signals

    if line_cross is not None and len(values) == 3:

        lc = methods["line_cross"]

        other = [methods["label_primary"], methods["deduped_body"]]

        if all(abs(lc - o) > tol * 2 for o in other):

            methods = {k: v for k, v in methods.items() if k != "line_cross"}

            values = list(methods.values())



    if max(values) - min(values) <= tol:

        return int(median(values)), "high", methods



    # Find largest agreeing pair

    pairs = _pairs_within_tolerance(values, tol)

    if pairs:

        best_pair = max(pairs, key=lambda p: values[p[0]])

        agreeing = [values[best_pair[0]], values[best_pair[1]]]

        return int(median(agreeing)), "medium", methods



    # All disagree — prefer label_primary when labels are strong, else deduped body

    if label_primary >= deduped_body:

        return label_primary, "low", methods

    return deduped_body, "low", methods

```

---

### Full `scripts/tune_count.py` (verbatim)

```python
"""Parameter sweep for coach counting."""

from __future__ import annotations



import argparse

import json

import sys

from pathlib import Path



ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT))



from app.config import settings

from app.pipeline.tracker import CoachTracker





def _load_gt_videos(all_videos: bool, video_arg: str) -> list[tuple[Path, int]]:

    if all_videos:

        gt_path = ROOT / "data" / "ground_truth.json"

        if not gt_path.exists():

            raise SystemExit("ground_truth.json required for --all")

        gt = json.loads(gt_path.read_text(encoding="utf-8"))

        entries = []

        for entry in gt.get("videos", []):

            if entry.get("train_count") is not None:

                continue

            count = entry.get("coach_count")

            if count is None:

                continue

            entries.append((ROOT / entry["path"], count))

        return entries



    video = ROOT / video_arg

    return [(video, 0)]





def main() -> None:

    parser = argparse.ArgumentParser(description="Sweep conf + min_frames for counting")

    parser.add_argument("--video", default="data/raw_videos/Indian_railways_1.mp4")

    parser.add_argument("--gt", type=int, default=25)

    parser.add_argument("--all", action="store_true", help="Sweep all GT videos in ground_truth.json")

    args = parser.parse_args()



    if args.all:

        videos = _load_gt_videos(True, args.video)

        if not videos:

            raise SystemExit("No evaluable videos in ground_truth.json")

    else:

        videos = [(ROOT / args.video, args.gt)]



    best_global: tuple[float, float, int, int, object] | None = None



    for conf in (0.50, 0.45, 0.40, 0.35, 0.30, 0.25):

        for min_f in (40, 35, 30, 25, 20, 15):

            total_err = 0

            last_result = None

            for video, gt in videos:

                if not video.exists():

                    continue

                gt_val = gt if gt > 0 else args.gt

                tracker = CoachTracker(conf=conf)

                result = tracker.count_coaches_in_video(video, min_track_frames=min_f)

                total_err += abs(result.total_coaches - gt_val)

                last_result = result



            if last_result is None:

                continue



            avg_err = total_err / len(videos)

            print(

                f"conf={conf:.2f} min_f={min_f:2d} avg_err={avg_err:.2f} "

                f"sample_total={last_result.total_coaches} "

                f"dedup={last_result.deduped_body_count} line={last_result.line_cross_count}"

            )

            if best_global is None or avg_err < best_global[0]:

                best_global = (avg_err, conf, min_f, total_err, last_result)



    print()

    if best_global:

        avg_err, conf, min_f, total_err, result = best_global

        print(

            f"BEST: conf={conf}, min_frames={min_f}, avg_err={avg_err:.2f}, "

            f"total_err={total_err}, sample_total={result.total_coaches}, "

            f"dedup={result.deduped_body_count}, line={result.line_cross_count}"

        )



        profiles_path = ROOT / "data" / "camera_profiles.json"

        profiles_path.write_text(

            json.dumps({

                "default": {

                    "conf": conf,

                    "min_track_frames": min_f,

                    "min_track_frames_body": settings.MIN_TRACK_FRAMES_BODY,

                    "line_cross_x": settings.LINE_CROSS_X,

                }

            }, indent=2),

            encoding="utf-8",

        )

        print(f"Wrote best params to {profiles_path}")





if __name__ == "__main__":

    main()

```

---

### Full `app/pipeline/tracker.py` (verbatim)

```python
"""

Level 1 — Coach tracking and counting.



Pipeline per video:

  1. YOLO detects coach + coach-label boxes every frame

  2. ByteTrack assigns persistent track IDs

  3. TrackStateManager records each ID's lifecycle

  4. CoachCounter produces final count using label ROIs as primary anchor



ByteTrack config: cfg/bytetrack_coach.yaml (tuned for side-view station footage)

"""

from __future__ import annotations



from pathlib import Path

from typing import Any, Dict, List, Optional



from ultralytics import YOLO



from app.config import settings

from app.pipeline.counter import CoachCounter, CountResult

from app.pipeline.line_cross_counter import LineCrossCounter

from app.pipeline.track_state import TrackStateManager

from app.pipeline.video_loader import get_video_metadata

from app.pipeline.visualiser import (

    DebugVideoWriter,

    draw_count_banner,

    draw_detections,

)





# Absolute path to our tuned ByteTrack config

_CFG_DIR = Path(__file__).resolve().parent.parent.parent / "cfg"

BYTETRACK_CFG = str(_CFG_DIR / "bytetrack_coach.yaml")





def _parse_detections(result: Any) -> List[Dict[str, Any]]:

    """

    Extract per-box data from one YOLO result frame.

    Returns list of dicts: track_id, class_id, confidence, x1/y1/x2/y2.

    track_id is None when ByteTrack has not yet assigned an ID.

    """

    detections: List[Dict[str, Any]] = []

    if result.boxes is None or len(result.boxes) == 0:

        return detections



    boxes = result.boxes

    ids = boxes.id  # None if no tracking IDs



    for i in range(len(boxes)):

        track_id = int(ids[i].item()) if ids is not None else None

        cls_id = int(boxes.cls[i].item())

        conf = float(boxes.conf[i].item())

        x1, y1, x2, y2 = boxes.xyxy[i].tolist()



        detections.append(

            {

                "track_id": track_id,

                "class_id": cls_id,

                "confidence": conf,

                "x1": x1,

                "y1": y1,

                "x2": x2,

                "y2": y2,

            }

        )

    return detections





class CoachTracker:

    """

    Runs YOLO + ByteTrack on a video and returns coach count + track details.



    Primary counting anchor: coach-label ROI tracks (paper technique from

    Laroca et al. arXiv:2010.16307 — achieved 100% counting accuracy).

    Fallback: full coach body tracks when label plate is not visible.

    """



    def __init__(

        self,

        model_path: Optional[str] = None,

        tracker_cfg: Optional[str] = None,

        conf: float = settings.YOLO_CONF,

        iou: float = settings.YOLO_IOU,

    ):

        path = model_path or settings.YOLO_MODEL_PATH

        if not Path(path).exists():

            raise FileNotFoundError(

                f"YOLO model not found: {path}\n"

                "Run:  python scripts/download_model.py\n"

                "Or:   python train_detector.py\n"

                "Or place pretrained weights in models/yolo_coach.pt"

            )

        self.model = YOLO(path)

        self.tracker_cfg = tracker_cfg or (

            BYTETRACK_CFG if Path(BYTETRACK_CFG).exists() else "bytetrack.yaml"

        )

        self.conf = conf

        self.iou = iou

        self._last_counter: Optional[CoachCounter] = None

        self._last_state_mgr: Optional[TrackStateManager] = None



    def count_coaches_in_video(

        self,

        video_path: str | Path,

        min_track_frames: int = settings.MIN_TRACK_FRAMES,

        save_debug_video: bool = False,

        debug_output_dir: Optional[str] = None,

    ) -> CountResult:

        video_path = Path(video_path)

        meta = get_video_metadata(video_path)



        state_mgr = TrackStateManager(min_frames=min_track_frames)



        counter = CoachCounter(

            min_track_frames=min_track_frames,

            min_track_frames_body=settings.MIN_TRACK_FRAMES_BODY,

            class_coach=settings.CLASS_COACH,

            class_coach_label=settings.CLASS_COACH_LABEL,

        )



        line_counter = LineCrossCounter(

            frame_width=meta.width,

            fps=meta.fps,

        )



        results = self.model.track(

            source=str(video_path),

            tracker=self.tracker_cfg,

            persist=True,

            conf=self.conf,

            iou=self.iou,

            stream=True,

            verbose=False,

        )



        class_names = dict(self.model.names)

        debug_writer: Optional[DebugVideoWriter] = None

        if save_debug_video:

            out_dir = Path(debug_output_dir or settings.OUTPUT_DIR)

            out_dir.mkdir(parents=True, exist_ok=True)

            debug_writer = DebugVideoWriter(

                out_dir / f"{video_path.stem}_debug.mp4",

                meta.fps,

                meta.width,

                meta.height,

            )



        frame_idx = 0

        try:

            for result in results:

                detections = _parse_detections(result)



                for det in detections:

                    tid = det["track_id"]

                    if tid is None:

                        continue



                    state_mgr.update(

                        track_id=tid,

                        class_id=det["class_id"],

                        frame_idx=frame_idx,

                        x1=det["x1"],

                        y1=det["y1"],

                        x2=det["x2"],

                        y2=det["y2"],

                        confidence=det["confidence"],

                    )



                    counter.update(

                        track_id=tid,

                        class_id=det["class_id"],

                        frame_index=frame_idx,

                    )



                line_counter.update_frame(frame_idx, detections)



                if debug_writer is not None and result.orig_img is not None:

                    vis = draw_detections(result.orig_img, detections, class_names)

                    vis = draw_count_banner(

                        vis,

                        frame_idx,

                        label_tracks=len(state_mgr.coach_label_tracks()),

                        coach_tracks=len(state_mgr.coach_body_tracks()),

                    )

                    debug_writer.write(vis)



                frame_idx += 1

        finally:

            if debug_writer is not None:

                debug_writer.close()



        line_cross_result = line_counter.finalize()

        body_states = [

            t

            for t in state_mgr.get_by_class(settings.CLASS_COACH)

            if t.frames_seen >= settings.MIN_TRACK_FRAMES_BODY

        ]

        label_states = state_mgr.coach_label_tracks()

        count_result = counter.finalize(

            body_track_states=body_states,

            label_track_states=label_states,

            line_cross_count=line_cross_result.crossings,

        )



        count_result.label_track_details = label_states

        count_result.ocr_label_track_details = state_mgr.label_tracks_for_ocr(

            min_frames=settings.MIN_OCR_TRACK_FRAMES,

        )

        count_result.coach_track_details = body_states

        count_result.track_summary = state_mgr.summary()

        count_result.all_track_states = state_mgr.get_all()



        self._last_counter = counter

        self._last_state_mgr = state_mgr



        return count_result



    def detect_frame(self, frame, conf: Optional[float] = None):

        """Detect coach + coach-label in one frame. Returns raw YOLO result."""

        return self.model(frame, conf=conf or self.conf, verbose=False)[0]

```

---

## 6. Video Inventory & Ground Truth

### Ground truth methodology
- **Method:** Manual count while watching video; includes engine/loco if visible (noted in `ground_truth.json` notes field).
- **Not frame-by-frame** formal audit — single-pass human count.
- **Confidence:** User-provided; assumed high for videos 1–4. Videos 5–10 **not yet counted** (`coach_count: null`).

### Full video table

| Video | Resolution | FPS | Duration (s / frames) | Camera / angle notes | GT coaches | **Old pred** (pre multi-signal) | **New pred** (2026-07-08) | Passage duration | Body tracks | Label tracks | Deduped | Line cross | Notes |
|-------|------------|-----|----------------------|----------------------|------------|--------------------------------|---------------------------|------------------|-------------|--------------|---------|------------|-------|
| Indian_railways_1.mp4 | 1920×1080 | 25.0 | 90.2 / 2254 | Side view; original test video | **25** | **25** ✓ | **33** ✗ (+8) | ~full video (single train) | 32 | 11 | 31 | 33 | Sparse labels; overcount after refactor |
| indian_railway_2.mp4 | 1280×720 | 25.0 | 107.6 / 2691 | Side view | **24** | **23** (±1) | **35** ✗ (+11) | ~full video | 34 | 12 | 34 | 32 | Worst regression |
| Indian_Railways_3.mp4 | 1280×720 | 25.0 | 66.2 / 1654 | Side view | **18** | **8** ✗ | **18** ✓ | Tracks span ~frames 92–1595 (~full 66s) | 19 | 4 | 18 | 21 | **Fixed** by new logic |
| indian_railway_4.mp4 | 768×432 | 30.0 | 59.9 / 1797 | Side view; lower res | **24** | **25** (±1) | **24** ✓ | ~full video | 24 | 29 | 24 | 24 | Best label coverage; exact match |
| indian_railways_5.mp4 | 1280×720 | 25.0 | 899.8 / 22496 | New from zip | **null** | not run | not eval | unknown | — | — | — | — | ~15 min; GT pending |
| indian_railways_6.mp4 | 1920×1080 | 25.0 | 358.7 / 8967 | New from zip | **null** | not run | not eval | unknown | — | — | — | — | ~6 min |
| indian_railways_7.mp4 | 1920×1080 | 25.0 | 298.4 / 7461 | New from zip | **null** | not run | not eval | unknown | — | — | — | — | ~5 min |
| indian_railways_8.mp4 | 1920×1080 | 25.0 | 599.6 / 14990 | New from zip | **null** | not run | not eval | unknown | — | — | — | — | ~10 min |
| indian_railways_9.mp4 | 1920×1080 | 18.0 | 1379.7 / 24835 | New from zip | **null** | not run | not eval | unknown | — | — | — | — | ~23 min |
| indian_railways_10.mp4 | 1920×1080 | 25.0 | 1381.3 / 34533 | New from zip | **null** | not run | not eval | unknown | — | — | — | — | ~23 min |
| dual_platform.mp4 | unknown | unknown | unknown | Between two platforms | **40 total** (22+18) | not run | not eval | unknown | — | — | — | — | **File missing** from raw_videos/ |

**Old pred source:** `outputs/raw_videos_summary.json` (pre multi-signal counting run).  
**New pred source:** `outputs/count_evaluation.json` (2026-07-08 batch eval).

### Method breakdown (new pipeline) — videos 1–4

| Video | label_primary | deduped_body | line_cross | final | confidence |
|-------|--------------:|-------------:|-----------:|------:|------------|
| 1 | 34 | 31 | 33 | 33 | medium |
| 2 | 36 | 34 | 32 (dropped as outlier in one run) | 35 | medium |
| 3 | 18 | 18 | 21 | 18 | medium |
| 4 | 29 | 24 | 24 | 24 | medium |

---

## 7. Diagnostics Already Run

### Video 3 "detection gap" investigation (prior conversation)
- **Initial symptom:** Predicted 8 vs GT 18 — looked like train only detected for ~15s of 66s.
- **Finding:** Body tracks span frames **92–1595** (~full video). **Not** a pure empty-frame / invisible-train problem.
- **Root cause identified:** ByteTrack fragmentation + strict `MIN_TRACK_FRAMES_BODY=50` + `/1.5` heuristic undercounting.
- **Confirmation method:** Track-level analysis (first_frame, last_frame, valid track counts) — not full frame-by-frame visual audit documented in repo.

### Debug videos available
| Video | Path |
|-------|------|
| 1 | `outputs/Indian_railways_1_debug.mp4` |
| 2 | `outputs/indian_railway_2_debug.mp4` |
| 3 | `outputs/Indian_Railways_3_debug.mp4` |
| 4 | `outputs/indian_railway_4_debug.mp4` |

Generate more: `python scripts/run_count.py --video <path> --save-debug`

### Confidence threshold sweep
- **`tune_count.py`** sweeps `YOLO_CONF` ∈ {0.50, 0.45, 0.40, 0.35, 0.30, 0.25} × `min_track_frames` ∈ {40,35,30,25,20,15}.
- **Full sweep results not saved** to a file in repo at dump time — script prints to stdout only.
- **Formal recall/FP curve vs conf:** not run / unknown.

### `tune_count.py` runs
- Script exists with `--all` flag for all GT videos with non-null coach_count.
- **`data/camera_profiles.json`:** written only after a successful `--all` sweep; may not exist yet.

### Unit tests
- **96 pytest tests pass** including `test_track_deduper`, `test_line_cross_counter`, `test_count_ensemble`, `test_counter`.
- **Single-train regression test** (`scripts/evaluate_single_train_regression.py`): existed for multi-train backward compat; 4/4 passed before counting refactor.

---

## 8. Known Issues / Edge Cases Observed

### Multi-train-in-frame
- **Implemented:** `MULTI_TRAIN_ENABLED=True` (default).
- **How:** `TrainSegmenter` clusters tracks by direction, time gap (`TRAIN_GAP_SECONDS=20`), lane (`PLATFORM_SPLIT_Y` for cy-based split).
- **Single train backward compat:** When `train_count==1`, uses global count (not per-passage subset).
- **Over-segmentation guard:** `_maybe_collapse_passages()` merges spurious splits.
- **API:** `GET /jobs/{id}/multi_train`

### Occlusion sources
- Platform pillars (explicitly mentioned in ByteTrack yaml comments)
- Unknown: signage, crowds, overlapping coaches

### Lighting / weather
- Not systematically tested; videos appear daytime.

### Label detection good/bad by video
| Video | Label tracks | Assessment |
|-------|-------------|------------|
| 4 | 29 | **Good** — labels drive accurate count |
| 1, 2 | 11–12 | **Bad** — ~50% label recall vs coaches |
| 3 | 4 | **Very bad** for labels; bodies saved the count after refactor |

---

## 9. What's Already Been Tried

| Change | Measured effect |
|--------|-----------------|
| **Original `/1.5` fallback** | Video 1 exact (25); video 2 close (23); video 3 severe undercount (8) |
| **Multi-train pipeline** | 82→96 tests; single-train regression 4/4 pass; no change to global count when 1 train |
| **MIN_TRACK_FRAMES_BODY 50→40** | Recovers short body fragments; helps video 3 |
| **Geometric track dedup** | Barely merges on v1–2 (32→31); fixed over-merging bug (sequential chaining entire train) |
| **Line-crossing counter** | Often **over-counts** on v1–2 (33, 32) due to fragment IDs |
| **Count ensemble** | When all 3 signals agree high, locks in wrong count on v1–2 |
| **Remove `/1.5`, use label + all unpaired deduped bodies** | **Regression on v1–2** (+8 to +11 error); **fix on v3** (8→18) |
| **Line-cross outlier rejection** | Helps video 2 slightly (drops line_cross when far from others) |
| **Body state filter fix** (use MIN_TRACK_FRAMES_BODY not 15 for dedup input) | Improved numbers vs broken state where dedup used 15f tracks |
| **Fine-tune on videos 5–10** | **Not done** — Roboflow export missing; 60 sample frames in `data/frames_new/` |
| **tune_count.py --all** | Implemented; full results not archived |

### Ruled out
- **"Video 3 train only visible 15s"** — ruled out via track span analysis.
- **Pure YOLO model swap** — same `yolo_coach.pt`; counting math change caused v1–2 regression, not retraining.

---

## 10. Open Questions / Where Help Is Needed

### Immediate ambiguity
1. **Restore `/1.5` (or equivalent) only when label coverage < 70%?** Would recover v1–2 without breaking v3 if tuned carefully.
2. **Should line-cross count per deduped cluster instead of per track ID?** Would reduce 33→~25 on video 1.
3. **Is GT count methodology consistent?** Engine included in all counts — are partial coaches at frame edge counted?

### Priority order (user may want to revise)
1. **Fix videos 1 & 2 regression** (counting logic — highest pain)
2. **Fill GT for videos 5–10** (blocks full 10-video gate)
3. **Roboflow label `coach-label` on frames_new** + fine-tune (detection improvement)
4. **Per-camera profiles** (`camera_profiles.json` actually loaded at inference)
5. **GPU inference** (speed for 15–23 min videos)

### Specific decision requested
> Should the ensemble trust **label_primary** when `label_track_count` is low (<50% of deduped_body), or cap fallback using a fragmentation factor?

### Regression math example (video 1) for external reviewer
```
OLD: 11 labels + round((32-11)/1.5) = 11 + 14 = 25
NEW: 11 labels + (31 deduped - 8 paired bodies) = 11 + 23 = 34 → ensemble → 33
```
The `/1.5` assumed ~1.5 body IDs per unlabeled coach. Dedup only achieves ~1.28× on video 1, then **all** unpaired bodies are added back.

---

## Appendix A: `cfg/bytetrack_coach.yaml` (verbatim)

```yaml
# ByteTrack configuration tuned for Indian railway coach tracking
# Side-view, fixed camera, train moving horizontally through frame

tracker_type: bytetrack

# --- Detection thresholds ---
track_high_thresh: 0.50
track_low_thresh: 0.20
new_track_thresh: 0.50

# --- Track lifecycle ---
track_buffer: 120

# --- Association ---
match_thresh: 0.70
fuse_score: true
```

---

## Appendix B: `app/config.py` (verbatim)

```python
from pathlib import Path



from pydantic_settings import BaseSettings





class Settings(BaseSettings):

    UPLOAD_DIR: str = "./uploads"

    OUTPUT_DIR: str = "./outputs"

    YOLO_MODEL_PATH: str = "./models/yolo_coach.pt"

    FRAME_SAMPLE_RATE: int = 3

    YOLO_CONF: float = 0.25

    YOLO_IOU: float = 0.45

    TRACK_BUFFER: int = 30

    MIN_TRACK_FRAMES: int = 15

    MIN_TRACK_FRAMES_BODY: int = 40

    DEDUP_GAP_FRAMES: int = 60

    DEDUP_CY_BAND_PX: float = 80.0

    DEDUP_CX_BAND_PX: float = 120.0

    LINE_CROSS_X: float = 0.5

    LINE_CROSS_DEBOUNCE_SEC: float = 0.8

    COUNT_AGREEMENT_TOLERANCE: int = 2

    SHARP_FRAME_COUNT: int = 5

    DATABASE_URL: str = "sqlite:///./atcr.db"

    MIN_OCR_TRACK_FRAMES: int = 5

    OCR_FRAME_SAMPLES: int = 5

    OCR_CROP_PAD: float = 0.25

    OCR_LANGUAGES: str = "en,hi"

    CLASS_COACH: int = 0

    CLASS_COACH_LABEL: int = 1

    MULTI_TRAIN_ENABLED: bool = True

    TRAIN_GAP_SECONDS: float = 20.0

    DIRECTION_VELOCITY_THRESH: float = 0.5

    PLATFORM_SPLIT_X: float = 0.5

    PLATFORM_SPLIT_Y: float = 0.5

    MIN_TRAIN_TRACKS: int = 3

    STATIONARY_VELOCITY_THRESH: float = 0.3



    @property

    def project_root(self) -> Path:

        return Path(__file__).resolve().parent.parent





settings = Settings()

```

---

## Appendix C: Key output file paths

```
outputs/count_evaluation.json          # latest batch eval (4 videos)
outputs/raw_videos_summary.json        # OLD counts before refactor
outputs/Indian_railways_1_count.json   # per-video detail with count_methods
outputs/*_debug.mp4                    # annotated debug videos
data/ground_truth.json                 # manual GT
data/frames_new/                       # 60 frames (sample extraction from v5-10)
```

---

*End of context dump. Update this file when GT, model, or counting logic changes.*
