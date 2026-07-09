# Level 1 Count Policy

## Definition

`coach_count` in `data/ground_truth.json` is the number of **rolling stock units** that pass the camera, including the locomotive when visible.

| Setting | Meaning |
|---------|---------|
| `count_policy.includes_engine: true` (GT) | Manual counts include loco |
| `COUNT_INCLUDES_ENGINE=true` (config) | Do not subtract loco heuristically |
| `COUNT_INCLUDES_ENGINE=false` | Drop one leading loco candidate via `loco_filter.py` |

Keep GT and config aligned. Mismatch of ±1 on every video usually means engine policy drift.

## Primary algorithm

1. **Line-cross** (primary) — centroid crosses `LINE_CROSS_X` with **global** debounce (`LINE_CROSS_DEBOUNCE_SEC≈0.55`)  
2. **Deduped body tracks** (secondary) — geometric merge of ByteTrack fragments (predicted-cx continuity)  
3. **Label tracks** (tertiary) — capped unpaired-body fallback (max 30% of labels)  
4. **Ensemble guards** — if line+body look inflated vs labels, blend; if bodies incomplete, trust line-cross  

Configured by `COUNT_PRIMARY=line_cross` in `app/config.py`.  
Loco filter: only active when `COUNT_INCLUDES_ENGINE=false` (GT currently includes engine).

## Eval hygiene

```powershell
# Always clean stale JSONs before comparing
.\venv\Scripts\python.exe scripts/evaluate_count.py --clean --no-gate
```

Single source of truth: `outputs/count_evaluation.json` written by that script.  
`evaluate_count_batch.py` is the same entry point.

## Improving detector (Priority C)

```powershell
.\venv\Scripts\python.exe scripts/label_coverage_report.py
# Annotate more coach-label frames until >= 500 images with class 1
.\venv\Scripts\python.exe train_detector.py   # default yolov8s
```

Do not expand GT videos 5–10 until videos 1–4 are within ±1.
