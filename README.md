# ATCR System

Application code for the [Coach Detection](https://github.com/brainRottedCoder/coach-detection) project.

**Full setup and usage instructions:** see the [root README](../README.md).

## Quick commands

```powershell
.\setup.ps1                                                    # one-time setup
python scripts/run_count.py --video data/raw_videos/VIDEO.mp4  # count coaches
python scripts/run_type_count.py --video data/raw_videos/VIDEO.mp4  # + types
uvicorn app.main:app --reload --port 8000                      # REST API
```

## Docs in this folder

| File | Purpose |
|------|---------|
| `LEVEL1_DATASET_GUIDE.md` | Annotation & training workflow |
| `DATASETS.md` | External YOLO datasets |
| `scripts/download_model.py` | Fetch `yolo_coach.pt` from GitHub Releases |

## Layout

```
app/pipeline/   detector, tracker, counter, OCR, visualiser
app/coach_type/ type classification & coach registry
scripts/        CLI entry points
models/         yolo_coach.pt (pre-trained)
cfg/            ByteTrack tuning
```
