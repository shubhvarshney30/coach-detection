"""GPU / device helpers for YOLO and OCR."""
from __future__ import annotations

from typing import Union

Device = Union[str, int]


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def resolve_yolo_device(requested: str) -> Device:
    """
    Map config YOLO_DEVICE to an Ultralytics device argument.

    - auto: cuda:0 when available, else cpu
    - 0 / cuda / cuda:0: use GPU when available, else cpu
    - cpu: always CPU
    """
    req = (requested or "auto").strip().lower()
    if req == "cpu":
        return "cpu"
    if req in {"auto", "0", "cuda", "cuda:0", "gpu"}:
        return 0 if _cuda_available() else "cpu"
    return requested


def resolve_ocr_gpu(requested: bool | None = None) -> bool:
    """Use GPU for EasyOCR when configured and CUDA is available."""
    if requested is not None:
        return bool(requested) and _cuda_available()
    try:
        from app.config import settings

        return bool(settings.OCR_GPU) and _cuda_available()
    except Exception:
        return False


def gpu_status() -> dict:
    """Summary for /health and diagnostics."""
    try:
        import torch

        cuda = torch.cuda.is_available()
        device_name = torch.cuda.get_device_name(0) if cuda else None
        return {
            "cuda_available": cuda,
            "device_name": device_name,
            "torch_version": torch.__version__,
        }
    except Exception as exc:
        return {"cuda_available": False, "device_name": None, "error": str(exc)}
