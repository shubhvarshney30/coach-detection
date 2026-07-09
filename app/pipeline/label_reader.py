"""
Level 2 — crop coach-label ROI and run OCR.

Strategy: raw colour crop first (best for dark-blue Indian Railways plates),
then padded wide crop, then preprocessed binary, then Tesseract fallback.
Engines: EasyOCR (en + hi) when models are available; RapidOCR (offline ONNX) fallback.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from app.config import settings
from app.gpu import resolve_ocr_gpu


@dataclass
class OCRResult:
    raw_text: str
    confidence: float


def _parse_languages(raw: str | None) -> List[str]:
    if not raw:
        return ["en", "hi"]
    return [lang.strip() for lang in raw.split(",") if lang.strip()]


# EasyOCR lang code -> recognizer weight filename (after zip extract)
_EASYOCR_LANG_WEIGHTS = {
    "en": "english_g2.pth",
    "hi": "devanagari.pth",
}


def _easyocr_models_ready(languages: List[str], model_dir: Path | None = None) -> bool:
    """True only when detector + requested language weights exist locally (no download)."""
    root = model_dir or (Path.home() / ".EasyOCR" / "model")
    if not (root / "craft_mlt_25k.pth").is_file():
        return False
    for lang in languages:
        weight = _EASYOCR_LANG_WEIGHTS.get(lang)
        if weight and not (root / weight).is_file():
            return False
    return True


def _upscale_bgr(crop_bgr: np.ndarray, scale: int = 4) -> np.ndarray:
    h, w = crop_bgr.shape[:2]
    if h < 8 or w < 8:
        return crop_bgr
    return cv2.resize(crop_bgr, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)


def _preprocess_crop(crop_bgr: np.ndarray, scale: int = 4) -> np.ndarray:
    """Enhance small label crops for OCR (fallback path)."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if h < 8 or w < 8:
        return gray

    upscaled = cv2.resize(gray, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(upscaled)
    _, thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    opened = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    return opened


def crop_bbox(
    frame_bgr: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    pad: float = 0.25,
) -> np.ndarray:
    """Crop bbox from frame with optional proportional padding."""
    h, w = frame_bgr.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    px, py = bw * pad, bh * pad
    cx1 = max(0, int(x1 - px))
    cy1 = max(0, int(y1 - py))
    cx2 = min(w, int(x2 + px))
    cy2 = min(h, int(y2 + py))
    if cx2 <= cx1 or cy2 <= cy1:
        return np.empty((0, 0, 3), dtype=frame_bgr.dtype)
    return frame_bgr[cy1:cy2, cx1:cx2].copy()


class LabelReader:
    """OCR reader for coach-label plate crops."""

    def __init__(
        self,
        languages: Optional[List[str]] = None,
        gpu: bool | None = None,
        crop_pad: float | None = None,
    ):
        self.languages = languages or _parse_languages(settings.OCR_LANGUAGES)
        self.gpu = resolve_ocr_gpu(gpu)
        self.crop_pad = crop_pad if crop_pad is not None else settings.OCR_CROP_PAD
        self._easyocr_reader = None
        self._easyocr_init_failed = not _easyocr_models_ready(self.languages)
        self._rapidocr_reader = None
        self._rapidocr_init_failed = False

    def _get_easyocr(self):
        if self._easyocr_init_failed:
            return None
        if self._easyocr_reader is None:
            try:
                import easyocr  # lazy import — heavy dependency

                self._easyocr_reader = easyocr.Reader(
                    self.languages, gpu=self.gpu, verbose=False, download_enabled=False
                )
            except Exception:
                self._easyocr_init_failed = True
                return None
        return self._easyocr_reader

    def _run_easyocr(self, image: np.ndarray) -> OCRResult:
        reader = self._get_easyocr()
        if reader is None:
            return OCRResult("", 0.0)
        if len(image.shape) == 2:
            inp = image
        else:
            inp = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        detections = reader.readtext(inp, detail=1, paragraph=False)
        if not detections:
            return OCRResult("", 0.0)

        texts: List[str] = []
        confidences: List[float] = []
        for _bbox, text, conf in detections:
            if text and str(text).strip():
                texts.append(str(text).strip())
                confidences.append(float(conf))

        combined = " ".join(texts)
        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
        return OCRResult(combined, avg_conf)

    def _get_rapidocr(self):
        if self._rapidocr_init_failed:
            return None
        if self._rapidocr_reader is None:
            try:
                from rapidocr_onnxruntime import RapidOCR

                self._rapidocr_reader = RapidOCR()
            except Exception:
                self._rapidocr_init_failed = True
                return None
        return self._rapidocr_reader

    def _run_rapidocr(self, image: np.ndarray) -> OCRResult:
        reader = self._get_rapidocr()
        if reader is None:
            return OCRResult("", 0.0)
        if len(image.shape) == 2:
            inp = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            inp = image

        detections, _ = reader(inp)
        if not detections:
            return OCRResult("", 0.0)

        texts: List[str] = []
        confidences: List[float] = []
        for _box, text, conf in detections:
            if text and str(text).strip():
                texts.append(str(text).strip())
                confidences.append(float(conf))

        combined = " ".join(texts)
        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
        return OCRResult(combined, avg_conf)

    def _run_tesseract(self, image: np.ndarray) -> OCRResult:
        try:
            import pytesseract
        except ImportError:
            return OCRResult("", 0.0)

        config = "--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "
        text = pytesseract.image_to_string(image, config=config).strip()
        return OCRResult(text, 0.5 if text else 0.0)

    def read_crop(self, crop_bgr: np.ndarray) -> OCRResult:
        """Run OCR on a BGR crop — colour first, then fallbacks."""
        if crop_bgr.size == 0:
            return OCRResult("", 0.0)

        upscaled = _upscale_bgr(crop_bgr)
        primary: List[np.ndarray] = [crop_bgr, upscaled]
        fallback: List[np.ndarray] = [_preprocess_crop(crop_bgr), _preprocess_crop(upscaled)]

        engines: List[tuple] = []
        if not self._easyocr_init_failed:
            engines.append(("easyocr", self._run_easyocr))
        engines.append(("rapidocr", self._run_rapidocr))
        engines.append(("tesseract", self._run_tesseract))

        for run in (primary, fallback):
            for img in run:
                for _name, fn in engines:
                    try:
                        result = fn(img)
                        if result.raw_text:
                            return result
                    except Exception:
                        continue

        return OCRResult("", 0.0)

    def read_from_frame(
        self,
        frame_bgr: np.ndarray,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        pad: float | None = None,
    ) -> OCRResult:
        pad = self.crop_pad if pad is None else pad
        crop = crop_bbox(frame_bgr, x1, y1, x2, y2, pad=pad)
        result = self.read_crop(crop)
        if result.raw_text:
            return result

        # Wider crop captures bilingual class text above/beside the plate
        wide = crop_bbox(frame_bgr, x1, y1, x2, y2, pad=max(pad, 0.4))
        if wide.size > 0 and wide.shape != crop.shape:
            wide_result = self.read_crop(wide)
            if wide_result.raw_text:
                return wide_result

        return result
