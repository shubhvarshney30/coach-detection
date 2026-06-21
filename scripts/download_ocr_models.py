"""
Download / verify OCR engines for coach-label reading.

Tries EasyOCR model weights from GitHub; if that fails (network), verifies
RapidOCR (ONNX models ship with pip — no GitHub needed).

Usage:
    python scripts/download_ocr_models.py
    python scripts/download_ocr_models.py --languages en
    python scripts/download_ocr_models.py --rapidocr-only
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# EasyOCR model URLs (GitHub releases)
MODELS = {
    "craft_mlt_25k.zip": {
        "url": "https://github.com/JaidedAI/EasyOCR/releases/download/pre-v1.1.6/craft_mlt_25k.zip",
        "md5": "2f8227d2def4037cdb3b34389dcf9ec1",
        "always": True,
    },
    "english_g2.zip": {
        "url": "https://github.com/JaidedAI/EasyOCR/releases/download/v1.3/english_g2.zip",
        "md5": "5864788e1821be9e454ec108d61b887d",
        "langs": {"en"},
    },
    "devanagari.zip": {
        "url": "https://github.com/JaidedAI/EasyOCR/releases/download/pre-v1.1.6/devanagari.zip",
        "md5": "db6b1f074fae3070f561675db908ac08",
        "langs": {"hi"},
    },
}

DEFAULT_MODEL_DIR = Path.home() / ".EasyOCR" / "model"


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def download_and_extract(name: str, info: dict, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    zip_path = dest / name

    if zip_path.exists():
        print(f"  skip (exists): {name}")
    else:
        print(f"  downloading: {name}")
        print(f"    from {info['url']}")
        urlretrieve(info["url"], zip_path)
        print(f"    saved {zip_path.stat().st_size // 1024} KB")

    print(f"  extracting: {name}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest)

    if name == "craft_mlt_25k.zip":
        pth = dest / "craft_mlt_25k.pth"
        if pth.exists() and _md5(pth) != info["md5"]:
            print(f"  WARNING: MD5 mismatch for {pth.name}")


def verify_easyocr(langs: set[str]) -> bool:
    dest = DEFAULT_MODEL_DIR
    print(f"\nEasyOCR model directory: {dest}")
    try:
        for name, info in MODELS.items():
            if info.get("always"):
                download_and_extract(name, info, dest)
                continue
            model_langs = info.get("langs", set())
            if langs & model_langs:
                download_and_extract(name, info, dest)
    except (URLError, TimeoutError, OSError) as exc:
        print(f"\nEasyOCR download failed: {exc}")
        return False

    print("\nVerifying EasyOCR Reader...")
    import easyocr

    lang_list = sorted(langs)
    easyocr.Reader(lang_list, gpu=False, verbose=True)
    print(f"OK — EasyOCR ready for {lang_list}")
    print(f"Models in: {dest}")
    return True


def ensure_rapidocr_installed() -> None:
    try:
        import rapidocr_onnxruntime  # noqa: F401
    except ImportError:
        print("Installing rapidocr-onnxruntime...")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "rapidocr-onnxruntime>=1.2.3"]
        )


def verify_rapidocr() -> bool:
    ensure_rapidocr_installed()
    print("\nVerifying RapidOCR (ONNX, offline)...")
    import cv2
    import numpy as np
    from rapidocr_onnxruntime import RapidOCR

    engine = RapidOCR()
    # Smoke test on a blank image — engine init + inference must succeed
    blank = np.zeros((32, 128, 3), dtype=np.uint8)
    cv2.putText(blank, "TEST", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    result, _ = engine(blank)
    print(f"OK — RapidOCR ready (smoke test: {result})")
    return True


def main():
    parser = argparse.ArgumentParser(description="Download / verify OCR models")
    parser.add_argument(
        "--dir",
        default=str(DEFAULT_MODEL_DIR),
        help="EasyOCR model storage directory (default: ~/.EasyOCR/model)",
    )
    parser.add_argument(
        "--languages",
        default="en,hi",
        help="Languages for EasyOCR recognizer models (default: en,hi)",
    )
    parser.add_argument(
        "--rapidocr-only",
        action="store_true",
        help="Skip EasyOCR download; only install/verify RapidOCR",
    )
    args = parser.parse_args()

    langs = {x.strip() for x in args.languages.split(",") if x.strip()}
    easyocr_ok = False

    if not args.rapidocr_only:
        easyocr_ok = verify_easyocr(langs)

    rapidocr_ok = verify_rapidocr()

    if easyocr_ok:
        print("\nPrimary engine: EasyOCR")
    elif rapidocr_ok:
        print("\nPrimary engine: RapidOCR (EasyOCR unavailable — GitHub may be blocked)")
    else:
        print("\nERROR: No OCR engine available.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
