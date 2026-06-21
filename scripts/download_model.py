"""
Download pre-trained YOLO coach detector weights from GitHub Releases.

Usage:
    python scripts/download_model.py
    python scripts/download_model.py --tag v1.0.0
    python scripts/download_model.py --url https://example.com/yolo_coach.pt
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEST = ROOT / "models" / "yolo_coach.pt"
DEFAULT_REPO = "brainRottedCoder/coach-detection"
DEFAULT_TAG = "v1.0.0"
ASSET_NAME = "yolo_coach.pt"


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def release_url(repo: str, tag: str) -> str:
    return f"https://github.com/{repo}/releases/download/{tag}/{ASSET_NAME}"


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".pt.download")
    print(f"Downloading: {url}")
    print(f"Destination: {dest}")
    try:
        urlretrieve(url, tmp)
    except (URLError, TimeoutError, OSError) as exc:
        tmp.unlink(missing_ok=True)
        raise SystemExit(
            f"Download failed: {exc}\n"
            "Ensure the GitHub Release exists, or copy yolo_coach.pt into models/ manually."
        ) from exc

    tmp.replace(dest)
    size_mb = dest.stat().st_size / (1024 * 1024)
    print(f"OK — saved {size_mb:.1f} MB to {dest}")
    print(f"MD5: {_md5(dest)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download yolo_coach.pt from GitHub Releases")
    parser.add_argument("--dest", default=str(DEFAULT_DEST), help="Output path")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="GitHub owner/repo")
    parser.add_argument("--tag", default=DEFAULT_TAG, help="Release tag")
    parser.add_argument("--url", default=None, help="Direct download URL (overrides --repo/--tag)")
    parser.add_argument("--force", action="store_true", help="Re-download even if file exists")
    args = parser.parse_args()

    dest = Path(args.dest)
    if dest.exists() and not args.force:
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"Model already exists ({size_mb:.1f} MB): {dest}")
        print("Use --force to re-download.")
        return

    url = args.url or release_url(args.repo, args.tag)
    download(url, dest)


if __name__ == "__main__":
    main()
