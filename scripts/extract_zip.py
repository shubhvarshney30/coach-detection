"""Extract Roboflow zips on Windows (handles long filenames)."""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def win_long_path(path: Path) -> str:
    resolved = str(path.resolve())
    if resolved.startswith("\\\\?\\"):
        return resolved
    return "\\\\?\\" + resolved


def extract_zip(zip_path: Path, dest: Path) -> tuple[int, int]:
    dest.mkdir(parents=True, exist_ok=True)
    ok = 0
    failed = 0

    with zipfile.ZipFile(win_long_path(zip_path)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            out = dest / info.filename
            out_parent = dest / Path(info.filename).parent
            out_parent.mkdir(parents=True, exist_ok=True)
            try:
                data = zf.read(info.filename)
                out_path = Path(win_long_path(out))
                out_path.write_bytes(data)
                ok += 1
            except OSError as exc:
                failed += 1
                if failed <= 5:
                    print(f"FAILED: {info.filename[:80]}... -> {exc}")

    return ok, failed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("zip_path")
    parser.add_argument("--dest", default=None)
    args = parser.parse_args()

    zip_path = Path(args.zip_path)
    if not zip_path.is_absolute():
        zip_path = ROOT / zip_path
    dest = Path(args.dest) if args.dest else zip_path.parent / zip_path.stem

    print(f"Extracting: {zip_path.name}")
    print(f"Destination: {dest}")
    ok, failed = extract_zip(zip_path, dest)
    print(f"Extracted: {ok} files | Failed: {failed}")


if __name__ == "__main__":
    main()
