"""
Grow coach_registry.json from confirmed type_count pipeline outputs.

Usage:
    python scripts/build_registry.py --input outputs/Indian_railways_1_type_count.json
    python scripts/build_registry.py --input outputs/*.json --min-confidence 0.7
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.coach_type.registry import CoachRegistry  # noqa: E402
from app.coach_type.signals import SignalExtractor  # noqa: E402
from app.pipeline.type_normaliser import CoachType  # noqa: E402

REGISTRY_PATH = ROOT / "data" / "coach_registry.json"


def _process_file(
    path: Path,
    registry: CoachRegistry,
    extractor: SignalExtractor,
    min_confidence: float,
) -> tuple[int, int, int]:
    """Returns (added, skipped_existing, skipped_low_conf)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    label_reads = data.get("label_reads", [])
    added = skipped_existing = skipped_low_conf = 0

    for read in label_reads:
        coach_type = read.get("coach_type")
        confidence = float(read.get("confidence", 0.0))
        raw_text = read.get("raw_text", "")

        if coach_type in (None, CoachType.UNKNOWN.value, "unknown"):
            continue
        if confidence < min_confidence:
            skipped_low_conf += 1
            continue

        signals = extractor.extract(raw_text)
        for number in signals.coach_numbers:
            if registry.lookup(number) is not None:
                skipped_existing += 1
                continue
            if registry.register(number, coach_type, overwrite=False):
                added += 1
                print(f"  + {number} -> {coach_type}  (from {path.name})")

    return added, skipped_existing, skipped_low_conf


def main():
    parser = argparse.ArgumentParser(description="Build coach number registry from type_count JSON")
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="Path(s) to *_type_count.json output file(s)",
    )
    parser.add_argument(
        "--registry",
        default=str(REGISTRY_PATH),
        help="Registry JSON path (default: data/coach_registry.json)",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.7,
        help="Minimum label read confidence to register (default: 0.7)",
    )
    args = parser.parse_args()

    registry = CoachRegistry(path=args.registry)
    extractor = SignalExtractor()

    total_added = total_skip_existing = total_skip_conf = 0
    files = []
    for pattern in args.input:
        p = Path(pattern)
        if p.is_file():
            files.append(p)
        else:
            files.extend(Path(ROOT).glob(pattern))

    if not files:
        raise SystemExit("No input files found.")

    print(f"Registry: {args.registry} ({len(registry)} entries)")
    print(f"Processing {len(files)} file(s)...")

    for path in files:
        if not path.exists():
            print(f"SKIP missing: {path}")
            continue
        added, skip_ex, skip_conf = _process_file(
            path, registry, extractor, args.min_confidence
        )
        total_added += added
        total_skip_existing += skip_ex
        total_skip_conf += skip_conf

    print("-" * 48)
    print(f"Added:              {total_added}")
    print(f"Skipped (existing): {total_skip_existing}")
    print(f"Skipped (low conf): {total_skip_conf}")
    print(f"Registry size:      {len(registry)}")


if __name__ == "__main__":
    main()
