"""
Batch evaluate counting on all ground-truth videos.

Thin wrapper around evaluate_count.py (single eval path).

Usage:
    python scripts/evaluate_count_batch.py
    python scripts/evaluate_count_batch.py --clean
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    target = ROOT / "scripts" / "evaluate_count.py"
    # Keep user CLI flags (--clean, --no-gate)
    sys.argv[0] = str(target)
    runpy.run_path(str(target), run_name="__main__")
