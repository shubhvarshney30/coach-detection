"""
Coach number registry — lookup 5-6 digit coach numbers to canonical types.

Data file: data/coach_registry.json
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

_DEFAULT_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "coach_registry.json"
_default_instance: Optional["CoachRegistry"] = None


class CoachRegistry:
    """In-memory coach number registry backed by JSON."""

    def __init__(
        self,
        path: str | Path | None = None,
        data: dict[str, str] | None = None,
    ):
        self.path = Path(path) if path else None
        self._entries: dict[str, str] = {}
        if data is not None:
            self._entries = {k: v for k, v in data.items() if not str(k).startswith("_")}
        elif self.path is not None:
            self._load()
        elif path is None and data is None:
            self.path = _DEFAULT_PATH
            self._load()

    def _load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        self._entries = {k: v for k, v in raw.items() if not str(k).startswith("_")}

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "_description": "Coach number to coach_type mapping. Grows via scripts/build_registry.py.",
            **dict(sorted(self._entries.items())),
        }
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def default(cls) -> CoachRegistry:
        global _default_instance
        if _default_instance is None:
            _default_instance = cls(path=_DEFAULT_PATH)
        return _default_instance

    @classmethod
    def reset_default(cls) -> None:
        """Clear cached default instance (for tests)."""
        global _default_instance
        _default_instance = None

    def lookup(self, coach_number: str) -> Optional[str]:
        return self._entries.get(coach_number)

    def register(self, coach_number: str, coach_type: str, overwrite: bool = False) -> bool:
        """
        Add coach number mapping. Returns True if registered, False if skipped.
        """
        if not overwrite and coach_number in self._entries:
            return False
        self._entries[coach_number] = coach_type
        self._save()
        return True

    def __len__(self) -> int:
        return len(self._entries)

    def items(self):
        return self._entries.items()
