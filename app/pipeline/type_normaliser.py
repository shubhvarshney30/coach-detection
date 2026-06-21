"""
Map raw OCR text from coach-label plates to canonical coach types.

Indian Railways label codes (examples):
  S1-S12  → sleeper
  B1-B6, 3A → ac_3tier
  A1-A4, 2A → ac_2tier
  H1-H2, 1A → ac_1tier
  GS, GEN → general
  PC, EOG, SLR → power
  WAP, WAG, WDP → engine
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple


class CoachType(str, Enum):
    SLEEPER = "sleeper"
    AC3 = "ac_3tier"
    AC2 = "ac_2tier"
    AC1 = "ac_1tier"
    GENERAL = "general"
    POWER = "power"
    ENGINE = "engine"
    UNKNOWN = "unknown"


# (pattern, coach_type, code_group_index or None)
_PATTERNS: list[tuple[re.Pattern[str], CoachType, Optional[int]]] = [
    (re.compile(r"\b(WAP\d*|WAG\d*|WDP\d*|WAM\d*|WAP7|WAG9)\b", re.I), CoachType.ENGINE, 1),
    (re.compile(r"\b(EOG|SLR|PC|POWER\s*CAR)\b", re.I), CoachType.POWER, 1),
    (re.compile(r"\b(1A)\b", re.I), CoachType.AC1, 1),
    (re.compile(r"\b(H[12])\b", re.I), CoachType.AC1, 1),
    (re.compile(r"\b(2A)\b", re.I), CoachType.AC2, 1),
    (re.compile(r"\b(A[1-4])\b", re.I), CoachType.AC2, 1),
    (re.compile(r"\b(3A)\b", re.I), CoachType.AC3, 1),
    (re.compile(r"\b(B[1-6])\b", re.I), CoachType.AC3, 1),
    (re.compile(r"\b(S1[0-2]|S[1-9])\b", re.I), CoachType.SLEEPER, 1),
    (re.compile(r"\b(SL)\b", re.I), CoachType.SLEEPER, 1),
    (re.compile(r"\b(GS|GEN|GENERAL)\b", re.I), CoachType.GENERAL, 1),
]


@dataclass
class NormalisedLabel:
    coach_type: CoachType
    coach_code: Optional[str]
    confidence: float


def _clean_ocr_text(text: str) -> str:
    """Normalise common OCR artefacts before regex matching."""
    t = text.upper().strip()
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\s+", " ", t)
    # Common confusions on small plates
    t = t.replace("0", "O") if re.search(r"S0|B0|A0|H0", t) else t
    return t


class CoachTypeNormaliser:
    """Convert raw OCR strings to canonical coach types."""

    def normalise(self, raw_text: str, ocr_confidence: float = 0.0) -> NormalisedLabel:
        cleaned = _clean_ocr_text(raw_text)
        if not cleaned:
            return NormalisedLabel(CoachType.UNKNOWN, None, 0.0)

        for pattern, coach_type, group_idx in _PATTERNS:
            match = pattern.search(cleaned)
            if match:
                code = match.group(group_idx).upper() if group_idx else None
                return NormalisedLabel(coach_type, code, ocr_confidence)

        return NormalisedLabel(CoachType.UNKNOWN, None, ocr_confidence * 0.5)

    def normalise_batch(self, items: list[tuple[str, float]]) -> list[NormalisedLabel]:
        return [self.normalise(text, conf) for text, conf in items]
