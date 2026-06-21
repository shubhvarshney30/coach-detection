"""
Extract structured signals from raw OCR text on coach-label plates.

Signals:
  - coach_codes: S8, B3, GS, etc.
  - class_texts: SLEEPER, AC THREE TIER, etc.
  - capacities: 72, 64, 46, etc.
  - coach_numbers: 194321, 174551, etc.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.coach_type.constants import ZONE_CODES
from app.pipeline.type_normaliser import _clean_ocr_text


@dataclass
class CoachSignals:
    raw_text: str
    coach_codes: list[str] = field(default_factory=list)
    class_texts: list[str] = field(default_factory=list)
    capacities: list[int] = field(default_factory=list)
    coach_numbers: list[str] = field(default_factory=list)


# Coach code patterns — order matters (longer/more specific first)
_COACH_CODE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(WAP\d*|WAG\d*|WDP\d*|WAM\d*)\b", re.I),
    re.compile(r"\b(POWER\s*CAR)\b", re.I),
    re.compile(r"\b(HA\d+)\b", re.I),
    re.compile(r"\b(3A|2A|1A)\b", re.I),
    re.compile(r"\b(S\d+)\b", re.I),
    re.compile(r"\b(B\d+)\b", re.I),
    re.compile(r"\b(A\d+)\b", re.I),
    re.compile(r"\b(H\d+)\b", re.I),
    re.compile(r"\b(C\d+)\b", re.I),
    re.compile(r"\b(D\d+)\b", re.I),
    re.compile(r"\b(EOG|SLR|PC|GS|GEN|SL)\b", re.I),
]

# Explicit class text on Indian Railways plates
_CLASS_TEXT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"AC\s*THREE\s*TIER", re.I), "AC THREE TIER"),
    (re.compile(r"AC\s*TWO\s*TIER", re.I), "AC TWO TIER"),
    (re.compile(r"FIRST\s*AC", re.I), "FIRST AC"),
    (re.compile(r"SECOND\s*SITTING", re.I), "SECOND SITTING"),
    (re.compile(r"CHAIR\s*CAR", re.I), "CHAIR CAR"),
    (re.compile(r"PANTRY\s*CAR", re.I), "PANTRY CAR"),
    (re.compile(r"GENERATOR", re.I), "GENERATOR"),
    (re.compile(r"LUGGAGE", re.I), "LUGGAGE"),
    (re.compile(r"SLEEPER", re.I), "SLEEPER"),
    (re.compile(r"GENERAL", re.I), "GENERAL"),
    (re.compile(r"HIGH\s*CAPACITY\s*PARCEL", re.I), "HIGH CAPACITY PARCEL"),
]

# Capacity: "72 BERTH", "108 SEAT", "72 SEATS"
_CAPACITY_PATTERN = re.compile(
    r"\b(\d{2,3})\s*(?:BERTH|BERHS|SEAT|SEATS)\b",
    re.I,
)

# 5-6 digit Indian Railways coach numbers
_COACH_NUMBER_PATTERN = re.compile(r"\b(\d{5,6})\b")

# Exclude berth/seat counts accidentally read as long numbers
_BERTH_SEAT_NUMBER_PATTERN = re.compile(
    r"\b(\d{5,6})\s*(?:BERTH|BERHS|SEAT|SEATS)\b",
    re.I,
)


class SignalExtractor:
    """Parse raw OCR text into coach classification signals."""

    def extract(self, raw_text: str) -> CoachSignals:
        cleaned = _clean_ocr_text(raw_text)
        if not cleaned:
            return CoachSignals(raw_text=raw_text)

        coach_codes = self._extract_coach_codes(cleaned)
        class_texts = self._extract_class_texts(cleaned)
        capacities = self._extract_capacities(cleaned)
        coach_numbers = self._extract_coach_numbers(cleaned)

        return CoachSignals(
            raw_text=raw_text,
            coach_codes=coach_codes,
            class_texts=class_texts,
            capacities=capacities,
            coach_numbers=coach_numbers,
        )

    def _extract_coach_codes(self, cleaned: str) -> list[str]:
        found: list[str] = []
        seen: set[str] = set()
        for pattern in _COACH_CODE_PATTERNS:
            for match in pattern.finditer(cleaned):
                code = match.group(1).upper().replace(" ", "")
                if code in ZONE_CODES:
                    continue
                if code not in seen:
                    seen.add(code)
                    found.append(code)
        return found

    def _extract_class_texts(self, cleaned: str) -> list[str]:
        found: list[str] = []
        seen: set[str] = set()
        for pattern, label in _CLASS_TEXT_PATTERNS:
            if pattern.search(cleaned) and label not in seen:
                seen.add(label)
                found.append(label)
        return found

    def _extract_capacities(self, cleaned: str) -> list[int]:
        found: list[int] = []
        seen: set[int] = set()
        for match in _CAPACITY_PATTERN.finditer(cleaned):
            cap = int(match.group(1))
            if cap not in seen:
                seen.add(cap)
                found.append(cap)
        return found

    def _extract_coach_numbers(self, cleaned: str) -> list[str]:
        """Extract 5-6 digit coach numbers, excluding berth/seat false positives."""
        found: list[str] = []
        seen: set[str] = set()

        berth_seat_nums = {
            m.group(1) for m in _BERTH_SEAT_NUMBER_PATTERN.finditer(cleaned)
        }

        for match in _COACH_NUMBER_PATTERN.finditer(cleaned):
            number = match.group(1)
            if number in berth_seat_nums:
                continue
            if number.startswith(("72", "64", "46", "108", "78")) and len(number) == 5:
                continue
            if number not in seen:
                seen.add(number)
                found.append(number)
        return found
