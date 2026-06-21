"""
Filter non-type label text (zone plates, end-of-train banners).

Zone-only reads like "SWR" are blocked unless paired with a type signal
(coach number, class text, or coach code).
"""
from __future__ import annotations

import re

from app.coach_type.constants import ZONE_CODES
from app.coach_type.signals import SignalExtractor
from app.pipeline.type_normaliser import _clean_ocr_text

_BANNER_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bTHANK\b", re.I),
    re.compile(r"TRAVEL", re.I),
    re.compile(r"\bZONE\b", re.I),
    re.compile(r"HAVE\s+A\s+NICE", re.I),
]


def is_banner_text(cleaned: str) -> bool:
    return any(p.search(cleaned) for p in _BANNER_PATTERNS)


def is_zone_only_text(cleaned: str) -> bool:
    tokens = cleaned.split()
    if not tokens:
        return False
    if len(tokens) == 1 and tokens[0] in ZONE_CODES:
        return True
    if all(t in ZONE_CODES for t in tokens):
        return True
    return False


def should_block_type_read(raw_text: str) -> bool:
    """
    Return True when OCR text should not contribute to coach-type classification.
    """
    cleaned = _clean_ocr_text(raw_text)
    if not cleaned:
        return False

    if is_banner_text(cleaned):
        return True

    if is_zone_only_text(cleaned):
        return True

    # Zone code + nothing else useful (e.g. "SWR" with no number/class)
    signals = SignalExtractor().extract(raw_text)
    has_type_signal = bool(
        signals.coach_codes
        or signals.class_texts
        or signals.capacities
        or signals.coach_numbers
    )
    if not has_type_signal and any(t in ZONE_CODES for t in cleaned.split()):
        # Text mentions a zone but carries no type info
        zone_tokens = [t for t in cleaned.split() if t in ZONE_CODES]
        remaining = [t for t in cleaned.split() if t not in ZONE_CODES]
        if zone_tokens and not remaining:
            return True

    return False
