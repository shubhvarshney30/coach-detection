"""
Multi-signal weighted voting engine for coach-type classification.

Combines coach_code, class_text, capacity, and coach_number (registry) signals.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

from app.coach_type.registry import CoachRegistry
from app.coach_type.signals import CoachSignals
from app.pipeline.type_normaliser import CoachType, NormalisedLabel


@dataclass
class Evidence:
    coach_type: str
    confidence: float
    source: str  # coach_code | class_text | capacity | coach_number


WEIGHTS: dict[str, float] = {
    "coach_code": 1.00,
    "class_text": 1.00,
    "capacity": 0.95,
    "coach_number": 0.98,
}

# Coach code → type
_EXPLICIT_CODES: dict[str, CoachType] = {
    "GS": CoachType.GENERAL,
    "GEN": CoachType.GENERAL,
    "SL": CoachType.SLEEPER,
    "PC": CoachType.POWER,
    "SLR": CoachType.POWER,
    "EOG": CoachType.POWER,
    "3A": CoachType.AC3,
    "2A": CoachType.AC2,
    "1A": CoachType.AC1,
}

_PREFIX_TYPES: list[tuple[str, CoachType]] = [
    ("WAP", CoachType.ENGINE),
    ("WAG", CoachType.ENGINE),
    ("WDP", CoachType.ENGINE),
    ("WAM", CoachType.ENGINE),
    ("HA", CoachType.AC1),
    ("S", CoachType.SLEEPER),
    ("B", CoachType.AC3),
    ("A", CoachType.AC2),
    ("H", CoachType.AC1),
    ("C", CoachType.GENERAL),
    ("D", CoachType.GENERAL),
]

_CLASS_TEXT_TO_TYPE: dict[str, CoachType] = {
    "SLEEPER": CoachType.SLEEPER,
    "SECOND SITTING": CoachType.GENERAL,
    "AC THREE TIER": CoachType.AC3,
    "AC TWO TIER": CoachType.AC2,
    "FIRST AC": CoachType.AC1,
    "CHAIR CAR": CoachType.GENERAL,
    "PANTRY CAR": CoachType.POWER,
    "LUGGAGE": CoachType.POWER,
    "GENERATOR": CoachType.POWER,
    "GENERAL": CoachType.GENERAL,
    "HIGH CAPACITY PARCEL": CoachType.POWER,
}

_CAPACITY_TO_TYPE: dict[int, CoachType] = {
    72: CoachType.SLEEPER,
    64: CoachType.SLEEPER,
    46: CoachType.AC3,
    108: CoachType.GENERAL,
    78: CoachType.GENERAL,
}

_COACH_NUMBER_CONFIDENCE = 0.98


def _code_to_type(code: str) -> Optional[CoachType]:
    upper = code.upper()
    if upper in _EXPLICIT_CODES:
        return _EXPLICIT_CODES[upper]
    if "POWER" in upper and "CAR" in upper:
        return CoachType.POWER
    for prefix, coach_type in _PREFIX_TYPES:
        if upper.startswith(prefix) and (
            len(upper) == len(prefix) or upper[len(prefix) :].isdigit()
        ):
            return coach_type
    return None


class VotingEngine:
    """Weighted vote across all extracted signals."""

    def __init__(self, registry: CoachRegistry | None = None):
        self.registry = registry

    def _build_evidence(self, signals: CoachSignals, ocr_confidence: float) -> list[Evidence]:
        base = max(ocr_confidence, 0.5) if signals.raw_text.strip() else 0.0
        evidence: list[Evidence] = []

        for code in signals.coach_codes:
            coach_type = _code_to_type(code)
            if coach_type:
                evidence.append(
                    Evidence(coach_type=coach_type.value, confidence=base, source="coach_code")
                )

        for text in signals.class_texts:
            coach_type = _CLASS_TEXT_TO_TYPE.get(text)
            if coach_type:
                evidence.append(
                    Evidence(coach_type=coach_type.value, confidence=base, source="class_text")
                )

        for cap in signals.capacities:
            coach_type = _CAPACITY_TO_TYPE.get(cap)
            if coach_type:
                evidence.append(
                    Evidence(
                        coach_type=coach_type.value,
                        confidence=base * 0.95,
                        source="capacity",
                    )
                )

        if self.registry is not None:
            for number in signals.coach_numbers:
                coach_type_str = self.registry.lookup(number)
                if coach_type_str:
                    evidence.append(
                        Evidence(
                            coach_type=coach_type_str,
                            confidence=_COACH_NUMBER_CONFIDENCE,
                            source="coach_number",
                        )
                    )

        return evidence

    def vote(self, signals: CoachSignals, ocr_confidence: float = 0.0) -> NormalisedLabel:
        evidence = self._build_evidence(signals, ocr_confidence)

        if not evidence:
            return NormalisedLabel(
                CoachType.UNKNOWN,
                signals.coach_codes[0] if signals.coach_codes else None,
                ocr_confidence * 0.5 if signals.raw_text.strip() else 0.0,
            )

        scores: dict[str, float] = defaultdict(float)
        for e in evidence:
            weight = WEIGHTS.get(e.source, 0.5)
            scores[e.coach_type] += e.confidence * weight

        winner_key = max(scores, key=scores.get)
        winner_type = CoachType(winner_key)

        total_weight = sum(WEIGHTS.values())
        best_conf = min(1.0, scores[winner_key] / total_weight)

        coach_code: Optional[str] = None
        for code in signals.coach_codes:
            if _code_to_type(code) == winner_type:
                coach_code = code
                break
        if coach_code is None and signals.coach_codes:
            coach_code = signals.coach_codes[0]

        return NormalisedLabel(winner_type, coach_code, best_conf)

    def vote_with_evidence(
        self, signals: CoachSignals, ocr_confidence: float = 0.0
    ) -> tuple[NormalisedLabel, list[Evidence]]:
        """Return prediction plus evidence list (for debugging/tests)."""
        evidence = self._build_evidence(signals, ocr_confidence)
        label = self.vote(signals, ocr_confidence)
        return label, evidence
