"""
Standard Indian Railways rake type patterns for template-based gap filling.

Templates are coarse type sequences (not exact coach codes). Used only to
upgrade unknown slots when direct OCR and numeric gap-fill did not apply.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from app.pipeline.sequence_infer import CompositionEntry
from app.pipeline.type_normaliser import CoachType

# Typical rake type blocks (engine excluded — counted as coach body in side view)
TEMPLATE_TYPE_SEQUENCES: Dict[str, List[str]] = {
    "express_lhb": [
        CoachType.POWER.value,
        CoachType.SLEEPER.value,
        CoachType.AC3.value,
        CoachType.GENERAL.value,
        CoachType.POWER.value,
    ],
    "express_icf": [
        CoachType.POWER.value,
        CoachType.SLEEPER.value,
        CoachType.AC3.value,
        CoachType.AC2.value,
        CoachType.GENERAL.value,
        CoachType.POWER.value,
    ],
    "rajdhani": [
        CoachType.POWER.value,
        CoachType.AC1.value,
        CoachType.AC2.value,
        CoachType.AC3.value,
        CoachType.POWER.value,
    ],
    "mail": [
        CoachType.POWER.value,
        CoachType.SLEEPER.value,
        CoachType.AC3.value,
        CoachType.GENERAL.value,
        CoachType.POWER.value,
    ],
}

_TEMPLATE_CONFIDENCE = 0.60


def _observed_signature(composition: List[CompositionEntry]) -> List[Optional[str]]:
    return [
        None if e.coach_type == CoachType.UNKNOWN.value else e.coach_type
        for e in composition
    ]


def _score_template(observed: List[Optional[str]], template: List[str]) -> float:
    """Simple alignment score: fraction of known observed types matching template."""
    if not observed:
        return 0.0
    known_positions = [(i, t) for i, t in enumerate(observed) if t is not None]
    if not known_positions:
        return 0.0

    best_score = 0.0
    # Slide template window over observed length
    for offset in range(max(1, len(observed) - len(template) + 1)):
        matches = 0
        total = 0
        for i, obs_type in enumerate(observed):
            if obs_type is None:
                continue
            total += 1
            t_idx = i - offset
            if 0 <= t_idx < len(template) and template[t_idx] == obs_type:
                matches += 1
        if total:
            best_score = max(best_score, matches / total)
    return best_score


def _best_template(observed: List[Optional[str]]) -> Tuple[Optional[str], List[str], float]:
    best_name: Optional[str] = None
    best_seq: List[str] = []
    best_score = 0.0
    for name, seq in TEMPLATE_TYPE_SEQUENCES.items():
        score = _score_template(observed, seq)
        if score > best_score:
            best_score = score
            best_name = name
            best_seq = seq
    return best_name, best_seq, best_score


def _neighbor_type(composition: List[CompositionEntry], idx: int, direction: int) -> Optional[str]:
    j = idx + direction
    while 0 <= j < len(composition):
        t = composition[j].coach_type
        if t != CoachType.UNKNOWN.value:
            return t
        j += direction
    return None


class TemplateAligner:
    """Fill remaining unknown composition slots using rake templates and neighbors."""

    min_template_score: float = 0.35

    def apply(self, composition: List[CompositionEntry]) -> int:
        if not composition:
            return 0

        filled = 0
        observed = _observed_signature(composition)
        template_name, template_seq, score = _best_template(observed)

        for i, entry in enumerate(composition):
            if entry.coach_type != CoachType.UNKNOWN.value:
                continue
            if entry.coach_code:
                continue  # already has code from gap infer
            if entry.source == "unknown":
                continue  # synthetic padding slot — do not guess

            suggested: Optional[str] = None
            before = _neighbor_type(composition, i, -1)
            after = _neighbor_type(composition, i, 1)

            if before and after and before == after:
                suggested = before
            elif before and not after:
                suggested = before
            elif after and not before:
                suggested = after
            elif template_name and score >= self.min_template_score:
                # Map position to template segment
                ratio = i / max(len(composition) - 1, 1)
                t_idx = min(int(ratio * len(template_seq)), len(template_seq) - 1)
                suggested = template_seq[t_idx]

            if suggested and suggested != CoachType.UNKNOWN.value:
                entry.coach_type = suggested
                entry.confidence = max(entry.confidence, _TEMPLATE_CONFIDENCE)
                entry.inferred = True
                entry.source = "template"
                refs = [x for x in [before, after, template_name] if x]
                entry.inferred_from = refs
                filled += 1

        return filled
