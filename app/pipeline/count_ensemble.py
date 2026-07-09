"""
Combine multiple counting signals into a final total with confidence.

Default policy (COUNT_PRIMARY=line_cross):
  - Prefer line-crossing when available
  - When line + body agree but labels are much lower → both may be inflated; blend
  - When line >> body → bodies incomplete; trust line-cross
  - When line << body → debounce under-count; blend up
"""
from __future__ import annotations

from statistics import median
from typing import Dict, List, Optional, Tuple

from app.config import settings


def _pairs_within_tolerance(values: List[int], tolerance: int) -> List[Tuple[int, int]]:
    pairs: List[Tuple[int, int]] = []
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            if abs(values[i] - values[j]) <= tolerance:
                pairs.append((i, j))
    return pairs


def ensemble_count(
    label_primary: int,
    deduped_body: int,
    line_cross: Optional[int] = None,
    tolerance: int | None = None,
    primary: str | None = None,
) -> Tuple[int, str, Dict[str, int]]:
    """
    Combine counting methods into final total + confidence.

    Returns (total, confidence, methods_dict).
    """
    tol = tolerance if tolerance is not None else settings.COUNT_AGREEMENT_TOLERANCE
    mode = (primary or settings.COUNT_PRIMARY).lower()

    methods: Dict[str, int] = {
        "label_primary": label_primary,
        "deduped_body": deduped_body,
    }
    if line_cross is not None:
        methods["line_cross"] = line_cross

    if mode == "line_cross" and line_cross is not None:
        return _line_cross_primary(label_primary, deduped_body, line_cross, tol, methods)

    if mode == "label_primary":
        return label_primary, "medium", methods

    return _median_ensemble(label_primary, deduped_body, line_cross, tol, methods)


def _line_cross_primary(
    label_primary: int,
    deduped_body: int,
    line_cross: int,
    tol: int,
    methods: Dict[str, int],
) -> Tuple[int, str, Dict[str, int]]:
    # Line-cross failed entirely (dual-train / frontal / long idle) — do not
    # return 0 when other signals exist.
    if line_cross <= 0:
        fallback = max(label_primary, deduped_body)
        if fallback > 0:
            return fallback, "low", methods
        return 0, "low", methods

    vals = [label_primary, deduped_body, line_cross]

    # A — all agree
    if max(vals) - min(vals) <= tol:
        return int(median(vals)), "high", methods

    # B — line + body look inflated vs labels: blend all three
    # (common when ID fragmentation / double-cross inflate both geometric signals)
    floor_signal = min(line_cross, deduped_body)
    if (
        label_primary >= 5
        and floor_signal - label_primary > tol * 2
        and deduped_body >= 8
    ):
        blended = int(
            round(0.30 * label_primary + 0.35 * deduped_body + 0.35 * line_cross)
        )
        return blended, "medium", methods

    # C — line and body agree within tolerance
    if abs(line_cross - deduped_body) <= tol:
        return int(median([line_cross, deduped_body])), "high", methods

    # D — line much higher than body → body detections incomplete; trust line
    if line_cross > deduped_body + tol * 2:
        return line_cross, "medium", methods

    # E — line much lower than body → debounce under-count; blend up
    if (
        deduped_body >= 8
        and line_cross < deduped_body * 0.75
        and deduped_body - line_cross > tol * 2
    ):
        blended = int(round(0.55 * line_cross + 0.45 * deduped_body))
        return blended, "medium", methods

    # F — soft agreement
    if abs(deduped_body - line_cross) <= tol * 2:
        return int(round(0.7 * line_cross + 0.3 * deduped_body)), "medium", methods

    return line_cross, "medium", methods


def _median_ensemble(
    label_primary: int,
    deduped_body: int,
    line_cross: Optional[int],
    tol: int,
    methods: Dict[str, int],
) -> Tuple[int, str, Dict[str, int]]:
    values = list(methods.values())

    if len(values) == 1:
        return values[0], "medium", methods

    if line_cross is not None and len(values) == 3:
        lp = methods["label_primary"]
        other = [methods["deduped_body"], methods["line_cross"]]
        if all(lp - o > tol * 2 for o in other):
            methods = {k: v for k, v in methods.items() if k != "label_primary"}
            values = list(methods.values())

    if max(values) - min(values) <= tol:
        return int(median(values)), "high", methods

    pairs = _pairs_within_tolerance(values, tol)
    if pairs:
        names = list(methods.keys())

        def pair_score(p: Tuple[int, int]) -> Tuple[int, int]:
            has_lc = 1 if (
                line_cross is not None
                and ("line_cross" in (names[p[0]], names[p[1]]))
            ) else 0
            return (has_lc, -abs(values[p[0]] - values[p[1]]))

        best_pair = max(pairs, key=pair_score)
        agreeing = [values[best_pair[0]], values[best_pair[1]]]
        return int(median(agreeing)), "medium", methods

    if line_cross is not None:
        return line_cross, "low", methods
    if label_primary >= deduped_body:
        return label_primary, "low", methods
    return deduped_body, "low", methods
