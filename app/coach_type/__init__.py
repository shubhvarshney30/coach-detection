"""
Multi-signal coach-type classifier — drop-in replacement for CoachTypeNormaliser.
"""
from __future__ import annotations

from app.coach_type.blocklist import should_block_type_read
from app.coach_type.registry import CoachRegistry
from app.coach_type.signals import SignalExtractor
from app.coach_type.voting import VotingEngine
from app.pipeline.type_normaliser import CoachType, NormalisedLabel


class CoachTypeClassifier:
    """
    Classify coach type from raw OCR text using multi-signal voting.

    Interface matches CoachTypeNormaliser.normalise() for pipeline compatibility.
    """

    def __init__(
        self,
        registry: CoachRegistry | None = None,
        extractor: SignalExtractor | None = None,
        voter: VotingEngine | None = None,
    ):
        self.registry = registry or CoachRegistry.default()
        self.extractor = extractor or SignalExtractor()
        self.voter = voter or VotingEngine(registry=self.registry)

    def normalise(self, raw_text: str, ocr_confidence: float = 0.0) -> NormalisedLabel:
        if should_block_type_read(raw_text):
            return NormalisedLabel(CoachType.UNKNOWN, None, 0.0)
        signals = self.extractor.extract(raw_text)
        return self.voter.vote(signals, ocr_confidence)

    def normalise_batch(self, items: list[tuple[str, float]]) -> list[NormalisedLabel]:
        return [self.normalise(text, conf) for text, conf in items]
