"""Tests for coach-type OCR fixes (blocklist, multi-frame selection)."""
from app.coach_type.blocklist import should_block_type_read
from app.coach_type import CoachTypeClassifier
from app.pipeline.level2_reader import _top_bboxes
from app.pipeline.track_state import BBox, TrackState
from app.pipeline.type_normaliser import CoachType


def test_blocklist_zone_only():
    assert should_block_type_read("SWR") is True
    assert should_block_type_read("NR") is True


def test_blocklist_banner():
    assert should_block_type_read("Thank you for travelling") is True
    assert should_block_type_read("South Western Railway Zone") is True


def test_blocklist_allows_coach_number_with_zone():
    assert should_block_type_read("SWR 40237") is False


def test_blocklist_allows_sleeper_label():
    assert should_block_type_read("SLEEPER") is False


def test_classifier_blocks_zone_only():
    clf = CoachTypeClassifier(registry=None)
    # Pass registry via empty data dict - use CoachRegistry(data={})
    from app.coach_type.registry import CoachRegistry
    clf = CoachTypeClassifier(registry=CoachRegistry(data={}))
    label = clf.normalise("SWR", ocr_confidence=0.9)
    assert label.coach_type == CoachType.UNKNOWN


def test_classifier_reads_sleeper():
    from app.coach_type.registry import CoachRegistry
    clf = CoachTypeClassifier(registry=CoachRegistry(data={}))
    label = clf.normalise("SLEEPER 72 BERTH", ocr_confidence=0.9)
    assert label.coach_type == CoachType.SLEEPER


def test_top_bboxes_picks_distinct_frames():
    track = TrackState(track_id=1, class_id=1, first_frame=0)
    for i, conf in enumerate([0.5, 0.9, 0.8, 0.7]):
        track.update(BBox(10, 10, 50, 30, frame_idx=i * 10, confidence=conf))
    picks = _top_bboxes(track, n=3)
    assert len(picks) == 3
    frames = [b.frame_idx for b in picks]
    assert len(set(frames)) == 3
    assert picks[0].confidence == 0.9
