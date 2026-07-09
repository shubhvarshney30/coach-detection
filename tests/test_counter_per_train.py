"""Unit tests for per-train CoachCounter.finalize_for_tracks."""
from app.pipeline.counter import CoachCounter

CLASS_COACH = 0
CLASS_LABEL = 1


def feed(counter, track_id, class_id, frames, start=0):
    for f in range(start, start + frames):
        counter.update(track_id, class_id, f)


def test_finalize_for_tracks_subset():
    c = CoachCounter(min_track_frames=5, min_track_frames_body=5)
    feed(c, 1, CLASS_LABEL, 20)
    feed(c, 2, CLASS_LABEL, 20)
    feed(c, 3, CLASS_LABEL, 20)
    feed(c, 10, CLASS_COACH, 20)
    feed(c, 11, CLASS_COACH, 20)
    feed(c, 12, CLASS_COACH, 20)

    train_a = c.finalize_for_tracks({1, 2}, {10, 11})
    train_b = c.finalize_for_tracks({3}, {12})

    assert train_a.total_coaches == 2
    assert train_b.total_coaches == 1
    assert train_a.total_coaches + train_b.total_coaches == c.finalize().total_coaches


def test_disjoint_passages_sum_to_global():
    c = CoachCounter(min_track_frames=5, min_track_frames_body=5)
    for tid in range(1, 6):
        feed(c, tid, CLASS_LABEL, 15)
        feed(c, tid + 100, CLASS_COACH, 15)
    for tid in range(6, 11):
        feed(c, tid, CLASS_LABEL, 15, start=500)
        feed(c, tid + 100, CLASS_COACH, 15, start=500)

    p1 = c.finalize_for_tracks({1, 2, 3, 4, 5}, {101, 102, 103, 104, 105})
    p2 = c.finalize_for_tracks({6, 7, 8, 9, 10}, {106, 107, 108, 109, 110})
    global_count = c.finalize()

    assert p1.total_coaches == 5
    assert p2.total_coaches == 5
    assert p1.total_coaches + p2.total_coaches == global_count.total_coaches
