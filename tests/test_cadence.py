"""Contact memory: timers that span windows, bursts, and what does not count as steady"""

from __future__ import annotations

import numpy as np

from netwatch.features.cadence import (
    CADENCE_CONTACTS,
    HORIZON_SECONDS,
    STEADY_MAX_VARIANCE,
    CadenceTracker,
)

PEER = "203.0.113.99"


def test_a_slow_timer_is_steady_once_it_has_enough_contacts(noon) -> None:
    tracker = CadenceTracker()
    for i in range(CADENCE_CONTACTS - 1):
        tracker.observe("app", PEER, noon + 600 * i)
    assert tracker.cadence("app", PEER) is None  # one contact short

    tracker.observe("app", PEER, noon + 600 * (CADENCE_CONTACTS - 1))
    cadence = tracker.cadence("app", PEER)
    assert cadence is not None
    assert cadence.remote_ip == PEER
    assert cadence.period_seconds == 600
    assert cadence.variance < 1e-9
    assert cadence.contacts == CADENCE_CONTACTS
    assert tracker.cadence("other", PEER) is None


def test_a_timer_with_jitter_is_still_steady(noon) -> None:
    rng = np.random.default_rng(0)
    tracker = CadenceTracker()
    for i in range(20):
        tracker.observe("app", PEER, noon + 600 * i + rng.uniform(-60, 60))
    cadence = tracker.cadence("app", PEER)
    assert cadence is not None
    assert 500 < cadence.period_seconds < 700
    assert 0 < cadence.variance < STEADY_MAX_VARIANCE


def test_irregular_contacts_are_not_steady(noon) -> None:
    rng = np.random.default_rng(1)
    tracker = CadenceTracker()
    for t in np.cumsum(rng.exponential(600, size=200)):
        tracker.observe("app", PEER, noon + float(t))
        assert tracker.cadence("app", PEER) is None


def test_a_burst_of_connections_is_one_contact(noon) -> None:
    """a timer whose every check-in opens several connections is still a timer"""
    tracker = CadenceTracker()
    for i in range(CADENCE_CONTACTS):
        for offset in (0, 1, 5, 9):
            tracker.observe("app", PEER, noon + 600 * i + offset)
    cadence = tracker.cadence("app", PEER)
    assert cadence is not None
    assert cadence.period_seconds == 600


def test_recording_events_again_changes_nothing(make_event, noon) -> None:
    events = [make_event(noon + 600 * i, remote_ip=PEER) for i in range(CADENCE_CONTACTS)]
    tracker = CadenceTracker()
    tracker.observe_events(reversed(events))  # any order
    first = tracker.cadence("app", PEER)
    tracker.observe_events(events)
    tracker.observe_events(events[3:])
    assert first is not None
    assert tracker.cadence("app", PEER) == first


def test_only_the_latest_contacts_count(noon) -> None:
    """a peer that used to be contacted irregularly and is now on a timer is steady"""
    tracker = CadenceTracker()
    for t in (0, 40, 700, 720, 3000):
        tracker.observe("app", PEER, noon + t)
    for i in range(CADENCE_CONTACTS):
        tracker.observe("app", PEER, noon + 10_000 + 300 * i)
    cadence = tracker.cadence("app", PEER)
    assert cadence is not None
    assert cadence.period_seconds == 300


def test_idle_pairs_are_pruned(noon) -> None:
    tracker = CadenceTracker()
    tracker.observe("app", PEER, noon)
    tracker.observe("app", "192.0.2.1", noon + HORIZON_SECONDS)
    assert tracker.prune(noon + HORIZON_SECONDS + 1) == 1
    assert len(tracker) == 1
