"""Memory of when each process last contacted each peer

The per-window ``interval_variance`` feature only sees faster beacons.
This memory keeps each (process, peer) pair's most recent contact times across windows,
and reports the pairs whose gaps are similar.

Contacts, not connections:
    A page load or a sync opens several connections to one peer within a few seconds. Those
    count as one contact. 
    (a connection following the previous one to the same peer within ``merge_seconds`` is part of the same contact)

Nothing is stored:
    The memory is rebuilt from the events table when a command starts
    (:func:`netwatch.pipeline.seed_cadence`). Recording an event a second time changes nothing.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field

from netwatch.features.encoders import normalized_interval_variance
from netwatch.models import Cadence, ConnectionEvent

# Contacts a cadence is measured over
CADENCE_CONTACTS = 8
# Gaps count as steady below this normalised variance. A timer with up to about 20% jitter passes
STEADY_MAX_VARIANCE = 0.02
# Connections to one peer this close together are the same contact
MERGE_SECONDS = 10.0
# A pair not contacted for this long is dropped. Also how far back a command reads stored
# events to rebuild the memory, so the slowest timer it can see has a period of about
# ``HORIZON_SECONDS / (CADENCE_CONTACTS - 1)`` (3.5 hours)
HORIZON_SECONDS = 86_400.0


@dataclass(slots=True)
class _Contacts:
    times: deque[float] = field(default_factory=lambda: deque(maxlen=CADENCE_CONTACTS))
    last_seen: float = float("-inf")


class CadenceTracker:
    """remembers the latest contact times of each (process, peer) pair

    Arguments:
        merge_seconds: connections to a peer closer together than this are the same contact
        horizon_seconds: pairs idle for longer are dropped by :meth:`prune`
    """

    def __init__(
        self, merge_seconds: float = MERGE_SECONDS, horizon_seconds: float = HORIZON_SECONDS
    ) -> None:
        self.merge_seconds = merge_seconds
        self.horizon_seconds = horizon_seconds
        self._contacts: dict[tuple[str, str], _Contacts] = {}

    def __len__(self) -> int:
        return len(self._contacts)

    def observe(self, process_name: str, remote_ip: str, timestamp: float) -> None:
        """record a connection. Must be called in time order per pair

        A timestamp at or before the pair's latest is ignored
        """
        contacts = self._contacts.setdefault((process_name, remote_ip), _Contacts())
        if timestamp <= contacts.last_seen:
            return
        if timestamp - contacts.last_seen > self.merge_seconds:
            contacts.times.append(timestamp)
        contacts.last_seen = timestamp

    def observe_events(self, events: Iterable[ConnectionEvent]) -> None:
        """record ``events``, in any order"""
        for event in sorted(events, key=lambda e: e.timestamp):
            self.observe(event.process_name, event.remote_ip, event.timestamp)

    def cadence(self, process_name: str, remote_ip: str) -> Cadence | None:
        """the pair's cadence if its latest contacts are evenly spaced"""
        contacts = self._contacts.get((process_name, remote_ip))
        if contacts is None or len(contacts.times) < CADENCE_CONTACTS:
            return None
        times = list(contacts.times)
        variance = normalized_interval_variance(times, CADENCE_CONTACTS)
        if variance is None or variance >= STEADY_MAX_VARIANCE:
            return None
        period = (times[-1] - times[0]) / (len(times) - 1)
        return Cadence(remote_ip, period, variance, len(times))

    def prune(self, now: float) -> int:
        """drop pairs idle since before ``now - horizon_seconds``"""
        cutoff = now - self.horizon_seconds
        stale = [key for key, contacts in self._contacts.items() if contacts.last_seen < cutoff]
        for key in stale:
            del self._contacts[key]
        return len(stale)
