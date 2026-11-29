"""Layer 4: sequence detector

Window features ignore order, but many processes connect in a habitual order (a mail client:
its IMAP host, then its SMTP host). Malware inside such a process breaks the habit.

1. Which destination comes next
    Each window stores the order in which its destinations were contacted
    (``destination_sequence``). Per process, a Markov model counts in how many training windows
    each destination followed each other one. A window's score is the surprise
    ``-log10 P(next | previous)`` of its least likely step. Which comes first is not judged.

    The model knows three kinds of destination:

    * the process's own: contacted in at least two training windows
    * new: flagged as new for the process by novelty memory when the window was built. All of
      them count as one, so the model learns how often the process goes somewhere new (and
      circumstances around it).
    * the rest (familiar, but not seen enough in training to have habits). The model has
      nothing for these and skips the steps that touch them.

2. Timers that span windows
    Windowing reports the peers a process has been contacting at nearly equal gaps across
    windows (``steady_contacts``, see :mod:`netwatch.features.cadence`), which is how a beacon
    too slow for the per-window ``interval_variance`` feature shows up.

Each process with enough training windows gets its own model. The rest share a machine-wide model.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Self

import numpy as np

from netwatch.detectors.base import Detector
from netwatch.features.cadence import STEADY_MAX_VARIANCE
from netwatch.models import Cadence, Destination, FeatureWindow

# A step is worth explaining at this
EXPLAIN_SURPRISE = 2.0
# How many steps to name
MAX_REASONS = 3
# A destination is one of the process's own when this many training windows contacted it
MIN_KNOWN_WINDOWS = 2
# Stand-in count for something the other windows never did
UNSEEN_COUNT = 0.5
# Score added for a steady peer the process did not contact steadily in training
TIMER_SURPRISE = 10.0
# A peer is an expected timer when it was steady in this many training windows
MIN_TIMER_WINDOWS = 2
# Variance below this adds nothing: collector snapshots are not that precise
MIN_VARIANCE = 1e-4

NEW = "new"
Token = Destination | str
Step = tuple[Destination, Destination]


def _familiar(window: FeatureWindow) -> list[tuple[Destination, bool]]:
    """the window's sequence, each destination with whether it was familiar to the process"""
    new_ips, new_ports = set(window.new_remote_ips), set(window.new_remote_ports)
    return [
        (d, d.remote_ip not in new_ips and d.remote_port not in new_ports)
        for d in window.destination_sequence
    ]


@dataclass(slots=True)
class Habits:
    """how often each destination followed each other one, counted in training windows

    Attributes:
        windows: training windows with a sequence
        contacted: destination -> windows that contacted it when it was not new
        seen: token -> windows where it came right after another destination
        follows: previous token -> next token -> windows containing that step
    """

    windows: int = 0
    contacted: Counter[Destination] = field(default_factory=Counter)
    seen: Counter[Token] = field(default_factory=Counter)
    follows: dict[Token, Counter[Token]] = field(default_factory=dict)
    _total: int = 0
    _out: dict[Token, int] = field(default_factory=dict)

    @classmethod
    def learn(cls, windows: Iterable[FeatureWindow]) -> Habits:
        sequenced = [w for w in windows if w.destination_sequence]
        habits = cls(windows=len(sequenced))
        for window in sequenced:
            habits.contacted.update({d for d, familiar in _familiar(window) if familiar})
        for window in sequenced:
            taken = habits.steps(window)
            habits.seen.update({following for _, following in taken})
            for previous, following in taken:
                habits.follows.setdefault(previous, Counter())[following] += 1
        habits._total = sum(habits.seen.values())
        habits._out = {prev: sum(nexts.values()) for prev, nexts in habits.follows.items()}
        return habits

    def steps(self, window: FeatureWindow) -> dict[tuple[Token, Token], Step]:
        """the window's distinct steps, each with its first example

        Steps to or from a destination the model has no habits for are skipped
        """
        taken: dict[tuple[Token, Token], Step] = {}
        before: Token | None = None
        previous: Destination | None = None
        for destination, familiar in _familiar(window):
            after: Token | None = NEW
            if familiar:
                own = self.contacted.get(destination, 0) >= MIN_KNOWN_WINDOWS
                after = destination if own else None
            if previous is not None and before is not None and after is not None:
                taken.setdefault((before, after), (previous, destination))
            before, previous = after, destination
        return taken

    def _anywhere(self, token: Token) -> float:
        """chance that the next token is ``token``, whatever came before"""
        return max(self.seen.get(token, 0) - 1, UNSEEN_COUNT) / self._total

    def probability(self, previous: Token, following: Token) -> float:
        """chance that ``following`` comes right after ``previous``, from the other windows"""
        nexts = self.follows.get(previous)
        if not nexts:
            return self._anywhere(following)
        counted = max(nexts.get(following, 0) - 1, 0)
        return (counted + len(nexts) * self._anywhere(following)) / self._out[previous]

    def surprises(self, window: FeatureWindow) -> list[tuple[float, tuple[Token, Token], Step]]:
        """``(surprise, step, example)`` per distinct step of ``window``, most surprising first"""
        if not self._total:
            return []
        found = [
            (float(math.floor(-math.log10(self.probability(*tokens)))), tokens, example)
            for tokens, example in self.steps(window).items()
        ]
        return sorted(found, key=lambda item: -item[0])

    def describe(self, tokens: tuple[Token, Token], example: Step) -> str:
        """reasons for an unlikely step"""
        (before, after), (previous, following) = tokens, example
        if after == NEW:
            return f"connected to {following}, and this process rarely goes anywhere new"
        if before == NEW:
            return f"{following} rarely comes right after a new destination"
        if not self.follows.get(before, {}).get(after):
            return f"after {previous} this process has never gone to {following}"
        return f"after {previous} this process rarely goes to {following}"


def _duration(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} seconds"
    if seconds < 90 * 60:
        return f"{seconds / 60:.0f} minutes"
    return f"{seconds / 3600:.1f} hours"


class SequenceDetector(Detector):
    """Per-process destination-order models with machine-wide fallback and timer checks

    Arguments:
        min_windows_per_process: training windows with a sequence that a process needs to get
            its own model
    """

    name = "sequence"

    def __init__(self, min_windows_per_process: int = 50) -> None:
        super().__init__()
        self.min_windows_per_process = min_windows_per_process
        self.habits: dict[str, Habits] = {}
        self.global_habits = Habits()
        self.timers: dict[str, frozenset[str]] = {}

    def fit(self, windows: Sequence[FeatureWindow]) -> Self:
        if not windows:
            raise ValueError("cannot fit the sequence detector on zero windows")
        by_process: dict[str, list[FeatureWindow]] = defaultdict(list)
        for window in windows:
            by_process[window.process_name].append(window)

        self.global_habits = Habits.learn(windows)
        learned = {process: Habits.learn(own) for process, own in by_process.items()}
        self.habits = {
            process: habits
            for process, habits in learned.items()
            if habits.windows >= self.min_windows_per_process
        }
        self.timers = {}
        for process, own in by_process.items():
            steady = Counter(c.remote_ip for w in own for c in w.steady_contacts)
            self.timers[process] = frozenset(
                ip for ip, count in steady.items() if count >= MIN_TIMER_WINDOWS
            )
        self._fitted = True
        return self

    def _habits_for(self, process_name: str) -> tuple[Habits, bool]:
        """model to judge ``process_name`` with, and if it is the process's"""
        own = self.habits.get(process_name)
        return (own, True) if own is not None else (self.global_habits, False)

    def new_timers(self, window: FeatureWindow) -> list[Cadence]:
        """steady contacts the process did not have in training, steadiest first"""
        expected = self.timers.get(window.process_name, frozenset())
        found = [c for c in window.steady_contacts if c.remote_ip not in expected]
        return sorted(found, key=lambda c: c.variance)

    def score_window(self, window: FeatureWindow) -> float:
        habits, _ = self._habits_for(window.process_name)
        surprises = habits.surprises(window)
        score = surprises[0][0] if surprises else 0.0
        timers = self.new_timers(window)
        if timers:
            steadiness = STEADY_MAX_VARIANCE / max(timers[0].variance, MIN_VARIANCE)
            score += TIMER_SURPRISE + math.log10(steadiness)
        return score

    def score(self, windows: Sequence[FeatureWindow]) -> np.ndarray:
        self._require_fitted()
        return np.array([self.score_window(w) for w in windows], dtype=float)

    def explain(self, window: FeatureWindow) -> list[str]:
        self._require_fitted()
        reasons = [
            f"contacts {c.remote_ip} like clockwork, about every {_duration(c.period_seconds)} "
            "(possible beaconing)"
            for c in self.new_timers(window)
        ]
        habits, own = self._habits_for(window.process_name)
        for surprise, tokens, example in habits.surprises(window)[:MAX_REASONS]:
            if surprise >= EXPLAIN_SURPRISE:
                reason = habits.describe(tokens, example)
                if reason not in reasons:
                    reasons.append(reason)
        if not reasons:
            reasons.append("destinations were contacted in an unusual order for this process")
        if not own:
            reasons.append("little or no history for this process; compared against all processes")
        return reasons
