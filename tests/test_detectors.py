"""Detectors: the shared interface and each layer"""

from __future__ import annotations

import math

import numpy as np
import pytest

from netwatch.config import DetectorsConfig
from netwatch.detectors import (
    AutoencoderDetector,
    BaselineDetector,
    Detector,
    IsolationForestDetector,
    NotFittedError,
    NoveltyDetector,
    SequenceDetector,
    build_detectors,
)
from netwatch.detectors.novelty_detector import poisson_tail_surprise
from netwatch.detectors.sequence import TIMER_SURPRISE, Habits
from netwatch.models import Cadence, Destination

IMPLEMENTED = [
    NoveltyDetector,
    BaselineDetector,
    IsolationForestDetector,
    AutoencoderDetector,
    SequenceDetector,
]


# shared interface


@pytest.mark.parametrize("cls", IMPLEMENTED)
def test_scoring_before_fit_raises(cls: type[Detector], make_window) -> None:
    with pytest.raises(NotFittedError):
        cls().score([make_window()])


@pytest.mark.parametrize("cls", IMPLEMENTED)
def test_score_shape_and_explain_type(cls: type[Detector], normal_windows, make_window) -> None:
    detector = cls().fit(normal_windows)
    scores = detector.score(normal_windows[:10])
    assert scores.shape == (10,)
    assert np.isfinite(scores).all()
    odd = make_window(
        "daemon", connection_count=80, new_ip_count=1, new_remote_ips=("203.0.113.7",)
    )
    reasons = detector.explain(odd)
    assert reasons
    assert all(isinstance(r, str) and r for r in reasons)


def test_build_detectors_follows_config() -> None:
    config = DetectorsConfig()
    assert [d.name for d in build_detectors(config)] == [
        "novelty",
        "baseline",
        "isolation_forest",
        "autoencoder",
        "sequence",
    ]
    config.baseline.enabled = False
    config.autoencoder.enabled = False
    assert [d.name for d in build_detectors(config)] == ["novelty", "isolation_forest", "sequence"]
    config.autoencoder.enabled = True
    config.autoencoder.hidden_units = 5
    (autoencoder,) = (d for d in build_detectors(config) if d.name == "autoencoder")
    assert autoencoder.hidden_units == 5


# Layer 1: novelty


def test_poisson_tail_surprise() -> None:
    assert poisson_tail_surprise(0, 0.5) == 0.0
    # P(X >= 1) = 1 - e^-rate
    assert poisson_tail_surprise(1, 0.5) == pytest.approx(-math.log10(1 - math.exp(-0.5)))
    # more new destinations is always more surprising. Huge counts stay finite
    values = [poisson_tail_surprise(k, 0.2) for k in range(1, 8)]
    assert values == sorted(values)
    assert math.isfinite(poisson_tail_surprise(500, 0.01))
    assert poisson_tail_surprise(500, 0.01) > 100


def test_a_new_ip_is_more_surprising_for_a_quiet_process(normal_windows, make_window) -> None:
    detector = NoveltyDetector().fit(normal_windows)
    quiet, busy = detector.score(
        [make_window("daemon", new_ip_count=1), make_window("browser", new_ip_count=1)]
    )
    assert quiet > busy
    assert busy < 1.0  # one new IP is routine for the browser


def test_unseen_processes_get_extra_surprise(normal_windows, make_window) -> None:
    detector = NoveltyDetector(unseen_process_surprise=4.0).fit(normal_windows)
    known, unseen = detector.score(
        [make_window("daemon", new_ip_count=1), make_window("dropper", new_ip_count=1)]
    )
    assert unseen > known
    assert "never seen during training" in detector.explain(make_window("dropper"))[0]


def test_novelty_explain_names_new_destinations_and_summarises_many(
    normal_windows, make_window
) -> None:
    detector = NoveltyDetector().fit(normal_windows)
    few = detector.explain(
        make_window(
            "daemon",
            new_ip_count=1,
            new_port_count=1,
            new_remote_ips=("203.0.113.7",),
            new_remote_ports=(8443,),
        )
    )
    assert "first connection from this process to 203.0.113.7" in few
    assert "first connection from this process on port 8443 (https alt)" in few

    ports = tuple(range(1, 151))
    many = detector.explain(make_window("daemon", new_port_count=150, new_remote_ports=ports))
    assert "first connections on 150 new ports (e.g. 1, 2, 3)" in many


# Layer 1b: baseline


def test_baseline_flags_volume_spikes_relative_to_the_process(normal_windows, make_window) -> None:
    detector = BaselineDetector().fit(normal_windows)
    typical, spike = detector.score(
        [make_window("daemon", connection_count=2), make_window("daemon", connection_count=60)]
    )
    assert spike > typical + 3
    reasons = detector.explain(make_window("daemon", connection_count=60))
    assert any(r.startswith("connection count") and "typical window" in r for r in reasons)


def test_baseline_flags_beacon_timing_and_port_scans(normal_windows, make_window) -> None:
    detector = BaselineDetector().fit(normal_windows)
    beacon = make_window("daemon", connection_count=3, interval_variance=0.01)
    assert "connections are highly periodic (possible beaconing)" in detector.explain(beacon)
    scan = make_window("daemon", connection_count=150, unique_remote_ports=150)
    assert any("possible port scan" in r for r in detector.explain(scan))


def test_baseline_flags_a_new_suspicious_path(normal_windows, make_window) -> None:
    detector = BaselineDetector().fit(normal_windows)
    window = make_window("daemon", exe_in_suspicious_path=True, exe_path="/tmp/.x/daemon")
    assert detector.score([window])[0] >= 6.0
    assert "executable is running from /tmp/.x" in detector.explain(window)


def test_baseline_uses_machine_wide_history_for_unknown_processes(
    normal_windows, make_window
) -> None:
    detector = BaselineDetector().fit(normal_windows)
    _, own = detector.baseline_for("dropper")
    assert own is False
    assert any("compared against all processes" in r for r in detector.explain(make_window("x")))


# Layer 2: isolation forest


def test_isolation_forest_scores_odd_windows_higher(normal_windows, make_window) -> None:
    detector = IsolationForestDetector(n_estimators=50).fit(normal_windows)
    normal = detector.score(normal_windows[:200:2]).mean()  # daemon windows
    odd = detector.score(
        [make_window("daemon", connection_count=40, unique_remote_ips=12, new_ip_count=6)]
    )[0]
    assert odd > normal


def test_isolation_forest_builds_per_process_models_with_fallback(
    normal_windows, make_window
) -> None:
    detector = IsolationForestDetector(n_estimators=20, min_windows_per_process=50)
    detector.fit([*normal_windows, make_window("rare", connection_count=1)])
    assert set(detector.models) == {"daemon", "browser"}
    # "rare" has one window: scored by the shared forest, and says so
    assert detector.score([make_window("rare")]).shape == (1,)
    assert any("compared against all processes" in r for r in detector.explain(make_window("rare")))


# Layer 3: autoencoder


def test_autoencoder_ranks_a_broken_combination_above_the_single_feature_layers(
    normal_windows, make_window
) -> None:
    browser = [w for w in normal_windows if w.process_name == "browser"]
    odd = make_window("browser", connection_count=28, unique_remote_ips=2, new_ip_count=1)
    usual = make_window("browser", connection_count=12, unique_remote_ips=4, new_ip_count=1)

    def rank(detector: Detector, window) -> float:
        return float((detector.score(browser) < detector.score([window])[0]).mean())

    autoencoder = AutoencoderDetector().fit(normal_windows)
    assert rank(autoencoder, odd) > 0.98
    assert rank(autoencoder, usual) < 0.5
    assert rank(BaselineDetector().fit(normal_windows), odd) < 0.95
    assert autoencoder.explain(odd) == [
        "28 connections where the rest of this window's activity suggests about 12"
    ]


def test_autoencoder_names_the_features_it_could_not_rebuild(normal_windows, make_window) -> None:
    detector = AutoencoderDetector().fit(normal_windows)
    spike = make_window("daemon", connection_count=80)
    assert detector.score([spike])[0] > detector.score(normal_windows).max()
    (reason,) = detector.explain(spike)
    assert reason.startswith("80 connections where the rest of this window's activity suggests")

    moved = make_window("daemon", exe_in_suspicious_path=True, exe_path="/tmp/.x/daemon")
    assert detector.explain(moved)[0] == "executable is running from /tmp/.x"
    # nothing stands out in an ordinary window
    ordinary = make_window("daemon", connection_count=2, hour_sin=1.0, hour_cos=0.0)
    assert detector.explain(ordinary) == ["unusual combination of activity for this process"]


def test_autoencoder_builds_per_process_models_with_fallback(normal_windows, make_window) -> None:
    detector = AutoencoderDetector(min_windows_per_process=50)
    detector.fit([*normal_windows, make_window("rare", connection_count=1)])
    assert set(detector.models) == {"daemon", "browser"}
    assert detector.score([make_window("rare")]).shape == (1,)
    assert any("compared against all processes" in r for r in detector.explain(make_window("rare")))


def test_autoencoder_training_is_reproducible(normal_windows) -> None:
    first = AutoencoderDetector().fit(normal_windows).score(normal_windows[:50])
    second = AutoencoderDetector().fit(normal_windows).score(normal_windows[:50])
    assert np.array_equal(first, second)


# Layer 4: sequence

IMAP = Destination("192.0.2.60", 993)
SMTP = Destination("192.0.2.61", 587)
WEB = Destination("192.0.2.62", 443)


@pytest.fixture
def mail_windows(make_window, noon) -> list:
    """a mail client with habits: IMAP then SMTP, or IMAP, the web host and IMAP again"""
    patterns = [(IMAP, SMTP)] * 6 + [(IMAP, WEB, IMAP)] * 3 + [(IMAP,)]
    return [
        make_window("mail", noon + 300 * i, destination_sequence=patterns[i % 10])
        for i in range(300)
    ]


def test_sequence_flags_a_step_the_process_never_takes(mail_windows, make_window, noon) -> None:
    detector = SequenceDetector().fit(mail_windows)
    later = noon + 300 * 400
    usual = make_window("mail", later, destination_sequence=(IMAP, SMTP))
    broken = make_window("mail", later, destination_sequence=(IMAP, WEB, SMTP))
    assert detector.score(mail_windows).max() == 0.0
    assert detector.score([usual, broken]).tolist() == [0.0, 2.0]
    assert detector.explain(broken) == [
        "after 192.0.2.62:443 this process has never gone to 192.0.2.61:587"
    ]


def test_sequence_takes_new_destinations_from_novelty_memory(
    mail_windows, make_window, noon
) -> None:
    """new means flagged by novelty memory, so an address learned after training is not news"""
    detector = SequenceDetector().fit(mail_windows)
    later = noon + 300 * 400
    peer = Destination("203.0.113.7", 443)
    new = make_window(
        "mail", later, destination_sequence=(IMAP, peer), new_remote_ips=("203.0.113.7",)
    )
    assert detector.score([new])[0] >= 3.0
    assert detector.explain(new) == [
        "connected to 203.0.113.7:443, and this process rarely goes anywhere new"
    ]
    # the same address once novelty memory knows it: the model has no habits for it and says
    # nothing, about the step to it or the step after it
    learned = make_window("mail", later, destination_sequence=(IMAP, peer, SMTP))
    assert detector.score([learned])[0] == 0.0
    # a known address on a port that is new for the process is new too
    port = make_window(
        "mail",
        later,
        destination_sequence=(IMAP, Destination("192.0.2.60", 4444)),
        new_remote_ports=(4444,),
    )
    assert detector.score([port])[0] >= 3.0


def test_sequence_learns_how_often_a_process_goes_somewhere_new(make_window, noon) -> None:
    """a browser meets new addresses all the time, so for it a new one is no surprise"""
    home = Destination("192.0.2.10", 443)
    windows = []
    for i in range(300):
        ip = f"198.18.0.{i % 250 + 1}"
        fresh = i % 3 == 0
        windows.append(
            make_window(
                "browser",
                noon + 300 * i,
                destination_sequence=(home, Destination(ip, 443), home) if fresh else (home,),
                new_remote_ips=(ip,) if fresh else (),
            )
        )
    detector = SequenceDetector().fit(windows)
    new = make_window(
        "browser",
        noon + 300 * 400,
        destination_sequence=(home, Destination("203.0.113.7", 443)),
        new_remote_ips=("203.0.113.7",),
    )
    assert detector.score([new])[0] == 0.0


def test_a_step_seen_in_one_training_window_counts_as_never_seen(make_window, noon) -> None:
    """every count is used minus one, so a training window cannot vouch for itself"""
    a, b = Destination("192.0.2.70", 443), Destination("192.0.2.71", 443)
    sequences = [(IMAP, a)] * 50 + [(IMAP, b)] * 51 + [(IMAP, WEB, IMAP)] * 50 + [(WEB, a)]
    habits = Habits.learn(
        make_window("mail", noon + 300 * i, destination_sequence=sequence)
        for i, sequence in enumerate(sequences)
    )
    assert habits.follows[WEB][a] == 1
    assert b not in habits.follows[WEB]
    assert habits.probability(WEB, a) == habits.probability(WEB, b)
    assert habits.probability(WEB, IMAP) > 0.9


def test_sequence_flags_a_timer_the_process_did_not_have_in_training(make_window, noon) -> None:
    poll = Cadence("198.51.100.50", 60.0, 0.001, 8)
    beacon = Cadence("203.0.113.99", 600.0, 0.002, 8)
    api = (Destination("198.51.100.50", 443),)
    training = [
        make_window(
            "sync",
            noon + 300 * i,
            destination_sequence=api,
            steady_contacts=(poll,) if i > 5 else (),
        )
        for i in range(100)
    ]
    detector = SequenceDetector().fit(training)
    assert detector.timers == {"sync": frozenset({"198.51.100.50"})}
    later = noon + 300 * 200
    expected = make_window("sync", later, destination_sequence=api, steady_contacts=(poll,))
    unexpected = make_window(
        "sync", later, destination_sequence=api, steady_contacts=(poll, beacon)
    )
    assert detector.score([expected])[0] == 0.0
    assert detector.score([unexpected])[0] == pytest.approx(TIMER_SURPRISE + 1.0)
    assert detector.explain(unexpected) == [
        "contacts 203.0.113.99 like clockwork, about every 10 minutes (possible beaconing)"
    ]
    # another process polling the same host has not earned it
    other = make_window("dropper", later, steady_contacts=(poll,))
    assert detector.score([other])[0] > TIMER_SURPRISE
    assert detector.explain(other) == [
        "contacts 198.51.100.50 like clockwork, about every 60 seconds (possible beaconing)",
        "little or no history for this process; compared against all processes",
    ]


def test_sequence_says_nothing_about_windows_without_a_sequence(
    normal_windows, mail_windows, make_window
) -> None:
    """windows stored before sequences were recorded score 0 and teach nothing"""
    detector = SequenceDetector().fit(normal_windows)
    assert not detector.score(normal_windows).any()
    assert detector.score([mail_windows[0]])[0] == 0.0

    mixed = SequenceDetector().fit([*normal_windows, *mail_windows])
    assert set(mixed.habits) == {"mail"}
    assert mixed.score([make_window("mail")])[0] == 0.0
