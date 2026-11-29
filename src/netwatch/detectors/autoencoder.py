"""Layer 3: autoencoder over window features

A small neural network is trained to squeeze a window's features through a narrow middle layer
and rebuild them.

Why a separate layer: a forest splits on one feature at a time. An autoencoder learns how
features go together and it says which feature is out of step with the others, which a forest can't.

Inputs are the isolation forest's (:func:`~netwatch.detectors.isolation_forest.feature_matrix`),
standardised per model. A feature that never varied in training gets a minimum spread.

Processes with enough training windows get their own network. The rest share a machine-wide network.

The network is scikit-learn's ``MLPRegressor`` with a hidden layer.
"""

from __future__ import annotations

import math
import os
import warnings
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor

from netwatch.detectors.base import Detector
from netwatch.detectors.isolation_forest import feature_matrix
from netwatch.features.encoders import hour_of_day
from netwatch.models import FeatureWindow

# Minimum spread of a standardised feature, in ``feature_matrix``'s units
MIN_SCALE = 0.25
# A feature is worth explaining when the network misses it by this many training spreads
EXPLAIN_ERROR = 2.0
EXPLAIN_SHARE = 0.6
# When no feature reaches EXPLAIN_ERROR, the worst one is still named if it is off by this much
MIN_ERROR = 1.0
# How many features to name
MAX_REASONS = 3
# L2 penalty on the network's weights
WEIGHT_DECAY = 0.01
MAX_ITERATIONS = 500

# columns of ``feature_matrix``
_CONNECTIONS, _IPS, _PORTS, _NEW_IPS, _NEW_PORTS, _HOUR_SIN, _HOUR_COS, _TIMING, _PATH = range(9)
# counts with an expected amount worth quoting: column -> what it counts
_COUNTED = {_CONNECTIONS: "connections", _IPS: "distinct IPs", _PORTS: "distinct remote ports"}
_NEW = {_NEW_IPS: "new IPs", _NEW_PORTS: "new ports"}


@dataclass(frozen=True, slots=True)
class Autoencoder:
    """a fitted network with the scaling of its inputs"""

    center: np.ndarray
    scale: np.ndarray
    network: MLPRegressor

    @classmethod
    def fit(cls, X: np.ndarray, hidden_units: int, random_state: int) -> Autoencoder:
        center = X.mean(axis=0)
        scale = np.maximum(X.std(axis=0), MIN_SCALE)
        Z = (X - center) / scale
        network = MLPRegressor(
            hidden_layer_sizes=(hidden_units,),
            activation="tanh",
            solver="lbfgs",
            alpha=WEIGHT_DECAY,
            max_iter=MAX_ITERATIONS,
            random_state=random_state,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            network.fit(Z, Z)
        return cls(center, scale, network)

    def rebuild(self, X: np.ndarray) -> np.ndarray:
        """the network's reconstruction of ``X``, in the units of ``X``"""
        rebuilt = self.network.predict((X - self.center) / self.scale)
        return rebuilt.reshape(X.shape) * self.scale + self.center

    def errors(self, X: np.ndarray) -> np.ndarray:
        """seen minus rebuilt, per feature, in training spreads"""
        return (X - self.rebuild(X)) / self.scale


class AutoencoderDetector(Detector):
    """Per-process autoencoders with machine-wide fallback

    Arguments:
        hidden_units: width of the middle layer
        min_windows_per_process: training windows a process needs to get a network
        random_state: seed, so training is reproducible
    """

    name = "autoencoder"

    def __init__(
        self,
        hidden_units: int = 3,
        min_windows_per_process: int = 50,
        random_state: int = 42,
    ) -> None:
        super().__init__()
        self.hidden_units = hidden_units
        self.min_windows_per_process = min_windows_per_process
        self.random_state = random_state
        self.models: dict[str, Autoencoder] = {}
        self.global_model: Autoencoder | None = None

    def _new_model(self, X: np.ndarray) -> Autoencoder:
        return Autoencoder.fit(X, self.hidden_units, self.random_state)

    def fit(self, windows: Sequence[FeatureWindow]) -> Self:
        if len(windows) < 2:
            raise ValueError("the autoencoder needs at least 2 training windows")
        X = feature_matrix(windows)
        by_process: dict[str, list[int]] = defaultdict(list)
        for i, w in enumerate(windows):
            by_process[w.process_name].append(i)

        self.global_model = self._new_model(X)
        self.models = {
            process: self._new_model(X[idx])
            for process, idx in by_process.items()
            if len(idx) >= self.min_windows_per_process
        }
        self._fitted = True
        return self

    def _model_for(self, process_name: str) -> tuple[Autoencoder, bool]:
        """network to judge ``process_name`` with, and if it is the process's own"""
        own = self.models.get(process_name)
        if own is not None:
            return own, True
        assert self.global_model is not None
        return self.global_model, False

    def score(self, windows: Sequence[FeatureWindow]) -> np.ndarray:
        self._require_fitted()
        X = feature_matrix(windows)
        scores = np.zeros(len(windows), dtype=float)
        by_process: dict[str, list[int]] = defaultdict(list)
        for i, w in enumerate(windows):
            by_process[w.process_name].append(i)
        for process, idx in by_process.items():
            model, _ = self._model_for(process)
            scores[idx] = np.mean(model.errors(X[idx]) ** 2, axis=1)
        return scores

    def explain(self, window: FeatureWindow) -> list[str]:
        self._require_fitted()
        model, own = self._model_for(window.process_name)
        X = feature_matrix([window])
        seen, rebuilt, errors = X[0], model.rebuild(X)[0], model.errors(X)[0]
        errors[_HOUR_SIN] = errors[_HOUR_COS] = math.hypot(errors[_HOUR_SIN], errors[_HOUR_COS])

        ranked = [int(column) for column in np.argsort(-np.abs(errors))]
        worst = abs(errors[ranked[0]])
        if worst >= EXPLAIN_ERROR:
            enough = max(EXPLAIN_ERROR, EXPLAIN_SHARE * worst)
            named = [column for column in ranked if abs(errors[column]) >= enough]
        else:
            named = ranked[:1] if worst >= MIN_ERROR else []
        described = (_describe(column, window, seen, rebuilt) for column in named)
        reasons = list(dict.fromkeys(described))[:MAX_REASONS]
        if not reasons:
            reasons.append("unusual combination of activity for this process")
        if not own:
            reasons.append("little or no history for this process; compared against all processes")
        return reasons


def _describe(column: int, window: FeatureWindow, seen: np.ndarray, rebuilt: np.ndarray) -> str:
    """reasons for a feature the network could not rebuild"""
    rest = "the rest of this window's activity suggests"
    more = seen[column] > rebuilt[column]
    if column in _COUNTED:
        # every window has at least one connection, peer and port
        expected = max(1, round(math.expm1(rebuilt[column])))
        return f"{round(math.expm1(seen[column]))} {_COUNTED[column]} where {rest} about {expected}"
    if column in _NEW:
        count = round(math.expm1(seen[column]))
        return f"{'more' if more else 'fewer'} {_NEW[column]} than {rest} ({count})"
    if column in (_HOUR_SIN, _HOUR_COS):
        hour = int(hour_of_day((window.window_start + window.window_end) / 2)) % 24
        return f"unusual activity for this time of day ({hour:02d}:00-{(hour + 1) % 24:02d}:00)"
    if column == _TIMING:
        return f"connection timing is {'more erratic' if more else 'steadier'} than {rest}"
    if more:
        where = os.path.dirname(window.exe_path) if window.exe_path else "a suspicious path"
        return f"executable is running from {where}"
    return "executable is not running from its usual path"
