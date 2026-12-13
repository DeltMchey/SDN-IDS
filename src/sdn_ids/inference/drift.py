"""Thread-safe online sliding-window Population Stability Index (PSI) drift detector."""

from __future__ import annotations

from bisect import bisect_right
from collections import deque
from dataclasses import dataclass
import logging
import math
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

DRIFT_STATE_NONE = 0
DRIFT_STATE_WARN = 1
DRIFT_STATE_ALERT = 2

_DEFAULT_LOGGER = logging.getLogger("sdn_ids.inference.drift")


def _log_structured(logger: Any, level: str, message: str, **extra: Any) -> None:
    log_fn = getattr(logger, level, None)
    if not callable(log_fn):
        return
    try:
        log_fn(message, extra=extra)
    except TypeError:
        log_fn(message)


@dataclass(frozen=True)
class DriftStatus:
    """Snapshot of online feature PSI and prediction positive-rate drift."""

    state: int
    max_psi: float
    feature_psi: Dict[str, float]
    positive_rate: float
    sample_count: int
    alert: bool


class OnlineDriftDetector:
    """O(F log K) incremental sliding-window PSI & positive-rate shift detector."""

    def __init__(
        self,
        drift_baseline: Mapping[str, Any],
        window_size: int = 500,
        min_samples: int = 100,
        warn_psi: float = 0.10,
        alert_psi: float = 0.25,
        pos_rate_delta_alert: float = 0.35,
        warn_interval_sec: float = 30.0,
        clock_fn: Optional[Callable[[], float]] = None,
        logger: Optional[Any] = None,
    ) -> None:
        if not isinstance(drift_baseline, Mapping):
            raise ValueError("drift_baseline must be a mapping")
        raw_features = drift_baseline.get("features")
        if not isinstance(raw_features, Mapping) or not raw_features:
            raise ValueError("drift_baseline['features'] must be a non-empty mapping")
        if not isinstance(window_size, int) or isinstance(window_size, bool) or window_size <= 0:
            raise ValueError("window_size must be a positive integer")
        if (
            not isinstance(min_samples, int)
            or isinstance(min_samples, bool)
            or min_samples <= 0
            or min_samples > window_size
        ):
            raise ValueError("min_samples must be an integer in 1..window_size")
        if not (0.0 < float(warn_psi) <= float(alert_psi)):
            raise ValueError("Expected 0 < warn_psi <= alert_psi")
        if not (0.0 < float(pos_rate_delta_alert) <= 1.0):
            raise ValueError("Expected 0 < pos_rate_delta_alert <= 1")

        self.window_size = int(window_size)
        self.min_samples = int(min_samples)
        self.warn_psi = float(warn_psi)
        self.alert_psi = float(alert_psi)
        self.pos_rate_delta_alert = float(pos_rate_delta_alert)
        self.laplace_eps = float(drift_baseline.get("laplace_eps", 1e-4))
        if not math.isfinite(self.laplace_eps) or self.laplace_eps <= 0.0:
            raise ValueError("laplace_eps must be a positive finite float")

        base_pos = float(drift_baseline.get("baseline_positive_rate", 0.5))
        if not math.isfinite(base_pos) or not (0.0 <= base_pos <= 1.0):
            raise ValueError("baseline_positive_rate must be in [0, 1]")
        self.baseline_positive_rate = base_pos

        self._warn_interval_sec = float(warn_interval_sec)
        self._clock_fn = time.monotonic if clock_fn is None else clock_fn
        self._logger = _DEFAULT_LOGGER if logger is None else logger

        names: List[str] = []
        edges_list: List[Tuple[float, ...]] = []
        expected_list: List[Tuple[float, ...]] = []
        bin_counts: List[List[int]] = []

        for col, spec in raw_features.items():
            if not isinstance(spec, Mapping):
                raise ValueError(f"Feature baseline for {col!r} must be a mapping")
            raw_edges = spec.get("bin_edges")
            raw_expected = spec.get("expected_ratios")
            if not isinstance(raw_edges, list) or not isinstance(raw_expected, list):
                raise ValueError(f"Feature baseline for {col!r} requires bin_edges and expected_ratios lists")
            edges_tuple = tuple(float(x) for x in raw_edges)
            if any(edges_tuple[i] >= edges_tuple[i + 1] for i in range(len(edges_tuple) - 1)):
                raise ValueError(f"bin_edges for {col!r} must be strictly ascending")
            expected_tuple = tuple(float(p) for p in raw_expected)
            if len(expected_tuple) != len(edges_tuple) + 1:
                raise ValueError(
                    f"expected_ratios length ({len(expected_tuple)}) must equal len(bin_edges)+1 for {col!r}"
                )
            if any((not math.isfinite(p) or p <= 0.0) for p in expected_tuple):
                raise ValueError(f"expected_ratios for {col!r} must be positive finite numbers")

            names.append(str(col))
            edges_list.append(edges_tuple)
            expected_list.append(expected_tuple)
            bin_counts.append([0] * len(expected_tuple))

        self._feature_names: Tuple[str, ...] = tuple(names)
        self._edges: Tuple[Tuple[float, ...], ...] = tuple(edges_list)
        self._expected: Tuple[Tuple[float, ...], ...] = tuple(expected_list)
        self._bin_counts: List[List[int]] = bin_counts
        self._window: deque = deque()
        self._pos_count: int = 0
        self._last_warn_at: float = -1e18
        self._lock = threading.Lock()

    def _compute_status_unlocked(self) -> DriftStatus:
        n = len(self._window)
        if n == 0:
            return DriftStatus(
                state=DRIFT_STATE_NONE,
                max_psi=0.0,
                feature_psi={col: 0.0 for col in self._feature_names},
                positive_rate=0.0,
                sample_count=0,
                alert=False,
            )

        eps = self.laplace_eps
        feature_psi: Dict[str, float] = {}
        max_psi = 0.0
        for idx, col in enumerate(self._feature_names):
            counts = self._bin_counts[idx]
            expected = self._expected[idx]
            k = len(expected)
            denom = float(n) + k * eps
            psi_val = 0.0
            for b_i in range(k):
                obs_ratio = (counts[b_i] + eps) / denom
                exp_ratio = expected[b_i]
                psi_val += (obs_ratio - exp_ratio) * math.log(obs_ratio / exp_ratio)
            psi_clean = max(0.0, float(psi_val))
            feature_psi[col] = psi_clean
            if psi_clean > max_psi:
                max_psi = psi_clean

        pos_rate = self._pos_count / float(n)
        if n < self.min_samples:
            state = DRIFT_STATE_NONE
            alert = False
        else:
            pos_delta = abs(pos_rate - self.baseline_positive_rate)
            if max_psi >= self.alert_psi or pos_delta >= self.pos_rate_delta_alert:
                state = DRIFT_STATE_ALERT
                alert = True
            elif max_psi >= self.warn_psi:
                state = DRIFT_STATE_WARN
                alert = False
            else:
                state = DRIFT_STATE_NONE
                alert = False

        return DriftStatus(
            state=state,
            max_psi=max_psi,
            feature_psi=feature_psi,
            positive_rate=pos_rate,
            sample_count=n,
            alert=alert,
        )

    def observe(self, features: Mapping[str, Any], is_positive: bool) -> DriftStatus:
        """Record one inference sample and return updated :class:`DriftStatus`."""
        bin_indices = tuple(
            bisect_right(self._edges[idx], float(features.get(col, 0.0)))
            for idx, col in enumerate(self._feature_names)
        )
        pos_int = 1 if is_positive else 0
        should_log_alert = False

        with self._lock:
            if len(self._window) >= self.window_size:
                old_bins, old_pos = self._window.popleft()
                for idx, old_b in enumerate(old_bins):
                    self._bin_counts[idx][old_b] -= 1
                self._pos_count -= old_pos

            self._window.append((bin_indices, pos_int))
            for idx, b_idx in enumerate(bin_indices):
                self._bin_counts[idx][b_idx] += 1
            self._pos_count += pos_int

            status = self._compute_status_unlocked()
            if status.alert:
                now = self._clock_fn()
                if (now - self._last_warn_at) >= self._warn_interval_sec:
                    self._last_warn_at = now
                    should_log_alert = True

        if should_log_alert:
            _log_structured(
                self._logger,
                "warning",
                (
                    f"Online concept drift ALERT: max_psi={status.max_psi:.4f}, "
                    f"pos_rate={status.positive_rate:.4f} (baseline={self.baseline_positive_rate:.4f})"
                ),
                event="concept_drift_alert",
                max_psi=round(status.max_psi, 6),
                positive_rate=round(status.positive_rate, 6),
                baseline_positive_rate=round(self.baseline_positive_rate, 6),
                sample_count=status.sample_count,
            )

        return status

    def status(self) -> DriftStatus:
        """Return current :class:`DriftStatus` without adding a sample."""
        with self._lock:
            return self._compute_status_unlocked()


__all__ = [
    "DRIFT_STATE_ALERT",
    "DRIFT_STATE_NONE",
    "DRIFT_STATE_WARN",
    "DriftStatus",
    "OnlineDriftDetector",
]
