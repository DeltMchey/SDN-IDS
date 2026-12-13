"""Zero-dependency thread-safe Prometheus 0.0.4 text exposition registry."""

from __future__ import annotations

from bisect import bisect_left
import math
import re
import threading
from typing import Callable, Dict, List, Sequence, Tuple

PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
DEFAULT_LATENCY_BUCKETS: Tuple[float, ...] = (
    0.0005,
    0.001,
    0.0025,
    0.005,
    0.01,
    0.015,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
)

_METRIC_NAME_RE = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")
_LABEL_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


def escape_label_value(raw: object) -> str:
    """Escape ``\\``, ``\"``, and ``\\n`` per Prometheus 0.0.4 exposition specification."""
    text = str(raw)
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _format_float(value: float) -> str:
    val = float(value)
    if math.isnan(val):
        return "NaN"
    if math.isinf(val):
        return "+Inf" if val > 0 else "-Inf"
    if val == 0.0:
        return "0"
    if val.is_integer() and abs(val) < 1e15:
        return str(int(val))
    return f"{val:.12g}"


def _format_labels(
    label_names: Tuple[str, ...],
    label_values: Tuple[str, ...],
    extra_pair: Tuple[str, str] = ("", ""),
) -> str:
    parts: List[str] = [
        f'{name}="{escape_label_value(val)}"'
        for name, val in zip(label_names, label_values)
    ]
    if extra_pair[0]:
        parts.append(f'{extra_pair[0]}="{escape_label_value(extra_pair[1])}"')
    if not parts:
        return ""
    return "{" + ",".join(parts) + "}"


def _validate_names(name: str, label_names: Sequence[str]) -> Tuple[str, ...]:
    if not _METRIC_NAME_RE.match(name):
        raise ValueError(f"Invalid Prometheus metric name: {name!r}")
    labels_tuple = tuple(str(lbl) for lbl in label_names)
    for lbl in labels_tuple:
        if not _LABEL_NAME_RE.match(lbl) or lbl.startswith("__"):
            raise ValueError(f"Invalid Prometheus label name {lbl!r} on metric {name!r}")
    if len(set(labels_tuple)) != len(labels_tuple):
        raise ValueError(f"Duplicate label names on metric {name!r}: {labels_tuple!r}")
    return labels_tuple


def _resolve_label_tuple(
    metric_name: str, label_names: Tuple[str, ...], labels: Dict[str, object]
) -> Tuple[str, ...]:
    if len(labels) != len(label_names) or any(k not in labels for k in label_names):
        raise ValueError(
            f"Metric {metric_name!r} expects labels {label_names}, got {tuple(labels.keys())}"
        )
    return tuple(str(labels[k]) for k in label_names)


class Counter:
    """Monotonically increasing Prometheus counter."""

    metric_type = "counter"

    def __init__(
        self,
        name: str,
        help_text: str,
        label_names: Sequence[str] = (),
        lock: threading.Lock = None,  # type: ignore[assignment]
    ) -> None:
        self.name = name
        self.help_text = help_text.replace("\n", " ")
        self.label_names = _validate_names(name, label_names)
        self._lock = threading.Lock() if lock is None else lock
        self._values: Dict[Tuple[str, ...], float] = {}
        if not self.label_names:
            self._values[()] = 0.0

    def inc(self, amount: float = 1.0, **labels: object) -> None:
        delta = float(amount)
        if not math.isfinite(delta) or delta < 0.0:
            raise ValueError(f"Counter increment must be finite and >= 0, got {amount!r}")
        key = _resolve_label_tuple(self.name, self.label_names, labels)
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + delta

    def set_monotonic(self, total: float, **labels: object) -> None:
        """Advance counter monotonically to at least ``total`` (useful for syncing external totals)."""
        target = float(total)
        if not math.isfinite(target) or target < 0.0:
            return
        key = _resolve_label_tuple(self.name, self.label_names, labels)
        with self._lock:
            current = self._values.get(key, 0.0)
            if target >= current:
                self._values[key] = target

    def render_lines(self) -> List[str]:
        with self._lock:
            snapshot = sorted(self._values.items())
        lines = [
            f"# HELP {self.name} {self.help_text}",
            f"# TYPE {self.name} counter",
        ]
        for label_vals, val in snapshot:
            suffix = _format_labels(self.label_names, label_vals)
            lines.append(f"{self.name}{suffix} {_format_float(val)}")
        return lines


class Gauge:
    """Arbitrary up/down Prometheus gauge."""

    metric_type = "gauge"

    def __init__(
        self,
        name: str,
        help_text: str,
        label_names: Sequence[str] = (),
        lock: threading.Lock = None,  # type: ignore[assignment]
    ) -> None:
        self.name = name
        self.help_text = help_text.replace("\n", " ")
        self.label_names = _validate_names(name, label_names)
        self._lock = threading.Lock() if lock is None else lock
        self._values: Dict[Tuple[str, ...], float] = {}
        if not self.label_names:
            self._values[()] = 0.0

    def set(self, value: float, **labels: object) -> None:
        key = _resolve_label_tuple(self.name, self.label_names, labels)
        with self._lock:
            self._values[key] = float(value)

    def inc(self, amount: float = 1.0, **labels: object) -> None:
        key = _resolve_label_tuple(self.name, self.label_names, labels)
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + float(amount)

    def dec(self, amount: float = 1.0, **labels: object) -> None:
        self.inc(-float(amount), **labels)

    def remove(self, **labels: object) -> None:
        key = _resolve_label_tuple(self.name, self.label_names, labels)
        with self._lock:
            self._values.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._values.clear()
            if not self.label_names:
                self._values[()] = 0.0

    def render_lines(self) -> List[str]:
        with self._lock:
            snapshot = sorted(self._values.items())
        lines = [
            f"# HELP {self.name} {self.help_text}",
            f"# TYPE {self.name} gauge",
        ]
        for label_vals, val in snapshot:
            suffix = _format_labels(self.label_names, label_vals)
            lines.append(f"{self.name}{suffix} {_format_float(val)}")
        return lines


class Histogram:
    """Cumulative Prometheus histogram with configurable upper bounds."""

    metric_type = "histogram"

    def __init__(
        self,
        name: str,
        help_text: str,
        label_names: Sequence[str] = (),
        buckets: Sequence[float] = DEFAULT_LATENCY_BUCKETS,
        lock: threading.Lock = None,  # type: ignore[assignment]
    ) -> None:
        self.name = name
        self.help_text = help_text.replace("\n", " ")
        self.label_names = _validate_names(name, label_names)
        if "le" in self.label_names:
            raise ValueError("Histogram label_names must not contain reserved label 'le'")
        clean_buckets = sorted({float(b) for b in buckets if math.isfinite(float(b))})
        if not clean_buckets:
            raise ValueError("Histogram buckets must contain at least one finite bound")
        self.buckets: Tuple[float, ...] = tuple(clean_buckets)
        self._lock = threading.Lock() if lock is None else lock
        # Per label tuple: [non-cumulative bucket counts..., +Inf overflow], sum, total_count
        self._series: Dict[Tuple[str, ...], List[object]] = {}
        if not self.label_names:
            self._series[()] = [[0] * (len(self.buckets) + 1), 0.0, 0]

    def observe(self, value: float, **labels: object) -> None:
        val = float(value)
        if not math.isfinite(val):
            return
        key = _resolve_label_tuple(self.name, self.label_names, labels)
        idx = bisect_left(self.buckets, val)
        with self._lock:
            entry = self._series.get(key)
            if entry is None:
                entry = [[0] * (len(self.buckets) + 1), 0.0, 0]
                self._series[key] = entry
            bins = entry[0]
            assert isinstance(bins, list)
            bins[idx] += 1
            entry[1] = float(entry[1]) + val  # type: ignore[arg-type]
            entry[2] = int(entry[2]) + 1  # type: ignore[arg-type]

    def render_lines(self) -> List[str]:
        with self._lock:
            snapshot = sorted(
                (
                    key,
                    list(entry[0]),  # type: ignore[arg-type]
                    float(entry[1]),  # type: ignore[arg-type]
                    int(entry[2]),  # type: ignore[arg-type]
                )
                for key, entry in self._series.items()
            )
        lines = [
            f"# HELP {self.name} {self.help_text}",
            f"# TYPE {self.name} histogram",
        ]
        for label_vals, raw_bins, total_sum, total_count in snapshot:
            cumulative = 0
            for b_bound, b_count in zip(self.buckets, raw_bins[:-1]):
                cumulative += b_count
                b_suffix = _format_labels(
                    self.label_names, label_vals, extra_pair=("le", _format_float(b_bound))
                )
                lines.append(f"{self.name}_bucket{b_suffix} {cumulative}")
            cumulative += raw_bins[-1]
            inf_suffix = _format_labels(
                self.label_names, label_vals, extra_pair=("le", "+Inf")
            )
            lines.append(f"{self.name}_bucket{inf_suffix} {cumulative}")
            base_suffix = _format_labels(self.label_names, label_vals)
            lines.append(f"{self.name}_sum{base_suffix} {_format_float(total_sum)}")
            lines.append(f"{self.name}_count{base_suffix} {total_count}")
        return lines


class MetricsRegistry:
    """Thread-safe Prometheus metric registry supporting Counter, Gauge, and Histogram."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._metrics: Dict[str, object] = {}
        self._order: List[str] = []
        self._collectors: List[Callable[[], None]] = []

    def counter(
        self, name: str, help_text: str, label_names: Sequence[str] = ()
    ) -> Counter:
        with self._lock:
            if name in self._metrics:
                existing = self._metrics[name]
                if isinstance(existing, Counter):
                    return existing
                raise ValueError(f"Metric {name!r} already registered with a different type")
            metric = Counter(name, help_text, label_names=label_names)
            self._metrics[name] = metric
            self._order.append(name)
            return metric

    def gauge(
        self, name: str, help_text: str, label_names: Sequence[str] = ()
    ) -> Gauge:
        with self._lock:
            if name in self._metrics:
                existing = self._metrics[name]
                if isinstance(existing, Gauge):
                    return existing
                raise ValueError(f"Metric {name!r} already registered with a different type")
            metric = Gauge(name, help_text, label_names=label_names)
            self._metrics[name] = metric
            self._order.append(name)
            return metric

    def histogram(
        self,
        name: str,
        help_text: str,
        label_names: Sequence[str] = (),
        buckets: Sequence[float] = DEFAULT_LATENCY_BUCKETS,
    ) -> Histogram:
        with self._lock:
            if name in self._metrics:
                existing = self._metrics[name]
                if isinstance(existing, Histogram):
                    return existing
                raise ValueError(f"Metric {name!r} already registered with a different type")
            metric = Histogram(
                name, help_text, label_names=label_names, buckets=buckets
            )
            self._metrics[name] = metric
            self._order.append(name)
            return metric

    def register_collector(self, fn: Callable[[], None]) -> None:
        """Register a pre-scrape callback used to refresh live gauge snapshots."""
        with self._lock:
            self._collectors.append(fn)

    def render_prometheus(self) -> str:
        """Render all registered metrics into valid Prometheus 0.0.4 text format."""
        with self._lock:
            collectors = list(self._collectors)
            ordered_metrics = [self._metrics[name] for name in self._order]

        for collector in collectors:
            collector()

        blocks: List[str] = []
        for metric in ordered_metrics:
            render_fn = getattr(metric, "render_lines", None)
            if callable(render_fn):
                blocks.extend(render_fn())
        return "\n".join(blocks) + "\n" if blocks else ""


__all__ = [
    "Counter",
    "DEFAULT_LATENCY_BUCKETS",
    "Gauge",
    "Histogram",
    "MetricsRegistry",
    "PROMETHEUS_CONTENT_TYPE",
    "escape_label_value",
]
