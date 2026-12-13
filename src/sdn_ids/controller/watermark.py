"""Hysteresis-backed switch flow-table watermark and adaptive idle_timeout controller."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import time
from typing import Any, Callable, Dict, Optional, Tuple

from sdn_ids.common.constants import (
    DEFAULT_MAX_SWITCH_FLOWS,
    DEFAULT_WATERMARK_CRITICAL_RATIO,
    DEFAULT_WATERMARK_HIGH_RATIO,
    DEFAULT_WATERMARK_HYSTERESIS,
    FLOW_IDLE_TIMEOUT_MIN_SEC,
    FLOW_IDLE_TIMEOUT_SEC,
    L2_FLOW_IDLE_TIMEOUT_SEC,
)

WATERMARK_NORMAL = 0
WATERMARK_HIGH = 1
WATERMARK_CRITICAL = 2

WATERMARK_STATE_NAMES: Dict[int, str] = {
    WATERMARK_NORMAL: "NORMAL",
    WATERMARK_HIGH: "HIGH",
    WATERMARK_CRITICAL: "CRITICAL",
}

_DEFAULT_LOGGER = logging.getLogger("sdn_ids.controller.watermark")


def _is_nonbool_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _log_structured(logger: Any, level: str, message: str, **extra: Any) -> None:
    log_fn = getattr(logger, level, None)
    if not callable(log_fn):
        return
    try:
        log_fn(message, extra=extra)
    except TypeError:
        log_fn(message)


@dataclass(frozen=True)
class WatermarkSnapshot:
    """Point-in-time flow-table utilization and adaptive timeout decision for a switch."""

    state: int
    active_flows: int
    utilization_ratio: float
    ipv4_idle_timeout: int
    l2_idle_timeout: int
    transitioned: bool


class SwitchWatermarkManager:
    """Three-band hysteresis watermark manager adapting IPv4 and L2 ``idle_timeout``."""

    def __init__(
        self,
        max_switch_flows: int = DEFAULT_MAX_SWITCH_FLOWS,
        high_ratio: float = DEFAULT_WATERMARK_HIGH_RATIO,
        critical_ratio: float = DEFAULT_WATERMARK_CRITICAL_RATIO,
        hysteresis: float = DEFAULT_WATERMARK_HYSTERESIS,
        base_ipv4_idle: int = FLOW_IDLE_TIMEOUT_SEC,
        high_ipv4_idle: int = 5,
        min_ipv4_idle: int = FLOW_IDLE_TIMEOUT_MIN_SEC,
        base_l2_idle: int = L2_FLOW_IDLE_TIMEOUT_SEC,
        high_l2_idle: int = 15,
        min_l2_idle: int = 5,
        warn_interval_sec: float = 10.0,
        clock_fn: Optional[Callable[[], float]] = None,
        logger: Optional[Any] = None,
    ) -> None:
        if not _is_nonbool_int(max_switch_flows) or max_switch_flows <= 0:
            raise ValueError(f"max_switch_flows must be a positive integer, got {max_switch_flows!r}")
        if (
            not _is_finite_number(high_ratio)
            or not _is_finite_number(critical_ratio)
            or not _is_finite_number(hysteresis)
        ):
            raise ValueError("high_ratio, critical_ratio, and hysteresis must be finite numbers")
        if not (0.0 < float(high_ratio) < float(critical_ratio) <= 1.0):
            raise ValueError(
                f"Expected 0 < high_ratio < critical_ratio <= 1, got high={high_ratio!r}, critical={critical_ratio!r}"
            )
        if not (0.0 <= float(hysteresis) < float(high_ratio)):
            raise ValueError(
                f"Expected 0 <= hysteresis < high_ratio, got hysteresis={hysteresis!r}, high={high_ratio!r}"
            )

        for name, val in (
            ("base_ipv4_idle", base_ipv4_idle),
            ("high_ipv4_idle", high_ipv4_idle),
            ("min_ipv4_idle", min_ipv4_idle),
            ("base_l2_idle", base_l2_idle),
            ("high_l2_idle", high_l2_idle),
            ("min_l2_idle", min_l2_idle),
        ):
            if not _is_nonbool_int(val) or val <= 0:
                raise ValueError(f"{name} must be a positive integer, got {val!r}")

        if not (min_ipv4_idle <= high_ipv4_idle <= base_ipv4_idle):
            raise ValueError(
                "IPv4 idle timeouts must satisfy min_ipv4_idle <= high_ipv4_idle <= base_ipv4_idle"
            )
        if not (min_l2_idle <= high_l2_idle <= base_l2_idle):
            raise ValueError(
                "L2 idle timeouts must satisfy min_l2_idle <= high_l2_idle <= base_l2_idle"
            )
        if not _is_finite_number(warn_interval_sec) or float(warn_interval_sec) < 0.0:
            raise ValueError("warn_interval_sec must be a non-negative finite number")

        self.max_switch_flows = int(max_switch_flows)
        self.high_ratio = float(high_ratio)
        self.critical_ratio = float(critical_ratio)
        self.hysteresis = float(hysteresis)
        self._high_down = round(self.high_ratio - self.hysteresis, 9)
        self._critical_down = round(self.critical_ratio - self.hysteresis, 9)

        self.base_ipv4_idle = int(base_ipv4_idle)
        self.high_ipv4_idle = int(high_ipv4_idle)
        self.min_ipv4_idle = int(min_ipv4_idle)
        self.base_l2_idle = int(base_l2_idle)
        self.high_l2_idle = int(high_l2_idle)
        self.min_l2_idle = int(min_l2_idle)

        self._warn_interval_sec = float(warn_interval_sec)
        self._clock_fn = time.monotonic if clock_fn is None else clock_fn
        self._logger = _DEFAULT_LOGGER if logger is None else logger

        self._states: Dict[int, int] = {}
        self._snapshots: Dict[int, WatermarkSnapshot] = {}
        self._last_alert_at: Dict[int, float] = {}

    def _timeouts_for_state(self, state: int) -> Tuple[int, int]:
        if state == WATERMARK_CRITICAL:
            return (self.min_ipv4_idle, self.min_l2_idle)
        if state == WATERMARK_HIGH:
            return (self.high_ipv4_idle, self.high_l2_idle)
        return (self.base_ipv4_idle, self.base_l2_idle)

    def _next_state(self, prev_state: int, ratio: float) -> int:
        if prev_state == WATERMARK_NORMAL:
            if ratio >= self.critical_ratio:
                return WATERMARK_CRITICAL
            if ratio >= self.high_ratio:
                return WATERMARK_HIGH
            return WATERMARK_NORMAL

        if prev_state == WATERMARK_HIGH:
            if ratio >= self.critical_ratio:
                return WATERMARK_CRITICAL
            if ratio < self._high_down:
                return WATERMARK_NORMAL
            return WATERMARK_HIGH

        # prev_state == WATERMARK_CRITICAL
        if ratio < self._high_down:
            return WATERMARK_NORMAL
        if ratio < self._critical_down:
            return WATERMARK_HIGH
        return WATERMARK_CRITICAL

    def update(self, dpid: int, active_flows: int) -> WatermarkSnapshot:
        """Update flow-table utilization for ``dpid`` and return the resulting snapshot."""
        count = max(0, int(active_flows))
        ratio = count / float(self.max_switch_flows)
        prev_state = self._states.get(dpid, WATERMARK_NORMAL)
        new_state = self._next_state(prev_state, ratio)
        transitioned = new_state != prev_state
        self._states[dpid] = new_state

        ipv4_idle, l2_idle = self._timeouts_for_state(new_state)
        snapshot = WatermarkSnapshot(
            state=new_state,
            active_flows=count,
            utilization_ratio=ratio,
            ipv4_idle_timeout=ipv4_idle,
            l2_idle_timeout=l2_idle,
            transitioned=transitioned,
        )
        self._snapshots[dpid] = snapshot

        now = self._clock_fn()
        last_alert = self._last_alert_at.get(dpid, -1e18)
        should_emit = (new_state > prev_state) or (
            (now - last_alert) >= self._warn_interval_sec
        )

        if new_state == WATERMARK_CRITICAL and should_emit:
            self._last_alert_at[dpid] = now
            _log_structured(
                self._logger,
                "error",
                (
                    f"Switch dpid={dpid} flow table CRITICAL: {count}/{self.max_switch_flows} "
                    f"({ratio:.1%}); shrinking idle_timeout to ipv4={ipv4_idle}s, l2={l2_idle}s"
                ),
                event="switch_watermark_critical",
                dpid=dpid,
                active_flows=count,
                max_switch_flows=self.max_switch_flows,
                utilization_ratio=round(ratio, 4),
                ipv4_idle_timeout=ipv4_idle,
                l2_idle_timeout=l2_idle,
                transitioned=transitioned,
            )
        elif new_state == WATERMARK_HIGH and should_emit:
            self._last_alert_at[dpid] = now
            _log_structured(
                self._logger,
                "warning",
                (
                    f"Switch dpid={dpid} flow table HIGH: {count}/{self.max_switch_flows} "
                    f"({ratio:.1%}); shrinking idle_timeout to ipv4={ipv4_idle}s, l2={l2_idle}s"
                ),
                event="switch_watermark_high",
                dpid=dpid,
                active_flows=count,
                max_switch_flows=self.max_switch_flows,
                utilization_ratio=round(ratio, 4),
                ipv4_idle_timeout=ipv4_idle,
                l2_idle_timeout=l2_idle,
                transitioned=transitioned,
            )
        elif new_state == WATERMARK_NORMAL and prev_state != WATERMARK_NORMAL:
            self._last_alert_at.pop(dpid, None)
            _log_structured(
                self._logger,
                "info",
                (
                    f"Switch dpid={dpid} flow table recovered to NORMAL: {count}/{self.max_switch_flows} "
                    f"({ratio:.1%}); restoring idle_timeout to ipv4={ipv4_idle}s, l2={l2_idle}s"
                ),
                event="switch_watermark_recovered",
                dpid=dpid,
                active_flows=count,
                max_switch_flows=self.max_switch_flows,
                utilization_ratio=round(ratio, 4),
                ipv4_idle_timeout=ipv4_idle,
                l2_idle_timeout=l2_idle,
                transitioned=True,
            )

        return snapshot

    def get_state(self, dpid: int) -> int:
        """Return current watermark state for ``dpid`` (defaults to ``WATERMARK_NORMAL``)."""
        return self._states.get(dpid, WATERMARK_NORMAL)

    def get_timeouts(self, dpid: int) -> Tuple[int, int]:
        """Return ``(ipv4_idle_timeout, l2_idle_timeout)`` for ``dpid``."""
        return self._timeouts_for_state(self._states.get(dpid, WATERMARK_NORMAL))

    def clear_datapath(self, dpid: int) -> None:
        """Remove all watermark state for a disconnected switch ``dpid``."""
        self._states.pop(dpid, None)
        self._snapshots.pop(dpid, None)
        self._last_alert_at.pop(dpid, None)


__all__ = [
    "SwitchWatermarkManager",
    "WATERMARK_CRITICAL",
    "WATERMARK_HIGH",
    "WATERMARK_NORMAL",
    "WATERMARK_STATE_NAMES",
    "WatermarkSnapshot",
]
