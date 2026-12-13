"""Bounded-backpressure, retry, and circuit-breaker client for the AI inference engine."""

from __future__ import annotations

import json
import logging
import queue
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

from sdn_ids.common.auth import HMACSigner

_DEFAULT_LOGGER = logging.getLogger("sdn_ids.controller.ai_client")


def _log_structured(
    logger: Any, level: str, message: str, **extra: Any
) -> None:
    """Emit a log message supporting both stdlib Logger and minimal test stubs."""
    log_fn = getattr(logger, level, None)
    if not callable(log_fn):
        return
    try:
        log_fn(message, extra=extra)
    except TypeError:
        log_fn(message)


class AIEngineClient:
    """Asynchronous bounded-queue AI client with 1x transient retry and circuit breaker."""

    def __init__(
        self,
        url: str,
        post_fn: Callable[..., Any],
        timeout_sec: float = 1.0,
        queue_max: int = 256,
        max_workers: int = 4,
        cb_fail_threshold: int = 5,
        cb_cooldown_sec: float = 15.0,
        retry_backoff_sec: float = 0.1,
        fail_policy: str = "fail_open",
        queue_warn_interval_sec: float = 5.0,
        sleep_fn: Optional[Callable[[float], None]] = None,
        clock_fn: Optional[Callable[[], float]] = None,
        logger: Optional[Any] = None,
        auth_mode: str = "disabled",
        hmac_secret: str = "",
        signer: Optional[HMACSigner] = None,
    ) -> None:
        if queue_max <= 0:
            raise ValueError("queue_max must be positive")
        if max_workers <= 0:
            raise ValueError("max_workers must be positive")
        if cb_fail_threshold <= 0:
            raise ValueError("cb_fail_threshold must be positive")
        if cb_cooldown_sec <= 0:
            raise ValueError("cb_cooldown_sec must be positive")
        if fail_policy not in ("fail_open", "fail_closed"):
            raise ValueError("fail_policy must be 'fail_open' or 'fail_closed'")

        self.url = url
        self._post_fn = post_fn
        self.timeout_sec = float(timeout_sec)
        self.queue_max = int(queue_max)
        self.max_workers = int(max_workers)
        self.cb_fail_threshold = int(cb_fail_threshold)
        self.cb_cooldown_sec = float(cb_cooldown_sec)
        self.retry_backoff_sec = float(retry_backoff_sec)
        self.fail_policy = fail_policy
        self._queue_warn_interval_sec = float(queue_warn_interval_sec)
        self._sleep_fn = time.sleep if sleep_fn is None else sleep_fn
        self._clock_fn = time.monotonic if clock_fn is None else clock_fn
        self._logger = _DEFAULT_LOGGER if logger is None else logger
        self.auth_mode = auth_mode
        if auth_mode not in ("hmac", "mtls", "disabled"):
            raise ValueError(
                f"auth_mode must be 'hmac', 'mtls', or 'disabled', got {auth_mode!r}"
            )
        if signer is not None:
            self._signer: Optional[HMACSigner] = signer
        elif auth_mode == "hmac":
            if not isinstance(hmac_secret, str) or not hmac_secret.strip():
                raise ValueError(
                    "hmac_secret must be non-empty when auth_mode='hmac'"
                )
            self._signer = HMACSigner(hmac_secret)
        else:
            self._signer = None

        self._queue: queue.Queue = queue.Queue(maxsize=self.queue_max)
        self._dropped_count: int = 0
        self._requests_success_count: int = 0
        self._requests_failure_count: int = 0
        self._requests_skipped_cb_count: int = 0
        self._consecutive_failures: int = 0
        self._degraded: bool = False
        self._degraded_until: float = 0.0
        self._probe_in_flight: bool = False
        self._last_queue_warn_at: float = -1e18
        self._running: bool = False
        self._workers: List[Any] = []

    @property
    def degraded(self) -> bool:
        return self._degraded

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    @property
    def requests_success_count(self) -> int:
        return self._requests_success_count

    @property
    def requests_failure_count(self) -> int:
        return self._requests_failure_count

    @property
    def requests_skipped_cb_count(self) -> int:
        return self._requests_skipped_cb_count

    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    @property
    def queue_size(self) -> int:
        return self._queue.qsize()

    def _allow_request(self, now: float) -> Tuple[bool, bool]:
        """Return ``(allowed, is_half_open_probe)`` under current circuit-breaker state."""
        if not self._degraded:
            return True, False
        if now < self._degraded_until:
            return False, False
        if self._probe_in_flight:
            return False, False
        self._probe_in_flight = True
        return True, True

    def _record_success(self) -> None:
        self._requests_success_count += 1
        was_degraded = self._degraded
        self._consecutive_failures = 0
        self._degraded = False
        self._degraded_until = 0.0
        self._probe_in_flight = False
        if was_degraded:
            _log_structured(
                self._logger,
                "info",
                "AI engine recovered from degraded state",
                event="ai_engine_recovered",
                url=self.url,
            )

    def _record_failure(self, now: float, reason: str, was_probe: bool = False) -> None:
        self._requests_failure_count += 1
        self._probe_in_flight = False
        self._consecutive_failures += 1
        if was_probe:
            self._degraded = True
            self._degraded_until = now + self.cb_cooldown_sec
            _log_structured(
                self._logger,
                "error",
                "AI engine half-open probe failed; remaining degraded",
                event="ai_engine_degraded",
                fail_policy=self.fail_policy,
                consecutive_failures=self._consecutive_failures,
                reason=reason,
            )
            return

        if not self._degraded and self._consecutive_failures >= self.cb_fail_threshold:
            self._degraded = True
            self._degraded_until = now + self.cb_cooldown_sec
            _log_structured(
                self._logger,
                "error",
                f"AI engine entered DEGRADED state after {self._consecutive_failures} consecutive failures",
                event="ai_engine_degraded",
                fail_policy=self.fail_policy,
                consecutive_failures=self._consecutive_failures,
                cooldown_sec=self.cb_cooldown_sec,
                reason=reason,
            )

    def submit(
        self,
        payload: Dict[str, Any],
        on_result: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> bool:
        """Non-blocking enqueue with circuit-breaker short-circuit and bounded drop."""
        now = self._clock_fn()
        if self._degraded and now < self._degraded_until:
            self._requests_skipped_cb_count += 1
            return False

        try:
            self._queue.put_nowait((payload, on_result))
            return True
        except queue.Full:
            self._dropped_count += 1
            if (now - self._last_queue_warn_at) >= self._queue_warn_interval_sec:
                self._last_queue_warn_at = now
                _log_structured(
                    self._logger,
                    "warning",
                    f"AI engine queue full (maxsize={self.queue_max}); dropped={self._dropped_count}",
                    event="ai_queue_full",
                    queue_max=self.queue_max,
                    dropped_count=self._dropped_count,
                )
            return False

    def process_payload(
        self,
        payload: Dict[str, Any],
        on_result: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Execute one AI inference request with 1x transient retry and circuit-breaker tracking."""
        now = self._clock_fn()
        allowed, is_probe = self._allow_request(now)
        if not allowed:
            self._requests_skipped_cb_count += 1
            return None

        max_attempts = 1 if is_probe else 2
        last_reason = "unknown"

        for attempt in range(max_attempts):
            try:
                if self._signer is not None:
                    raw_body = json.dumps(
                        payload, separators=(",", ":"), sort_keys=True
                    ).encode("utf-8")
                    path = urlsplit(self.url).path or "/detect"
                    headers = self._signer.sign_request("POST", path, raw_body)
                    headers["Content-Type"] = "application/json"
                    response = self._post_fn(
                        self.url,
                        data=raw_body,
                        headers=headers,
                        timeout=self.timeout_sec,
                    )
                else:
                    response = self._post_fn(
                        self.url, json=payload, timeout=self.timeout_sec
                    )
            except Exception as exc:
                last_reason = f"{type(exc).__name__}: {exc}"
                if attempt + 1 < max_attempts:
                    self._sleep_fn(self.retry_backoff_sec)
                    continue
                self._record_failure(self._clock_fn(), last_reason, was_probe=is_probe)
                return None

            status_code = getattr(response, "status_code", 200)
            if 400 <= status_code < 500:
                _log_structured(
                    self._logger,
                    "error",
                    f"AI engine rejected request with HTTP {status_code}; not retrying",
                    event="ai_engine_http_4xx",
                    status_code=status_code,
                    url=self.url,
                )
                self._record_failure(
                    self._clock_fn(), f"http_{status_code}", was_probe=is_probe
                )
                return None

            if status_code >= 500 or status_code != 200:
                last_reason = f"http_{status_code}"
                if attempt + 1 < max_attempts:
                    self._sleep_fn(self.retry_backoff_sec)
                    continue
                self._record_failure(self._clock_fn(), last_reason, was_probe=is_probe)
                return None

            try:
                result = response.json()
            except (ValueError, TypeError, AttributeError) as exc:
                self._record_failure(
                    self._clock_fn(), f"invalid_json: {exc}", was_probe=is_probe
                )
                return None

            if not isinstance(result, dict):
                self._record_failure(
                    self._clock_fn(), "non_dict_response", was_probe=is_probe
                )
                return None

            self._record_success()
            if on_result is not None:
                on_result(result)
            return result

        return None

    def process_one(
        self, block: bool = False, timeout: Optional[float] = None
    ) -> bool:
        """Dequeue and process a single item; returns False if the queue was empty."""
        try:
            payload, on_result = self._queue.get(block=block, timeout=timeout)
        except queue.Empty:
            return False
        try:
            self.process_payload(payload, on_result=on_result)
        finally:
            self._queue.task_done()
        return True

    def _worker_loop(self) -> None:
        while self._running:
            processed = self.process_one(block=False)
            if not processed:
                self._sleep_fn(0.05)

    def start_workers(self, spawn_fn: Callable[..., Any]) -> None:
        """Start ``max_workers`` cooperative worker coroutines."""
        if self._running:
            return
        self._running = True
        self._workers = [
            spawn_fn(self._worker_loop) for _ in range(self.max_workers)
        ]

    def stop_workers(self) -> None:
        self._running = False
        self._workers = []
