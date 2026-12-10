"""Rate limiting, body-size guard, and bind-host security policy for inference service."""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional

from sdn_ids.common.config import SecurityConfig

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
DEFAULT_MAX_CONTENT_LENGTH = 16384


class TokenBucketRateLimiter:
    """Deterministic in-memory token-bucket rate limiter."""

    def __init__(
        self,
        rate_per_sec: float,
        burst: int,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        if rate_per_sec <= 0:
            raise ValueError("rate_per_sec must be positive")
        if burst <= 0:
            raise ValueError("burst must be positive")
        self.rate_per_sec = float(rate_per_sec)
        self.burst = float(burst)
        self._clock = time.monotonic if clock is None else clock
        self._tokens = float(burst)
        self._last_refill = float(self._clock())
        self._lock = threading.Lock()

    def allow(self, tokens: float = 1.0) -> bool:
        with self._lock:
            now = float(self._clock())
            elapsed = max(0.0, now - self._last_refill)
            self._last_refill = now
            self._tokens = min(self.burst, self._tokens + elapsed * self.rate_per_sec)
            if self._tokens >= tokens:
                self._tokens -= tokens
                return True
            return False


def validate_bind_and_auth_policy(host: str, security: SecurityConfig) -> None:
    """Enforce fail-fast startup rules for bind host and authentication mode."""
    if security.auth_mode == "hmac" and not security.hmac_secret.strip():
        raise ValueError(
            "security.hmac_secret must be configured when security.auth_mode='hmac'"
        )
    normalized_host = host.strip().lower()
    if (
        normalized_host not in LOOPBACK_HOSTS
        and security.auth_mode == "disabled"
        and not security.allow_insecure_bind
    ):
        raise ValueError(
            f"Refusing to bind non-loopback host {host!r} with auth_mode='disabled' "
            "unless security.allow_insecure_bind=True"
        )
