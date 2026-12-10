"""HMAC-SHA256 request signing/verification with replay protection and mTLS verification."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import hmac
import os
import threading
import time
from typing import Callable, Dict, Mapping, Optional, Tuple

from sdn_ids.common.lru import lru_upsert

HEADER_TIMESTAMP = "X-SDN-IDS-Timestamp"
HEADER_NONCE = "X-SDN-IDS-Nonce"
HEADER_SIGNATURE = "X-SDN-IDS-Signature"

DEFAULT_MTLS_VERIFY_HEADER = "X-Client-Cert-Verify"
DEFAULT_MTLS_VERIFY_VALUE = "SUCCESS"

VALID_AUTH_MODES = ("hmac", "mtls", "disabled")


def compute_hmac_signature(
    secret: str,
    timestamp: str,
    nonce: str,
    method: str,
    path: str,
    raw_body: bytes,
) -> str:
    """Compute hex HMAC-SHA256 over ``{ts}.{nonce}.{METHOD}.{path}.`` + raw_body."""
    prefix = f"{timestamp}.{nonce}.{method.upper()}.{path}.".encode("utf-8")
    return hmac.new(secret.encode("utf-8"), prefix + raw_body, hashlib.sha256).hexdigest()


def _get_header_ci(headers: Mapping[str, str], target: str) -> Optional[str]:
    target_lower = target.lower()
    for key, val in headers.items():
        if isinstance(key, str) and key.lower() == target_lower:
            return val
    return None


class HMACSigner:
    """Signs outgoing HTTP requests with timestamp, random 16B hex nonce, and HMAC-SHA256."""

    def __init__(
        self,
        secret: str,
        clock_fn: Optional[Callable[[], float]] = None,
        nonce_fn: Optional[Callable[[], str]] = None,
    ) -> None:
        if not isinstance(secret, str) or not secret.strip():
            raise ValueError("HMAC secret must be a non-empty string")
        self._secret = secret
        self._clock_fn = time.time if clock_fn is None else clock_fn
        self._nonce_fn = (lambda: os.urandom(16).hex()) if nonce_fn is None else nonce_fn

    def sign_request(self, method: str, path: str, raw_body: bytes) -> Dict[str, str]:
        ts_str = str(int(self._clock_fn()))
        nonce = self._nonce_fn()
        sig = compute_hmac_signature(self._secret, ts_str, nonce, method, path, raw_body)
        return {
            HEADER_TIMESTAMP: ts_str,
            HEADER_NONCE: nonce,
            HEADER_SIGNATURE: sig,
        }


class HMACVerifier:
    """Verifies HMAC-SHA256 headers with clock-skew check and bounded TTL nonce cache."""

    def __init__(
        self,
        secret: str,
        max_skew_sec: float = 30.0,
        max_nonces: int = 10000,
        clock_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        if not isinstance(secret, str) or not secret.strip():
            raise ValueError("HMAC secret must be a non-empty string")
        if max_skew_sec <= 0:
            raise ValueError("max_skew_sec must be positive")
        if max_nonces <= 0:
            raise ValueError("max_nonces must be positive")

        self._secret = secret
        self.max_skew_sec = float(max_skew_sec)
        self.max_nonces = int(max_nonces)
        self.nonce_ttl_sec = max(60.0, 2.0 * self.max_skew_sec)
        self._clock_fn = time.time if clock_fn is None else clock_fn
        self._seen_nonces: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def _prune_expired_nonces(self, now: float) -> None:
        expired = [
            nonce for nonce, exp in self._seen_nonces.items() if exp <= now
        ]
        for nonce in expired:
            self._seen_nonces.pop(nonce, None)

    def verify(
        self,
        headers: Mapping[str, str],
        method: str,
        path: str,
        raw_body: bytes,
    ) -> Tuple[bool, str]:
        ts_raw = _get_header_ci(headers, HEADER_TIMESTAMP)
        nonce = _get_header_ci(headers, HEADER_NONCE)
        sig = _get_header_ci(headers, HEADER_SIGNATURE)

        if not ts_raw or not nonce or not sig:
            return False, "missing_auth_headers"

        try:
            ts_int = int(ts_raw.strip())
        except ValueError:
            return False, "invalid_timestamp"

        now = float(self._clock_fn())
        if abs(now - ts_int) > self.max_skew_sec:
            return False, "timestamp_out_of_range"

        nonce_clean = nonce.strip()
        if not nonce_clean:
            return False, "invalid_nonce"

        expected = compute_hmac_signature(
            self._secret, ts_raw.strip(), nonce_clean, method, path, raw_body
        )

        with self._lock:
            self._prune_expired_nonces(now)
            if nonce_clean in self._seen_nonces:
                return False, "replayed_nonce"
            if not hmac.compare_digest(expected, sig.strip()):
                return False, "invalid_signature"
            lru_upsert(
                self._seen_nonces,
                nonce_clean,
                now + self.nonce_ttl_sec,
                self.max_nonces,
            )
        return True, "ok"


class AuthVerifier:
    """Unified request authenticator supporting ``hmac``, ``mtls``, and ``disabled`` modes."""

    def __init__(
        self,
        auth_mode: str = "hmac",
        hmac_secret: str = "",
        max_skew_sec: float = 30.0,
        max_nonces: int = 10000,
        mtls_verify_header: str = DEFAULT_MTLS_VERIFY_HEADER,
        mtls_verify_value: str = DEFAULT_MTLS_VERIFY_VALUE,
        clock_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        if auth_mode not in VALID_AUTH_MODES:
            raise ValueError(
                f"auth_mode must be one of {VALID_AUTH_MODES}, got {auth_mode!r}"
            )
        self.auth_mode = auth_mode
        self.mtls_verify_header = mtls_verify_header
        self.mtls_verify_value = mtls_verify_value
        self._hmac_verifier: Optional[HMACVerifier] = None

        if auth_mode == "hmac":
            self._hmac_verifier = HMACVerifier(
                secret=hmac_secret,
                max_skew_sec=max_skew_sec,
                max_nonces=max_nonces,
                clock_fn=clock_fn,
            )

    def verify(
        self,
        headers: Mapping[str, str],
        method: str,
        path: str,
        raw_body: bytes,
    ) -> Tuple[bool, str]:
        if self.auth_mode == "disabled":
            return True, "disabled"
        if self.auth_mode == "mtls":
            val = _get_header_ci(headers, self.mtls_verify_header)
            if val is not None and val.strip() == self.mtls_verify_value:
                return True, "ok"
            return False, "mtls_cert_verify_failed"
        assert self._hmac_verifier is not None
        return self._hmac_verifier.verify(headers, method, path, raw_body)
