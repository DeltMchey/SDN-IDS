"""HTTP routes for the SDN-IDS inference service (/detect, /healthz, /readyz)."""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Mapping, Optional

from sdn_ids import __version__
from sdn_ids.common.auth import AuthVerifier
from sdn_ids.common.model_io import ModelBundle, predict_features
from sdn_ids.inference.ryu_client import RyuRestClient
from sdn_ids.inference.schema import validate_detect_payload
from sdn_ids.inference.security import (
    DEFAULT_MAX_CONTENT_LENGTH,
    TokenBucketRateLimiter,
)


def _extract_raw_body(flask_request: Any) -> bytes:
    get_data = getattr(flask_request, "get_data", None)
    if callable(get_data):
        try:
            raw = get_data(cache=True)
            if isinstance(raw, bytes):
                return raw
            if isinstance(raw, str):
                return raw.encode("utf-8")
        except Exception as exc:
            if type(exc).__name__ == "RequestEntityTooLarge" or getattr(exc, "code", None) == 413:
                raise
            pass
    raw_attr = getattr(flask_request, "data", None)
    if isinstance(raw_attr, bytes):
        return raw_attr
    if isinstance(raw_attr, str):
        return raw_attr.encode("utf-8")
    json_attr = getattr(flask_request, "json", None)
    if json_attr is not None:
        try:
            return json.dumps(json_attr, separators=(",", ":"), sort_keys=True).encode("utf-8")
        except (TypeError, ValueError):
            return b""
    return b""


def _extract_headers(flask_request: Any) -> Mapping[str, str]:
    headers = getattr(flask_request, "headers", None)
    if isinstance(headers, Mapping):
        return headers
    if headers is None or isinstance(headers, (str, bytes, bytearray)):
        return {}
    items_fn = getattr(headers, "items", None)
    if callable(items_fn):
        try:
            items = items_fn()
            if isinstance(items, (str, bytes, bytearray)):
                return {}
            return dict(items)
        except Exception:
            return {}
    return {}


def _extract_json_payload(flask_request: Any, raw_body: bytes) -> Any:
    if raw_body:
        try:
            return json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
    get_json = getattr(flask_request, "get_json", None)
    if callable(get_json):
        try:
            return get_json(silent=True)
        except Exception:
            return None
    return getattr(flask_request, "json", None)


def register_routes(
    app: Any,
    get_model_bundle: Callable[[], Optional[ModelBundle]],
    ryu_client: RyuRestClient,
    logger: logging.Logger,
    flask_request: Any,
    flask_jsonify: Callable[[Any], Any],
    auth_verifier: Optional[AuthVerifier] = None,
    rate_limiter: Optional[TokenBucketRateLimiter] = None,
    max_content_length: int = DEFAULT_MAX_CONTENT_LENGTH,
) -> None:
    """Register ``/detect``, ``/healthz``, and ``/readyz`` routes on a Flask app."""

    @app.route("/healthz", methods=["GET"])
    def healthz():
        if rate_limiter is not None and not rate_limiter.allow():
            return flask_jsonify({"status": "error", "message": "Rate limit exceeded"}), 429
        return flask_jsonify({"status": "ok", "version": __version__}), 200

    @app.route("/readyz", methods=["GET"])
    def readyz():
        if rate_limiter is not None and not rate_limiter.allow():
            return flask_jsonify({"status": "error", "message": "Rate limit exceeded"}), 429
        bundle = get_model_bundle()
        if bundle is None:
            return (
                flask_jsonify({"status": "not_ready", "reason": "model_not_loaded"}),
                503,
            )
        return (
            flask_jsonify(
                {
                    "status": "ready",
                    "model_sha256": bundle.model_sha256,
                    "feature_count": len(bundle.feature_columns),
                }
            ),
            200,
        )

    @app.route("/detect", methods=["POST"])
    def detect_and_intercept():
        # 1) MAX_CONTENT_LENGTH guard (413): check Content-Length BEFORE reading body
        content_len = getattr(flask_request, "content_length", None)
        if isinstance(content_len, int) and content_len > max_content_length:
            return (
                flask_jsonify(
                    {
                        "status": "error",
                        "message": f"Payload exceeds max_content_length ({max_content_length} bytes)",
                    }
                ),
                413,
            )

        try:
            raw_body = _extract_raw_body(flask_request)
        except Exception as exc:
            if type(exc).__name__ == "RequestEntityTooLarge" or getattr(exc, "code", None) == 413:
                return (
                    flask_jsonify(
                        {
                            "status": "error",
                            "message": f"Payload exceeds max_content_length ({max_content_length} bytes)",
                        }
                    ),
                    413,
                )
            raise

        if len(raw_body) > max_content_length:
            return (
                flask_jsonify(
                    {
                        "status": "error",
                        "message": f"Payload exceeds max_content_length ({max_content_length} bytes)",
                    }
                ),
                413,
            )

        # 2) Token-bucket rate limit (429)
        if rate_limiter is not None and not rate_limiter.allow():
            return (
                flask_jsonify({"status": "error", "message": "Rate limit exceeded"}),
                429,
            )

        # 3) Authentication (HMAC / mTLS / disabled) (401)
        if auth_verifier is not None:
            headers = _extract_headers(flask_request)
            method = getattr(flask_request, "method", "POST") or "POST"
            path = getattr(flask_request, "path", "/detect") or "/detect"
            ok, reason = auth_verifier.verify(headers, method, path, raw_body)
            if not ok:
                logger.warning(
                    "Authentication failed on %s: reason=%s",
                    path,
                    reason,
                    extra={"event": "auth_failed", "reason": reason, "path": path},
                )
                return (
                    flask_jsonify({"status": "error", "message": "Unauthorized"}),
                    401,
                )

        # 4) Readiness check (503)
        bundle = get_model_bundle()
        if bundle is None:
            return (
                flask_jsonify({"status": "error", "message": "Model bundle not loaded"}),
                503,
            )

        # 5) Strict JSON & schema validation (400)
        data = _extract_json_payload(flask_request, raw_body)
        valid, err_msg = validate_detect_payload(data)
        if not valid:
            return flask_jsonify({"status": "error", "message": err_msg}), 400

        # 6) Inference & narrow drop callback
        features = data["features"]
        match_info = data["match"]
        dpid = data["dpid"]

        pred_value, prob = predict_features(bundle, features)
        if pred_value == 1:
            logger.warning(
                "Malicious flow detected on dpid=%s (score=%.4f)",
                dpid,
                prob,
                extra={"event": "attack_detected", "dpid": dpid, "score": prob},
            )
            ryu_client.install_narrow_drop(dpid, match_info)

        return flask_jsonify({"status": "success", "prediction": pred_value}), 200
