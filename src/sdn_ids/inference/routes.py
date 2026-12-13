"""HTTP routes for the SDN-IDS inference service (/detect, /healthz, /readyz, /metrics)."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Callable, Mapping, Optional

from sdn_ids import __version__
from sdn_ids.common.auth import AuthVerifier
from sdn_ids.common.metrics import PROMETHEUS_CONTENT_TYPE, MetricsRegistry
from sdn_ids.common.model_io import ModelBundle, predict_features
from sdn_ids.controller.icmp_sessions import build_narrow_drop_match
from sdn_ids.inference.drift import OnlineDriftDetector
from sdn_ids.inference.ryu_client import RyuRestClient
from sdn_ids.inference.schema import validate_detect_payload
from sdn_ids.inference.security import (
    DEFAULT_MAX_CONTENT_LENGTH,
    TokenBucketRateLimiter,
)

DETECT_SCHEMA_VERSION = "2.0"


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


def build_inference_metrics_registry(
    get_model_bundle: Callable[[], Optional[ModelBundle]],
    get_drift_detector: Optional[Callable[[], Optional[OnlineDriftDetector]]] = None,
) -> MetricsRegistry:
    """Create and wire the Prometheus 0.0.4 registry for the inference service."""
    reg = MetricsRegistry()
    reg.counter(
        "sdn_ids_inference_requests_total",
        "Total HTTP requests handled by the inference service.",
        label_names=("endpoint", "status"),
    )
    reg.counter(
        "sdn_ids_inference_auth_failures_total",
        "Total HTTP 401 authentication failures by reason.",
        label_names=("reason",),
    )
    reg.counter(
        "sdn_ids_inference_decisions_total",
        "Total flow detection decisions by decision band and recommended action.",
        label_names=("band", "action"),
    )
    reg.histogram(
        "sdn_ids_inference_latency_seconds",
        "End-to-end POST /detect request processing latency in seconds.",
    )
    g_max_psi = reg.gauge(
        "sdn_ids_drift_max_psi",
        "Maximum sliding-window Population Stability Index across all model features.",
    )
    g_feat_psi = reg.gauge(
        "sdn_ids_drift_feature_psi",
        "Per-feature sliding-window Population Stability Index.",
        label_names=("feature",),
    )
    g_pos_rate = reg.gauge(
        "sdn_ids_drift_positive_rate",
        "Sliding-window predicted positive rate on POST /detect.",
    )
    g_drift_state = reg.gauge(
        "sdn_ids_drift_state",
        "Online concept drift state (0=normal, 1=warn, 2=alert).",
    )
    reg.counter(
        "sdn_ids_drift_alerts_total",
        "Total POST /detect responses emitted while online concept drift was in ALERT state.",
    )
    g_model_info = reg.gauge(
        "sdn_ids_model_loaded_info",
        "Loaded native LightGBM model bundle metadata (1 when ready).",
        label_names=("model_sha256", "schema_version"),
    )

    def _sync_live_gauges() -> None:
        g_model_info.clear()
        bundle = get_model_bundle()
        if bundle is not None:
            g_model_info.set(
                1.0,
                model_sha256=bundle.model_sha256,
                schema_version=bundle.schema_version,
            )

        detector = get_drift_detector() if callable(get_drift_detector) else None
        if detector is not None:
            st = detector.status()
            g_max_psi.set(st.max_psi)
            g_pos_rate.set(st.positive_rate)
            g_drift_state.set(float(st.state))
            g_feat_psi.clear()
            for feat_name, psi_val in st.feature_psi.items():
                g_feat_psi.set(psi_val, feature=feat_name)
        else:
            g_max_psi.set(0.0)
            g_pos_rate.set(0.0)
            g_drift_state.set(0.0)

    reg.register_collector(_sync_live_gauges)
    return reg


def register_routes(
    app: Any,
    get_model_bundle: Callable[[], Optional[ModelBundle]],
    ryu_client: Optional[RyuRestClient],
    logger: logging.Logger,
    flask_request: Any,
    flask_jsonify: Callable[[Any], Any],
    auth_verifier: Optional[AuthVerifier] = None,
    rate_limiter: Optional[TokenBucketRateLimiter] = None,
    max_content_length: int = DEFAULT_MAX_CONTENT_LENGTH,
    threshold_suspect: float = 0.50,
    threshold_block: float = 0.85,
    get_drift_detector: Optional[Callable[[], Optional[OnlineDriftDetector]]] = None,
    metrics_registry: Optional[MetricsRegistry] = None,
) -> None:
    """Register ``/detect``, ``/healthz``, ``/readyz``, and ``/metrics`` routes on a Flask app."""
    registry = (
        build_inference_metrics_registry(get_model_bundle, get_drift_detector)
        if metrics_registry is None
        else metrics_registry
    )
    c_requests = registry.counter(
        "sdn_ids_inference_requests_total",
        "Total HTTP requests handled by the inference service.",
        label_names=("endpoint", "status"),
    )
    c_auth_fail = registry.counter(
        "sdn_ids_inference_auth_failures_total",
        "Total HTTP 401 authentication failures by reason.",
        label_names=("reason",),
    )
    c_decisions = registry.counter(
        "sdn_ids_inference_decisions_total",
        "Total flow detection decisions by decision band and recommended action.",
        label_names=("band", "action"),
    )
    h_latency = registry.histogram(
        "sdn_ids_inference_latency_seconds",
        "End-to-end POST /detect request processing latency in seconds.",
    )
    c_drift_alerts = registry.counter(
        "sdn_ids_drift_alerts_total",
        "Total POST /detect responses emitted while online concept drift was in ALERT state.",
    )

    @app.route("/healthz", methods=["GET"])
    def healthz():
        if rate_limiter is not None and not rate_limiter.allow():
            c_requests.inc(endpoint="/healthz", status="429")
            return flask_jsonify({"status": "error", "message": "Rate limit exceeded"}), 429
        c_requests.inc(endpoint="/healthz", status="200")
        return flask_jsonify({"status": "ok", "version": __version__}), 200

    @app.route("/readyz", methods=["GET"])
    def readyz():
        if rate_limiter is not None and not rate_limiter.allow():
            c_requests.inc(endpoint="/readyz", status="429")
            return flask_jsonify({"status": "error", "message": "Rate limit exceeded"}), 429
        bundle = get_model_bundle()
        if bundle is None:
            c_requests.inc(endpoint="/readyz", status="503")
            return (
                flask_jsonify({"status": "not_ready", "reason": "model_not_loaded"}),
                503,
            )
        c_requests.inc(endpoint="/readyz", status="200")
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

    @app.route("/metrics", methods=["GET"])
    def metrics():
        if rate_limiter is not None and not rate_limiter.allow():
            c_requests.inc(endpoint="/metrics", status="429")
            return flask_jsonify({"status": "error", "message": "Rate limit exceeded"}), 429
        c_requests.inc(endpoint="/metrics", status="200")
        body_text = registry.render_prometheus()
        return body_text, 200, {"Content-Type": PROMETHEUS_CONTENT_TYPE}

    @app.route("/detect", methods=["POST"])
    def detect_and_intercept():
        started_at = time.perf_counter()

        def _finish(resp_body: Any, status_code: int):
            c_requests.inc(endpoint="/detect", status=str(status_code))
            h_latency.observe(max(0.0, time.perf_counter() - started_at))
            return resp_body, status_code

        # 1) MAX_CONTENT_LENGTH guard (413): check Content-Length BEFORE reading body
        content_len = getattr(flask_request, "content_length", None)
        if isinstance(content_len, int) and content_len > max_content_length:
            return _finish(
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
                return _finish(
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
            return _finish(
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
            return _finish(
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
                c_auth_fail.inc(reason=str(reason or "unknown"))
                logger.warning(
                    "Authentication failed on %s: reason=%s",
                    path,
                    reason,
                    extra={"event": "auth_failed", "reason": reason, "path": path},
                )
                return _finish(
                    flask_jsonify({"status": "error", "message": "Unauthorized"}),
                    401,
                )

        # 4) Readiness check (503)
        bundle = get_model_bundle()
        if bundle is None:
            return _finish(
                flask_jsonify({"status": "error", "message": "Model bundle not loaded"}),
                503,
            )

        # 5) Strict JSON & schema validation (400) dynamically matched to bundle.feature_columns
        data = _extract_json_payload(flask_request, raw_body)
        valid, err_msg = validate_detect_payload(
            data, expected_columns=bundle.feature_columns
        )
        if not valid:
            return _finish(
                flask_jsonify({"status": "error", "message": err_msg}),
                400,
            )

        # 6) Inference & v2.0 synchronous disposition response (zero :8080 callback by default)
        features = data["features"]
        match_info = data["match"]
        dpid = data["dpid"]

        _, prob = predict_features(bundle, features)
        prob_val = float(prob)
        if prob_val < threshold_suspect:
            pred_value = 0
            decision_band = "benign"
            recommended_action = "allow"
            narrow_match = None
        else:
            pred_value = 1
            if prob_val >= threshold_block:
                decision_band = "malicious"
                recommended_action = "drop"
            else:
                decision_band = "suspect"
                recommended_action = "rate_limit"

            narrow_match = build_narrow_drop_match(match_info)
            if narrow_match is None:
                recommended_action = "allow"
                logger.warning(
                    "Rejected broad or invalid narrow_match on dpid=%s (score=%.4f, band=%s)",
                    dpid,
                    prob_val,
                    decision_band,
                    extra={
                        "event": "narrow_match_rejected",
                        "dpid": dpid,
                        "score": prob_val,
                        "decision_band": decision_band,
                    },
                )
            else:
                logger.warning(
                    "Threat flow detected on dpid=%s (score=%.4f, band=%s, action=%s)",
                    dpid,
                    prob_val,
                    decision_band,
                    recommended_action,
                    extra={
                        "event": "attack_detected",
                        "dpid": dpid,
                        "score": prob_val,
                        "decision_band": decision_band,
                        "recommended_action": recommended_action,
                    },
                )
                if ryu_client is not None:
                    ryu_client.install_narrow_drop(dpid, match_info)

        c_decisions.inc(band=decision_band, action=recommended_action)

        drift_alert = False
        if get_drift_detector is not None:
            detector = get_drift_detector()
            if detector is not None:
                drift_status = detector.observe(
                    features, is_positive=(pred_value == 1)
                )
                drift_alert = bool(drift_status.alert)
                if drift_alert:
                    c_drift_alerts.inc()

        return _finish(
            flask_jsonify(
                {
                    "status": "success",
                    "schema_version": DETECT_SCHEMA_VERSION,
                    "prediction": pred_value,
                    "probability": prob_val,
                    "decision_band": decision_band,
                    "recommended_action": recommended_action,
                    "narrow_match": narrow_match,
                    "drift_alert": drift_alert,
                }
            ),
            200,
        )
