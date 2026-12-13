"""Flask application factory and production WSGI CLI entrypoint for SDN-IDS inference."""

from __future__ import annotations

import argparse
from typing import Any, Callable, Mapping, Optional, Sequence

from sdn_ids.common.auth import AuthVerifier
from sdn_ids.common.config import SDNIDSConfig, load_config
from sdn_ids.common.logging import configure_logging
from sdn_ids.common.metrics import MetricsRegistry
from sdn_ids.common.model_io import ModelBundle, load_model_bundle
from sdn_ids.inference.drift import OnlineDriftDetector
from sdn_ids.inference.routes import build_inference_metrics_registry, register_routes
from sdn_ids.inference.ryu_client import RyuRestClient
from sdn_ids.inference.security import (
    TokenBucketRateLimiter,
    validate_bind_and_auth_policy,
)
from sdn_ids.inference.wsgi import (
    VALID_WSGI_SERVERS,
    serve_production,
    validate_single_worker_guard,
)


def create_app(
    config: Optional[SDNIDSConfig] = None,
    model_bundle: Optional[ModelBundle] = None,
    ryu_client: Optional[RyuRestClient] = None,
    drift_detector: Optional[OnlineDriftDetector] = None,
    metrics_registry: Optional[MetricsRegistry] = None,
    load_model: bool = False,
    auth_clock_fn: Optional[Callable[[], float]] = None,
    rate_limit_clock_fn: Optional[Callable[[], float]] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> Any:
    """Create and configure the Flask inference application with security and worker enforcement."""
    cfg = load_config() if config is None else config
    validate_bind_and_auth_policy(cfg.inference.host, cfg.security)
    validate_single_worker_guard(cfg, environ=environ)

    from flask import Flask, jsonify, request

    logger = configure_logging(
        level=cfg.logging.level,
        fmt=cfg.logging.format,
        logger_name="sdn_ids.inference",
    )

    bundle = model_bundle
    if bundle is None and load_model:
        bundle = load_model_bundle(cfg.inference.model_manifest_path)

    # v0.3.0 synchronous closed-loop: default create_app never creates or calls RyuRestClient (:8080).
    client = ryu_client

    auth_verifier = AuthVerifier(
        auth_mode=cfg.security.auth_mode,
        hmac_secret=cfg.security.hmac_secret,
        max_skew_sec=cfg.security.timestamp_skew_sec,
        max_nonces=cfg.security.max_nonces,
        mtls_verify_header=cfg.security.mtls_verify_header,
        mtls_verify_value=cfg.security.mtls_verify_value,
        clock_fn=auth_clock_fn,
    )
    rate_limiter = TokenBucketRateLimiter(
        rate_per_sec=cfg.security.rate_limit_rps,
        burst=cfg.security.rate_limit_burst,
        clock=rate_limit_clock_fn,
    )

    app = Flask(__name__)
    if hasattr(app, "config") and isinstance(app.config, dict):
        app.config["MAX_CONTENT_LENGTH"] = cfg.security.max_content_length

    detector = drift_detector
    if detector is None and bundle is not None and isinstance(bundle.drift_baseline, dict):
        detector = OnlineDriftDetector(bundle.drift_baseline, logger=logger)

    state: dict = {
        "config": cfg,
        "model_bundle": bundle,
        "ryu_client": client,
        "drift_detector": detector,
        "auth_verifier": auth_verifier,
        "rate_limiter": rate_limiter,
    }
    registry = (
        build_inference_metrics_registry(
            get_model_bundle=lambda: state["model_bundle"],
            get_drift_detector=lambda: state["drift_detector"],
        )
        if metrics_registry is None
        else metrics_registry
    )
    state["metrics_registry"] = registry

    register_routes(
        app=app,
        get_model_bundle=lambda: state["model_bundle"],
        ryu_client=client,
        logger=logger,
        flask_request=request,
        flask_jsonify=jsonify,
        auth_verifier=auth_verifier,
        rate_limiter=rate_limiter,
        max_content_length=cfg.security.max_content_length,
        threshold_suspect=cfg.inference.threshold_suspect,
        threshold_block=cfg.inference.threshold_block,
        get_drift_detector=lambda: state["drift_detector"],
        metrics_registry=registry,
    )
    app.sdn_ids_state = state
    return app


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sdn-ids-ai",
        description="Launch SDN-IDS LightGBM inference service (production single-worker WSGI)",
    )
    parser.add_argument(
        "--config",
        dest="config_path",
        default=None,
        help="Path to JSON config file (overrides config/default.json)",
    )
    parser.add_argument(
        "--wsgi-server",
        dest="wsgi_server",
        choices=VALID_WSGI_SERVERS,
        default=None,
        help="Production WSGI server backend (auto|gunicorn|waitress)",
    )
    parser.add_argument(
        "--dev-server",
        dest="dev_server",
        action="store_true",
        help="Run Flask built-in development server instead of production WSGI",
    )
    args = parser.parse_args(argv)

    cfg = load_config(config_path=args.config_path)
    app = create_app(config=cfg, load_model=True)
    if args.dev_server:
        app.run(host=cfg.inference.host, port=cfg.inference.port)
    else:
        serve_production(app, cfg, server=args.wsgi_server)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
