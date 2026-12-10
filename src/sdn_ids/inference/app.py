"""Flask application factory and CLI entrypoint for the SDN-IDS inference service."""

from __future__ import annotations

import argparse
from typing import Any, Callable, Optional, Sequence

from sdn_ids.common.auth import AuthVerifier
from sdn_ids.common.config import SDNIDSConfig, load_config
from sdn_ids.common.logging import configure_logging
from sdn_ids.common.model_io import ModelBundle, load_model_bundle
from sdn_ids.inference.routes import register_routes
from sdn_ids.inference.ryu_client import RyuRestClient
from sdn_ids.inference.security import (
    TokenBucketRateLimiter,
    validate_bind_and_auth_policy,
)


def create_app(
    config: Optional[SDNIDSConfig] = None,
    model_bundle: Optional[ModelBundle] = None,
    ryu_client: Optional[RyuRestClient] = None,
    load_model: bool = False,
    auth_clock_fn: Optional[Callable[[], float]] = None,
    rate_limit_clock_fn: Optional[Callable[[], float]] = None,
) -> Any:
    """Create and configure the Flask inference application with security enforcement."""
    cfg = load_config() if config is None else config
    validate_bind_and_auth_policy(cfg.inference.host, cfg.security)

    from flask import Flask, jsonify, request

    logger = configure_logging(
        level=cfg.logging.level,
        fmt=cfg.logging.format,
        logger_name="sdn_ids.inference",
    )

    bundle = model_bundle
    if bundle is None and load_model:
        bundle = load_model_bundle(cfg.inference.model_manifest_path)

    client = ryu_client
    if client is None:
        client = RyuRestClient(
            rest_api_url=cfg.inference.ryu_rest_api,
            timeout_sec=cfg.inference.ryu_request_timeout_sec,
            drop_priority=cfg.inference.drop_priority,
            drop_hard_timeout_sec=cfg.inference.drop_hard_timeout_sec,
            logger=logger,
        )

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

    state = {
        "config": cfg,
        "model_bundle": bundle,
        "ryu_client": client,
        "auth_verifier": auth_verifier,
        "rate_limiter": rate_limiter,
    }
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
    )
    app.sdn_ids_state = state
    return app


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sdn-ids-ai",
        description="Launch SDN-IDS LightGBM inference service",
    )
    parser.add_argument(
        "--config",
        dest="config_path",
        default=None,
        help="Path to JSON config file (overrides config/default.json)",
    )
    args = parser.parse_args(argv)

    cfg = load_config(config_path=args.config_path)
    app = create_app(config=cfg, load_model=True)
    app.run(host=cfg.inference.host, port=cfg.inference.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
