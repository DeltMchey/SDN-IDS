"""Unit tests for Phase A configuration model and structured redacting logger."""

from __future__ import annotations

import io
import json
import sys

import pytest

from sdn_ids.common.config import (
    ENV_CONFIG_PATH,
    SDNIDSConfig,
    default_config_path,
    load_config,
)
from sdn_ids.common.logging import (
    REDACTED_VALUE,
    SensitiveRedactionFilter,
    configure_logging,
)


def test_default_json_loads_without_ryu_or_flask():
    assert default_config_path().is_file()
    cfg = load_config(environ={})
    assert isinstance(cfg, SDNIDSConfig)
    assert cfg.controller.ofp_listen_port == 6653
    assert cfg.controller.max_scan_tracker_entries == 4096
    assert cfg.controller.max_flow_history_entries == 10000
    assert cfg.inference.port == 5000
    assert cfg.inference.threshold_suspect == pytest.approx(0.50)
    assert cfg.inference.threshold_block == pytest.approx(0.85)
    assert cfg.logging.level == "INFO"
    assert cfg.logging.format == "json"
    assert "os_ken" not in sys.modules
    assert "ryu" not in sys.modules
    assert "flask" not in sys.modules


def test_deprecated_v02_wsapi_and_ryu_rest_keys_are_ignored_gracefully(tmp_path):
    legacy_file = tmp_path / "legacy_v02.json"
    legacy_file.write_text(
        json.dumps(
            {
                "controller": {"wsapi_host": "127.0.0.1", "wsapi_port": 8080},
                "inference": {
                    "ryu_rest_api": "http://127.0.0.1:8080/stats/flowentry/add",
                    "ryu_request_timeout_sec": 2.0,
                    "threshold_suspect": 0.45,
                    "threshold_block": 0.80,
                },
            }
        ),
        encoding="utf-8",
    )
    cfg = load_config(
        config_path=legacy_file,
        environ={
            "SDN_IDS_RYU_REST_URL": "http://controller:8080/stats/flowentry/add",
            "SDN_IDS_WSAPI_PORT": "8080",
            "SDN_IDS_CONTROLLER__WSAPI_HOST": "0.0.0.0",
            "SDN_IDS_INFERENCE__RYU_REST_API": "http://127.0.0.1:8080",
        },
    )
    assert cfg.inference.threshold_suspect == pytest.approx(0.45)
    assert cfg.inference.threshold_block == pytest.approx(0.80)


def test_config_precedence_file_and_env_overrides(tmp_path):
    custom_file = tmp_path / "custom.json"
    custom_file.write_text(
        json.dumps(
            {
                "controller": {
                    "ai_engine_url": "http://10.0.0.10:5000/detect",
                    "scan_port_threshold": 50,
                    "enable_fragment_gating": False,
                },
                "logging": {"level": "DEBUG", "format": "text"},
            }
        ),
        encoding="utf-8",
    )

    env = {
        ENV_CONFIG_PATH: str(custom_file),
        "SDN_IDS_AI_ENGINE_URL": "http://10.0.0.20:5000/detect",
        "SDN_IDS_CONTROLLER__SCAN_PORT_THRESHOLD": "75",
        "SDN_IDS_CONTROLLER__ENABLE_FRAGMENT_GATING": "true",
        "SDN_IDS_LOGGING__LEVEL": "warning",
        "SDN_IDS_LOGGING__FORMAT": "json",
    }
    cfg = load_config(environ=env)
    assert cfg.controller.ai_engine_url == "http://10.0.0.20:5000/detect"
    assert cfg.controller.scan_port_threshold == 75
    assert cfg.controller.enable_fragment_gating is True
    assert cfg.logging.level == "WARNING"
    assert cfg.logging.format == "json"


@pytest.mark.parametrize(
    "env_overrides",
    [
        {"SDN_IDS_CONTROLLER__OFP_LISTEN_PORT": "0"},
        {"SDN_IDS_INFERENCE__THRESHOLD_SUSPECT": "0.0"},
        {"SDN_IDS_INFERENCE__THRESHOLD_BLOCK": "1.0"},
        {
            "SDN_IDS_INFERENCE__THRESHOLD_SUSPECT": "0.90",
            "SDN_IDS_INFERENCE__THRESHOLD_BLOCK": "0.85",
        },
        {"SDN_IDS_CONTROLLER__AI_REQUEST_TIMEOUT_SEC": "-1.0"},
        {"SDN_IDS_CONTROLLER__AI_ENGINE_URL": "ftp://127.0.0.1/detect"},
        {"SDN_IDS_CONTROLLER__MAX_SCAN_TRACKER_ENTRIES": "0"},
        {"SDN_IDS_CONTROLLER__TRAFFIC_LABEL": "2"},
        {"SDN_IDS_INFERENCE__PORT": "65536"},
        {"SDN_IDS_SECURITY__AUTH_MODE": "invalid"},
        {"SDN_IDS_SECURITY__MAX_CONTENT_LENGTH": "0"},
        {"SDN_IDS_LOGGING__LEVEL": "VERBOSE"},
        {"SDN_IDS_LOGGING__FORMAT": "xml"},
        {"SDN_IDS_CONTROLLER__ENABLE_FRAGMENT_GATING": "maybe"},
        {"SDN_IDS_UNKNOWN__FOO": "1"},
    ],
)
def test_invalid_config_fails_fast(env_overrides):
    with pytest.raises(ValueError):
        load_config(environ=env_overrides)


def test_json_logging_and_sensitive_redaction():
    buf = io.StringIO()
    logger = configure_logging(
        level="INFO",
        fmt="json",
        logger_name="sdn_ids.test.json",
        stream=buf,
    )
    logger.info(
        "auth failed secret=super_secret_123 token=tok_456 "
        "X-SDN-IDS-Sig: sig_789 authorization=BearerXYZ",
        extra={
            "hmac_secret": "raw-hmac-key",
            "x-sdn-ids-sig": "deadbeef",
            "signature": "sig-value",
            "headers": {"Authorization": "Bearer secret-jwt", "X-Other": "ok"},
            "dpid": 7,
        },
    )
    raw = buf.getvalue().strip()
    parsed = json.loads(raw)

    assert parsed["level"] == "INFO"
    assert parsed["logger"] == "sdn_ids.test.json"
    assert "timestamp" in parsed
    assert parsed["dpid"] == 7

    # No secret leaks anywhere in serialized output
    for leaked in ("super_secret_123", "tok_456", "sig_789", "BearerXYZ", "raw-hmac-key", "deadbeef", "sig-value", "secret-jwt"):
        assert leaked not in raw

    assert parsed["hmac_secret"] == REDACTED_VALUE
    assert parsed["x-sdn-ids-sig"] == REDACTED_VALUE
    assert parsed["signature"] == REDACTED_VALUE
    assert parsed["headers"]["Authorization"] == REDACTED_VALUE
    assert parsed["headers"]["X-Other"] == "ok"


def test_text_logging_and_filter_direct():
    buf = io.StringIO()
    logger = configure_logging(
        level="DEBUG",
        fmt="text",
        logger_name="sdn_ids.test.text",
        stream=buf,
    )
    assert any(
        isinstance(f, SensitiveRedactionFilter)
        for f in logger.handlers[0].filters
    )
    logger.debug("Using token=%s", "my_secret_token")
    output = buf.getvalue()
    assert "DEBUG" in output
    assert "my_secret_token" not in output
    assert REDACTED_VALUE in output


def test_bearer_basic_and_exception_traceback_redaction():
    json_buf = io.StringIO()
    json_logger = configure_logging(
        level="ERROR", fmt="json", logger_name="sdn_ids.test.exc_json", stream=json_buf
    )
    text_buf = io.StringIO()
    text_logger = configure_logging(
        level="ERROR", fmt="text", logger_name="sdn_ids.test.exc_text", stream=text_buf
    )

    try:
        raise RuntimeError(
            "upstream failed Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig "
            "and Basic dXNlcjpwYXNz secret=top_secret_xyz"
        )
    except RuntimeError:
        json_logger.exception("request error with Bearer my_jwt_123 and Basic abc_456")
        text_logger.exception("request error with Bearer my_jwt_123 and Basic abc_456")

    json_out = json_buf.getvalue()
    text_out = text_buf.getvalue()
    for leaked in (
        "eyJhbGciOiJIUzI1NiJ9.payload.sig",
        "dXNlcjpwYXNz",
        "top_secret_xyz",
        "my_jwt_123",
        "abc_456",
    ):
        assert leaked not in json_out
        assert leaked not in text_out

    parsed = json.loads(json_out.strip())
    assert "exception" in parsed
    assert REDACTED_VALUE in parsed["exception"]
    assert REDACTED_VALUE in text_out
