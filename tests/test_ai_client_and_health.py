"""Unit tests for AIEngineClient backpressure/circuit-breaker and inference health endpoints."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import types

import pytest

from sdn_ids import __version__
from sdn_ids.common.config import load_config
from sdn_ids.common.constants import FEATURE_COLUMNS
from sdn_ids.common.logging import configure_logging
from sdn_ids.common.model_io import ModelBundle
from sdn_ids.controller.ai_client import AIEngineClient
from sdn_ids.inference.app import create_app
from sdn_ids.inference.ryu_client import RyuRestClient


def test_ai_client_queue_full_drops_and_warns():
    log_buf = io.StringIO()
    logger = configure_logging(
        level="INFO", fmt="json", logger_name="sdn_ids.test.ai_queue", stream=log_buf
    )
    clock = [100.0]
    client = AIEngineClient(
        url="http://127.0.0.1:5000/detect",
        post_fn=lambda *a, **k: types.SimpleNamespace(status_code=200, json=lambda: {"prediction": 0}),
        queue_max=2,
        queue_warn_interval_sec=5.0,
        clock_fn=lambda: clock[0],
        sleep_fn=lambda s: None,
        logger=logger,
    )

    assert client.submit({"dpid": 1}) is True
    assert client.submit({"dpid": 2}) is True
    assert client.submit({"dpid": 3}) is False
    assert client.dropped_count == 1

    # Immediate second drop is rate-limited (no duplicate warning within 5s)
    assert client.submit({"dpid": 4}) is False
    assert client.dropped_count == 2

    lines = [json.loads(line) for line in log_buf.getvalue().splitlines() if line.strip()]
    warn_events = [row for row in lines if row.get("event") == "ai_queue_full"]
    assert len(warn_events) == 1
    assert warn_events[0]["level"] == "WARNING"

    # Drain queue via process_one
    assert client.process_one() is True
    assert client.process_one() is True
    assert client.process_one() is False


def test_ai_client_transient_retry_and_4xx_no_retry():
    sleeps = []
    calls = []

    def flaky_post(url, json=None, timeout=None):
        calls.append((url, timeout))
        if len(calls) == 1:
            raise TimeoutError("transient timeout")
        return types.SimpleNamespace(
            status_code=200, json=lambda: {"status": "success", "prediction": 1}
        )

    client = AIEngineClient(
        url="http://127.0.0.1:5000/detect",
        post_fn=flaky_post,
        timeout_sec=1.0,
        retry_backoff_sec=0.1,
        sleep_fn=lambda s: sleeps.append(s),
    )

    received = []
    res = client.process_payload({"dpid": 1}, on_result=lambda r: received.append(r))
    assert res == {"status": "success", "prediction": 1}
    assert len(calls) == 2
    assert sleeps == [0.1]
    assert received == [{"status": "success", "prediction": 1}]
    assert client.consecutive_failures == 0

    # 4xx must NOT retry
    calls_4xx = []
    client_4xx = AIEngineClient(
        url="http://127.0.0.1:5000/detect",
        post_fn=lambda *a, **k: (
            calls_4xx.append(1) or types.SimpleNamespace(status_code=400, json=lambda: {})
        ),
        sleep_fn=lambda s: sleeps.append(s),
    )
    assert client_4xx.process_payload({"dpid": 1}) is None
    assert len(calls_4xx) == 1
    assert client_4xx.consecutive_failures == 1


def test_ai_client_circuit_breaker_degrades_skips_and_recovers():
    log_buf = io.StringIO()
    logger = configure_logging(
        level="INFO", fmt="json", logger_name="sdn_ids.test.ai_cb", stream=log_buf
    )
    clock = [100.0]
    mode = ["fail"]
    http_calls = []

    def post_fn(url, json=None, timeout=None):
        http_calls.append(clock[0])
        if mode[0] == "fail":
            raise ConnectionError("connection refused")
        return types.SimpleNamespace(
            status_code=200, json=lambda: {"status": "success", "prediction": 0}
        )

    client = AIEngineClient(
        url="http://127.0.0.1:5000/detect",
        post_fn=post_fn,
        cb_fail_threshold=5,
        cb_cooldown_sec=15.0,
        fail_policy="fail_open",
        clock_fn=lambda: clock[0],
        sleep_fn=lambda s: None,
        logger=logger,
    )

    for _ in range(5):
        assert client.process_payload({"dpid": 1}) is None
    assert client.degraded is True
    assert client.consecutive_failures == 5

    # During cooldown (< 15s), requests are skipped without calling HTTP
    calls_before_cooldown = len(http_calls)
    clock[0] = 110.0
    assert client.submit({"dpid": 1}) is False
    assert client.process_payload({"dpid": 1}) is None
    assert len(http_calls) == calls_before_cooldown

    # After cooldown (>= 15s), half-open probe succeeds and recovers
    clock[0] = 115.0
    mode[0] = "ok"
    res = client.process_payload({"dpid": 1})
    assert res == {"status": "success", "prediction": 0}
    assert client.degraded is False
    assert client.consecutive_failures == 0

    events = [json.loads(line).get("event") for line in log_buf.getvalue().splitlines() if line.strip()]
    assert "ai_engine_degraded" in events
    assert "ai_engine_recovered" in events


@pytest.fixture
def flask_stub_env(monkeypatch):
    """Provide a minimal Flask stub when Flask is not installed, with zero sys.modules leak."""
    flask_mod = types.ModuleType("flask")
    monkeypatch.setitem(sys.modules, "flask", flask_mod)

    class FakeFlask:
        def __init__(self, import_name):
            self.import_name = import_name
            self.routes = {}

        def route(self, rule, **options):
            def decorator(fn):
                self.routes[rule] = fn
                return fn
            return decorator

    request_ns = types.SimpleNamespace(json=None)
    flask_mod.Flask = FakeFlask
    flask_mod.request = request_ns
    flask_mod.jsonify = lambda payload: payload

    yield types.SimpleNamespace(request=request_ns)


def test_inference_routes_healthz_readyz_and_detect(flask_stub_env):
    ryu_posts = []
    ryu_client = RyuRestClient(
        rest_api_url="http://127.0.0.1:8080/stats/flowentry/add",
        post_fn=lambda url, json=None, timeout=None: (
            ryu_posts.append(json) or types.SimpleNamespace(status_code=200)
        ),
    )

    # 1) Without model bundle -> /healthz=200, /readyz=503, /detect=503
    app_unready = create_app(
        config=load_config(environ={"SDN_IDS_SECURITY__AUTH_MODE": "disabled"}),
        model_bundle=None,
        ryu_client=ryu_client,
    )
    h_body, h_status = app_unready.routes["/healthz"]()
    assert h_status == 200
    assert h_body == {"status": "ok", "version": __version__}

    r_body, r_status = app_unready.routes["/readyz"]()
    assert r_status == 503
    assert r_body["status"] == "not_ready"

    d_body, d_status = app_unready.routes["/detect"]()
    assert d_status == 503

    # 2) With verified ModelBundle -> /readyz=200, /detect=200 + narrow Ryu drop
    fake_bundle = ModelBundle(
        booster=types.SimpleNamespace(predict=lambda rows: [0.95]),
        manifest={"model_format": "lightgbm_text"},
        feature_columns=FEATURE_COLUMNS,
        decision_threshold=0.5,
        model_sha256="a" * 64,
        manifest_path=Path("artifacts/model_manifest.json"),
    )
    app_ready = create_app(
        config=load_config(environ={"SDN_IDS_SECURITY__AUTH_MODE": "disabled"}),
        model_bundle=fake_bundle,
        ryu_client=ryu_client,
    )
    r2_body, r2_status = app_ready.routes["/readyz"]()
    assert r2_status == 200
    assert r2_body == {
        "status": "ready",
        "model_sha256": "a" * 64,
        "feature_count": 6,
    }

    flask_stub_env.request.json = {
        "dpid": 1,
        "features": {col: 100.0 for col in FEATURE_COLUMNS},
        "match": {
            "eth_type": 0x0800,
            "ipv4_src": "10.0.0.1",
            "ipv4_dst": "10.0.0.2",
            "ip_proto": 1,
            "icmpv4_type": 8,
            "icmpv4_code": 0,
        },
    }
    d2_body, d2_status = app_ready.routes["/detect"]()
    assert d2_status == 200
    assert d2_body == {"status": "success", "prediction": 1}
    assert len(ryu_posts) == 1
    assert ryu_posts[0]["match"]["icmpv4_type"] == 8

    # Malformed request -> 400
    flask_stub_env.request.json = ["bad"]
    d3_body, d3_status = app_ready.routes["/detect"]()
    assert d3_status == 400
    assert d3_body["status"] == "error"


def test_ai_client_hmac_mode_fails_fast_without_secret():
    with pytest.raises(ValueError, match="hmac_secret"):
        AIEngineClient(
            url="http://127.0.0.1:5000/detect",
            post_fn=lambda *a, **k: None,
            auth_mode="hmac",
            hmac_secret="",
        )


def test_flask_stub_does_not_leak_outside_fixture():
    assert "flask" not in sys.modules
