"""Unit tests for the safe ``ai_engine`` thin shim and ``sdn_ids.inference`` contract."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys
import types

import pytest

from sdn_ids.common.config import load_config
from sdn_ids.common.constants import FEATURE_COLUMNS
from sdn_ids.common.model_io import ModelBundle
from sdn_ids.inference.ryu_client import RyuRestClient


EXPECTED_COLUMNS = list(FEATURE_COLUMNS)


@pytest.fixture
def ai_env(monkeypatch):
    flask_mod = types.ModuleType("flask")
    monkeypatch.setitem(sys.modules, "flask", flask_mod)

    class FakeFlask:
        def __init__(self, import_name):
            self.import_name = import_name
            self.config = {}
            self.routes = {}

        def route(self, rule, **options):
            def decorator(fn):
                self.routes[rule] = fn
                return fn
            return decorator

    request_ns = types.SimpleNamespace(
        headers={},
        data=b"",
        json=None,
        method="POST",
        path="/detect",
        content_length=None,
    )
    flask_mod.Flask = FakeFlask
    flask_mod.request = request_ns
    flask_mod.jsonify = lambda payload: payload

    fake_booster = types.SimpleNamespace(predict=lambda rows: [0.95])
    fake_bundle = ModelBundle(
        booster=fake_booster,
        manifest={"model_format": "lightgbm_text"},
        feature_columns=FEATURE_COLUMNS,
        decision_threshold=0.5,
        model_sha256="c" * 64,
        manifest_path=Path("artifacts/model/model_manifest.json"),
    )

    ryu_calls = []

    def fake_post(url, json=None, timeout=None):
        ryu_calls.append({"url": url, "json": json, "timeout": timeout})
        return types.SimpleNamespace(status_code=200)

    ryu_client = RyuRestClient(post_fn=fake_post)

    monkeypatch.delitem(sys.modules, "ai_engine", raising=False)
    ai_mod = importlib.import_module("ai_engine")

    cfg = load_config(environ={"SDN_IDS_SECURITY__AUTH_MODE": "disabled"})
    app = ai_mod.create_app(
        config=cfg,
        model_bundle=fake_bundle,
    )
    assert app.sdn_ids_state["ryu_client"] is None

    try:
        yield types.SimpleNamespace(
            module=ai_mod,
            app=app,
            cfg=cfg,
            bundle=fake_bundle,
            request=request_ns,
            booster=fake_booster,
            ryu_calls=ryu_calls,
            legacy_ryu_client=ryu_client,
        )
    finally:
        sys.modules.pop("ai_engine", None)


def _call_detect(ai_env, payload):
    ai_env.request.json = payload
    ai_env.request.data = (
        json.dumps(payload).encode("utf-8") if payload is not None else b""
    )
    return ai_env.app.routes["/detect"]()


def test_ai_engine_stubs_do_not_leak_outside_fixture():
    assert "flask" not in sys.modules
    assert "joblib" not in sys.modules
    assert "ai_engine" not in sys.modules


def test_ai_engine_shim_enforces_hmac_fail_fast(ai_env):
    with pytest.raises(ValueError, match="hmac_secret"):
        ai_env.module.create_app(config=load_config(environ={}))


def test_detect_v2_returns_malicious_suspect_and_benign_without_calling_ryu_rest(ai_env):
    icmp_match = {
        "eth_type": 0x0800,
        "ipv4_src": "10.0.0.1",
        "ipv4_dst": "10.0.0.2",
        "ip_proto": 1,
        "icmpv4_type": 8,
        "icmpv4_code": 0,
    }

    # 1) prob >= threshold_block (0.85) -> malicious / drop / narrow_match, zero :8080 calls
    ai_env.booster.predict = lambda rows: [0.95]
    body, status = _call_detect(
        ai_env,
        {
            "dpid": 1,
            "features": {col: 100 for col in EXPECTED_COLUMNS},
            "match": icmp_match,
        },
    )
    assert status == 200
    assert body == {
        "status": "success",
        "schema_version": "2.0",
        "prediction": 1,
        "probability": pytest.approx(0.95),
        "decision_band": "malicious",
        "recommended_action": "drop",
        "narrow_match": icmp_match,
        "drift_alert": False,
    }
    assert ai_env.ryu_calls == []

    # 2) threshold_suspect (0.50) <= prob < threshold_block (0.85) -> suspect / rate_limit
    ai_env.booster.predict = lambda rows: [0.65]
    body_sus, status_sus = _call_detect(
        ai_env,
        {
            "dpid": 1,
            "features": {col: 50 for col in EXPECTED_COLUMNS},
            "match": icmp_match,
        },
    )
    assert status_sus == 200
    assert body_sus == {
        "status": "success",
        "schema_version": "2.0",
        "prediction": 1,
        "probability": pytest.approx(0.65),
        "decision_band": "suspect",
        "recommended_action": "rate_limit",
        "narrow_match": icmp_match,
        "drift_alert": False,
    }
    assert ai_env.ryu_calls == []


def test_detect_v2_downgrades_to_allow_when_narrow_match_rejected(ai_env):
    ai_env.booster.predict = lambda rows: [0.95]
    for broad_match in (
        {"ipv4_src": "10.0.0.1"},
        {"eth_src": "00:11:22:33:44:55"},
        {"eth_type": 0x0800, "ipv4_src": "10.0.0.1", "ipv4_dst": "10.0.0.2", "ip_proto": 1},
    ):
        body, status = _call_detect(
            ai_env,
            {
                "dpid": 1,
                "features": {col: 100 for col in EXPECTED_COLUMNS},
                "match": broad_match,
            },
        )
        assert status == 200
        assert body == {
            "status": "success",
            "schema_version": "2.0",
            "prediction": 1,
            "probability": pytest.approx(0.95),
            "decision_band": "malicious",
            "recommended_action": "allow",
            "narrow_match": None,
            "drift_alert": False,
        }
    assert ai_env.ryu_calls == []


def test_detect_explicit_deprecated_ryu_client_compat(ai_env):
    legacy_app = ai_env.module.create_app(
        config=ai_env.cfg,
        model_bundle=ai_env.bundle,
        ryu_client=ai_env.legacy_ryu_client,
    )
    ai_env.booster.predict = lambda rows: [0.95]
    payload = {
        "dpid": 1,
        "features": {col: 100 for col in EXPECTED_COLUMNS},
        "match": {
            "eth_type": 0x0800,
            "ipv4_src": "10.0.0.1",
            "ipv4_dst": "10.0.0.2",
            "ip_proto": 1,
            "icmpv4_type": 8,
            "icmpv4_code": 0,
        },
    }
    ai_env.request.json = payload
    ai_env.request.data = json.dumps(payload).encode("utf-8")
    body, status = legacy_app.routes["/detect"]()
    assert status == 200
    assert body["recommended_action"] == "drop"
    assert len(ai_env.ryu_calls) == 1
    assert ai_env.ryu_calls[0]["json"]["priority"] == 40000


def test_detect_benign_prediction_returns_v2_allow(ai_env):
    ai_env.booster.predict = lambda rows: [0.1]
    body, status = _call_detect(
        ai_env,
        {
            "dpid": 1,
            "features": {col: 1 for col in EXPECTED_COLUMNS},
            "match": {
                "eth_type": 0x0800,
                "ipv4_src": "10.0.0.2",
                "ipv4_dst": "10.0.0.1",
                "ip_proto": 1,
                "icmpv4_type": 0,
                "icmpv4_code": 0,
            },
        },
    )
    assert status == 200
    assert body == {
        "status": "success",
        "schema_version": "2.0",
        "prediction": 0,
        "probability": pytest.approx(0.1),
        "decision_band": "benign",
        "recommended_action": "allow",
        "narrow_match": None,
        "drift_alert": False,
    }
    assert ai_env.ryu_calls == []


@pytest.mark.parametrize(
    "bad_payload",
    [
        None,
        ["not", "an", "object"],
        "raw-non-json",
        {"dpid": 1, "features": {col: 1 for col in EXPECTED_COLUMNS}, "match": None},
        {"dpid": 1, "features": {col: 1 for col in EXPECTED_COLUMNS}, "match": ["bad"]},
        {"dpid": 1, "features": None, "match": {}},
        {"dpid": 1, "features": ["bad"], "match": {}},
    ],
)
def test_detect_rejects_malformed_or_null_inputs_with_400(ai_env, bad_payload):
    body, status = _call_detect(ai_env, bad_payload)
    assert status == 400
    assert body["status"] == "error"
    assert ai_env.ryu_calls == []


@pytest.mark.parametrize(
    ("raw_url", "expected_url"),
    [
        ("http://127.0.0.1:8080", "http://127.0.0.1:8080/stats/flowentry/add"),
        ("http://127.0.0.1:8080/", "http://127.0.0.1:8080/stats/flowentry/add"),
        (
            "http://127.0.0.1:8080/stats/flowentry/add",
            "http://127.0.0.1:8080/stats/flowentry/add",
        ),
        (
            "http://127.0.0.1:8080/stats/flowentry/add/",
            "http://127.0.0.1:8080/stats/flowentry/add",
        ),
        ("http://ryu-controller:8080", "http://ryu-controller:8080/stats/flowentry/add"),
    ],
)
def test_ryu_rest_client_normalizes_base_and_full_urls(raw_url, expected_url):
    posted_urls = []

    def fake_post(url, json=None, timeout=None):
        posted_urls.append(url)
        return types.SimpleNamespace(status_code=200)

    client = RyuRestClient(rest_api_url=raw_url, post_fn=fake_post)
    assert client.rest_api_url == expected_url

    ok = client.install_narrow_drop(
        1,
        {
            "eth_type": 0x0800,
            "ipv4_src": "10.0.0.1",
            "ipv4_dst": "10.0.0.2",
            "ip_proto": 1,
            "icmpv4_type": 8,
            "icmpv4_code": 0,
        },
    )
    assert ok is True
    assert posted_urls == [expected_url]
