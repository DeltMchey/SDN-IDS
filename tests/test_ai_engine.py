import importlib
import sys
import types

import pytest


EXPECTED_COLUMNS = [
    "Flow Duration",
    "Tot Fwd Pkts",
    "TotLen Fwd Pkts",
    "Flow Byts/s",
    "Flow Pkts/s",
    "Pkt Len Mean",
]


@pytest.fixture
def ai_env(monkeypatch):
    def _make_module(name):
        mod = types.ModuleType(name)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    flask_mod = _make_module("flask")
    joblib_mod = _make_module("joblib")
    requests_mod = _make_module("requests")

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

    def fake_jsonify(payload):
        return payload

    flask_mod.Flask = FakeFlask
    flask_mod.request = request_ns
    flask_mod.jsonify = fake_jsonify

    fake_model = types.SimpleNamespace(predict=lambda rows: [1])

    def fake_joblib_load(path):
        if "expected_columns" in path:
            return list(EXPECTED_COLUMNS)
        return fake_model

    joblib_mod.load = fake_joblib_load

    ryu_calls = []

    def fake_post(url, json=None, timeout=None):
        ryu_calls.append({"url": url, "json": json, "timeout": timeout})
        return types.SimpleNamespace(status_code=200)

    requests_mod.post = fake_post

    monkeypatch.delitem(sys.modules, "ai_engine", raising=False)
    ai_mod = importlib.import_module("ai_engine")

    try:
        yield types.SimpleNamespace(
            module=ai_mod,
            request=request_ns,
            model=fake_model,
            ryu_calls=ryu_calls,
            requests=requests_mod,
        )
    finally:
        sys.modules.pop("ai_engine", None)


def _call_detect(ai_mod):
    result = ai_mod.detect_and_intercept()
    if isinstance(result, tuple):
        return result[0], result[1]
    return result, 200


def test_ai_engine_stubs_do_not_leak_outside_fixture():
    assert "flask" not in sys.modules
    assert "joblib" not in sys.modules
    assert "ai_engine" not in sys.modules


def test_detect_posts_narrow_icmp_drop_on_attack_prediction(ai_env):
    ai_env.model.predict = lambda rows: [1]
    ai_env.request.json = {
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

    body, status = _call_detect(ai_env.module)
    assert status == 200
    assert body == {"status": "success", "prediction": 1}
    assert len(ai_env.ryu_calls) == 1
    posted = ai_env.ryu_calls[0]["json"]
    assert posted == {
        "dpid": 1,
        "table_id": 0,
        "priority": 40000,
        "hard_timeout": 60,
        "match": {
            "eth_type": 0x0800,
            "ipv4_src": "10.0.0.1",
            "ipv4_dst": "10.0.0.2",
            "ip_proto": 1,
            "icmpv4_type": 8,
            "icmpv4_code": 0,
        },
        "actions": [],
    }


def test_detect_skips_ryu_rest_when_build_narrow_drop_match_returns_none(ai_env):
    ai_env.model.predict = lambda rows: [1]
    for broad_match in (
        {"ipv4_src": "10.0.0.1"},
        {"eth_src": "00:11:22:33:44:55"},
        {"eth_type": 0x0800, "ipv4_src": "10.0.0.1", "ipv4_dst": "10.0.0.2", "ip_proto": 1},
    ):
        ai_env.request.json = {
            "dpid": 1,
            "features": {col: 100 for col in EXPECTED_COLUMNS},
            "match": broad_match,
        }
        body, status = _call_detect(ai_env.module)
        assert status == 200
        assert body == {"status": "success", "prediction": 1}
    assert ai_env.ryu_calls == []


def test_detect_benign_prediction_does_not_call_ryu(ai_env):
    ai_env.model.predict = lambda rows: [0]
    ai_env.request.json = {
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
    }

    body, status = _call_detect(ai_env.module)
    assert status == 200
    assert body == {"status": "success", "prediction": 0}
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
    ai_env.request.json = bad_payload
    body, status = _call_detect(ai_env.module)
    assert status == 400
    assert body["status"] == "error"
    assert ai_env.ryu_calls == []


def test_detect_handles_flask_get_json_silent_returning_none(ai_env, monkeypatch):
    monkeypatch.setattr(ai_env.request, "get_json", lambda silent=False: None, raising=False)
    body, status = _call_detect(ai_env.module)
    assert status == 400
    assert body["status"] == "error"
    assert ai_env.ryu_calls == []
