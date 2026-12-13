"""Security hardening tests for Phase D (auth/schema/rate-limit/body-size/bind-guard) and Phase C (ldos_sim)."""

from __future__ import annotations

from collections.abc import Mapping
import io
import json
from pathlib import Path
import sys
import threading
import types

import pytest

from sdn_ids.common.auth import (
    HEADER_NONCE,
    HEADER_SIGNATURE,
    HEADER_TIMESTAMP,
    HMACSigner,
    HMACVerifier,
)
from sdn_ids.common.config import load_config
from sdn_ids.common.constants import FEATURE_COLUMNS
from sdn_ids.common.logging import REDACTED_VALUE, configure_logging
from sdn_ids.common.model_io import ModelBundle
from sdn_ids.controller.ai_client import AIEngineClient
from sdn_ids.inference.app import create_app
from sdn_ids.inference.ryu_client import RyuRestClient
from sdn_ids.inference.schema import validate_detect_payload
from sdn_ids.inference.security import TokenBucketRateLimiter
from sdn_ids.tools.ldos_sim import run_ldos_simulation, validate_lab_target


def _valid_payload():
    return {
        "dpid": 1,
        "features": {col: 10.0 for col in FEATURE_COLUMNS},
        "match": {
            "eth_type": 0x0800,
            "ipv4_src": "10.0.0.1",
            "ipv4_dst": "10.0.0.2",
            "eth_src": "00:11:22:33:44:55",
            "ip_proto": 1,
            "icmpv4_type": 8,
            "icmpv4_code": 0,
        },
    }


def _fake_bundle():
    return ModelBundle(
        booster=types.SimpleNamespace(predict=lambda rows: [0.9]),
        manifest={"model_format": "lightgbm_text"},
        feature_columns=FEATURE_COLUMNS,
        decision_threshold=0.5,
        model_sha256="b" * 64,
        manifest_path=Path("artifacts/model_manifest.json"),
    )


@pytest.fixture
def flask_sec_env(monkeypatch):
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

    req = types.SimpleNamespace(
        headers={},
        data=b"",
        json=None,
        method="POST",
        path="/detect",
        content_length=None,
    )
    flask_mod.Flask = FakeFlask
    flask_mod.request = req
    flask_mod.jsonify = lambda payload: payload

    yield types.SimpleNamespace(request=req)


def test_hmac_e2e_client_to_inference_and_replay_and_skew(flask_sec_env):
    secret = "test-super-secret-hmac-key-012345"
    clock = [1700000000.0]

    cfg = load_config(
        environ={
            "SDN_IDS_SECURITY__AUTH_MODE": "hmac",
            "SDN_IDS_SECURITY__HMAC_SECRET": secret,
            "SDN_IDS_SECURITY__TIMESTAMP_SKEW_SEC": "30",
        }
    )
    ryu_calls = []
    ryu_client = RyuRestClient(
        post_fn=lambda url, json=None, timeout=None: (
            ryu_calls.append(json) or types.SimpleNamespace(status_code=200)
        )
    )
    app = create_app(
        config=cfg,
        model_bundle=_fake_bundle(),
        ryu_client=ryu_client,
        auth_clock_fn=lambda: clock[0],
    )

    # End-to-end AIEngineClient -> HMACSigner -> /detect route
    captured_headers = []
    captured_bodies = []

    def dispatch_to_route(url, data=None, headers=None, timeout=None):
        captured_headers.append(dict(headers or {}))
        captured_bodies.append(data)
        flask_sec_env.request.headers = dict(headers or {})
        flask_sec_env.request.data = data
        flask_sec_env.request.method = "POST"
        flask_sec_env.request.path = "/detect"
        body, status = app.routes["/detect"]()
        return types.SimpleNamespace(status_code=status, json=lambda: body)

    signer = HMACSigner(secret, clock_fn=lambda: clock[0])
    client = AIEngineClient(
        url="http://127.0.0.1:5000/detect",
        post_fn=dispatch_to_route,
        auth_mode="hmac",
        signer=signer,
    )

    res = client.process_payload(_valid_payload())
    assert res is not None
    assert res["status"] == "success"
    assert res["schema_version"] == "2.0"
    assert res["prediction"] == 1
    assert res["decision_band"] == "malicious"
    assert res["recommended_action"] == "drop"
    assert res["narrow_match"]["icmpv4_type"] == 8
    assert len(ryu_calls) == 1

    # Replay same signed request (same nonce) -> 401
    flask_sec_env.request.headers = captured_headers[0]
    flask_sec_env.request.data = captured_bodies[0]
    body, status = app.routes["/detect"]()
    assert status == 401
    assert secret not in json.dumps(body)

    # Missing auth headers -> 401
    flask_sec_env.request.headers = {}
    flask_sec_env.request.data = captured_bodies[0]
    _, status = app.routes["/detect"]()
    assert status == 401

    # Wrong signature -> 401
    bad_headers = dict(captured_headers[0])
    bad_headers[HEADER_NONCE] = "deadbeef" * 4
    bad_headers[HEADER_SIGNATURE] = "0" * 64
    flask_sec_env.request.headers = bad_headers
    _, status = app.routes["/detect"]()
    assert status == 401

    # Expired timestamp (> 30s skew) -> 401
    old_signer = HMACSigner(secret, clock_fn=lambda: clock[0] - 60.0)
    expired_headers = old_signer.sign_request("POST", "/detect", captured_bodies[0])
    flask_sec_env.request.headers = expired_headers
    _, status = app.routes["/detect"]()
    assert status == 401


def test_mtls_mode_allows_valid_and_rejects_invalid(flask_sec_env):
    cfg = load_config(
        environ={
            "SDN_IDS_SECURITY__AUTH_MODE": "mtls",
        }
    )
    app = create_app(
        config=cfg,
        model_bundle=_fake_bundle(),
        ryu_client=RyuRestClient(post_fn=lambda *a, **k: types.SimpleNamespace(status_code=200)),
    )
    raw = json.dumps(_valid_payload()).encode("utf-8")
    flask_sec_env.request.data = raw

    # Missing mTLS header -> 401
    flask_sec_env.request.headers = {}
    _, status = app.routes["/detect"]()
    assert status == 401

    # Wrong mTLS header -> 401
    flask_sec_env.request.headers = {"X-Client-Cert-Verify": "FAILED"}
    _, status = app.routes["/detect"]()
    assert status == 401

    # Valid mTLS header -> 200
    flask_sec_env.request.headers = {"X-Client-Cert-Verify": "SUCCESS"}
    body, status = app.routes["/detect"]()
    assert status == 200
    assert body["prediction"] == 1


def test_fail_fast_bind_and_missing_hmac_secret(flask_sec_env):
    # Default config has auth_mode="hmac" and empty hmac_secret -> create_app fails fast
    with pytest.raises(ValueError, match="hmac_secret"):
        create_app(config=load_config(environ={}))

    # Non-loopback host with auth_mode="disabled" and allow_insecure_bind=False -> fails fast
    with pytest.raises(ValueError, match="non-loopback"):
        create_app(
            config=load_config(
                environ={
                    "SDN_IDS_INFERENCE__HOST": "0.0.0.0",
                    "SDN_IDS_SECURITY__AUTH_MODE": "disabled",
                }
            )
        )

    # Explicitly setting allow_insecure_bind=True permits startup
    app = create_app(
        config=load_config(
            environ={
                "SDN_IDS_INFERENCE__HOST": "0.0.0.0",
                "SDN_IDS_SECURITY__AUTH_MODE": "disabled",
                "SDN_IDS_SECURITY__ALLOW_INSECURE_BIND": "true",
            }
        )
    )
    assert app is not None


def test_body_size_413_and_rate_limit_429(flask_sec_env):
    clock = [100.0]
    cfg = load_config(
        environ={
            "SDN_IDS_SECURITY__AUTH_MODE": "disabled",
            "SDN_IDS_SECURITY__MAX_CONTENT_LENGTH": "16384",
            "SDN_IDS_SECURITY__RATE_LIMIT_RPS": "1",
            "SDN_IDS_SECURITY__RATE_LIMIT_BURST": "2",
        }
    )
    app = create_app(
        config=cfg,
        model_bundle=_fake_bundle(),
        ryu_client=RyuRestClient(post_fn=lambda *a, **k: types.SimpleNamespace(status_code=200)),
        rate_limit_clock_fn=lambda: clock[0],
    )

    # > 16 KiB payload -> 413 (checked before rate limit)
    flask_sec_env.request.data = b"x" * 16385
    _, status = app.routes["/detect"]()
    assert status == 413

    # Valid body: burst=2 allows 2 calls, 3rd returns 429
    flask_sec_env.request.data = json.dumps(_valid_payload()).encode("utf-8")
    _, s1 = app.routes["/detect"]()
    _, s2 = app.routes["/detect"]()
    _, s3 = app.routes["/detect"]()
    assert (s1, s2, s3) == (200, 200, 429)

    # /healthz and /readyz also protected by rate limiter
    _, h_status = app.routes["/healthz"]()
    _, r_status = app.routes["/readyz"]()
    assert h_status == 429
    assert r_status == 429


@pytest.mark.parametrize(
    "mutator",
    [
        lambda p: p.update({"dpid": 0}),
        lambda p: p.update({"dpid": True}),
        lambda p: p.update({"dpid": 1 << 64}),
        lambda p: p["features"].pop("Flow Duration"),
        lambda p: p["features"].update({"Flow Duration": float("nan")}),
        lambda p: p["features"].update({"Flow Duration": float("inf")}),
        lambda p: p["features"].update({"Flow Duration": -1.0}),
        lambda p: p["features"].update({"Flow Duration": True}),
        lambda p: p["features"].update({"Flow Duration": "100"}),
        lambda p: p["match"].update({"ipv4_src": "999.0.0.1"}),
        lambda p: p["match"].update({"eth_src": "not-a-mac"}),
        lambda p: p["match"].update({"ip_proto": 256}),
        lambda p: p["match"].update({"icmpv4_type": -1}),
        lambda p: p["match"].update({"tcp_dst": 70000}),
        lambda p: p["match"].update({"udp_dst": False}),
    ],
)
def test_strict_detect_schema_rejects_invalid_inputs(mutator):
    payload = _valid_payload()
    mutator(payload)
    ok, reason = validate_detect_payload(payload)
    assert ok is False
    assert reason


def test_auth_failure_logs_redact_secrets_and_signatures():
    buf = io.StringIO()
    logger = configure_logging(
        level="WARNING", fmt="json", logger_name="sdn_ids.test.auth_redact", stream=buf
    )
    secret = "ultra-secret-value-999"
    verifier = HMACVerifier(secret)
    ok, reason = verifier.verify(
        {
            HEADER_TIMESTAMP: "1700000000",
            HEADER_NONCE: "abcd",
            HEADER_SIGNATURE: "bad-sig-val",
        },
        "POST",
        "/detect",
        b"{}",
    )
    assert ok is False
    assert secret not in reason

    logger.warning(
        "HMAC auth failed secret=%s X-SDN-IDS-Signature=%s",
        secret,
        "bad-sig-val",
        extra={"hmac_secret": secret, "signature": "bad-sig-val"},
    )
    out = buf.getvalue()
    assert secret not in out
    assert "bad-sig-val" not in out
    assert REDACTED_VALUE in out


def test_ldos_sim_guardrails_reject_public_ip_and_missing_confirmation():
    # Missing --confirm-isolated-lab -> rejected
    with pytest.raises(ValueError, match="confirm-isolated-lab"):
        validate_lab_target("10.0.0.2", confirm_isolated_lab=False)

    # Public IP, 0.0.0.0/8, and link-local 169.254.0.0/16 -> rejected even with confirmation
    for bad_ip in ("8.8.8.8", "0.0.0.0", "169.254.1.1", "224.0.0.1"):
        with pytest.raises(ValueError, match="non-RFC1918"):
            validate_lab_target(bad_ip, confirm_isolated_lab=True)

    # Non-finite or out-of-bounds burst/sleep -> rejected
    for bad_burst, bad_sleep in (
        (float("nan"), 0.5),
        (float("inf"), 0.5),
        (120.0, 0.5),
        (0.1, float("inf")),
        (0.1, 7200.0),
    ):
        with pytest.raises(ValueError):
            run_ldos_simulation(
                target_ip="10.0.0.2",
                target_port=80,
                burst_sec=bad_burst,
                sleep_sec=bad_sleep,
                count=1,
                confirm_isolated_lab=True,
            )

    # RFC1918 & loopback with confirmation -> accepted
    assert str(validate_lab_target("10.0.0.2", confirm_isolated_lab=True)) == "10.0.0.2"
    assert str(validate_lab_target("172.16.0.5", confirm_isolated_lab=True)) == "172.16.0.5"
    assert str(validate_lab_target("192.168.1.10", confirm_isolated_lab=True)) == "192.168.1.10"
    assert str(validate_lab_target("127.0.0.1", confirm_isolated_lab=True)) == "127.0.0.1"


def test_multithreaded_hmac_replay_and_rate_limiter_thread_safety():
    secret = "concurrent-hmac-secret-key-123456"
    fixed_ts = 1700000100.0
    signer = HMACSigner(secret, clock_fn=lambda: fixed_ts, nonce_fn=lambda: "fixednonce123456")
    verifier = HMACVerifier(secret, max_skew_sec=30.0, clock_fn=lambda: fixed_ts)
    body = b'{"dpid":1}'
    headers = signer.sign_request("POST", "/detect", body)

    barrier = threading.Barrier(16)
    results = []
    errors = []

    def _verify_worker():
        try:
            barrier.wait()
            results.append(verifier.verify(headers, "POST", "/detect", body))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_verify_worker) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert sum(1 for ok, _ in results if ok) == 1
    assert sum(1 for ok, reason in results if not ok and reason == "replayed_nonce") == 15

    # Concurrent token-bucket rate limiter: burst=5 across 16 threads at frozen clock -> strictly 5 allowed
    limiter = TokenBucketRateLimiter(rate_per_sec=1.0, burst=5, clock=lambda: 100.0)
    rl_barrier = threading.Barrier(16)
    rl_results = []
    rl_errors = []

    def _rl_worker():
        try:
            rl_barrier.wait()
            rl_results.append(limiter.allow())
        except Exception as exc:
            rl_errors.append(exc)

    rl_threads = [threading.Thread(target=_rl_worker) for _ in range(16)]
    for t in rl_threads:
        t.start()
    for t in rl_threads:
        t.join()

    assert rl_errors == []
    assert sum(1 for allowed in rl_results if allowed) == 5


def test_content_length_preread_413_and_request_entity_too_large(flask_sec_env):
    cfg = load_config(
        environ={
            "SDN_IDS_SECURITY__AUTH_MODE": "disabled",
            "SDN_IDS_SECURITY__MAX_CONTENT_LENGTH": "16384",
        }
    )
    app = create_app(
        config=cfg,
        model_bundle=_fake_bundle(),
        ryu_client=RyuRestClient(post_fn=lambda *a, **k: types.SimpleNamespace(status_code=200)),
    )

    # Content-Length > 16384 triggers 413 BEFORE reading body
    read_called = []
    flask_sec_env.request.content_length = 20000
    flask_sec_env.request.get_data = lambda cache=True: (read_called.append(True) or b"")
    body, status = app.routes["/detect"]()
    assert status == 413
    assert body["status"] == "error"
    assert read_called == []

    # RequestEntityTooLarge raised during get_data -> JSON 413
    class RequestEntityTooLarge(Exception):
        code = 413

    flask_sec_env.request.content_length = None

    def _raise_413(cache=True):
        raise RequestEntityTooLarge("too large")

    flask_sec_env.request.get_data = _raise_413
    body2, status2 = app.routes["/detect"]()
    assert status2 == 413
    assert body2["status"] == "error"


def test_security_flask_stub_does_not_leak():
    assert "flask" not in sys.modules


class NonMappingHeaders:
    """Mimics Werkzeug's EnvironHeaders, which does not inherit from dict or Mapping."""

    def __init__(self, pairs):
        if isinstance(pairs, dict):
            self._pairs = list(pairs.items())
        else:
            self._pairs = list(pairs)

    def items(self):
        return iter(self._pairs)

    def get(self, key, default=None):
        key_lower = key.lower()
        for k, v in self._pairs:
            if k.lower() == key_lower:
                return v
        return default


def test_non_mapping_headers_e2e_hmac_and_mtls(flask_sec_env):
    assert not isinstance(NonMappingHeaders({}), Mapping)
    assert not isinstance(NonMappingHeaders({}), dict)

    secret = "non-mapping-headers-hmac-secret-01"
    clock = [1700000500.0]

    hmac_cfg = load_config(
        environ={
            "SDN_IDS_SECURITY__AUTH_MODE": "hmac",
            "SDN_IDS_SECURITY__HMAC_SECRET": secret,
            "SDN_IDS_SECURITY__TIMESTAMP_SKEW_SEC": "30",
        }
    )
    ryu_calls = []
    hmac_app = create_app(
        config=hmac_cfg,
        model_bundle=_fake_bundle(),
        ryu_client=RyuRestClient(
            post_fn=lambda url, json=None, timeout=None: (
                ryu_calls.append((url, json)) or types.SimpleNamespace(status_code=200)
            )
        ),
        auth_clock_fn=lambda: clock[0],
    )

    raw_body = json.dumps(_valid_payload()).encode("utf-8")
    signer = HMACSigner(secret, clock_fn=lambda: clock[0])
    signed_headers = signer.sign_request("POST", "/detect", raw_body)

    # 1) Valid HMAC with NonMappingHeaders -> 200
    flask_sec_env.request.headers = NonMappingHeaders(signed_headers)
    flask_sec_env.request.data = raw_body
    flask_sec_env.request.method = "POST"
    flask_sec_env.request.path = "/detect"
    body, status = hmac_app.routes["/detect"]()
    assert status == 200
    assert body["status"] == "success"
    assert body["schema_version"] == "2.0"
    assert body["prediction"] == 1
    assert body["recommended_action"] == "drop"
    assert len(ryu_calls) == 1

    # 2) Replay same nonce with NonMappingHeaders -> 401
    flask_sec_env.request.headers = NonMappingHeaders(signed_headers)
    _, status = hmac_app.routes["/detect"]()
    assert status == 401

    # 3) Case-insensitive lowercase header names in NonMappingHeaders -> 200
    signed_headers_2 = signer.sign_request("POST", "/detect", raw_body)
    lower_headers = [(k.lower(), v) for k, v in signed_headers_2.items()]
    flask_sec_env.request.headers = NonMappingHeaders(lower_headers)
    body, status = hmac_app.routes["/detect"]()
    assert status == 200
    assert body["prediction"] == 1

    # 4) Wrong signature with NonMappingHeaders -> 401
    bad_headers = dict(signed_headers_2)
    bad_headers[HEADER_NONCE] = "cafebabe" * 4
    bad_headers[HEADER_SIGNATURE] = "0" * 64
    flask_sec_env.request.headers = NonMappingHeaders(bad_headers)
    _, status = hmac_app.routes["/detect"]()
    assert status == 401

    # 5) Empty / invalid / raising headers -> 401 without crashing
    class BrokenHeaders:
        def items(self):
            raise RuntimeError("boom")

    for bad_hdr in (NonMappingHeaders({}), None, "not-headers", BrokenHeaders()):
        flask_sec_env.request.headers = bad_hdr
        _, status = hmac_app.routes["/detect"]()
        assert status == 401

    # 6) mTLS with NonMappingHeaders -> 200 (valid & case-insensitive) and 401 (invalid)
    mtls_cfg = load_config(environ={"SDN_IDS_SECURITY__AUTH_MODE": "mtls"})
    mtls_app = create_app(
        config=mtls_cfg,
        model_bundle=_fake_bundle(),
        ryu_client=RyuRestClient(post_fn=lambda *a, **k: types.SimpleNamespace(status_code=200)),
    )
    flask_sec_env.request.data = raw_body

    flask_sec_env.request.headers = NonMappingHeaders({"X-Client-Cert-Verify": "SUCCESS"})
    body, status = mtls_app.routes["/detect"]()
    assert status == 200
    assert body["prediction"] == 1

    flask_sec_env.request.headers = NonMappingHeaders([("x-client-cert-verify", "SUCCESS")])
    body, status = mtls_app.routes["/detect"]()
    assert status == 200
    assert body["prediction"] == 1

    flask_sec_env.request.headers = NonMappingHeaders({"X-Client-Cert-Verify": "FAILED"})
    _, status = mtls_app.routes["/detect"]()
    assert status == 401
