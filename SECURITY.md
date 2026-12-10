# Security Policy

## Trust Boundaries & Deployment Hardening

SDN-IDS enforces defense-in-depth controls across the controller, inference service, model artifacts, and simulation tools:

1. **Loopback-Only Default Binding**
   - `sdn-ids-ai` binds to `127.0.0.1:5000` by default.
   - Binding to a non-loopback address (`0.0.0.0` or external interface) with `auth_mode="disabled"` is rejected at startup unless `security.allow_insecure_bind=true` is explicitly configured.
   - `ryu.app.ofctl_rest` (WSAPI port `8080`) **must never** be exposed on `0.0.0.0` to untrusted networks; keep `--wsapi-host 127.0.0.1` on bare-metal/VM deployments or isolate it on an internal container network.

2. **API Authentication & Replay Protection (`POST /detect`)**
   - Default mode is `auth_mode="hmac"`. Startup fails fast if `SDN_IDS_HMAC_SECRET` is empty.
   - Requests are signed with `HMAC-SHA256` over `{timestamp}.{nonce}.{METHOD}.{path}.{raw_body}` and verified using constant-time `hmac.compare_digest`.
   - Requests with clock skew exceeding `timestamp_skew_sec` (default `30s`) or replayed nonces (tracked in a bounded TTL cache of 10,000 entries) are rejected with HTTP `401`.
   - Verification failures never disclose expected signatures, and structured logs automatically redact fields containing `secret`, `token`, `signature`, `authorization`, or `x-sdn-ids-sig`.
   - **mTLS Mode (`auth_mode="mtls"`)**: Relies on a trusted reverse proxy (e.g., Nginx/Envoy) terminating client-certificate TLS. The proxy **must strip** any client-supplied `X-Client-Cert-Verify` header from incoming external requests and inject the verified value itself.

3. **Request Limits & Strict Schema Validation**
   - `POST /detect` enforces `MAX_CONTENT_LENGTH` (default `16384` bytes, HTTP `413`), token-bucket rate limiting (`rate_limit_rps=100`, `rate_limit_burst=200`, HTTP `429`), and strict schema checks on `dpid`, all 6 non-negative finite features, IPv4/MAC/protocol/port fields (HTTP `400`).
   - `/healthz` and `/readyz` are unauthenticated for orchestrator probes but remain protected by the rate limiter.

4. **Model Artifact Integrity**
   - `sdn_ids.common.model_io.load_model_bundle` refuses `.pkl`, `.pickle`, and `.joblib` formats (`UnsafeModelFormatError`) and only accepts native `lightgbm_text` (`model.txt`) accompanied by `model_manifest.json`.
   - Model paths are checked against directory traversal, and `model.txt` must pass strict SHA-256 verification before loading.

5. **Traffic Simulation Guardrails**
   - `sdn_ids.tools.ldos_sim` (`src/tools/ldos.py`) refuses to run without `--confirm-isolated-lab` and rejects any target IPv4 address outside RFC1918 private networks or loopback (`127.0.0.0/8`).

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately via the repository's GitHub Security Advisories page rather than opening a public issue. Include reproduction steps, affected version/commit, and impact assessment.
