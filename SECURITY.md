# Security Policy

## Trust Boundaries & Deployment Hardening (`v0.3.0`)

SDN-IDS enforces defense-in-depth controls across the OpenFlow control plane, LightGBM inference service, southbound Open vSwitch datapath, model artifacts, and simulation tools:

1. **Zero Northbound Write API & Loopback-Only Default Binding**
   - Unauthenticated `ryu.app.ofctl_rest` and WSAPI port `:8080` are **completely removed** in `v0.3.0`. Flow-table and meter mitigation rules are installed strictly inside the OpenFlow controller process over its local `datapath` channel after a **second-pass `build_narrow_drop_match` validation** (never trusting unvalidated or broad match fields in HTTP responses).
   - `sdn-ids-ai` binds to `127.0.0.1:5000` by default; non-loopback binds (`0.0.0.0`) with `auth_mode="disabled"` fail fast at startup unless `security.allow_insecure_bind=true` is explicitly set.
   - Controller Prometheus telemetry binds to `127.0.0.1:9108` by default and is **strictly read-only** (`GET /metrics` and `GET /healthz` only; all `POST`/`PUT`/`DELETE`/`PATCH` requests return HTTP `405`).

2. **API Authentication, Replay Protection & Single-Worker WSGI Consistency (`POST /detect`)**
   - Default mode is `auth_mode="hmac"`. Startup fails fast if `SDN_IDS_HMAC_SECRET` is empty.
   - Requests are signed with `HMAC-SHA256` over `{timestamp}.{nonce}.{METHOD}.{path}.{raw_body}` and verified using constant-time `hmac.compare_digest`.
   - Requests exceeding `timestamp_skew_sec` (default `30s`) or replaying nonces (bounded 10,000-entry TTL cache) are rejected with HTTP `401`.
   - **Single-Worker Production WSGI Guard**: `sdn-ids-ai` runs under single-worker multi-thread Gunicorn (`gthread`, `workers=1, threads=4`) on POSIX or Waitress on Windows. Configuring `WEB_CONCURRENCY > 1` or `GUNICORN_CMD_ARGS="--workers > 1"` while `auth_mode="hmac"` fails fast with `RuntimeError` so in-memory replay nonces, token-bucket rate limits, and sliding-window PSI drift counters cannot be bypassed across split worker processes.
   - Structured logs automatically redact fields containing `secret`, `token`, `signature`, `authorization`, or `x-sdn-ids-sig`.
   - **mTLS Mode (`auth_mode="mtls"`)**: Requires a trusted reverse proxy terminating client-certificate TLS that strips external `X-Client-Cert-Verify` headers before injecting the verified header.

3. **Southbound Open vSwitch Hardening & OpenFlow 1.3 mTLS (`scripts/harden_ovs.sh`)**
   - `scripts/harden_ovs.sh` idempotently configures OVS `Controller` PacketIn token-bucket limits (`controller_rate_limit=1000`, `controller_burst_limit=200`) and `Flow_Table 0` capacity (`flow_limit=4096`, `overflow_policy=evict`, `groups="NXM_OF_IN_PORT[]"` per-ingress-port fair eviction) without creating orphan `Flow_Table` rows.
   - Non-Table-Miss L2 forwarding rules always carry finite adaptive `idle_timeout` (`30s → 15s → 5s` under `SwitchWatermarkManager`), preventing permanent L2 entries from starving `overflow_policy=evict`.
   - `--init-pki <dir>` refuses to generate private keys inside any Git worktree and enforces `umask 077` + `chmod 600` on all private keys; `controller.tls_enabled=true` fails fast if `tls_privkey_path`, `tls_cert_path`, or `tls_ca_cert_path` is missing.

4. **Request Limits & Dynamic Schema Validation**
   - `POST /detect` enforces `MAX_CONTENT_LENGTH` (default `16384` bytes, HTTP `413`), token-bucket rate limiting (`rate_limit_rps=100`, `rate_limit_burst=200`, HTTP `429`), and strict schema validation across `dpid`, all finite non-negative features (`13-dim` v2.0 Biflow or legacy `6-dim` v1), and IPv4/MAC/protocol/port fields (HTTP `400`).
   - `/healthz`, `/readyz`, and `/metrics` remain protected by the token-bucket rate limiter.

5. **Model Artifact Integrity**
   - `sdn_ids.common.model_io.load_model_bundle` rejects `.pkl`, `.pickle`, and `.joblib` formats (`UnsafeModelFormatError`), enforces manifest directory-boundary checks against path traversal, and verifies `model.txt` SHA-256 before loading native `lightgbm_text` boosters.

6. **Traffic Simulation & Adversarial Evaluation Guardrails**
   - `sdn_ids.tools.ldos_sim` (`src/tools/ldos.py`) requires `--confirm-isolated-lab` and rejects non-RFC1918 / non-loopback targets.
   - `sdn-ids-robustness` operates strictly offline on Holdout Test CSV folds (`y_test == 1`) within physical packet-size ceilings (`<= 1460 B/pkt`) and emits zero network packets.

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately via the repository's GitHub Security Advisories page rather than opening a public issue. Include reproduction steps, affected version/commit, and impact assessment.
