#!/usr/bin/env bash
set -euo pipefail

# Launch sdn-ids-ai and Ryu controller (ofctl_rest + sdn_ids.controller.app) locally.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${REPO_ROOT}/logs"
mkdir -p "${LOG_DIR}"

if [[ -f "${REPO_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/.env"
  set +a
fi

AUTH_MODE="${SDN_IDS_AUTH_MODE:-hmac}"
if [[ "${AUTH_MODE}" == "hmac" ]]; then
  if [[ -z "${SDN_IDS_HMAC_SECRET:-}" || "${SDN_IDS_HMAC_SECRET}" == "replace-with-32-byte-random-hex" ]]; then
    echo "[!] SDN_IDS_HMAC_SECRET must be set to a strong secret when SDN_IDS_AUTH_MODE=hmac" >&2
    exit 1
  fi
fi

AI_HOST="${SDN_IDS_AI_HOST:-127.0.0.1}"
AI_PORT="${SDN_IDS_AI_PORT:-5000}"
READY_URL="http://${AI_HOST}:${AI_PORT}/readyz"
READY_TIMEOUT_SEC="${SDN_IDS_READY_TIMEOUT_SEC:-30}"

echo "[*] Starting sdn-ids-ai on ${AI_HOST}:${AI_PORT}..."
sdn-ids-ai > "${LOG_DIR}/ai_engine.log" 2>&1 &
AI_PID=$!
echo "${AI_PID}" > "${LOG_DIR}/ai_engine.pid"

echo "[*] Waiting for ${READY_URL} (timeout=${READY_TIMEOUT_SEC}s)..."
READY=0
for ((i = 1; i <= READY_TIMEOUT_SEC; i++)); do
  if ! kill -0 "${AI_PID}" >/dev/null 2>&1; then
    echo "[!] sdn-ids-ai exited prematurely. Recent logs:" >&2
    tail -n 40 "${LOG_DIR}/ai_engine.log" >&2 || true
    exit 1
  fi
  if curl -fsS "${READY_URL}" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 1
done

if [[ "${READY}" -ne 1 ]]; then
  echo "[!] Timed out waiting for ${READY_URL}. Recent logs:" >&2
  tail -n 40 "${LOG_DIR}/ai_engine.log" >&2 || true
  kill "${AI_PID}" >/dev/null 2>&1 || true
  exit 1
fi

OF_PORT="${SDN_IDS_OF_PORT:-6653}"
echo "[+] sdn-ids-ai is ready (PID=${AI_PID})."
echo "[*] Starting ryu-manager (OpenFlow ${OF_PORT}, WSAPI 127.0.0.1:8080)..."
ryu-manager \
  --ofp-tcp-listen-port "${OF_PORT}" \
  --wsapi-host 127.0.0.1 \
  --wsapi-port 8080 \
  ryu.app.ofctl_rest \
  sdn_ids.controller.app \
  > "${LOG_DIR}/controller.log" 2>&1 &
RYU_PID=$!
echo "${RYU_PID}" > "${LOG_DIR}/controller.pid"

echo "[+] Controller started (PID=${RYU_PID}). Logs: ${LOG_DIR}/"
