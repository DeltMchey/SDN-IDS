#!/usr/bin/env bash
set -euo pipefail

# Gracefully stop sdn-ids-ai and OpenFlow controller started by scripts/run_local.sh.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${REPO_ROOT}/logs"
CLEAN_MN=0

for arg in "$@"; do
  case "${arg}" in
    --clean-mn)
      CLEAN_MN=1
      ;;
    *)
      echo "[!] Unknown option: ${arg}" >&2
      exit 1
      ;;
  esac
done

stop_pid_file() {
  local pid_file="$1"
  local name="$2"
  if [[ ! -f "${pid_file}" ]]; then
    return 0
  fi
  local pid
  pid="$(cat "${pid_file}")"
  if [[ -n "${pid}" ]] && kill -0 "${pid}" >/dev/null 2>&1; then
    echo "[*] Stopping ${name} (PID=${pid})..."
    pkill -TERM -P "${pid}" >/dev/null 2>&1 || true
    kill -TERM "${pid}" >/dev/null 2>&1 || true
    for _ in {1..10}; do
      if ! kill -0 "${pid}" >/dev/null 2>&1; then
        break
      fi
      sleep 0.5
    done
    if kill -0 "${pid}" >/dev/null 2>&1; then
      kill -KILL "${pid}" >/dev/null 2>&1 || true
    fi
  fi
  rm -f "${pid_file}"
}

stop_pid_file "${LOG_DIR}/controller.pid" "sdn-ids-controller"
stop_pid_file "${LOG_DIR}/ai_engine.pid" "sdn-ids-ai"

if [[ "${CLEAN_MN}" -eq 1 ]]; then
  echo "[*] Cleaning Mininet topology via sudo mn -c..."
  sudo mn -c
fi

echo "[+] Local SDN-IDS services stopped."
