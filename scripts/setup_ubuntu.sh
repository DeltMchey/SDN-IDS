#!/usr/bin/env bash
set -euo pipefail

# Ubuntu 20.04/22.04/24.04 bare-metal / VM environment check and installation helper.
# Prefers Python 3.12/3.11/3.10 (native os-ken) and falls back to Python 3.8 (ryu==4.34).

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-${REPO_ROOT}/.venv}"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  for candidate in python3.12 python3.11 python3.10 python3 python3.8; do
    if command -v "${candidate}" >/dev/null 2>&1; then
      PYTHON_BIN="${candidate}"
      break
    fi
  done
fi
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "[*] Checking Python version (${PYTHON_BIN})..."
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "[!] ${PYTHON_BIN} not found. Please install Python 3.8+ first." >&2
  exit 1
fi

"${PYTHON_BIN}" -c '
import sys
if sys.version_info < (3, 8):
    raise SystemExit("Python 3.8+ is required")
stack = "os-ken (primary)" if sys.version_info >= (3, 10) else "ryu 4.34 (legacy fallback)"
print(f"[+] Found Python {sys.version.split()[0]} -> OpenFlow stack: {stack}")
'

echo "[*] Checking Open vSwitch and Mininet..."
MISSING_PKGS=()
command -v ovs-vsctl >/dev/null 2>&1 || MISSING_PKGS+=(openvswitch-switch)
command -v mn >/dev/null 2>&1 || MISSING_PKGS+=(mininet)

if [[ ${#MISSING_PKGS[@]} -gt 0 ]]; then
  echo "[*] Installing missing system packages: ${MISSING_PKGS[*]}"
  sudo apt-get update
  sudo apt-get install -y "${MISSING_PKGS[@]}" python3-pip python3-venv
  sudo systemctl enable --now openvswitch-switch
else
  echo "[+] Open vSwitch and Mininet are already installed."
fi

echo "[*] Creating virtual environment at ${VENV_DIR}..."
"${PYTHON_BIN}" -m venv "${VENV_DIR}"
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

pip install --upgrade pip
pip install -e "${REPO_ROOT}[controller,training,wsgi]"

echo "[+] Setup complete. Activate with: source ${VENV_DIR}/bin/activate"
