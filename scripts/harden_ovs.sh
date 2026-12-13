#!/usr/bin/env bash
set -euo pipefail

# Idempotent Open vSwitch 2.13+ southbound hardening helper for SDN-IDS v0.3.0:
# - Controller PacketIn token-bucket rate limiting (controller_rate_limit / controller_burst_limit)
# - Flow_Table 0 capacity cap + per-in_port fair eviction (NXM_OF_IN_PORT[]) without orphan rows
# - Optional out-of-repo PKI initialization (chmod 600 private keys) and OpenFlow 1.3 mTLS

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BRIDGE=""
ALL_BRIDGES=0
RATE_LIMIT=1000
BURST_LIMIT=200
FLOW_LIMIT=4096
OVERFLOW_POLICY="evict"
INIT_PKI_DIR=""
PKI_DIR="/etc/sdn-ids/pki"
PKI_DIR_EXPLICIT=0
ENABLE_TLS=0
CONTROLLER_IP="127.0.0.1"
CONTROLLER_IP_EXPLICIT=0
PORT=6653
DRY_RUN=0
VERIFY_ONLY=0

usage() {
  cat <<'EOF'
Usage: harden_ovs.sh [OPTIONS]

Options:
  --bridge <br>                 Target OVS bridge name (e.g., s1)
  --all-bridges                 Apply hardening to all OVS bridges from ovs-vsctl list-br
  --rate-limit <pps>            Controller PacketIn rate limit in pkt/s (default: 1000, >= 100)
  --burst-limit <pkts>          Controller PacketIn burst limit in packets (default: 200, >= 25)
  --flow-limit <n>              Flow_Table 0 flow entry cap (default: 4096, >= 64)
  --overflow-policy <policy>    Flow_Table 0 overflow policy: evict|refuse (default: evict)
  --init-pki <dir>              Initialize CA/controller/switch mTLS keypairs outside Git worktree
  --pki-dir <dir>               Existing PKI directory for --enable-tls (default: /etc/sdn-ids/pki)
  --enable-tls                  Configure ovs-vsctl set-ssl and switch controller to ssl:<ip>:<port>
  --controller-ip <ip>          Controller IP for --enable-tls (default: 127.0.0.1)
  --port <port>                 Controller OpenFlow port (default: 6653, 1..65535)
  --dry-run                     Print commands without mutating OVS or filesystem state
  --verify                      Verify active OVS hardening invariants and exit non-zero on mismatch
  -h, --help                    Show this help message
EOF
}

die() {
  echo "[!] ERROR: $*" >&2
  exit 1
}

is_uint() {
  [[ "$1" =~ ^[0-9]+$ ]]
}

run_cmd() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '[DRY-RUN]'
    for arg in "$@"; do
      printf ' %q' "${arg}"
    done
    printf '\n'
    return 0
  fi
  "$@"
}

canonical_path() {
  local target="$1"
  if command -v realpath >/dev/null 2>&1; then
    realpath -m "${target}" 2>/dev/null && return 0
  fi
  if command -v python3 >/dev/null 2>&1; then
    python3 -c 'import os, sys; print(os.path.abspath(os.path.realpath(sys.argv[1])))' "${target}" && return 0
  fi
  readlink -f "${target}"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bridge)
      [[ $# -ge 2 ]] || die "--bridge requires an argument"
      BRIDGE="$2"
      shift 2
      ;;
    --all-bridges)
      ALL_BRIDGES=1
      shift
      ;;
    --rate-limit)
      [[ $# -ge 2 ]] || die "--rate-limit requires an argument"
      RATE_LIMIT="$2"
      shift 2
      ;;
    --burst-limit)
      [[ $# -ge 2 ]] || die "--burst-limit requires an argument"
      BURST_LIMIT="$2"
      shift 2
      ;;
    --flow-limit)
      [[ $# -ge 2 ]] || die "--flow-limit requires an argument"
      FLOW_LIMIT="$2"
      shift 2
      ;;
    --overflow-policy)
      [[ $# -ge 2 ]] || die "--overflow-policy requires an argument"
      OVERFLOW_POLICY="$2"
      shift 2
      ;;
    --init-pki)
      [[ $# -ge 2 ]] || die "--init-pki requires a directory path"
      INIT_PKI_DIR="$2"
      if [[ "${PKI_DIR_EXPLICIT}" -eq 0 ]]; then
        PKI_DIR="$2"
      fi
      shift 2
      ;;
    --pki-dir)
      [[ $# -ge 2 ]] || die "--pki-dir requires a directory path"
      PKI_DIR="$2"
      PKI_DIR_EXPLICIT=1
      shift 2
      ;;
    --enable-tls)
      ENABLE_TLS=1
      shift
      ;;
    --controller-ip)
      [[ $# -ge 2 ]] || die "--controller-ip requires an IP address"
      CONTROLLER_IP="$2"
      CONTROLLER_IP_EXPLICIT=1
      shift 2
      ;;
    --port)
      [[ $# -ge 2 ]] || die "--port requires a TCP/SSL port"
      PORT="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --verify)
      VERIFY_ONLY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "Unknown option: $1"
      ;;
  esac
done

# Validate numeric and enum parameters fail-fast
is_uint "${RATE_LIMIT}" && [[ "${RATE_LIMIT}" -ge 100 ]] || die "--rate-limit must be an integer >= 100 (got '${RATE_LIMIT}')"
is_uint "${BURST_LIMIT}" && [[ "${BURST_LIMIT}" -ge 25 ]] || die "--burst-limit must be an integer >= 25 (got '${BURST_LIMIT}')"
is_uint "${FLOW_LIMIT}" && [[ "${FLOW_LIMIT}" -ge 64 ]] || die "--flow-limit must be an integer >= 64 (got '${FLOW_LIMIT}')"
[[ "${OVERFLOW_POLICY}" == "evict" || "${OVERFLOW_POLICY}" == "refuse" ]] || die "--overflow-policy must be 'evict' or 'refuse' (got '${OVERFLOW_POLICY}')"
is_uint "${PORT}" && [[ "${PORT}" -ge 1 && "${PORT}" -le 65535 ]] || die "--port must be in 1..65535 (got '${PORT}')"
[[ "${CONTROLLER_IP}" =~ ^[A-Za-z0-9][A-Za-z0-9.:_-]{0,252}$ ]] || die "--controller-ip must be a valid IP/hostname without leading '-' (got '${CONTROLLER_IP}')"
if [[ -n "${BRIDGE}" ]]; then
  [[ "${BRIDGE}" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}$ ]] || die "--bridge contains unsafe characters or leading '-' (got '${BRIDGE}')"
fi

if [[ -n "${BRIDGE}" && "${ALL_BRIDGES}" -eq 1 ]]; then
  die "Specify either --bridge <br> or --all-bridges, not both"
fi

if [[ -z "${BRIDGE}" && "${ALL_BRIDGES}" -eq 0 && -z "${INIT_PKI_DIR}" ]]; then
  die "At least one action is required: --bridge <br>, --all-bridges, or --init-pki <dir>"
fi

init_pki() {
  local target_dir="$1"
  local resolved_target resolved_repo
  resolved_target="$(canonical_path "${target_dir}")"
  resolved_repo="$(canonical_path "${REPO_ROOT}")"

  if [[ "${resolved_target}" == "${resolved_repo}" || "${resolved_target}" == "${resolved_repo}/"* ]]; then
    die "Refusing to generate PKI private keys inside repository worktree '${resolved_repo}'"
  fi

  local parent_check="${resolved_target}"
  while [[ ! -d "${parent_check}" && "${parent_check}" != "/" ]]; do
    parent_check="$(dirname "${parent_check}")"
  done
  if command -v git >/dev/null 2>&1 && git -C "${parent_check}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    die "Refusing to generate PKI private keys inside Git working tree '${parent_check}'"
  fi

  echo "[*] Initializing OpenFlow mTLS PKI in ${resolved_target}..."
  run_cmd mkdir -p "${resolved_target}"
  run_cmd chmod 700 "${resolved_target}"

  local ca_key="${resolved_target}/ca-key.pem"
  local ca_cert="${resolved_target}/ca-cert.pem"
  local ctl_key="${resolved_target}/ctl-privkey.pem"
  local ctl_csr="${resolved_target}/ctl-req.csr"
  local ctl_cert="${resolved_target}/ctl-cert.pem"
  local sc_key="${resolved_target}/sc-privkey.pem"
  local sc_csr="${resolved_target}/sc-req.csr"
  local sc_cert="${resolved_target}/sc-cert.pem"

  if [[ "${DRY_RUN}" -eq 1 ]]; then
    run_cmd openssl req -x509 -newkey rsa:4096 -sha256 -days 3650 -nodes \
      -subj "/CN=SDN-IDS-OpenFlow-CA" -keyout "${ca_key}" -out "${ca_cert}"
    run_cmd openssl req -newkey rsa:4096 -sha256 -nodes \
      -subj "/CN=sdn-ids-controller" -keyout "${ctl_key}" -out "${ctl_csr}"
    run_cmd openssl x509 -req -sha256 -days 825 -in "${ctl_csr}" \
      -CA "${ca_cert}" -CAkey "${ca_key}" -CAcreateserial -out "${ctl_cert}"
    run_cmd openssl req -newkey rsa:4096 -sha256 -nodes \
      -subj "/CN=sdn-ids-ovs-switch" -keyout "${sc_key}" -out "${sc_csr}"
    run_cmd openssl x509 -req -sha256 -days 825 -in "${sc_csr}" \
      -CA "${ca_cert}" -CAkey "${ca_key}" -CAcreateserial -out "${sc_cert}"
    run_cmd chmod 600 "${ca_key}" "${ctl_key}" "${sc_key}"
    return 0
  fi

  command -v openssl >/dev/null 2>&1 || die "openssl is required for --init-pki"

  (
    umask 077
    if [[ ! -f "${ca_key}" || ! -f "${ca_cert}" ]]; then
      openssl req -x509 -newkey rsa:4096 -sha256 -days 3650 -nodes \
        -subj "/CN=SDN-IDS-OpenFlow-CA" -keyout "${ca_key}" -out "${ca_cert}" >/dev/null 2>&1
    fi
    if [[ ! -f "${ctl_key}" || ! -f "${ctl_cert}" ]]; then
      openssl req -newkey rsa:4096 -sha256 -nodes \
        -subj "/CN=sdn-ids-controller" -keyout "${ctl_key}" -out "${ctl_csr}" >/dev/null 2>&1
      openssl x509 -req -sha256 -days 825 -in "${ctl_csr}" \
        -CA "${ca_cert}" -CAkey "${ca_key}" -CAcreateserial -out "${ctl_cert}" >/dev/null 2>&1
      rm -f "${ctl_csr}"
    fi
    if [[ ! -f "${sc_key}" || ! -f "${sc_cert}" ]]; then
      openssl req -newkey rsa:4096 -sha256 -nodes \
        -subj "/CN=sdn-ids-ovs-switch" -keyout "${sc_key}" -out "${sc_csr}" >/dev/null 2>&1
      openssl x509 -req -sha256 -days 825 -in "${sc_csr}" \
        -CA "${ca_cert}" -CAkey "${ca_key}" -CAcreateserial -out "${sc_cert}" >/dev/null 2>&1
      rm -f "${sc_csr}"
    fi
    rm -f "${resolved_target}/ca-cert.srl"
  )

  chmod 600 "${ca_key}" "${ctl_key}" "${sc_key}"
  chmod 644 "${ca_cert}" "${ctl_cert}" "${sc_cert}"
  echo "[+] PKI ready in ${resolved_target} (private keys chmod 600)."
}

get_bridge_controller_uuids() {
  local br="$1"
  local raw
  local -a tokens=()
  raw="$(ovs-vsctl --if-exists get Bridge "${br}" controller 2>/dev/null || true)"
  raw="${raw//\[/}"
  raw="${raw//\]/}"
  raw="${raw//,/ }"
  IFS=' ' read -r -a tokens <<< "${raw}"
  for tok in "${tokens[@]}"; do
    if [[ -n "${tok}" ]]; then
      echo "${tok}"
    fi
  done
}

verify_bridge() {
  local br="$1"
  echo "[*] Verifying OVS hardening on bridge '${br}'..."
  ovs-vsctl br-exists "${br}" || die "Bridge '${br}' does not exist"

  local ft_uuid
  ft_uuid="$(ovs-vsctl --if-exists get Bridge "${br}" flow_tables:0 2>/dev/null || true)"
  [[ -n "${ft_uuid}" && "${ft_uuid}" != "[]" ]] || die "Bridge '${br}' has no Flow_Table 0 configured"

  local actual_limit actual_policy actual_groups
  actual_limit="$(ovs-vsctl get Flow_Table "${ft_uuid}" flow_limit)"
  actual_policy="$(ovs-vsctl get Flow_Table "${ft_uuid}" overflow_policy)"
  actual_groups="$(ovs-vsctl get Flow_Table "${ft_uuid}" groups)"

  [[ "${actual_limit}" == "${FLOW_LIMIT}" ]] || die "Bridge '${br}' flow_limit=${actual_limit} (expected ${FLOW_LIMIT})"
  [[ "${actual_policy}" == "${OVERFLOW_POLICY}" ]] || die "Bridge '${br}' overflow_policy=${actual_policy} (expected ${OVERFLOW_POLICY})"
  if [[ "${OVERFLOW_POLICY}" == "evict" ]]; then
    [[ "${actual_groups}" == *"NXM_OF_IN_PORT[]"* ]] || die "Bridge '${br}' groups=${actual_groups} missing NXM_OF_IN_PORT[]"
  fi

  local found_ctrl=0
  local uuid
  while IFS= read -r uuid; do
    [[ -n "${uuid}" ]] || continue
    found_ctrl=1
    local rl bl target
    rl="$(ovs-vsctl get Controller "${uuid}" controller_rate_limit)"
    bl="$(ovs-vsctl get Controller "${uuid}" controller_burst_limit)"
    [[ "${rl}" == "${RATE_LIMIT}" ]] || die "Controller ${uuid} controller_rate_limit=${rl} (expected ${RATE_LIMIT})"
    [[ "${bl}" == "${BURST_LIMIT}" ]] || die "Controller ${uuid} controller_burst_limit=${bl} (expected ${BURST_LIMIT})"
    if [[ "${ENABLE_TLS}" -eq 1 ]]; then
      target="$(ovs-vsctl get Controller "${uuid}" target)"
      [[ "${target}" == "\"ssl:${CONTROLLER_IP}:${PORT}\"" || "${target}" == "ssl:${CONTROLLER_IP}:${PORT}" ]] || \
        die "Controller ${uuid} target=${target} (expected ssl:${CONTROLLER_IP}:${PORT})"
    fi
  done < <(get_bridge_controller_uuids "${br}")

  [[ "${found_ctrl}" -eq 1 ]] || die "Bridge '${br}' has no Controller attached"
  if [[ "${ENABLE_TLS}" -eq 1 ]]; then
    local ssl_cfg
    ssl_cfg="$(ovs-vsctl get-ssl)"
    [[ -n "${ssl_cfg}" ]] || die "OVS global SSL configuration is empty"
  fi
  echo "[+] Bridge '${br}' passed all OVS hardening checks."
}

harden_bridge() {
  local br="$1"
  echo "[*] Hardening OVS bridge '${br}' (rate=${RATE_LIMIT} pps, burst=${BURST_LIMIT}, flow_limit=${FLOW_LIMIT}, policy=${OVERFLOW_POLICY})..."

  if [[ "${ENABLE_TLS}" -eq 1 ]]; then
    run_cmd ovs-vsctl set-controller "${br}" "ssl:${CONTROLLER_IP}:${PORT}"
  elif [[ "${CONTROLLER_IP_EXPLICIT}" -eq 1 ]]; then
    run_cmd ovs-vsctl set-controller "${br}" "tcp:${CONTROLLER_IP}:${PORT}"
  fi

  # 1) Idempotent Flow_Table 0 update (in-place set if present, atomic create+attach if absent -> zero orphan rows)
  local existing_ft=""
  if [[ "${DRY_RUN}" -eq 0 ]] || command -v ovs-vsctl >/dev/null 2>&1; then
    existing_ft="$(ovs-vsctl --if-exists get Bridge "${br}" flow_tables:0 2>/dev/null || true)"
  fi

  if [[ -n "${existing_ft}" && "${existing_ft}" != "[]" ]]; then
    if [[ "${OVERFLOW_POLICY}" == "evict" ]]; then
      run_cmd ovs-vsctl set Flow_Table "${existing_ft}" \
        "flow_limit=${FLOW_LIMIT}" \
        "overflow_policy=evict" \
        'groups="NXM_OF_IN_PORT[]"'
    else
      run_cmd ovs-vsctl set Flow_Table "${existing_ft}" \
        "flow_limit=${FLOW_LIMIT}" \
        "overflow_policy=refuse" \
        -- clear Flow_Table "${existing_ft}" groups
    fi
  else
    if [[ "${OVERFLOW_POLICY}" == "evict" ]]; then
      run_cmd ovs-vsctl \
        -- --id=@ft0 create Flow_Table name=table0 "flow_limit=${FLOW_LIMIT}" "overflow_policy=evict" 'groups="NXM_OF_IN_PORT[]"' \
        -- set Bridge "${br}" flow_tables:0=@ft0
    else
      run_cmd ovs-vsctl \
        -- --id=@ft0 create Flow_Table name=table0 "flow_limit=${FLOW_LIMIT}" "overflow_policy=refuse" \
        -- set Bridge "${br}" flow_tables:0=@ft0
    fi
  fi

  # 2) Idempotent Controller token-bucket rate & burst limiting
  local uuids=()
  if [[ "${DRY_RUN}" -eq 0 ]] || command -v ovs-vsctl >/dev/null 2>&1; then
    while IFS= read -r u; do
      [[ -n "${u}" ]] && uuids+=("${u}")
    done < <(get_bridge_controller_uuids "${br}")
  fi

  if [[ "${#uuids[@]}" -eq 0 ]]; then
    if [[ "${DRY_RUN}" -eq 1 ]]; then
      run_cmd ovs-vsctl set Controller "<controller-uuid-of-${br}>" \
        "controller_rate_limit=${RATE_LIMIT}" \
        "controller_burst_limit=${BURST_LIMIT}"
    else
      echo "[!] WARNING: Bridge '${br}' currently has no attached Controller; re-run after controller attachment or pass --controller-ip." >&2
    fi
  else
    for uuid in "${uuids[@]}"; do
      run_cmd ovs-vsctl set Controller "${uuid}" \
        "controller_rate_limit=${RATE_LIMIT}" \
        "controller_burst_limit=${BURST_LIMIT}"
    done
  fi
}

if [[ -n "${INIT_PKI_DIR}" && "${VERIFY_ONLY}" -eq 0 ]]; then
  init_pki "${INIT_PKI_DIR}"
fi

if [[ "${ENABLE_TLS}" -eq 1 && "${VERIFY_ONLY}" -eq 0 ]]; then
  resolved_pki="$(canonical_path "${PKI_DIR}")"
  sc_key="${resolved_pki}/sc-privkey.pem"
  sc_cert="${resolved_pki}/sc-cert.pem"
  ca_cert="${resolved_pki}/ca-cert.pem"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    [[ -f "${sc_key}" && -f "${sc_cert}" && -f "${ca_cert}" ]] || \
      die "Missing switch mTLS files in '${resolved_pki}' (expected sc-privkey.pem, sc-cert.pem, ca-cert.pem)"
  fi
  run_cmd ovs-vsctl set-ssl "${sc_key}" "${sc_cert}" "${ca_cert}"
fi

BRIDGES=()
if [[ -n "${BRIDGE}" ]]; then
  BRIDGES+=("${BRIDGE}")
elif [[ "${ALL_BRIDGES}" -eq 1 ]]; then
  if [[ "${DRY_RUN}" -eq 0 ]] || command -v ovs-vsctl >/dev/null 2>&1; then
    command -v ovs-vsctl >/dev/null 2>&1 || die "ovs-vsctl not found"
    while IFS= read -r b; do
      [[ -n "${b}" ]] && BRIDGES+=("${b}")
    done < <(ovs-vsctl list-br)
  fi
  if [[ "${#BRIDGES[@]}" -eq 0 && "${DRY_RUN}" -eq 1 ]]; then
    echo "[DRY-RUN] ovs-vsctl list-br (no local bridges discovered)"
  fi
fi

if [[ "${#BRIDGES[@]}" -gt 0 && "${DRY_RUN}" -eq 0 ]]; then
  command -v ovs-vsctl >/dev/null 2>&1 || die "ovs-vsctl is required to configure or verify OVS bridges"
fi

for br in "${BRIDGES[@]}"; do
  if [[ "${DRY_RUN}" -eq 0 && "${VERIFY_ONLY}" -eq 0 ]]; then
    ovs-vsctl br-exists "${br}" || die "Bridge '${br}' does not exist"
  fi
  if [[ "${VERIFY_ONLY}" -eq 1 ]]; then
    verify_bridge "${br}"
  else
    harden_bridge "${br}"
  fi
done
