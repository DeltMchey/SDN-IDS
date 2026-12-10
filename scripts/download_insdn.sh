#!/usr/bin/env bash
set -euo pipefail

# Verify public InSDN dataset CSV files and record SHA-256 checksums.
# Does not bundle or fetch from unofficial third-party mirrors.

DATA_DIR="${1:-dataset}"
REQUIRED_FILES=(
  "Normal_data.csv"
  "OVS.csv"
  "metasploitable-2.csv"
)

mkdir -p "${DATA_DIR}"

MISSING=()
for f in "${REQUIRED_FILES[@]}"; do
  if [[ ! -f "${DATA_DIR}/${f}" ]]; then
    MISSING+=("${f}")
  fi
done

if [[ ${#MISSING[@]} -gt 0 ]]; then
  cat >&2 <<EOF
[!] Missing required InSDN CSV file(s) in '${DATA_DIR}': ${MISSING[*]}

Please obtain the public InSDN dataset from the official upstream authors / IEEE DataPort
and extract the following CSV files into '${DATA_DIR}':
  - Normal_data.csv
  - OVS.csv
  - metasploitable-2.csv

Then re-run:
  bash scripts/download_insdn.sh "${DATA_DIR}"
EOF
  exit 1
fi

CHECKSUM_FILE="${DATA_DIR}/SHA256SUMS.txt"
: > "${CHECKSUM_FILE}"
for f in "${REQUIRED_FILES[@]}"; do
  sha256sum "${DATA_DIR}/${f}" | tee -a "${CHECKSUM_FILE}"
done

echo "[+] Verified all 3 public InSDN CSV files and saved checksums to ${CHECKSUM_FILE}"
