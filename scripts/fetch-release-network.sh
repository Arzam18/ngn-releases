#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

NETWORK_PATH="engine/candidate_assets/net.nnue"
NETWORK_URL="https://raw.githubusercontent.com/ehrlich-b/ngn-releases/main/engine/candidate_assets/net.nnue"
NETWORK_SIZE="15772292"
NETWORK_SHA256="c9983a6a48ca2300c0518d6a2891b0bc24cad85251c4d5f1e36eb0f42ba6cb4d"

mkdir -p "$(dirname "$NETWORK_PATH")"
verify_network() {
  local path="$1"
  local actual_size actual_hash
  actual_size="$(wc -c < "$path" | tr -d '[:space:]')"
  actual_hash="$(sha256sum "$path" | awk '{print $1}')"
  if [[ "$actual_size" != "$NETWORK_SIZE" ]]; then
    echo "ERROR: NGN 0.5.0 network size mismatch: expected $NETWORK_SIZE, got $actual_size" >&2
    return 1
  fi
  if [[ "$actual_hash" != "$NETWORK_SHA256" ]]; then
    echo "ERROR: NGN 0.5.0 network SHA-256 mismatch: expected $NETWORK_SHA256, got $actual_hash" >&2
    return 1
  fi
  echo "Verified NGN 0.5.0 network: $path ($actual_size bytes; SHA-256 $actual_hash)"
}

if [[ -s "$NETWORK_PATH" ]]; then
  if verify_network "$NETWORK_PATH"; then
    exit 0
  fi
  echo "Existing candidate network is invalid; replacing it from the release-pinned source." >&2
fi

command -v curl >/dev/null 2>&1 || {
  echo "ERROR: curl is required to retrieve the embedded NGN network." >&2
  exit 1
}

TMP_NETWORK="${NETWORK_PATH}.download.$$"
trap 'rm -f "$TMP_NETWORK"' EXIT

echo "Downloading the release-pinned NGN 0.5.0 network..."
curl --fail --location --show-error \
  --retry 8 --retry-delay 3 --retry-all-errors \
  --connect-timeout 30 --max-time 600 \
  "$NETWORK_URL" --output "$TMP_NETWORK"
verify_network "$TMP_NETWORK"
install -m 0644 "$TMP_NETWORK" "$NETWORK_PATH"
trap - EXIT
verify_network "$NETWORK_PATH"
