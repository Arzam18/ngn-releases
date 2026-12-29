#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

NETWORK_PATH="engine/candidate_assets/net.nnue"
NETWORK_URL="https://raw.githubusercontent.com/ehrlich-b/ngn-releases/main/engine/candidate_assets/net.nnue"
NETWORK_SHA256="a3b04ca8cf9e2724a8f0fbaa202093c0154eb5fa9f10ee4a41faec4743ac3f68"

mkdir -p "$(dirname "$NETWORK_PATH")"
verify_network() {
  local path="$1"
  local actual_size actual_hash
  actual_size="$(wc -c < "$path" | tr -d '[:space:]')"
  actual_hash="$(sha256sum "$path" | awk '{print $1}')"
  if [[ "$actual_hash" != "$NETWORK_SHA256" ]]; then
    echo "ERROR: NGN 0.6.0 network SHA-256 mismatch: expected $NETWORK_SHA256, got $actual_hash" >&2
    return 1
  fi
  echo "Verified NGN 0.6.0 network: $path ($actual_size bytes; SHA-256 $actual_hash)"
}

if [[ -s "$NETWORK_PATH" ]] && verify_network "$NETWORK_PATH"; then
  exit 0
fi
if [[ -e "$NETWORK_PATH" ]]; then
  echo "Existing candidate network is invalid; replacing it from the release-pinned source." >&2
fi

command -v curl >/dev/null 2>&1 || {
  echo "ERROR: curl is required to retrieve the embedded NGN network." >&2
  exit 1
}

TMP_NETWORK="${NETWORK_PATH}.download.$$"
trap 'rm -f "$TMP_NETWORK"' EXIT

echo "Downloading the release-pinned NGN 0.6.0 network..."
curl --fail --location --show-error \
  --retry 8 --retry-delay 3 --retry-all-errors \
  --connect-timeout 30 --max-time 900 \
  "$NETWORK_URL" --output "$TMP_NETWORK"
verify_network "$TMP_NETWORK"
install -m 0644 "$TMP_NETWORK" "$NETWORK_PATH"
trap - EXIT
verify_network "$NETWORK_PATH"
