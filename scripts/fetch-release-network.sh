#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

NETWORK_PATH="engine/nets/ngn-h768-2dcb6d93.nnue"
NETWORK_URL="https://raw.githubusercontent.com/ehrlich-b/ngn-releases/main/engine/nets/ngn-h768-2dcb6d93.nnue"
NETWORK_SIZE="9463428"
NETWORK_SHA256="2dcb6d936c0275927cb9e881f42e22558e618ad7e6fd998df6c4e5046d42c443"

mkdir -p "$(dirname "$NETWORK_PATH")"

if [[ ! -s "$NETWORK_PATH" ]]; then
  command -v curl >/dev/null 2>&1 || {
    echo "ERROR: curl is required to retrieve the embedded NGN network." >&2
    exit 1
  }

  TMP_NETWORK="${NETWORK_PATH}.download.$$"
  trap 'rm -f "$TMP_NETWORK"' EXIT
  echo "Downloading the release-pinned NGN network..."
  curl --fail --location --show-error \
    --retry 5 --retry-delay 3 --retry-all-errors \
    --connect-timeout 30 --max-time 600 \
    "$NETWORK_URL" --output "$TMP_NETWORK"

  ACTUAL_SIZE="$(wc -c < "$TMP_NETWORK" | tr -d '[:space:]')"
  if [[ "$ACTUAL_SIZE" != "$NETWORK_SIZE" ]]; then
    echo "ERROR: NGN network size mismatch: expected $NETWORK_SIZE, got $ACTUAL_SIZE" >&2
    exit 1
  fi

  printf '%s  %s\n' "$NETWORK_SHA256" "$TMP_NETWORK" | sha256sum --check --status || {
    echo "ERROR: NGN embedded network SHA-256 mismatch." >&2
    exit 1
  }

  mv "$TMP_NETWORK" "$NETWORK_PATH"
  trap - EXIT
fi

ACTUAL_SIZE="$(wc -c < "$NETWORK_PATH" | tr -d '[:space:]')"
if [[ "$ACTUAL_SIZE" != "$NETWORK_SIZE" ]]; then
  echo "ERROR: NGN network size mismatch: expected $NETWORK_SIZE, got $ACTUAL_SIZE" >&2
  exit 1
fi

printf '%s  %s\n' "$NETWORK_SHA256" "$NETWORK_PATH" | sha256sum --check --status || {
  echo "ERROR: NGN embedded network SHA-256 mismatch." >&2
  exit 1
}

echo "Verified NGN network: $NETWORK_PATH ($ACTUAL_SIZE bytes)"
