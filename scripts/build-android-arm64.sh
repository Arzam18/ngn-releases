#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ENGINE_VERSION="0.6.0"
NETWORK_SHA256="a3b04ca8cf9e2724a8f0fbaa202093c0154eb5fa9f10ee4a41faec4743ac3f68"
PROFILE_SHA256="a7c3840feba68728d039a973b924e1444bd8b025165efa52d3e668aae8a3c665"
OUTPUT="${1:-$ROOT/build/ngn-${ENGINE_VERSION}-android-arm64-neon}"
OUTPUT_DIR="$(dirname "$OUTPUT")"
mkdir -p "$OUTPUT_DIR"

bash scripts/fetch-release-network.sh

test -s default.pgo
test -s engine/candidate_assets/net.nnue
test -s engine/candidate_assets/profile.txt
test -s engine/ngnn1_kernels_arm64.go
test -s engine/ngnn1_kernels_arm64.s
test -s engine/ngnn_compact_kernels_arm64.go
test -s engine/ngnn_compact_kernels_arm64.s
test -s engine/ngnn_kernels_arm64_test.go

actual_profile_hash="$(sha256sum engine/candidate_assets/profile.txt | awk '{print $1}')"
if [[ "$actual_profile_hash" != "$PROFILE_SHA256" ]]; then
  echo "ERROR: NGN 0.6.0 profile SHA-256 mismatch: expected $PROFILE_SHA256, got $actual_profile_hash" >&2
  exit 1
fi

actual_net_hash="$(sha256sum engine/candidate_assets/net.nnue | awk '{print $1}')"
if [[ "$actual_net_hash" != "$NETWORK_SHA256" ]]; then
  echo "ERROR: NGN 0.6.0 network SHA-256 mismatch: expected $NETWORK_SHA256, got $actual_net_hash" >&2
  exit 1
fi

go version

# NGN 0.6.0's NGP2 v4 model still uses the NGNN feature-transformer
# accumulators. ARMv8-A provides Advanced SIMD (NEON); no DotProd/i8mm ISA
# is required. NGP2's newer heads and threat bookkeeping retain Go paths.
UNSTRIPPED="${OUTPUT}.unstripped"
STRIPPED="${OUTPUT}.stripped"
DISASSEMBLY="${OUTPUT}.neon-disassembly.txt"
trap 'rm -f "$UNSTRIPPED" "$STRIPPED" "$DISASSEMBLY"' EXIT

GOOS=android \
GOARCH=arm64 \
GOARM64=v8.0 \
CGO_ENABLED=0 \
GOFLAGS=-buildvcs=false \
go build \
  -trimpath \
  -tags=ngn_candidate \
  -pgo=default.pgo \
  -buildmode=pie \
  -ldflags="-R 0x4000 -X main.releaseVersion=${ENGINE_VERSION}" \
  -o "$UNSTRIPPED" \
  .

# Confirm the linked image actually contains NGN's AArch64 NEON kernels before
# stripping symbol/debug metadata from the engine-only release artifact.
go tool objdump \
  -s 'github.com/ehrlich-b/ngn/engine\.(ngnn1(AddRow|SubRow|MoveRows|CaptureRows|CastleRows|Dot)|ngnn16(AddRow|SubRow|MoveRows|Dot))' \
  "$UNSTRIPPED" > "$DISASSEMBLY"

for instruction in VLD1 VST1 VADD VSUB VSMAX VSMIN VMUL VSXTL; do
  grep -q "$instruction" "$DISASSEMBLY" || {
    echo "ERROR: expected ARM64 NEON instruction $instruction is missing from the linked binary." >&2
    exit 1
  }
done

GOOS=android \
GOARCH=arm64 \
GOARM64=v8.0 \
CGO_ENABLED=0 \
GOFLAGS=-buildvcs=false \
go build \
  -trimpath \
  -tags=ngn_candidate \
  -pgo=default.pgo \
  -buildmode=pie \
  -ldflags="-R 0x4000 -s -w -X main.releaseVersion=${ENGINE_VERSION}" \
  -o "$STRIPPED" \
  .

cp "$STRIPPED" "$OUTPUT"
printf 'Built NGN %s for Android arm64-v8a (ARMv8-A NEON): %s\n' "$ENGINE_VERSION" "$OUTPUT"
