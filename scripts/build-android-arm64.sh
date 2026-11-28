#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ENGINE_VERSION="0.4.0"
OUTPUT="${1:-$ROOT/build/ngn-${ENGINE_VERSION}-android-arm64-neon}"
OUTPUT_DIR="$(dirname "$OUTPUT")"
mkdir -p "$OUTPUT_DIR"

bash scripts/fetch-release-network.sh

test -s default.pgo
test -s engine/nets/ngn-h768-2dcb6d93.nnue
test -s go.mod
test -s engine/ngnn1_kernels_arm64.s
test -s engine/ngnn_compact_kernels_arm64.s

go version

# NGN is pure Go: the Android Go toolchain produces a PIE directly. ARMv8-A
# AArch64 guarantees Advanced SIMD (NEON); NGN does not require DotProd.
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
  -pgo=default.pgo \
  -buildmode=pie \
  -ldflags="-R 0x4000 -X main.releaseVersion=${ENGINE_VERSION}" \
  -o "$UNSTRIPPED" \
  .

# Confirm that the linked executable contains NGN's ARM64 NEON kernels before
# stripping symbol/debug metadata from the engine-only release artifact.
go tool objdump \
  -s 'github.com/ehrlich-b/ngn/engine\.(ngnn1(AddRow|SubRow|MoveRows|Dot)|ngnn16(AddRow|SubRow|MoveRows|Dot))' \
  "$UNSTRIPPED" > "$DISASSEMBLY"

for instruction in VLD1 VST1 VADD VSUB VSMAX VSMIN VMUL VSXTL; do
  grep -q "$instruction" "$DISASSEMBLY" || {
    echo "ERROR: expected ARM64 NEON instruction $instruction is missing from the linked binary." >&2
    exit 1
  }
done

# Use Go's own linker to strip the final AArch64 executable. Host GNU strip
# installations are not consistently built with AArch64 BFD support.
GOOS=android \
GOARCH=arm64 \
GOARM64=v8.0 \
CGO_ENABLED=0 \
GOFLAGS=-buildvcs=false \
go build \
  -trimpath \
  -pgo=default.pgo \
  -buildmode=pie \
  -ldflags="-R 0x4000 -s -w -X main.releaseVersion=${ENGINE_VERSION}" \
  -o "$STRIPPED" \
  .

cp "$STRIPPED" "$OUTPUT"
printf 'Built NGN %s for Android arm64-v8a (ARMv8-A NEON): %s\n' "$ENGINE_VERSION" "$OUTPUT"
