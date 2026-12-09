# NGN 0.5.0 Android ARM64 NEON verification notes

## Source comparison

The uploaded archive contained two sources. The older Android version is NGN
0.4.0 and already contained ARM64 assembly kernels, an Android build script,
a pinned-network fetch script, and an Android GitHub Actions workflow. The new
source is NGN 0.5.0. The port carries the architecture-specific code forward
without replacing 0.5.0 search/evaluation files with 0.4.0 versions.

The new source adds NGNN7 and paired NGP1 evaluator formats and new AVX2/AVX-512
code paths. On ARM64 those new evaluator formats currently compile and use the
existing portable Go fallback. The shipped 0.5.0 default model is NGNN3 H1280,
which continues to use the carried-forward NEON int16 kernels.

## Required embedded network

The archive did not include `engine/candidate_assets/net.nnue`, despite
`engine/default_net_candidate.go` embedding that path. The source documentation
pins the release asset at 15,772,292 bytes and SHA-256
`c9983a6a48ca2300c0518d6a2891b0bc24cad85251c4d5f1e36eb0f42ba6cb4d`.
`scripts/fetch-release-network.sh` fetches the exact raw release path and
checks both values. The Android workflow runs this step before `go test` or
`go build`. It does not use the old 0.4.0 H768 network.

## Kernel selection

Regular ARM64 builds select `ngnn1_kernels_arm64.go/.s` and
`ngnn_compact_kernels_arm64.go/.s`. The generic files' build constraints now
exclude ordinary ARM64 builds, while `purego` and `race` continue selecting the
generic Go implementation. The new NGNN7 and paired NGP1 generic kernel files
remain selected on ARM64; no DotProd code is introduced.

## Local checks performed

- `go test -run '^$' ./...` compile-only host package check with temporary
  placeholder `candidate_assets/net.nnue`: passed.
- `go vet ./...`: passed.
- Linux/ARM64 `go test -c ./engine`: passed and produced an AArch64 test binary.
- Android/ARM64 Go build with Go 1.23.2, `-pgo=off`, CGO disabled and 16 KiB
  linker rounding: passed.
- Android ELF header: `ELF64`, `DYN`, `AArch64`.
- Android interpreter: `/system/bin/linker64`.
- Every `PT_LOAD` alignment: `0x4000`.
- Dynamic table: no `DT_NEEDED` dependencies.
- Unstripped binary disassembly: the expected ARM64 NGNN1 and compact
  assembly symbols were linked; all requested NEON mnemonics were observed.
- Temporary network fixture was removed after compile checks. It is not part of
  the deliverable archives.

## Still required

- Workflow downloads and validates the real v0.5.0 network.
- Go 1.27.3 native ARM64 differential tests and `go vet` in Actions.
- Go 1.27.3 Android PGO build and CI ELF checks.
- DroidFish/device UCI startup, NNUE load, and search test.
