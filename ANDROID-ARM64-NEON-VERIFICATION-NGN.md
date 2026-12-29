# NGN 0.6.0 Android ARM64 NEON verification

## Source migration

This port is based on the uploaded NGN 0.6.0 source and the older adapted NGN
Android source. Only the architecture-specific kernel files and their generic
build constraints are carried forward. The 0.6.0 search, evaluation, network
loader, NGP2 implementation and release files remain the new-source versions.

The 0.6.0 model is NGP2 v4. Its 768-wide feature transformer continues to call
the NGNN1 accumulator operations. When compact input is proven safe, the
compact int16 accumulator path also uses NEON. The new `ngnn16RefreshRows`
call site introduced in 0.6.0 is implemented by applying the NEON add/sub row
kernels to the removed and added PP3Wide rows.

## Embedded model

The source ZIP omits `engine/candidate_assets/net.nnue`, but
`engine/default_net_candidate.go` embeds that path. The expected 0.6.0 model
SHA-256 is:

`a3b04ca8cf9e2724a8f0fbaa202093c0154eb5fa9f10ee4a41faec4743ac3f68`

`scripts/fetch-release-network.sh` downloads the raw upstream asset and
verifies this digest. The profile is verified separately against the SHA-256
of the `profile.txt` included in the uploaded 0.6.0 source archive:

`a7c3840feba68728d039a973b924e1444bd8b025165efa52d3e668aae8a3c665`

## CI gates

1. A native ARM64 runner executes `go test -short ./...` and `go vet ./...`
   with `GOARM64=v8.0`. This runs the ARM64 differential tests against the Go
   reference kernels.
2. The same runner builds the native ARM64 release candidate and checks UCI
   startup and the embedded-model SHA-256 line.
3. An x86-64 runner cross-compiles the engine for Android ARM64 with Go 1.27.3,
   CGO disabled, the source-provided `default.pgo` profile, PIE output and
   16 KiB linker rounding. No PGO training run is attempted on the
   cross-target Android executable.
4. The build script inspects the linked unstripped binary for the NEON row and
   dot-kernel instructions before writing the stripped artifact.
5. The workflow verifies AArch64 ELF type, `/system/bin/linker64`, 16 KiB
   `PT_LOAD` alignment and absence of dynamic shared-library dependencies.

The CI run and a physical Android device test are required before the port can
be called successful. The NEON implementation does not claim DotProd or i8mm.
