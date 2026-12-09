# NGN

NGN is a UCI chess engine written in Go by every LLM released since 2025, at
the request of Bryan Ehrlich. It started as an LLM benchmark and has become a
serious attempt at a top-10 chess engine and the top chess engine written in
Go. It brings together the best published techniques from the open-source
engines we know of, implemented in NGN's own code. Version 0.5.0 has a new tree
search and plays with a larger NGN-trained network embedded in the executable;
no sidecar is needed.

**How we're doing (November 29, 2026):** on the CCRL 40/15 single-CPU list, the
top 10 starts at 3610. NGN 0.4.0 is provisionally 3533 ±77 from 30 games: about
62nd, and roughly 77 Elo short of the top 10. Among engines written in Go it is
provisionally first, ahead of Rodent V 1.2 at 3469 ±18.

**NGN 0.5.0 (December 2, 2026)** is not rated by CCRL yet. In our own testing it
scores +183 Elo [+170, +197] over 1,000 games against 0.4.0 (10+0.1, one thread).

## Strength

**CCRL 40/15.** NGN 0.4.0 (1 CPU) is listed at **3533 ±77** from its first 30
games on the list computed November 27, 2026
([engine page](https://computerchess.org.uk/ccrl/4040/cgi/engine_details.cgi?print=Details&each_game=0&eng=NGN%200.4.0%2064-bit)).
That is provisional; CCRL ranks an entry once it has 200 games. NGN 0.3.0
(1 CPU) is ranked **#129 at 3424 ±30** from 205 games
([engine page](https://computerchess.org.uk/ccrl/4040/cgi/engine_details.cgi?print=Details&each_game=0&eng=NGN%200.3.0%2064-bit)).
NGN is not yet on the CCRL Blitz list.

**Where that is.** Counting each engine once, by its best version, 3533 would
place NGN about 62nd among single-CPU engines on the 40/15 list (about 72nd
counting multi-CPU builds). That is roughly 2020's state of the art: on the same
list Stockfish 11 (January 2020) is 3492 and Stockfish 12 (September 2020, the
first Stockfish with an NNUE network) is 3542. We're still pushing.

**Go.** We think NGN has passed Rodent V as the strongest chess engine written
in Go. On the November 27 list, NGN 0.4.0's 3533 is the highest rating of any
Go engine, ahead of Rodent V 1.2 at 3469 ±18; with 30 games the margin is still
wide. None of the engines rated above NGN is written in Go, as far as their
published sources show.

**0.5.0 against 0.4.0 (our own testing, 10+0.1, one thread):** +183 Elo [+170, +197] over 1,000 games.
CCRL has not rated 0.5.0 yet; the CCRL figures above are 0.4.0's and 0.3.0's.

**0.4.0 against earlier NGN (our own testing, 10+0.1, one thread):** +222
[+196, +248] Elo against 0.3.0 over 1,000 games, and +104 [+68, +140] against
the October 19 development build over 385 games. Before CCRL tested it, our
estimate for 0.4.0 on 40/15 was roughly 3450-3550.

**Earlier Blitz estimate, October 19 development build: about 3580 CCRL Blitz
(8 threads).** This is our own measurement, not an official rating. A 320-game
gauntlet at 10+0.1 with 8 threads against Koivisto 6.0, akimbo 1.0.0, Black
Marlin 9.0 and Berserk 12, using their CCRL Blitz 8CPU ratings as fixed anchors,
measured **3582 [3542, 3623]**. A longer 120+1 run against three of those
anchors stopped early at 368 games, at 3629 [3593, 3665].

For scale: CCRL 40/15 ratings run lower than Blitz ratings (the top of each
list, Stockfish 19, is 3650 on 40/15 and 3803 on Blitz). The same kind of local
calibration put 0.3.0 at 3462 against CCRL Blitz 1CPU anchors, and CCRL 40/15
now rates it 3424.

## 0.5.0 contents

- **Engine:** NGN search, board, move generation, hashing, time management and
  NNUE inference, with the Go runtime and standard library. No external Go modules.
  The default search is new in 0.5.0: a staged move picker, history and
  correction-history tables, and new pruning, reduction and extension rules.
  The previous search remains in the source; `SearchV2=0` selects it.
- **Network:** NGNN3, 8 mirrored king-context buckets × 768 piece-square inputs,
  1,280 hidden units per perspective (1280×2 SCReLU), 8 material output buckets.
  SHA-256 `c9983a6a48ca2300c0518d6a2891b0bc24cad85251c4d5f1e36eb0f42ba6cb4d`
  (15,772,292 bytes). NGN's PyTorch trainer trained it from scratch for 60
  epochs; no other engine's trained network is included. Its king-bucket layout
  is Rodent V's king-bucket table, credited in [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).
- **Training data:** public Leela Chess Zero training positions, search scores and
  game results, distributed by
  [official-stockfish/master-binpacks](https://huggingface.co/datasets/official-stockfish/master-binpacks)
  as the ODbL files farseerT76 and T60T70wIsRightFarseer; 0.4.0's T80 archive
  is not an input. The training record and corpus content pins are documented
  in [data provenance and method](docs/TRAINING-METHOD.md)
  and [data notice](LICENSES/TRAINING-DATA.txt).
- **Evaluation:** the embedded NGNN3 network is the default. `UseNNUE=false`
  selects NGN's classical evaluation. `EvalFile` can select another NGN network.
- **Source:** engine and trainer, small owned test fixtures, license texts,
  the PGO build profile, and the release network and parameter profile in
  `engine/candidate_assets/`. Research operations and opponent engines are excluded.

The engine uses published chess-programming techniques. [NOTICE](NOTICE) and
[docs/THIRD_PARTY.md](docs/THIRD_PARTY.md) credit the 0.5.0 king-bucket table and
preserve dated origins and named credits for earlier releases.
[Release notes](RELEASE-NOTES-v0.5.0.md) describe changes.

## UCI options

The 0.5.0 engine advertises these options at startup:

```text
option name Hash type spin default 128 min 1 max 1024
option name Threads type spin default 1 min 1 max 64
option name Move Overhead type spin default 100 min 0 max 5000
option name W2ScoreTime type spin default 0 min 0 max 1
option name OwnBook type check default false
option name EvalFile type string default <embedded>
option name UseNNUE type check default true
```

`W2ScoreTime` 1 scales the time budget by how the search score moves between
iterations; the default 0 leaves it off, as in 0.4.0.

Search and time-management parameters are not advertised but are still accepted by
`setoption`; start the engine with the environment variable `NGN_TUNABLES=1` to list
them all. `SearchV2` selects the search: 1 (the default) is the 0.5.0 search, 0 the
previous one. Tuning values are integer parameters; change them only for controlled
experiments.

Pondering is not advertised. If a GUI sends `go ponder` or `go infinite` anyway,
`bestmove` waits for `stop` or `ponderhit`.

## Build

Go 1.21.2 or newer is required. The commands below target x86-64-v3 (AVX2).

```sh
GOAMD64=v3 go build -trimpath -tags=ngn_candidate -ldflags "-X main.releaseVersion=0.5.0" -o ngn .
GOOS=windows GOARCH=amd64 GOAMD64=v3 go build -trimpath -tags=ngn_candidate -ldflags "-X main.releaseVersion=0.5.0" -o ngn.exe .
```

Every build embeds the release network and parameter profile,
`engine/candidate_assets/net.nnue` and `engine/candidate_assets/profile.txt`.
The `ngn_candidate` tag only changes the recorded build setting; it is in the
commands above because the release binaries were built with it.

For Android ARM64, the repository includes an ARMv8-A NEON backend for the
NGNN1 and compact int16 accumulator kernels. The 0.5.0 NGNN3 H1280 default
network is embedded into the engine executable; the build script downloads and
verifies its release-pinned 15,772,292-byte asset before compiling. Build with
Go 1.27.3 and CGO disabled:

```sh
bash scripts/fetch-release-network.sh
bash scripts/build-android-arm64.sh
```

The Android workflow runs the NEON differential tests on a native ARM64 runner,
checks the linked NEON instructions, and validates the Android PIE,
`/system/bin/linker64` interpreter and 16 KiB ELF segment alignment. NGNN7 and
NGP1 evaluator formats introduced in 0.5.0 retain their portable Go kernels on
ARM64 in this port. The default NGNN3 int16 network does not require DotProd.

For byte-identical builds from checkouts with different publication histories,
set `GOFLAGS=-buildvcs=false`; source archives contain no VCS metadata.
Use the same Go version, CGO setting and bundled `default.pgo` for comparisons.
The 0.5.0 release binaries were built with Go 1.27.3 and
`CGO_ENABLED=0 GOAMD64=v3 go build -trimpath -buildvcs=false -tags=ngn_candidate -ldflags "-X main.releaseVersion=0.5.0"`
(with `GOOS=windows GOARCH=amd64` for Windows). With those settings, this
source rebuilds them byte for byte: Linux `ngn` SHA-256 `1c47078666c7d3af78d4c9c18f7252ed335bdffc60fe7b96f213f90bfdb83199`,
Windows `ngn.exe` SHA-256 `3c2e78b9d158cfb8db7d1489f9ff24d26637c1536112913e2940eae1d89ab8ae`.

GPL-3.0-only; see [LICENSE](LICENSE) and [LICENSE-GRANT.txt](LICENSE-GRANT.txt).
