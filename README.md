# NGN

NGN is a UCI chess engine written in Go by every LLM released since 2025, at
the request of Bryan Ehrlich. It started as an LLM benchmark and has become a
serious attempt at a top-10 chess engine and the top chess engine written in
Go. It brings together the best published techniques from the open-source
engines we know of, implemented in NGN's own code. Version 0.6.0 has a new
network that sees which pieces attack which, a faster search and Syzygy
tablebase support. The network is embedded in the executable; no sidecar is
needed.

**How we're doing (December 29, 2026):** NGN 0.6.0 is on CCRL 40/15, at 3587 ±110 from its first 12 games.
That is provisional, and 24 Elo short of the single-CPU top 10, which starts at
3611. It is 10th of 21 on [Ipman Chess](https://ipmanchess.yolasite.com/r9-7945hx-ai-engines.php)'s
list of AI-assisted engines, after 9,000 games. NGN 0.5.0 is ranked on both CCRL
lists, 65th among single-CPU engines on each: 3539 ±17 from 700 games on 40/15
and 3641 ±15 from 1,060 games on Blitz. Among engines written in Go it is first
on both, ahead of Rodent V 1.2.

Downloads for Windows, Linux, ARM Linux and Android are on the
[release page](https://github.com/ehrlich-b/ngn-releases/releases/tag/v0.6.0).

## Strength

**CCRL 40/15.** NGN 0.6.0 (1 CPU) is listed at **3587 ±110** from its first 12
games on the list computed December 29, 2026
([engine page](https://computerchess.org.uk/4040/cgi/engine_details.cgi?print=Details&each_game=0&eng=NGN%200.6.0%2064-bit)).
All 12 were draws, against engines rated 3581 to 3638. That is provisional; CCRL
ranks an entry once it has 200 games. NGN 0.5.0 (1 CPU) is ranked
**#77 at 3539 ±17** from 700 games
([engine page](https://computerchess.org.uk/4040/cgi/engine_details.cgi?print=Details&each_game=0&eng=NGN%200.5.0%2064-bit)).
That counts each engine once, by its best version. Among single-CPU engines it
is 65th; the top 10 there starts at 3611. NGN 0.3.0 (1 CPU) is at 3430 ±28 from
235 games.

**CCRL Blitz.** NGN 0.5.0 (1 CPU) is ranked **#74 at 3641 ±15** from 1,060 games
on the list computed December 25, 2026
([engine page](https://computerchess.org.uk/404/cgi/engine_details.cgi?print=Details&each_game=0&eng=NGN%200.5.0%2064-bit)).
Among single-CPU engines it is 65th; the top 10 there starts at 3759. 0.6.0
isn't on this list yet.

**Ipman Chess.** NGN 0.6.0 is **10th of 21** on
[Ipman's list of AI-assisted engines](https://ipmanchess.yolasite.com/r9-7945hx-ai-engines.php)
(December 29, 2026), counting each engine once, by its best version. It scored
54.0% over 9,000 games at one second a move on a Ryzen 9 7945HX: 1,471 wins,
6,771 draws and 758 losses. Its rating there is 3562, and 0.5.0's is 3469. The
list has its own scale, so the numbers don't compare with CCRL's. Stockfish is
first on it, at 3647.

**Where that is.** On CCRL 40/15, 0.5.0's 3539 is level with 2020's state of the
art: on the same list Stockfish 11 (January 2020) is 3491 and Stockfish 12
(September 2020, the first Stockfish with an NNUE network) is 3542. 0.6.0's
early 3587 would be about 31st among single-CPU engines if it held. We're still
pushing.

**Go.** NGN is the highest-rated chess engine written in Go on both CCRL Blitz
and CCRL 40/15. On Blitz, NGN 0.5.0's 3641 ±15 is ahead of Rodent V 1.2 at
3544 ±13. On 40/15, its 3539 ±17 is ahead of Rodent V 1.2 at 3469 ±18. The error
ranges don't overlap on either list. None of the engines rated above NGN is written in Go, as
far as their published sources show.

**0.6.0 against engines near 10th place (our own testing).** This build scored 48.7% over 300 games against Crownd 1.0, Hobbes 4.0, Integral v8, pawnocchio 2.0.1 and Viridithas 20.0.0: 2 wins, 288 draws and 10 losses, or -9 Elo [-18, -2]. Those five are 8th to 13th on CCRL's 40/15 single-CPU list, at 3608 to 3611. The games were one thread at 40 moves in 450 seconds on a Ryzen 7 9800X3D, about CCRL's 40/15 pace, with 3-5-piece tablebases except against Hobbes. This is not a CCRL rating.

**0.6.0 against 0.5.0 (our own testing, 60+0.5, one thread):** +66.8 Elo
[+54, +80] over 400 games, without tablebases. The release build searches about 1.5 times as
many positions a second as the build that played that match (about 1.4 times on
processors without AVX-512), and picks the same moves in a 100-position check.

**0.5.0 against 0.4.0 (our own testing, 10+0.1, one thread):** +183 Elo [+170, +197] over 1,000 games.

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

For scale: CCRL 40/15 ratings run lower than Blitz ratings (Stockfish 19 is
3649 on 40/15 and 3805 on Blitz). The same kind of local calibration put 0.3.0
at 3462 against CCRL Blitz 1CPU anchors, and CCRL 40/15 now rates it 3430.

## 0.6.0 contents

- **Engine:** NGN search, board, move generation, hashing, time management and
  NNUE inference, with the Go runtime and standard library. No external Go modules.
  The search is tuned further than 0.5.0's and runs faster. Syzygy tablebase probing in `internal/syzygy` is MIT-licensed
  code by Ronald de Man, basil00 and Jon Dart. No tablebase files are included.
- **Network:** 768 hidden units per perspective. The inputs are pieces on squares
  with 16 mirrored king buckets, 1,488 pawn pairs and 50,416 piece threats; the
  output has 8 material buckets. SHA-256
  `a3b04ca8cf9e2724a8f0fbaa202093c0154eb5fa9f10ee4a41faec4743ac3f68`
  (60,382,628 bytes). NGN's PyTorch trainer trained it from scratch; no other
  engine's trained network is included. The design, inputs and layers both, is
  Stockfish's, credited in [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).
- **Training data:** 9.0 billion positions scored by Stockfish and Leela Chess
  Zero, from
  [official-stockfish/master-binpacks](https://huggingface.co/datasets/official-stockfish/master-binpacks)
  and [linrock/test80-2024](https://huggingface.co/datasets/linrock/test80-2024).
  Files, hashes and licenses are in [docs/TRAINING-DATA.md](docs/TRAINING-DATA.md);
  every change made to them is in [docs/TRAINING-METHOD.md](docs/TRAINING-METHOD.md).
- **Evaluation:** the embedded network is the default. `UseNNUE=false`
  selects NGN's classical evaluation. `EvalFile` can select another NGN network.
- **Source:** engine and trainer, small owned test fixtures, license texts,
  the PGO build profile, and the release network and parameter profile in
  `engine/candidate_assets/`. Research operations and opponent engines are excluded.

The engine uses published chess-programming techniques. [NOTICE](NOTICE) and
[docs/THIRD_PARTY.md](docs/THIRD_PARTY.md) carry the credits for this release and
preserve dated origins and named credits for earlier releases.
[Release notes](RELEASE-NOTES-v0.6.0.md) describe changes.

## UCI options

The 0.6.0 engine advertises these options at startup:

```text
option name Hash type spin default 128 min 1 max 1024
option name Threads type spin default 1 min 1 max 64
option name MultiPV type spin default 1 min 1 max 64
option name SyzygyPath type string default <empty>
option name SyzygyProbeDepth type spin default 1 min 1 max 100
option name Syzygy50MoveRule type check default true
option name SyzygyProbeLimit type spin default 7 min 0 max 7
option name Move Overhead type spin default 100 min 0 max 5000
option name W2ScoreTime type spin default 0 min 0 max 1
option name OwnBook type check default false
option name EvalFile type string default <embedded>
option name UseNNUE type check default true
option name PP3WideThreats type check default true
```

`SyzygyPath` is a folder of Syzygy tablebase files. `PP3WideThreats` must stay on
with the embedded network. `W2ScoreTime` 1 scales the time budget by how the
search score moves between iterations; the default 0 leaves it off.

The search's own settings are fixed in the release build, which is part of its
speed. To change them for an experiment, build without the `ngn_candidate` tag;
`setoption` then accepts them, and the environment variable `NGN_TUNABLES=1`
lists them.

Pondering is not advertised. If a GUI sends `go ponder` or `go infinite` anyway,
`bestmove` waits for `stop` or `ponderhit`.

## Build

Go 1.21.2 or newer and Python 3 are required. The release build targets
x86-64-v3 (AVX2) and embeds the network and parameter profile from
`engine/candidate_assets/`:

```sh
python3 scripts/build_candidate.py build --goos linux --net engine/candidate_assets/net.nnue \
  --profile engine/candidate_assets/profile.txt --out ngn --no-vcs
```

For Windows, use `--goos windows --out ngn.exe`. A plain `go build` also works
and searches the same way, but it's slower.

The 0.6.0 release binaries were built with Go 1.27.3. With that version, this
source rebuilds them byte for byte: Linux `ngn` SHA-256 `5cadb94b0f2de8c45fb21020178fdd06b9efdbfb09ef1f5c17e20dea62129379`,
Windows `ngn.exe` SHA-256 `d651e7011ea7539db3f3b4838d763a5c0210ddcecc7eedc52e9546c256330db9`.

GPL-3.0-only; see [LICENSE](LICENSE) and [LICENSE-GRANT.txt](LICENSE-GRANT.txt).
