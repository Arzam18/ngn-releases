# NGN 0.5.0

NGN 0.5.0 is a UCI chess engine written in Go, with an NGN-trained network embedded in the executable.

- **New search:** 0.5.0's default tree search is new, written for this release: a staged move picker, history and correction-history tables, and new pruning, reduction and extension rules. The previous search is still in the source and can be selected with the unadvertised UCI option `SearchV2=0`.
- **Stronger:** 0.5.0 scores +183 Elo [+170, +197] over 1,000 games against 0.4.0 at 10+0.1 with one thread.
- **Bigger network:** 1,280 hidden units per side, up from 768. It was trained from scratch with NGN's own trainer for 60 epochs; no other engine's network is used. Its king-bucket layout is the king-bucket table from Rodent V by Naman Thanki and Pawel Koziol (GPL-3.0), credited in docs/THIRD_PARTY.md.
- **Training data:** two ODbL binpacks from official-stockfish/master-binpacks, farseerT76 and T60T70wIsRightFarseer, replace 0.4.0's T80 file. The method and corpus pins are in docs/TRAINING-METHOD.md and LICENSES/TRAINING-DATA.txt.
- **Threads:** Lazy SMP searches 4.0x as many nodes per second on 4 threads as on 1, and 6.4x on 8 threads.
- **Time management:** the engine always completes at least a one-ply search, even with a few milliseconds left. `go movetime` above 30 seconds is honored. `go mate N` searches to depth 2N, and a bare `go` searches until `stop`.
- **UCI:** the engine now advertises only its public options (Hash, Threads, Move Overhead, W2ScoreTime, OwnBook, EvalFile, UseNNUE). The search and time-management parameters are still accepted by `setoption`, and `NGN_TUNABLES=1` lists them. Under `go infinite` and `go ponder`, `bestmove` now waits for `stop` or `ponderhit`.
- **Downloads:** Windows and Linux builds for x86-64 with AVX2, plus the complete source. The network is embedded, so there is nothing else to install. SHA-256: Linux `ngn` 1c47078666c7d3af78d4c9c18f7252ed335bdffc60fe7b96f213f90bfdb83199, Windows `ngn.exe` 3c2e78b9d158cfb8db7d1489f9ff24d26637c1536112913e2940eae1d89ab8ae.
- **Defaults:** Threads 1 (Lazy SMP up to 64), Hash 128 MB (up to 1024), Move Overhead 100 ms, no pondering.
- **Reproducible:** the binaries rebuild byte for byte from this release's source with Go 1.27.3: `CGO_ENABLED=0 GOAMD64=v3 go build -trimpath -buildvcs=false -tags=ngn_candidate -ldflags "-X main.releaseVersion=0.5.0"`. A plain `go build` embeds the same network and parameter profile; the tag only changes the recorded build setting.

CCRL has not rated 0.5.0 yet; the README's CCRL figures are 0.4.0's and 0.3.0's.

GPL-3.0-only. Credits are in NOTICE and docs/THIRD_PARTY.md.
