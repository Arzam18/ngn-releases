# NGN 0.5.0 data and network method

The public source contains the current trainer, direct record reader, objective,
exporter and integer reference. It does not contain the corpora or checkpoints.
NGN 0.5.0 embeds NGNN3 H1280/KB8/NB8, SHA-256
`c9983a6a48ca2300c0518d6a2891b0bc24cad85251c4d5f1e36eb0f42ba6cb4d`.
It was trained from a fresh NGN initialization, with no resumed or
warm-started checkpoint, for 60 epochs on the T76 and T60/T70 corpora pinned
below; its final export is the embedded network. 0.4.0's H768 record and
weight lineage are retained below as history. The checkpoints and corpora are
not distributed in this source archive.
See `trainer/README.md` for complete NGNN1/2/3 layouts and reader behavior.

## H1280 training record

The inputs are `t76.bf` and `t60t70.bf` only, pinned in the table at the end;
the T80 corpus is not an input. Their sources are described in the next
section. Third-party-evaluated positions are permitted training inputs. The
record specifies NGNN3 (format 3); H=1280, KB=8, NB=8; king map
`trainer/kb_maps/recipe-v2.json` with the king factorizer; batch 16384;
learning rate 0.0002; 60 epochs × 735 million positions; weight decay 0.01;
WDL lambda 0.90; K=400; cosine decay to 0.0025; BF16; seed 20261115; archive
holdout modulus 1024 and split seed 20261006. Over the run the trainer
presented about 37.19 billion T76 positions and 6.91 billion T60/T70 positions.
All 60 epochs are logged, the final validation loss is 0.003819, and the best
and final exports are the same file, which is the embedded network.
The king map is Rodent V's king-bucket table, credited in
[THIRD_PARTY](THIRD_PARTY.md). The run used the NGN trainer snapshot of
2026-11-18. The public `trainer/` is that snapshot without its unused binpack decoder (`trainer/binpack/`); files the snapshot did not change since 0.4.0 keep their published 0.4.0 text.
No third-party trained network or optimizer is an input.

## T76 and T60/T70 sources

Source: official-stockfish/master-binpacks revision
`1e095a758c630bc58d0b6dac4da44fcd38ac89c2`, the same revision as the T80 file
below. Files: `farseerT76.binpack`, 6,141,321,549 bytes, SHA-256
`255956f2d28d78e5eb050aa542d768b0d8e0667ea09bb250effc83706f26da54`; and `T60T70wIsRightFarseer.binpack`, 32,981,564,118
bytes, SHA-256 `8c329b988c02bdf4ccc13b3cc627f69531b8b6bb1719f17f775f49476d045c70`.
ODbL 1.0 applies independently of the engine/model GPL grant.

Their altered forms are `t76.bf` and `t60t70.bf`, in the same record format as
the T80 output below. The same score map (`data-method/score-map.json`) and the
same conflict-key exclusion as the T80 transformation apply to them.
They were converted by the same converter as the T80 pass (sfbinpack 0.6.4 decoder), with the same position rules: quiet, not-in-check positions from train-split chains, without VALUE_NONE scores. Every eligible T76 position was kept; T60/T70 was sampled at 35 per mille by a seeded draw. Before the score map, raw scores were scaled to match the T80 score distribution (x1.0105 for T76, x0.9998 for T60/T70). The outputs hold 1,738,363,377 and 322,952,536 32-byte records.
The same two altered files were also inputs to 0.4.0's H768 network.

## Historical T80 transformation (2026-09-24)

Source: official-stockfish/master-binpacks revision
`1e095a758c630bc58d0b6dac4da44fcd38ac89c2`, file
`test80-2022-08-aug-16tb7p.v6-dd.min.binpack`, 10,809,713,086 bytes,
SHA-256 `0d22957b8d4f0f8e6f2913be7b744b2dab5178c3563e0f916312d0d94c28b92b`.
ODbL 1.0 applies independently of the engine/model GPL grant.

The September decoder used sfbinpack 0.6.4. It kept quiet, not-in-check
train-split positions, rejected conflicting network-input keys using the Rodent
V1.2 layout (Naman Thanki and Pawel Koziol), dropped VALUE_NONE=32002, and
applied a monotone 64-knot score mapping calibrated on Stockfish 18 positions.
Scatter split seed: 26092001; bucket seed: 2026092401; 256 buckets;
gather seed: 2026092402. Output: 2,374,290,033 STM-normalized 32-byte boards,
SHA-256 `270f65bdf9f5c948160cae5330030a60f99e94383de2a290b565ae7aad7cde26`.
The current direct reader interprets this published layout without importing
the decoder. This data lineage is separate from engine implementation lineage.

The original conflict-key input (210,844,800 bytes, SHA-256
`bff4bd784b3431559c843ce7762700e49ad02fd1930f772d7f42c015fccdf857`),
exact older decoder and historical supplemental method archive are not included.
The retained score map is `data-method/score-map.json`, byte-identical to the
recorded source. This document is a method description, not a claim that the
historical altered database can be reproduced from this archive alone.

## H768 training record (0.4.0)

NGN 0.4.0 embedded NGNN3 H768/KB8/NB8, SHA-256
`2dcb6d936c0275927cb9e881f42e22558e618ad7e6fd998df6c4e5046d42c443`.
The verified lineage starts with NGN trainer revision `7ef9821`, a fresh
H512 initialization (resume null, seed 20261006), and 115 epochs. Its export
SHA-256 is `812152293dad04184599b2f9ab82779168e6e134b221de136d8f8daae86d9f22`;
its checkpoint SHA-256 is
`eb774fa78a6c30def4a336e5f1f3c46258a89c63774065161dc8e885f4c36c39`.
H768 widens that checkpoint and trains for 30 further epochs.

The preserved manifest names T80 corpus-a1, T76 and T60/T70 inputs in that order.
The corpus content identities are pinned below; the complete historical corpus
build inputs are not distributed. Third-party-evaluated positions are permitted
training inputs. The manifest records archive holdout modulus
1024 and split seed 20261006; H=768, KB=8, NB=8; batch 16384; learning rate
0.0002; 30 epochs × 256,000,000 positions; weight decay 0.01; WDL lambda 0.75;
K=400; cosine decay to 0.1; BF16; seed 20261006; keep-best-only. The recorded
entry point loads `widened.pt`; it is not the generic trainer's fresh-start CLI.
Current `trainer/train.py` and `trainer/model.py` show the training objective;
`trainer/archive.py` defines content-hash holdout and bounded block reads.
The export record reports byte-identical reexport and 20 integer parity cases.
Sanitized semantic records and those parity cases are in `data-method/`.
No new training, corpus fetch or strength experiment was run for the 0.4.0 source.

## H768 weight lineage (0.4.0) and corpus pins

The widening script checks the H512 checkpoint hash above, copies all 512 old
hidden weights and biases, copies both perspectives of the output weights and
the output biases, and preserves the king map. It seeds the added hidden weights
with 20261104 and initializes their output weights and biases to zero. Comparison
of the two integer exports confirms every retained value and every zero output.
The training entry point loads `widened.pt` strictly into NGN's model before
training. The final export matches the embedded network byte for byte.
The H768 config's resume-null field alone does not describe that injected load.
This verifies NGN weight lineage; it does not claim that the full historical
training run can be reproduced from the public archive alone.

Paths below are portable record identifiers; byte counts and hashes identify
corpus content. H512 uses T80, T76 and T74full; H768 uses T80, T76 and T60/T70;
H1280 uses T76 and T60/T70.
No third-party trained network or optimizer is an input to any of these networks.

| Corpus path | Bytes | SHA-256 |
| --- | ---: | --- |
| `corpus-a1/train-archive.bf` | 75977281056 | `270f65bdf9f5c948160cae5330030a60f99e94383de2a290b565ae7aad7cde26` |
| `session19-data/t76.bf` | 55627628064 | `a9ad07afcfeefca0d3080a2ac06657e334bf47645448ca183b51202f4412f8b3` |
| `session57-data-step2/t74full.bf` | 183371624416 | `dffe7f87cfc40b7e46bf2cf1fb0b1b203f6cc2eb63d94267d223f45bb6c2533d` |
| `session138-net/t60t70.bf` | 10334481152 | `421e8044023205f234586545a90bcdbd550ee2cdd941fc85c64bd055dfa33364` |
