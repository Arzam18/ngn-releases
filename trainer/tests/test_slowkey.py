"""Small arithmetic, symmetry, cache-input and decision controls."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from trainer.king_buckets import DEFAULT_MAP
from trainer.model import NGNN, decode_gpu
from trainer.ngnp import RECORD_DTYPE, Position, Shards, decode_record, encode_record
from trainer.slowkey import (ARMS, SlowNGNN, decision, load_data, modulation_parameters,
                             parser, pawn_keys, screen_decision, sha256, slow_inputs, train_one)
from trainer.tests.synthetic import random_records
from trainer.tests.test_ngnn3 import positions


def raw(records, device="cpu"):
    return torch.from_numpy(records.view(np.uint8).reshape(-1, 32).copy()).to(device)


def transform(records, flip=56, swap=True):
    output = []
    for record in records:
        p = decode_record(record)
        p = Position(p.squares ^ flip, (p.pieces + 6) % 12 if swap else p.pieces,
                     1 - p.stm if swap else p.stm)
        output.append(encode_record(p, -int(record["score"]) if swap else int(record["score"]),
                                    2 - int(record["result"]) if swap else int(record["result"])))
    return np.asarray(output, dtype=RECORD_DTYPE)


class SlowKeyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_none_identical_on_1000_positions(self):
        records = random_records(1000, np.random.default_rng(41))
        for hidden, buckets, mapping in ((768, 8, DEFAULT_MAP), (1024, 8, DEFAULT_MAP), (32, 1, None)):
            torch.manual_seed(53)
            original = NGNN(hidden, buckets, mapping)
            rng = torch.get_rng_state().clone()
            torch.manual_seed(53)
            model = SlowNGNN(hidden, buckets, mapping, "none")
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertEqual(set(original.state_dict()), set(model.state_dict()))
            for key in original.state_dict():
                self.assertTrue(torch.equal(original.state_dict()[key], model.state_dict()[key]), key)
            features, stm, _, _, bucket = decode_gpu(raw(records), buckets, original.king_map, original.king_buckets)
            with torch.no_grad():
                self.assertTrue(torch.equal(original(features, stm, bucket), model(features, stm, bucket)))
        parsed = parser().parse_args(["--manifest", "m", "--out", "o", "--slow-key", "none"])
        self.assertEqual(parsed.slow_key, "none")

    def check_mirrors(self, device):
        # Every own-king square, both turns, asymmetric material and promotions.
        records = np.asarray([encode_record(p, i * 3 - 100, i % 3) for i, p in enumerate(positions())], dtype=RECORD_DTYPE)
        original = raw(records, device)
        for arm in ARMS:
            torch.manual_seed(7)
            model = SlowNGNN(hidden=32, slow_key=arm).to(device)
            # Exercise learned nonzero modulation, not just the zero-lift path.
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name not in ("w1", "b1", "o", "ob"):
                        p.normal_(0, 0.03)
                def values(r):
                    f, s, score, result, b = decode_gpu(r, 8, model.king_map, model.king_buckets)
                    return model(f, s, b, slow_inputs(r)), score, result
                expected, score, result = values(original)
                for flip, swap in ((56, True), (7, False), (63, True)):
                    reflected = raw(transform(records, flip, swap), device)
                    actual, s, r = values(reflected)
                    torch.testing.assert_close(expected, actual, rtol=1e-5, atol=2e-4, msg=arm)
                    torch.testing.assert_close(score, s)
                    torch.testing.assert_close(result, r)

    def test_colour_and_file_mirrors_cpu(self):
        self.check_mirrors("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_colour_and_file_mirrors_cuda(self):
        self.check_mirrors("cuda")

    def test_descriptor_matches_reference_and_only_slow_features(self):
        records = random_records(12, np.random.default_rng(89))
        descriptor, counts = slow_inputs(raw(records))
        for i, record in enumerate(records):
            p = decode_record(record)
            for perspective in (0, 1):
                expected = np.zeros((2, 2, 64), np.float32)
                expected_counts = np.zeros((2, 5), np.int64)
                king = int(p.squares[p.pieces == (5 + 6 * perspective)][0]) ^ (56 * perspective)
                mirror = 7 if king % 8 >= 4 else 0
                for square, code in zip(p.squares, p.pieces):
                    colour, kind = int(code) // 6 != perspective, int(code) % 6
                    if kind < 5:
                        expected_counts[int(colour), kind] += 1
                    if kind in (0, 5):
                        expected[int(colour), int(kind == 5), int(square) ^ (56 * perspective) ^ mirror] = 1
                row = perspective * len(records) + i
                np.testing.assert_array_equal(descriptor[row, :256], expected.reshape(-1))
                np.testing.assert_array_equal(counts[row], expected_counts.reshape(-1))
        p = decode_record(records[0])
        i = np.flatnonzero((p.pieces % 6 > 0) & (p.pieces % 6 < 5))[0]
        free = next(s for s in range(64) if s not in p.squares)
        p.squares[i] = free
        moved = np.asarray([encode_record(p, 0)], dtype=RECORD_DTYPE)
        a, b = slow_inputs(raw(records[:1])), slow_inputs(raw(moved))
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, b)))

    def test_all_arms_train_and_capacity_matches(self):
        records = random_records(16, np.random.default_rng(22))
        baseline = sum(p.numel() for p in SlowNGNN(hidden=32).parameters())
        for arm in ARMS[1:]:
            model = SlowNGNN(hidden=32, slow_key=arm)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
            f, s, _, _, b = decode_gpu(raw(records), 8, model.king_map, model.king_buckets)
            model(f, s, b, slow_inputs(raw(records))).square().mean().backward()
            optimizer.step()
            # A second step opens the zero-initialized head's tower gradients.
            optimizer.zero_grad(set_to_none=True)
            model(f, s, b, slow_inputs(raw(records))).square().mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()), arm)
            if arm in ("capacity", "pawn-out"):
                self.assertEqual(sum(p.numel() for p in model.parameters()) - baseline, modulation_parameters(32))

    def test_pawn_keys_group_symmetries_but_ignore_kings(self):
        records = random_records(12, np.random.default_rng(71))
        keys = pawn_keys(records)
        self.assertEqual(keys, pawn_keys(transform(records)))
        self.assertEqual(keys, pawn_keys(transform(records, 7, False)))
        p = decode_record(records[0])
        free = next(s for s in range(64) if s not in p.squares)
        p.squares[np.flatnonzero(p.pieces == 5)[0]] = free
        self.assertEqual(keys[0], pawn_keys(np.asarray([encode_record(p, 0)], dtype=RECORD_DTYPE))[0])

    def test_manifest_rejects_game_and_pawn_leakage(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            records = random_records(6, np.random.default_rng(77))
            manifest = {}
            def write(split, rows, ids):
                r, g = path / (split + ".ngnp"), path / (split + ".npy")
                rows.tofile(r)
                np.save(g, ids)
                manifest[split] = {"records": r.name, "games": g.name, "count": len(rows),
                                   "sha256": sha256(r), "games_sha256": sha256(g)}
                (path / "manifest.json").write_text(json.dumps(manifest))
            write("train", records[:3], np.asarray([1, 1, 2]))
            write("game", records[3:], np.asarray([3, 3, 4]))
            write("unseen", records[3:4], np.asarray([3]))
            load_data(path / "manifest.json")
            write("unseen", transform(records[:1]), np.asarray([3]))
            with self.assertRaisesRegex(ValueError, "leaks training pawn"):
                load_data(path / "manifest.json")
            write("unseen", records[3:4], np.asarray([3]))
            write("game", records[3:], np.asarray([2, 3, 4]))
            with self.assertRaisesRegex(ValueError, "leaks training games"):
                load_data(path / "manifest.json")

    def test_go_requires_same_arm_to_win_both_sets_and_controls(self):
        runs = [{"arm": arm, "hidden": hidden, "history": [{"game_loss": loss, "unseen_loss": loss}]}
                for arm, hidden, loss in [("none", 768, .1), ("none", 1024, .08)]
                + [(a, 768, .09) for a in ARMS[1:]]]
        self.assertEqual(decision(runs)["decision"], "STOP")
        candidate = next(r for r in runs if r["arm"] == "pawn-out")
        candidate["history"][-1] = {"game_loss": .079, "unseen_loss": .08}
        self.assertEqual(decision(runs)["winner"], "pawn-out")
        candidate["history"][-1]["unseen_loss"] = .081
        self.assertEqual(decision(runs)["decision"], "STOP")
        self.assertEqual(decision(runs[:-1])["decision"], "STOP")

    def test_screen_requires_measured_budget_and_comparable_finite_runs(self):
        runs = [{"arm": arm, "hidden": hidden, "seconds": 3600,
                 "peak_vram_bytes": 1024, "history": [{"positions": 32000000,
                 "nonfinite_losses": 0, "loss": .01, "game_loss": loss, "unseen_loss": loss}]}
                for arm, hidden, loss in [("none", 768, .1), ("none", 1024, .08)]
                + [(a, 768, .07 if a == "pawn-pre" else .09) for a in ARMS[1:]]]
        report = {"config": {"screen": True, "calibrate": False, "device": "cuda",
                             "epochs": 1, "positions": 32000000, "gpu_hours": 8},
                  "gpu": "NVIDIA GeForce RTX 5080", "runs": runs}
        self.assertEqual(screen_decision(report)["winner"], "pawn-pre")
        for run in runs:
            run["seconds"] = 80
        stopped = screen_decision(report)
        self.assertEqual(stopped["decision"], "STOP")
        self.assertEqual(stopped["comparison"]["decision"], "GO")
        for run in runs:
            run["seconds"] = 3600
        row = runs[2]["history"][0]
        for key, invalid in (("positions", 1), ("nonfinite_losses", 1), ("game_loss", float("nan"))):
            original = row[key]
            row[key] = invalid
            self.assertEqual(screen_decision(report)["decision"], "STOP")
            row[key] = original
        report["config"]["gpu_hours"] = .17
        self.assertEqual(screen_decision(report)["decision"], "STOP")
        report["config"]["gpu_hours"] = 8
        report["config"]["device"] = "cuda:0"
        self.assertEqual(screen_decision(report)["winner"], "pawn-pre")
        report["gpu"] = "cpu"
        self.assertEqual(screen_decision(report)["decision"], "STOP")

    def test_cycled_tail_batches_reach_schedule_endpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            records = random_records(13, np.random.default_rng(13))
            records.tofile(path / "train.ngnp")
            shards = Shards([str(path / "train.ngnp")], require_kings=True)
            args = parser().parse_args(["--manifest", "unused", "--out", temporary,
                                        "--positions", "31", "--batch", "4", "--device", "cpu",
                                        "--precision", "fp32"])
            result = train_one("none", 16, shards, {"game": records, "unseen": records}, args)
            row = result["history"][-1]
            self.assertEqual(row["positions"], 31)
            self.assertEqual(row["steps"], 10)  # 4 + 4 + 2, including each cycle's tail.
            self.assertAlmostEqual(row["lr"], .0001)

    def test_interrupted_checkpoint_resumes_exact_updates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = random_records(13, np.random.default_rng(31))
            records.tofile(root / "train.ngnp")
            shards = Shards([str(root / "train.ngnp")], require_kings=True)
            for arm in ("none", "pawn-out"):
                args = parser().parse_args(["--manifest", "unused", "--out", str(root / "full"),
                    "--positions", "31", "--epochs", "2", "--batch", "4", "--device", "cpu",
                    "--precision", "fp32", "--checkpoints", "--checkpoint-steps", "3"])
                args.out.mkdir(exist_ok=True)
                held = {"game": records, "unseen": records}
                expected = train_one(arm, 16, shards, held, args)
                full = torch.load(args.out / f"{arm}-h16.pt", weights_only=False)
                args.out = root / "resumed"
                args.out.mkdir(exist_ok=True)

                def interrupt(message, **kwargs):
                    row = json.loads(message)
                    if row.get("event") == "progress" and row["steps"] == 3:
                        raise RuntimeError("simulated interruption")

                with patch("builtins.print", side_effect=interrupt):
                    with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                        train_one(arm, 16, shards, held, args)
                args.resume = True
                actual = train_one(arm, 16, shards, held, args)
                resumed = torch.load(args.out / f"{arm}-h16.pt", weights_only=False)
                self.assertEqual(actual["history"], expected["history"])
                for key in full["model"]:
                    self.assertTrue(torch.equal(full["model"][key], resumed["model"][key]), key)
                for index, state in full["optimizer"]["state"].items():
                    for key, value in state.items():
                        torch.testing.assert_close(value, resumed["optimizer"]["state"][index][key], rtol=0, atol=0)
                self.assertEqual(train_one(arm, 16, shards, held, args), actual)
                args.seed += 1
                with self.assertRaisesRegex(ValueError, "Checkpoint recipe differs"):
                    train_one(arm, 16, shards, held, args)


if __name__ == "__main__":
    unittest.main()
