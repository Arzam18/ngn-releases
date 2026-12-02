"""Float-only screen of cached material/pawn modulation; no engine export.

The slow descriptor contains both pawn bitboards, both king squares and ten
material counts, normalized independently for each colour just like NGNN3.
Only this descriptor feeds the pawn tower. Forward recomputes it for training;
an engine cache and its miss rate are deliberately outside this experiment.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from trainer.king_buckets import DEFAULT_MAP
from trainer.model import NGNN, SCALE, blended_loss, decode_gpu
from trainer.ngnp import RECORD_DTYPE, Shards, decode_records
from trainer.train import epoch_batches, learning_rate, prefetched

ARMS = ("none", "material-out", "pawn-out", "pawn-pre", "pawn-interact", "pawn-scalar", "capacity")
RANK = 32


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pawn_keys(records):
    """Exact pawn-only key, grouping colour/rank and file reflections together.

    King squares are intentionally excluded: unseen means the pawn structure
    never occurred, even if it was seen with different kings or material.
    """
    board = decode_records(records)["board"]
    bits = np.uint64(1) << np.arange(64, dtype=np.uint64)
    variants = []
    for flip, swap in ((0, False), (7, False), (56, True), (63, True)):
        a = ((board[:, np.arange(64) ^ flip] == (6 if swap else 0)) * bits).sum(axis=1, dtype=np.uint64)
        b = ((board[:, np.arange(64) ^ flip] == (0 if swap else 6)) * bits).sum(axis=1, dtype=np.uint64)
        variants.append(list(zip(a.tolist(), b.tolist())))
    return [min(values) for values in zip(*variants)]


def slow_inputs(raw):
    """[white B; black B] canonical descriptors and exact per-type counts."""
    features, _, _, _ = decode_gpu(raw)
    pieces = features.reshape(-1, 2, 6, 64)
    king = pieces[:, 0, 5].argmax(dim=1)
    squares = torch.arange(64, device=raw.device)
    mirror = torch.where((king & 7) >= 4, 7, 0)
    order = (squares[None, :] ^ mirror[:, None])[:, None, None, :]
    canonical = pieces.gather(3, order.expand(-1, 2, 6, -1))
    counts = pieces[:, :, :5].sum(dim=3).reshape(-1, 10).long()
    # Counts up to 32 include promoted pieces; no hashed signature collisions.
    descriptor = torch.cat((canonical[:, :, (0, 5)].reshape(-1, 256), counts.float() / 8), dim=1)
    return descriptor, counts


def pawn_tower():
    return nn.Sequential(nn.Linear(266, 128), nn.ReLU(), nn.Linear(128, RANK), nn.ReLU())


def modulation_parameters(hidden):
    """Extra parameters in pawn-out, the largest pawn modulator."""
    return 266 * 128 + 128 + 128 * RANK + RANK + RANK * (2 * hidden) + 2 * hidden


class SlowNGNN(NGNN):
    def __init__(self, hidden=768, buckets=8, king_map=DEFAULT_MAP, slow_key="none"):
        if slow_key not in ARMS:
            raise ValueError("Unknown slow key")
        super().__init__(hidden, buckets, king_map)
        self.slow_key = slow_key
        if slow_key == "none":
            return  # Preserve both initialization RNG and the original arithmetic.
        if slow_key == "material-out":
            self.material = nn.Embedding(10 * 33, RANK)
            nn.init.normal_(self.material.weight, std=0.02)
        elif slow_key != "capacity":
            self.tower = pawn_tower()
        if slow_key in ("material-out", "pawn-out", "pawn-pre", "pawn-scalar"):
            size = 2 * hidden if slow_key.endswith("out") else hidden if slow_key == "pawn-pre" else 1
            self.modulator = nn.Linear(RANK, size)
            nn.init.zeros_(self.modulator.weight)
            nn.init.zeros_(self.modulator.bias)
        elif slow_key == "pawn-interact":
            self.piece_rank = nn.Linear(hidden, RANK)
            self.roles = nn.Parameter(torch.zeros(2, RANK))
        else:
            # Match pawn-out exactly with an ordinary STM-ordered residual.
            # The remainder is an active linear skip, not unused padding.
            target = modulation_parameters(hidden)
            width, tail = divmod(target - 1, 2 * hidden + 2)
            self.residual = nn.Sequential(nn.Linear(2 * hidden, width), nn.ReLU(), nn.Linear(width, 1))
            nn.init.zeros_(self.residual[-1].weight)
            nn.init.zeros_(self.residual[-1].bias)
            self.tail = nn.Parameter(torch.zeros(tail))

    def forward(self, features, stm, bucket=None, slow=None):
        if self.slow_key == "none":
            return super().forward(features, stm, bucket)
        if self.buckets > 1 and bucket is None:
            raise ValueError("Material bucket indices are required")
        z = None
        if self.slow_key != "capacity":
            if slow is None:
                raise ValueError("Slow descriptor is required")
            descriptor, counts = slow
            if self.slow_key == "material-out":
                offsets = torch.arange(10, device=counts.device) * 33
                z = self.material(counts + offsets).sum(dim=1)
            else:
                z = self.tower(descriptor)
        acc = features @ self.effective_w1() + self.b1
        if self.slow_key == "pawn-pre":
            acc = acc + self.modulator(z)
        white, black = acc.clamp(0, 1).square().chunk(2, dim=0)
        turn = (stm == 0)[:, None]
        us, them = torch.where(turn, white, black), torch.where(turn, black, white)
        weights = self.o[bucket] if self.buckets > 1 else self.o.expand(len(stm), -1)
        bias = self.ob[bucket] if self.buckets > 1 else self.ob
        if self.slow_key in ("material-out", "pawn-out"):
            w, b = self.modulator(z).chunk(2, dim=0)
            own, enemy = torch.where(turn, w, b), torch.where(turn, b, w)
            delta = torch.cat((own[:, :self.hidden], enemy[:, self.hidden:]), dim=1)
            weights = weights + delta
        value = (us * weights[:, :self.hidden] + them * weights[:, self.hidden:]).sum(dim=1) + bias
        if self.slow_key == "pawn-interact":
            w, b = z.chunk(2, dim=0)
            own, enemy = torch.where(turn, w, b), torch.where(turn, b, w)
            value = value + ((self.piece_rank(us) * own * self.roles[0]).sum(dim=1)
                             + (self.piece_rank(them) * enemy * self.roles[1]).sum(dim=1)) / math.sqrt(RANK)
        elif self.slow_key == "pawn-scalar":
            w, b = self.modulator(z).chunk(2, dim=0)
            value = value + torch.where(turn[:, 0], (w - b)[:, 0], (b - w)[:, 0])
        elif self.slow_key == "capacity":
            x = torch.cat((us, them), dim=1)
            skip = torch.cat((x, torch.ones_like(x[:, :1])), dim=1)[:, :len(self.tail)]
            value = value + self.residual(x)[:, 0] + (skip * self.tail).sum(dim=1)
        return value.float() * SCALE


def load_data(path):
    """Verify source bytes, game separation and pawn novelty before any update."""
    path = Path(path)
    manifest = json.loads(path.read_text())
    records, games = {}, {}
    for split in ("train", "game", "unseen"):
        entry = manifest[split]
        record_path, game_path = path.parent / entry["records"], path.parent / entry["games"]
        if sha256(record_path) != entry["sha256"] or sha256(game_path) != entry["games_sha256"]:
            raise ValueError("Split input checksum differs")
        records[split] = np.memmap(record_path, dtype=RECORD_DTYPE, mode="r")
        games[split] = np.load(game_path, allow_pickle=False)
        if len(records[split]) != entry["count"] or len(games[split]) != entry["count"] or not entry["count"]:
            raise ValueError("Empty or inconsistent split")
    if set(games["train"]) & set(games["game"]):
        raise ValueError("Game holdout leaks training games")
    training_keys = set()
    for start in range(0, len(records["train"]), 65536):
        training_keys.update(pawn_keys(records["train"][start:start + 65536]))
    if training_keys.intersection(pawn_keys(records["unseen"])):
        raise ValueError("Pawn-unseen holdout leaks training pawn structures")
    game_rows = {(int(g), r.tobytes()) for g, r in zip(games["game"], records["game"])}
    if not all((int(g), r.tobytes()) in game_rows for g, r in zip(games["unseen"], records["unseen"])):
        raise ValueError("Pawn-unseen set is not a subset of held-out games")
    paths = [str(path.parent / manifest["train"]["records"])]
    train = Shards(paths, require_kings=True)
    if train.count != len(records["train"]):
        raise ValueError("Prepared training split contains filtered records")
    return manifest, train, records


def decoded(model, raw):
    features, stm, score, result, bucket = decode_gpu(raw, model.buckets, model.king_map, model.king_buckets)
    slow = slow_inputs(raw) if model.slow_key not in ("none", "capacity") else None
    return model(features, stm, bucket, slow), score, result


@torch.no_grad()
def evaluate(model, records, args, device):
    model.eval()
    total = 0.0
    for start in range(0, len(records), args.batch):
        raw = torch.from_numpy(records[start:start + args.batch].view(np.uint8).reshape(-1, 32).copy()).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.precision == "bf16"):
            value, score, result = decoded(model, raw)
            loss = blended_loss(value, score, result, args.wdl, args.k)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite held-out loss")
        total += loss.item() * len(raw)
    model.train()
    return total / len(records)


def train_one(arm, hidden, train, records, args, positions=None, save=True,
              batch_loader=prefetched, transfer=None):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        if "RTX 5080" not in torch.cuda.get_device_name(device):
            raise RuntimeError("This screen requires the local RTX 5080")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    model = SlowNGNN(hidden=hidden, slow_key=arm).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    positions = positions or args.positions
    cycles, remainder = divmod(positions, train.count)
    steps = (cycles * math.ceil(train.count / args.batch) + math.ceil(remainder / args.batch)) * args.epochs
    checkpoint = args.out / f"{arm}-h{hidden}.pt"
    recipe = {key: getattr(args, key) for key in (
        "seed", "batch", "epochs", "lr", "weight_decay", "min_lr_ratio", "decay",
        "wdl", "k", "precision", "device")}
    recipe.update(positions=positions, arm=arm, hidden=hidden,
                  manifest_sha256=getattr(args, "manifest_sha256", None))
    step, history, first_epoch, seen, total = 0, [], 0, 0, 0.0
    prior_seconds, peak, reserved = 0.0, 0, 0
    if save and args.resume and checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        if state["recipe"] != recipe:
            raise ValueError("Checkpoint recipe differs")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"].cpu(), device)
        step, history, first_epoch, seen, total = (state[k] for k in
            ("step", "history", "epoch", "seen", "total"))
        prior_seconds, peak, reserved = (state[k] for k in ("seconds", "peak", "reserved"))
        if "report" in state:
            print(json.dumps({"event": "completed_checkpoint", "arm": arm, "hidden": hidden}), flush=True)
            return state["report"]
    started = time.monotonic()

    def snapshot(epoch, report=None):
        nonlocal peak, reserved
        if device.type == "cuda":
            peak = max(peak, torch.cuda.max_memory_allocated())
            reserved = max(reserved, torch.cuda.max_memory_reserved())
        if save and args.checkpoints:
            state = {"recipe": recipe, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                     "step": step, "history": history, "epoch": epoch, "seen": seen, "total": total,
                     "seconds": prior_seconds + time.monotonic() - started, "peak": peak, "reserved": reserved}
            if report is not None:
                state["report"] = report
            # Publish a complete checkpoint; interruption preserves the previous one.
            temporary = checkpoint.with_suffix(".pt.tmp")
            with temporary.open("wb") as stream:
                torch.save(state, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, checkpoint)

    def progress(epoch):
        print(json.dumps({"event": "progress", "arm": arm, "hidden": hidden,
                          "epoch": epoch + 1, "positions": seen, "steps": step,
                          "loss": total / seen if seen else None,
                          "seconds": prior_seconds + time.monotonic() - started}), flush=True)

    snapshot(first_epoch)
    progress(first_epoch)
    model.train()
    for epoch in range(first_epoch, args.epochs):
        skip, nonfinite = seen, 0
        for numpy_raw in batch_loader(epoch_batches(train, args.batch, positions, args.seed + epoch * 1000003)):
            if skip:
                if skip < len(numpy_raw):
                    raise ValueError("Checkpoint is not at a batch boundary")
                skip -= len(numpy_raw)
                continue
            raw = (transfer(numpy_raw, device) if transfer is not None else
                   torch.from_numpy(np.ascontiguousarray(numpy_raw)).to(device))
            lr = learning_rate(args, step, steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.precision == "bf16"):
                value, score, result = decoded(model, raw)
                loss = blended_loss(value, score, result, args.wdl, args.k)
            if not torch.isfinite(loss):
                nonfinite += 1
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
                raise RuntimeError("Non-finite training gradient")
            optimizer.step()
            model.clip_quantized()
            total += loss.item() * len(raw)
            seen += len(raw)
            step += 1
            if save and step % args.checkpoint_steps == 0:
                snapshot(epoch)
                progress(epoch)
        row = {"epoch": epoch + 1, "positions": seen, "steps": step, "loss": total / seen,
               "nonfinite_losses": nonfinite, "lr": lr}
        if save:
            row.update(game_loss=evaluate(model, records["game"], args, device),
                       unseen_loss=evaluate(model, records["unseen"], args, device))
        history.append(row)
        print(json.dumps({"arm": arm, "hidden": hidden, **row}), flush=True)
        seen, total = 0, 0.0
        snapshot(epoch + 1)
    if device.type == "cuda":
        torch.cuda.synchronize()
    report = {"arm": arm, "hidden": hidden, "parameters": sum(p.numel() for p in model.parameters()),
              "seconds": prior_seconds + time.monotonic() - started, "history": history,
              "peak_vram_bytes": max(peak, torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0,
              "peak_reserved_bytes": max(reserved, torch.cuda.max_memory_reserved()) if device.type == "cuda" else 0}
    snapshot(args.epochs, report)
    return report


def decision(runs):
    """One arm must clear every comparison on BOTH sets; no per-set cherry pick."""
    indexed = {(r["arm"], r["hidden"]): r["history"][-1] for r in runs}
    expected = {("none", 768), ("none", 1024)} | {(arm, 768) for arm in ARMS[1:]}
    if set(indexed) != expected or len(runs) != 8:
        return {"decision": "STOP", "reason": "Eight comparable completed runs are required", "winner": None}
    eligible = []
    for arm in ("material-out", "pawn-out", "pawn-pre", "pawn-interact"):
        if all(indexed[(arm, 768)][metric] < indexed[("none", 768)][metric]
               and indexed[(arm, 768)][metric] <= indexed[("none", 1024)][metric]
               and indexed[(arm, 768)][metric] < indexed[("pawn-scalar", 768)][metric]
               and indexed[(arm, 768)][metric] < indexed[("capacity", 768)][metric]
               for metric in ("game_loss", "unseen_loss")):
            eligible.append(arm)
    winner = min(eligible, key=lambda arm: sum(indexed[(arm, 768)][m] for m in ("game_loss", "unseen_loss"))) if eligible else None
    return {"decision": "GO" if winner else "STOP", "winner": winner,
            "reason": "A single modulating arm clears both held-out sets" if winner else "No modulating arm clears every control on both sets"}


def screen_decision(report):
    """Qualify the measured recipe before interpreting numerical comparisons.

    An eight-arm smoke run can win every comparison without satisfying the
    requested compute budget. Keep that result separate from a completed screen.
    """
    config, runs = report["config"], report["runs"]
    stopped = {"decision": "STOP", "winner": None}
    if not config.get("screen") or config.get("calibrate"):
        return {**stopped, "reason": "A measured eight-arm screen is required"}
    if str(config.get("device")).partition(":")[0] != "cuda" or "RTX 5080" not in report.get("gpu", ""):
        return {**stopped, "reason": "The measured screen requires the local RTX 5080"}
    epochs, positions = config["epochs"], config["positions"]
    if epochs < 1 or positions < 1 or any(
            len(run["history"]) != epochs or any(
                row["positions"] != positions or row["nonfinite_losses"] != 0
                or not all(math.isfinite(row[key]) for key in ("loss", "game_loss", "unseen_loss"))
                for row in run["history"])
            or not math.isfinite(run["seconds"]) or run["seconds"] <= 0
            or run["peak_vram_bytes"] <= 0 for run in runs):
        return {**stopped, "reason": "Every arm must complete the same finite training recipe"}
    numerical = decision(runs)
    hours = sum(run["seconds"] for run in runs) / 3600
    target = config["gpu_hours"]
    if target != 8.0:
        return {**stopped, "reason": "This experiment requires an approximately eight-hour budget"}
    # Allow the calibration's documented 20% timing reserve in either direction.
    if not math.isfinite(target) or target <= 0 or not 0.8 * target <= hours <= 1.2 * target:
        return {**stopped, "reason": "Measured GPU run time is outside 20% of the requested budget",
                "comparison": numerical, "measured_gpu_hours": hours}
    return {**numerical, "measured_gpu_hours": hours}


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--manifest", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--slow-key", choices=ARMS, default="none")
    cli.add_argument("--hidden", type=int, default=768)
    cli.add_argument("--screen", action="store_true", help="Run the two baselines and all six H768 arms")
    cli.add_argument("--calibrate", action="store_true", help="Time small runs of all eight configurations")
    cli.add_argument("--calibration-positions", type=int, default=65536)
    cli.add_argument("--gpu-hours", type=float, default=8.0)
    cli.add_argument("--positions", type=int, default=0, help="Identical training presentations per epoch, required unless calibrating")
    cli.add_argument("--epochs", type=int, default=1)
    cli.add_argument("--batch", type=int, default=4096)
    cli.add_argument("--seed", type=int, default=20261113)
    cli.add_argument("--lr", type=float, default=0.001)
    cli.add_argument("--min-lr-ratio", type=float, default=0.1)
    cli.add_argument("--weight-decay", type=float, default=0.01)
    cli.add_argument("--wdl", type=float, default=0.75)
    cli.add_argument("--k", type=float, default=400)
    cli.add_argument("--decay", choices=("cosine",), default="cosine")
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--checkpoints", action="store_true")
    cli.add_argument("--resume", action="store_true", help="Resume each arm's latest complete checkpoint")
    cli.add_argument("--checkpoint-steps", type=int, default=1000)
    return cli


def main():
    args = parser().parse_args()
    if (args.positions < 0 or args.epochs < 1 or args.batch < 1 or args.threads < 1 or args.checkpoint_steps < 1
            or (args.resume and not args.checkpoints)
            or args.calibration_positions < 1 or not math.isfinite(args.gpu_hours) or args.gpu_hours <= 0
            or not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.k) or args.k <= 0
            or not 0 <= args.wdl <= 1 or not 0 <= args.min_lr_ratio <= 1
            or not math.isfinite(args.weight_decay) or args.weight_decay < 0
            or (not args.calibrate and not args.positions)):
        raise ValueError("Invalid screen options")
    if args.screen and args.calibrate:
        raise ValueError("Choose calibration or the measured screen")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    manifest, train, records = load_data(args.manifest)
    args.manifest_sha256 = sha256(args.manifest)
    args.out.mkdir(parents=True, exist_ok=True)
    configs = [("none", 768), ("none", 1024)] + [(arm, 768) for arm in ARMS[1:]]
    if not (args.screen or args.calibrate):
        configs = [(args.slow_key, args.hidden)]
    report = {"config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "manifest_sha256": sha256(args.manifest), "splits": manifest,
              "torch": torch.__version__, "cuda": torch.version.cuda,
              "gpu": torch.cuda.get_device_name(0) if torch.device(args.device).type == "cuda" else "cpu",
              "runs": []}
    for arm, hidden in configs:
        report["runs"].append(train_one(arm, hidden, train, records, args,
                                      args.calibration_positions if args.calibrate else None, not args.calibrate))
        (args.out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.calibrate:
        rate = sum(r["seconds"] for r in report["runs"]) / args.calibration_positions
        # Leave 20% for validation, startup, thermal variation and IO.
        report["suggested_positions_per_epoch"] = max(args.batch, int(args.gpu_hours * 3600 * 0.8 / rate / args.epochs) // args.batch * args.batch)
    else:
        report.update(screen_decision(report))
    (args.out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k in ("decision", "winner", "reason", "suggested_positions_per_epoch")}), flush=True)


if __name__ == "__main__":
    main()
