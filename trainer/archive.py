"""NGN reader for the published STM-normalized ChessBoard 32-byte layout.

This archive's gather step already mapped its i16 scores to NGN's sigmoid
scale. Preserve those scores and results. Original STM, castling and EP are
absent; canonical NGNP records describe us as White, with White to move.
No implementation or weights from another trainer are used here.
"""

import glob
from pathlib import Path

import numpy as np

from trainer.ngnp import RECORD_DTYPE, _BYTE_COUNTS
from trainer.remote_archive import RemoteArray


ARCHIVE_DTYPE = np.dtype([
    ("occupancy", "<u8"), ("pieces", "u1", (16,)), ("score", "<i2"),
    ("result", "u1"), ("us_king", "u1"), ("them_king", "u1"),
    ("reserved", "u1", (3,)),
])
HASH_VERSION = "ngn-board-mix64-v1"
_BITWISE_COUNT = getattr(np, "bitwise_count", None)


def piece_counts(occupancy):
    if _BITWISE_COUNT is not None:
        return _BITWISE_COUNT(occupancy)
    work = occupancy.copy()
    counts = np.zeros(len(work), dtype=np.uint8)
    for _ in range(8):
        counts += _BYTE_COUNTS[(work & 255).astype(np.uint8)]
        work >>= 8
    return counts


def _mix(value):
    """Independent unsigned avalanche; overflow is intentional arithmetic mod 2^64."""
    value = value ^ (value >> np.uint64(29))
    value *= np.uint64(0xD6E8FEB86659FD93)
    value ^= value >> np.uint64(32)
    value *= np.uint64(0xA24BAED4963EE407)
    return value ^ (value >> np.uint64(31))


def _occupied_words(records, counts):
    """Return the two packed piece words with padding nibbles cleared."""
    packed = np.ascontiguousarray(records["pieces"]).view("<u8").reshape(-1, 2)
    words = []
    for word in range(2):
        bits = np.clip(counts.astype(np.int16) * 4 - word * 64, 0, 64)
        # Shift by 64 yields zero; select the full-word mask separately.
        mask = (np.uint64(1) << np.minimum(bits, 63).astype(np.uint64)) - np.uint64(1)
        mask[bits == 64] = np.iinfo(np.uint64).max
        words.append(packed[:, word] & mask)
    return words


def board_hash(records, seed):
    """Hash exactly the occupied board, excluding labels and unused padding.

    Identical model inputs share a partition even with differing score/result.
    Hash collisions only reserve additional training positions for holdout.
    """
    counts = piece_counts(records["occupancy"])
    if np.any(counts > 32):
        raise ValueError("Archive occupancy exceeds 32 pieces")
    words = _occupied_words(records, counts)
    hashed = _mix(records["occupancy"] ^ np.uint64(seed & ((1 << 64) - 1)))
    hashed ^= _mix(words[0] ^ np.uint64(0x9E3779B185EBCA87))
    hashed ^= _mix(words[1] ^ np.uint64(0xC2B2AE3D27D4EB4F))
    return _mix(hashed)


def canonical_records(records, q_scores=False):
    """Validate occupied pieces/kings and transcode one bounded memory block."""
    records = np.asarray(records, dtype=ARCHIVE_DTYPE).reshape(-1)
    tagged = np.all(records["reserved"] == np.frombuffer(b"BTQ", dtype=np.uint8), axis=1)
    if np.any(tagged != q_scores):
        raise ValueError("Archive BT4 target tag disagrees with --archive-q-data")
    if q_scores and np.any((records["score"] < -32000) | (records["score"] > 32000)):
        raise ValueError("Invalid BT4 Q archive score")
    occupancy = records["occupancy"]
    counts = piece_counts(occupancy)
    if np.any(counts > 32) or np.any(records["result"] > 2):
        raise ValueError("Invalid archive occupancy, piece, or result")
    words = _occupied_words(records, counts)
    kings = []
    colors = []
    for word in words:
        # Each nibble is a color bit followed by a three-bit piece type.
        # Types 6 and 7 both have the next two bits set and are invalid.
        if np.any(word & (word >> 1) & np.uint64(0x2222222222222222)):
            raise ValueError("Invalid archive occupancy, piece, or result")
        difference = word ^ np.uint64(0x5555555555555555)
        kings.append(~(difference | (difference >> 1) | (difference >> 2))
                     & np.uint64(0x1111111111111111))
        colors.append((word >> 3) & np.uint64(0x1111111111111111))

    packed = np.empty((len(records), 2), dtype="<u8")
    for index, (word, color) in enumerate(zip(words, colors)):
        # Canonical black codes are two lower. A black nibble is at least
        # eight, so this word-wide subtraction cannot borrow across pieces.
        packed[:, index] = word - (color << 1)
    pieces = packed.view(np.uint8).reshape(-1, 16)
    for field, flip, code, king_pair in (
            ("us_king", 0, 5, (kings[0] & ~colors[0], kings[1] & ~colors[1])),
            ("them_king", 56, 11, (kings[0] & colors[0], kings[1] & colors[1]))):
        stored_square = records[field].astype(np.uint64)
        if np.any(stored_square >= 64) or np.any(piece_counts(king_pair[0]) + piece_counts(king_pair[1]) != 1):
            raise ValueError("Archive requires exactly one king per side")
        king_bit = np.uint64(1) << (stored_square ^ np.uint64(flip))
        ordinal = piece_counts(occupancy & (king_bit - np.uint64(1)))
        index = np.minimum(ordinal, 31)
        actual = (pieces[np.arange(len(records)), index // 2] >> ((index % 2) * 4)) & 15
        if np.any((occupancy & king_bit) == 0) or np.any(actual != code):
            raise ValueError("Archive king metadata disagrees with occupied board")
    output = np.zeros(len(records), dtype=RECORD_DTYPE)
    output["occupancy"] = records["occupancy"]
    output["pieces"] = pieces
    output["score"] = records["score"]
    output["result"] = records["result"]
    # The reserved byte marks Q targets in these in-memory batches only.
    output["reserved"] = q_scores
    return output


class Archive:
    """Read in place with a seeded, position-disjoint finite holdout.

    Initialization scans only board bytes, retains sparse holdout indexes, and
    counts both partitions exactly. Training and validation share this index.
    Each read validates labels and king metadata before yielding NGNP bytes.
    No file proportional to corpus size is written. Memory is O(block size +
    holdout records), about 9 MiB of sparse indexes for this 2.37B-row corpus.
    Validation lazily retains its canonical rows in RAM (32 bytes per held-out
    record), avoiding sparse corpus reads on subsequent validation passes.
    """

    def __init__(self, patterns, block_records=262144, seed=20261006, holdout_modulus=1024,
                 q_paths=()):
        if block_records < 1 or block_records > np.iinfo(np.uint32).max:
            raise ValueError("Invalid archive block size")
        if holdout_modulus < 2 or holdout_modulus & (holdout_modulus - 1):
            raise ValueError("Archive holdout modulus must be a power of two >= 2")
        paths = sorted({str(Path(p).resolve()) for pattern in patterns for p in glob.glob(pattern)})
        q_paths = {str(Path(p).resolve(strict=True)) for p in q_paths}
        if not q_paths.issubset(paths):
            raise ValueError("--archive-q-data must be included in --data")
        if not paths:
            raise ValueError("No archives match --data")
        self.paths, self.maps, self.blocks, self.heldout = paths, [], [], []
        self.q_scores = []
        self.raw_count, holdout_count = 0, 0
        sources = []
        for path in paths:
            remote = RemoteArray(path, ARCHIVE_DTYPE) if path.endswith(".archive.json") else None
            size = remote.size if remote is not None else Path(path).stat().st_size
            if size % 32:
                raise ValueError(f"{path}: archive size is not a multiple of 32")
            count = size // 32
            source = {"path": path, "bytes": size, "records": count}
            if path in q_paths:
                source["target_space"] = "bt4-q"
            if remote is not None:
                source["sha256"] = remote.descriptor["sha256"]
            sources.append(source)
            if not count:
                continue
            shard = len(self.maps)
            records = remote if remote is not None else np.memmap(path, dtype=ARCHIVE_DTYPE, mode="r", shape=(count,))
            self.maps.append(records)
            self.q_scores.append(path in q_paths)
            self.raw_count += count
            for start in range(0, count, block_records):
                end = min(start + block_records, count)
                selected = np.flatnonzero((board_hash(records[start:end], seed)
                                          & np.uint64(holdout_modulus - 1)) == 0).astype(np.uint32)
                self.blocks.append((shard, start, end))
                self.heldout.append(selected)
                holdout_count += len(selected)
        self.count = self.raw_count - holdout_count
        self.source_paths = [source["path"] for source in sources if source["records"]]
        self.exposure_counts = [0] * len(self.source_paths)
        self.batch_source_spans = []
        self.split = "train"
        self.split_receipt = {"hash": HASH_VERSION, "seed": seed, "modulus": holdout_modulus,
                              "holdout_remainder": 0, "block_records": block_records,
                              "sources": sources, "raw_records": self.raw_count,
                              "training_records": self.count, "holdout_records": holdout_count,
                              "contract": "identical occupied boards share partition; labels excluded"}
        if not self.count or not holdout_count:
            raise ValueError("Archive split has an empty training or holdout partition")
        # Only the sparse finite holdout is cached. Views share this RAM-only
        # list; the training path never populates it or caches corpus blocks.
        self._holdout_cache = [None] * len(self.blocks)

    def holdout(self):
        view = object.__new__(Archive)
        view.__dict__ = self.__dict__.copy()
        view.split = "holdout"
        view.count = self.split_receipt["holdout_records"]
        return view

    def batches(self, batch_size, seed, shuffle=True):
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(self.blocks)) if shuffle else range(len(self.blocks))
        pending = np.empty(0, dtype=RECORD_DTYPE)
        pending_spans = []
        for block_id in order:
            shard, start, end = self.blocks[block_id]
            selected = self.heldout[block_id]
            if self.split == "train":
                keep = np.ones(end - start, dtype=bool)
                keep[selected] = False
                indexes = np.flatnonzero(keep)
                if not len(indexes):
                    continue
                if shuffle:
                    rng.shuffle(indexes)
                records = canonical_records(self.maps[shard][start + indexes], self.q_scores[shard])
            else:
                if not len(selected):
                    continue
                # First materialize each block in source order. This makes
                # later order/shuffle choices independent of cache warmup.
                records = self._holdout_cache[block_id]
                if records is None:
                    # Sparse offsets fit uint32; absolute rows can exceed 2^32.
                    records = canonical_records(self.maps[shard][start + selected.astype(np.intp)],
                                                self.q_scores[shard])
                    self._holdout_cache[block_id] = records
                if shuffle:
                    indexes = np.arange(len(records))
                    rng.shuffle(indexes)
                    records = records[indexes]
            if len(pending):
                take = min(batch_size - len(pending), len(records))
                pending = np.concatenate((pending, records[:take]))
                pending_spans.append((shard, take))
                records = records[take:]
                if len(pending) == batch_size:
                    self.batch_source_spans = pending_spans
                    yield pending.view(np.uint8).reshape(-1, 32)
                    pending = np.empty(0, dtype=RECORD_DTYPE)
                    pending_spans = []
            full = len(records) // batch_size * batch_size
            for offset in range(0, full, batch_size):
                self.batch_source_spans = [(shard, batch_size)]
                yield records[offset:offset + batch_size].view(np.uint8).reshape(-1, 32)
            if full < len(records):
                pending = np.concatenate((pending, records[full:]))
                pending_spans.append((shard, len(records) - full))
        if len(pending):
            self.batch_source_spans = pending_spans
            yield pending.view(np.uint8).reshape(-1, 32)

    def record_exposure(self, take):
        """Count only rows admitted to training, including a truncated final batch.

        Called by epoch_batches in the same loader thread as batches; holdout
        reads and prefetched-but-unused validation rows never enter this count.
        Spans describe existing batch order without changing sampling or RNG.
        """
        for source, count in self.batch_source_spans:
            admitted = min(take, count)
            self.exposure_counts[source] += admitted
            take -= admitted
            if not take:
                break
        if take:
            raise ValueError("Exposure spans do not cover the training batch")
