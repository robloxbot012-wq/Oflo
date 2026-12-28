"""Async DataLoader, packed block-diagonal SFT collator, disjoint WeightedShardSampler, cursors."""

from __future__ import annotations

import queue
import threading
from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterator, Mapping, Sequence

import torch
from torch.utils.data import Dataset, Sampler


@dataclass
class DataCursor:
    """Deterministic checkpointable cursor for resumable shard iteration."""

    epoch: int = 0
    sample_offset: int = 0
    rank: int = 0
    world_size: int = 1
    shard_weight: float = 1.0
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DataCursor:
        return cls(
            epoch=int(data.get("epoch", 0)),
            sample_offset=int(data.get("sample_offset", 0)),
            rank=int(data.get("rank", 0)),
            world_size=int(data.get("world_size", 1)),
            shard_weight=float(data.get("shard_weight", 1.0)),
            seed=int(data.get("seed", 42)),
        )


def _compute_disjoint_shard_bounds(
    dataset_len: int,
    shard_weights: Sequence[float],
) -> list[tuple[int, int]]:
    """Partition `[0, dataset_len)` into strictly disjoint contiguous intervals matching `shard_weights`."""
    n_ranks = len(shard_weights)
    if n_ranks == 0:
        raise ValueError("shard_weights cannot be empty.")
    if dataset_len < 0:
        raise ValueError(f"dataset_len must be >= 0, got {dataset_len}.")
    total_w = sum(float(w) for w in shard_weights)
    if total_w <= 0.0:
        raise ValueError("shard_weights sum must be > 0.")

    norm = [float(w) / total_w for w in shard_weights]
    exact = [w * dataset_len for w in norm]
    counts = [int(x) for x in exact]
    remainders = [x - c for x, c in zip(exact, counts)]

    # Largest-remainder allocation guarantees sum(counts) == dataset_len
    deficit = dataset_len - sum(counts)
    order = sorted(range(n_ranks), key=lambda i: (-remainders[i], i))
    for i in order[:deficit]:
        counts[i] += 1

    # Guarantee every rank gets >= 1 sample whenever dataset_len >= n_ranks
    if dataset_len >= n_ranks:
        for i in range(n_ranks):
            if counts[i] == 0:
                donor = max(range(n_ranks), key=lambda j: counts[j])
                if counts[donor] > 1:
                    counts[donor] -= 1
                    counts[i] += 1

    bounds: list[tuple[int, int]] = []
    cursor = 0
    for c in counts:
        bounds.append((cursor, cursor + c))
        cursor += c
    assert cursor == dataset_len
    return bounds


class WeightedShardSampler(Sampler[int]):
    """Strictly disjoint throughput-weighted shard sampler with deterministic checkpoint cursors."""

    def __init__(
        self,
        dataset_len: int,
        *,
        rank: int,
        world_size: int,
        shard_weights: Sequence[float] | None = None,
        seed: int = 42,
        epoch: int = 0,
        start_offset: int = 0,
        shuffle: bool = True,
    ) -> None:
        if world_size < 1 or not (0 <= rank < world_size):
            raise ValueError(f"Invalid rank={rank} for world_size={world_size}.")
        self.dataset_len = int(dataset_len)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)

        weights = (
            [float(w) for w in shard_weights]
            if shard_weights is not None
            else [1.0 / world_size] * world_size
        )
        if len(weights) != world_size:
            raise ValueError(
                f"shard_weights length ({len(weights)}) must match world_size ({world_size})."
            )
        w_sum = sum(weights)
        self.shard_weights = [w / w_sum for w in weights]
        self._bounds = _compute_disjoint_shard_bounds(self.dataset_len, self.shard_weights)

        self._epoch = int(epoch)
        self._offset = max(0, int(start_offset))

    def _epoch_indices_for_rank(self, epoch: int) -> list[int]:
        if self.dataset_len == 0:
            return []
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + epoch * 1_000_003)
            perm = torch.randperm(self.dataset_len, generator=g).tolist()
        else:
            perm = list(range(self.dataset_len))
        start, end = self._bounds[self.rank]
        return perm[start:end]

    def set_epoch(self, epoch: int, *, reset_offset: bool = True) -> None:
        self._epoch = int(epoch)
        if reset_offset:
            self._offset = 0

    def get_cursor(self) -> DataCursor:
        return DataCursor(
            epoch=self._epoch,
            sample_offset=self._offset,
            rank=self.rank,
            world_size=self.world_size,
            shard_weight=self.shard_weights[self.rank],
            seed=self.seed,
        )

    def load_cursor(self, cursor: DataCursor) -> None:
        if cursor.rank != self.rank or cursor.world_size != self.world_size:
            raise ValueError(
                f"Cursor rank/world_size ({cursor.rank}/{cursor.world_size}) "
                f"does not match sampler ({self.rank}/{self.world_size})."
            )
        self._epoch = int(cursor.epoch)
        self._offset = max(0, int(cursor.sample_offset))
        self.seed = int(cursor.seed)

    def __len__(self) -> int:
        start, end = self._bounds[self.rank]
        return max(0, end - start - self._offset)

    def __iter__(self) -> Iterator[int]:
        indices = self._epoch_indices_for_rank(self._epoch)
        start_pos = min(self._offset, len(indices))
        for pos in range(start_pos, len(indices)):
            self._offset = pos + 1
            yield indices[pos]


def build_block_diagonal_causal_mask(
    doc_ids: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build 4D additive block-diagonal causal mask `(B, 1, S, S)` preventing cross-document attention.

    `doc_ids` has shape `(B, S)` where `>= 0` marks document segment IDs and `-1` marks padding.
    Allowed entries receive `0.0`; disallowed entries receive `torch.finfo(dtype).min`.
    """
    bsz, seq_len = doc_ids.shape
    device = doc_ids.device
    q_doc = doc_ids.unsqueeze(2)  # (B, S, 1)
    k_doc = doc_ids.unsqueeze(1)  # (B, 1, S)
    same_doc = (q_doc == k_doc) & (q_doc >= 0)

    pos = torch.arange(seq_len, device=device)
    causal = pos.unsqueeze(1) >= pos.unsqueeze(0)  # (S, S)
    allowed = same_doc & causal.unsqueeze(0)

    # Ensure every padded query row attends to itself so softmax never produces NaN
    is_pad_q = (doc_ids < 0).unsqueeze(2)
    diag = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0)
    allowed = allowed | (is_pad_q & diag)

    min_val = torch.finfo(dtype).min
    mask = torch.full((bsz, 1, seq_len, seq_len), min_val, dtype=dtype, device=device)
    mask.masked_fill_(allowed.unsqueeze(1), 0.0)
    return mask


class PackedBlockDiagonalCollator:
    """Pack variable-length SFT sequences with `cu_seqlens`, reset `position_ids`, and 4D block mask."""

    def __init__(
        self,
        max_seq_len: int,
        *,
        pad_token_id: int = 0,
        ignore_index: int = -100,
        mask_dtype: torch.dtype = torch.float32,
    ) -> None:
        self.max_seq_len = max(2, int(max_seq_len))
        self.pad_token_id = int(pad_token_id)
        self.ignore_index = int(ignore_index)
        self.mask_dtype = mask_dtype

    @staticmethod
    def _extract_ids_and_labels(sample: Mapping[str, Any]) -> tuple[list[int], list[int]]:
        raw_ids = sample["input_ids"]
        ids = raw_ids.tolist() if isinstance(raw_ids, torch.Tensor) else [int(x) for x in raw_ids]
        raw_labels = sample.get("labels")
        if raw_labels is None:
            labels = list(ids)
        else:
            labels = (
                raw_labels.tolist()
                if isinstance(raw_labels, torch.Tensor)
                else [int(x) for x in raw_labels]
            )
        return ids, labels

    def __call__(self, samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not samples:
            raise ValueError("PackedBlockDiagonalCollator received an empty sample batch.")

        # Greedy bin-packing of truncated segments into fixed-length rows <= max_seq_len
        rows: list[list[tuple[list[int], list[int]]]] = []
        current_row: list[tuple[list[int], list[int]]] = []
        current_len = 0

        for sample in samples:
            ids, labels = self._extract_ids_and_labels(sample)
            ids = ids[: self.max_seq_len]
            labels = labels[: self.max_seq_len]
            if not ids:
                continue
            seg_len = len(ids)
            if current_row and current_len + seg_len > self.max_seq_len:
                rows.append(current_row)
                current_row = []
                current_len = 0
            current_row.append((ids, labels))
            current_len += seg_len

        if current_row:
            rows.append(current_row)
        if not rows:
            raise ValueError("All samples in batch were empty.")

        num_rows = len(rows)
        seq_len = max(sum(len(seg_ids) for seg_ids, _ in row) for row in rows)
        seq_len = min(self.max_seq_len, max(2, seq_len))

        input_ids = torch.full((num_rows, seq_len), self.pad_token_id, dtype=torch.long)
        labels = torch.full((num_rows, seq_len), self.ignore_index, dtype=torch.long)
        position_ids = torch.zeros((num_rows, seq_len), dtype=torch.long)
        attention_mask_2d = torch.zeros((num_rows, seq_len), dtype=torch.long)
        doc_ids = torch.full((num_rows, seq_len), -1, dtype=torch.long)

        row_cu_seqlens: list[list[int]] = []
        flat_cu_seqlens: list[int] = [0]
        max_seg_len = 0
        flat_cursor = 0

        for r_idx, row in enumerate(rows):
            pos_cursor = 0
            cu_row = [0]
            for seg_idx, (seg_ids, seg_labels) in enumerate(row):
                s_len = len(seg_ids)
                end = pos_cursor + s_len
                input_ids[r_idx, pos_cursor:end] = torch.tensor(seg_ids, dtype=torch.long)

                seg_lab = list(seg_labels)
                # CRITICAL: Mask first token of packed segments > 0 so last token of doc k
                # NEVER contributes loss predicting the first token of doc k+1 after causal shift!
                if seg_idx > 0 and len(seg_lab) > 0:
                    seg_lab[0] = self.ignore_index
                labels[r_idx, pos_cursor:end] = torch.tensor(seg_lab, dtype=torch.long)

                # Reset position_ids cleanly to 0..s_len-1 per packed document
                position_ids[r_idx, pos_cursor:end] = torch.arange(s_len, dtype=torch.long)
                attention_mask_2d[r_idx, pos_cursor:end] = 1
                doc_ids[r_idx, pos_cursor:end] = seg_idx

                pos_cursor = end
                cu_row.append(pos_cursor)
                flat_cursor += s_len
                flat_cu_seqlens.append(flat_cursor)
                max_seg_len = max(max_seg_len, s_len)
            row_cu_seqlens.append(cu_row)

        block_mask_4d = build_block_diagonal_causal_mask(doc_ids, dtype=self.mask_dtype)
        num_valid_tokens = int((labels[:, 1:] != self.ignore_index).sum().item())

        return {
            "input_ids": input_ids,
            "labels": labels,
            "position_ids": position_ids,
            "attention_mask": block_mask_4d,
            "attention_mask_2d": attention_mask_2d,
            "doc_ids": doc_ids,
            "cu_seqlens": torch.tensor(flat_cu_seqlens, dtype=torch.int32),
            "row_cu_seqlens": row_cu_seqlens,
            "max_seqlen": max_seg_len,
            "num_valid_tokens": num_valid_tokens,
        }


def _pin_batch_tensors(batch: Any) -> Any:
    if isinstance(batch, torch.Tensor):
        if batch.device.type == "cpu":
            try:
                return batch.pin_memory()
            except RuntimeError:
                return batch
        return batch
    if isinstance(batch, dict):
        return {k: _pin_batch_tensors(v) for k, v in batch.items()}
    if isinstance(batch, list):
        return [_pin_batch_tensors(v) for v in batch]
    if isinstance(batch, tuple):
        return tuple(_pin_batch_tensors(v) for v in batch)
    return batch


class PrefetchAsyncDataLoader:
    """Thread-prefetched async DataLoader with deterministic checkpoint cursors (Windows & Linux safe)."""

    def __init__(
        self,
        dataset: Dataset[Any] | Sequence[Any],
        *,
        batch_size: int,
        sampler: WeightedShardSampler | None = None,
        collate_fn: Callable[[list[Any]], Any] | None = None,
        prefetch_factor: int = 2,
        pin_memory: bool | None = None,
        drop_last: bool = False,
    ) -> None:
        self.dataset = dataset
        self.batch_size = max(1, int(batch_size))
        self.sampler = sampler or WeightedShardSampler(
            len(dataset),  # type: ignore[arg-type]
            rank=0,
            world_size=1,
        )
        self.collate_fn = collate_fn
        self.prefetch_factor = max(1, int(prefetch_factor))
        self.pin_memory = torch.cuda.is_available() if pin_memory is None else bool(pin_memory)
        self.drop_last = bool(drop_last)

        self._active_lock = threading.Lock()
        self._active_stop_event: threading.Event | None = None
        self._active_queue: queue.Queue[tuple[Any, DataCursor] | Exception | None] | None = None
        self._active_worker: threading.Thread | None = None
        self._consumed_cursor: DataCursor = self.sampler.get_cursor()

    def get_cursor(self) -> DataCursor:
        """Return exact cursor of batches already consumed by the caller (safe against prefetch skew)."""
        return DataCursor.from_dict(self._consumed_cursor.to_dict())

    def load_cursor(self, cursor: DataCursor) -> None:
        self._stop_active_worker()
        self.sampler.load_cursor(cursor)
        self._consumed_cursor = DataCursor.from_dict(cursor.to_dict())

    def set_epoch(self, epoch: int, *, reset_offset: bool = True) -> None:
        self._stop_active_worker()
        self.sampler.set_epoch(epoch, reset_offset=reset_offset)
        self._consumed_cursor = self.sampler.get_cursor()

    def _stop_worker(
        self,
        stop_event: threading.Event,
        q: queue.Queue[tuple[Any, DataCursor] | Exception | None],
        worker: threading.Thread,
    ) -> None:
        stop_event.set()
        while worker.is_alive():
            try:
                q.get_nowait()
            except queue.Empty:
                if worker is threading.current_thread():
                    break
                worker.join(timeout=0.02)
        with self._active_lock:
            if self._active_worker is worker:
                self._active_stop_event = None
                self._active_queue = None
                self._active_worker = None

    def _stop_active_worker(self) -> None:
        with self._active_lock:
            stop_event = self._active_stop_event
            q = self._active_queue
            worker = self._active_worker
            self._active_stop_event = None
            self._active_queue = None
            self._active_worker = None
        if stop_event is not None and q is not None and worker is not None:
            self._stop_worker(stop_event, q, worker)

    def close(self) -> None:
        self._stop_active_worker()

    def __enter__(self) -> PrefetchAsyncDataLoader:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def _consume(
        self,
        stop_event: threading.Event,
        q: queue.Queue[tuple[Any, DataCursor] | Exception | None],
        worker: threading.Thread,
    ) -> Iterator[Any]:
        try:
            while True:
                if stop_event.is_set():
                    break
                try:
                    item = q.get(timeout=0.02)
                except queue.Empty:
                    if not worker.is_alive() and q.empty():
                        break
                    continue
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                batch, snap = item
                self._consumed_cursor = snap
                yield batch
        finally:
            self._stop_worker(stop_event, q, worker)

    def __iter__(self) -> Iterator[Any]:
        self._stop_active_worker()
        stop_event = threading.Event()
        q: queue.Queue[tuple[Any, DataCursor] | Exception | None] = queue.Queue(
            maxsize=self.prefetch_factor
        )

        def _put_with_stop(item: tuple[Any, DataCursor] | Exception | None) -> bool:
            while not stop_event.is_set():
                try:
                    q.put(item, timeout=0.02)
                    return True
                except queue.Full:
                    continue
            return False

        def _producer() -> None:
            try:
                batch_items: list[Any] = []
                for idx in self.sampler:
                    if stop_event.is_set():
                        return
                    batch_items.append(self.dataset[idx])
                    if len(batch_items) == self.batch_size:
                        batch = (
                            self.collate_fn(batch_items)
                            if self.collate_fn is not None
                            else list(batch_items)
                        )
                        if self.pin_memory:
                            batch = _pin_batch_tensors(batch)
                        snap = self.sampler.get_cursor()
                        if not _put_with_stop((batch, snap)):
                            return
                        batch_items = []

                if batch_items and not self.drop_last and not stop_event.is_set():
                    batch = (
                        self.collate_fn(batch_items)
                        if self.collate_fn is not None
                        else list(batch_items)
                    )
                    if self.pin_memory:
                        batch = _pin_batch_tensors(batch)
                    snap = self.sampler.get_cursor()
                    _put_with_stop((batch, snap))
            except Exception as exc:  # pragma: no cover - surfaced to consumer thread
                _put_with_stop(exc)
            finally:
                if not _put_with_stop(None):
                    try:
                        q.put_nowait(None)
                    except queue.Full:
                        pass

        worker = threading.Thread(
            target=_producer,
            name=f"oflo-prefetch-r{self.sampler.rank}",
            daemon=True,
        )
        with self._active_lock:
            self._active_stop_event = stop_event
            self._active_queue = q
            self._active_worker = worker
        worker.start()

        return self._consume(stop_event, q, worker)


__all__ = [
    "DataCursor",
    "WeightedShardSampler",
    "build_block_diagonal_causal_mask",
    "PackedBlockDiagonalCollator",
    "PrefetchAsyncDataLoader",
]
