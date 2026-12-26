"""TensorTransport ABC, PinnedBufferPool, and adaptive inter-node tensor codecs."""

from __future__ import annotations

import struct
import threading
import zlib
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

import torch

from oflo_train.schemas import WireCodec

try:
    import zstandard as _zstd
except ImportError:  # pragma: no cover - optional fallback
    _zstd = None

ChannelType = Literal["FWD", "BWD", "COLL"]
ReduceOp = Literal["sum", "mean", "max", "min"]

DEFAULT_BLOCK_SIZE = 128

_DTYPE_TO_ID: dict[torch.dtype, int] = {
    torch.float32: 0,
    torch.bfloat16: 1,
    torch.float16: 2,
    torch.int64: 3,
    torch.int32: 4,
    torch.int16: 5,
    torch.int8: 6,
    torch.uint8: 7,
    torch.bool: 8,
    torch.float64: 9,
}
_ID_TO_DTYPE: dict[int, torch.dtype] = {v: k for k, v in _DTYPE_TO_ID.items()}

CODEC_TO_ID: dict[WireCodec, int] = {
    "bf16_raw": 0,
    "fp16_raw": 1,
    "fp32_raw": 2,
    "fp8_e4m3_block": 3,
    "fp8_e5m2_block": 4,
    "int8_block": 5,
    "int8_zstd": 6,
    "fp8_zstd": 7,
}
ID_TO_CODEC: dict[int, WireCodec] = {v: k for k, v in CODEC_TO_ID.items()}

_HAS_FP8_E4M3 = hasattr(torch, "float8_e4m3fn")
_HAS_FP8_E5M2 = hasattr(torch, "float8_e5m2")

_FP8_E4M3_MAX = 448.0
_FP8_E5M2_MAX = 57344.0


@dataclass(frozen=True)
class EncodedTensor:
    """Wire-encoded tensor with compact binary metadata and payload."""

    codec: WireCodec
    effective_codec: WireCodec
    original_dtype: torch.dtype
    shape: tuple[int, ...]
    meta: bytes
    payload: bytes


class PinnedBufferPool:
    """Thread-safe power-of-two pool of pinned (when CUDA available) byte buffers."""

    def __init__(self, max_bytes: int = 128 * 1024 * 1024, *, pin_memory: bool | None = None) -> None:
        self._max_bytes = max(1024 * 1024, int(max_bytes))
        self._pin_memory = torch.cuda.is_available() if pin_memory is None else bool(pin_memory)
        self._lock = threading.Lock()
        self._buckets: dict[int, list[torch.Tensor]] = defaultdict(list)
        self._pooled_bytes = 0
        self._allocations = 0
        self._reuses = 0

    @staticmethod
    def _bucket_size(nbytes: int) -> int:
        if nbytes <= 4096:
            return 4096
        return 1 << (nbytes - 1).bit_length()

    def acquire(self, nbytes: int) -> torch.Tensor:
        """Acquire a contiguous uint8 host tensor of at least `nbytes`."""
        size = self._bucket_size(max(1, int(nbytes)))
        with self._lock:
            bucket = self._buckets[size]
            if bucket:
                buf = bucket.pop()
                self._pooled_bytes -= size
                self._reuses += 1
                return buf
            self._allocations += 1

        if self._pin_memory:
            try:
                return torch.empty(size, dtype=torch.uint8, pin_memory=True)
            except RuntimeError:
                self._pin_memory = False
        return torch.empty(size, dtype=torch.uint8)

    def release(self, buf: torch.Tensor) -> None:
        """Return a buffer to the pool if space permits."""
        if buf.dtype != torch.uint8 or buf.device.type != "cpu" or buf.ndim != 1:
            return
        size = int(buf.numel())
        with self._lock:
            if self._pooled_bytes + size <= self._max_bytes:
                self._buckets[size].append(buf)
                self._pooled_bytes += size

    def clear(self) -> None:
        with self._lock:
            self._buckets.clear()
            self._pooled_bytes = 0

    @property
    def stats(self) -> dict[str, int | bool]:
        with self._lock:
            return {
                "pooled_bytes": self._pooled_bytes,
                "max_bytes": self._max_bytes,
                "allocations": self._allocations,
                "reuses": self._reuses,
                "pin_memory": self._pin_memory,
            }


def _compress_bytes(raw: bytes) -> tuple[bytes, int]:
    """Compress payload with zstd (flag=1) or zlib fallback (flag=2)."""
    if _zstd is not None:
        compressor = _zstd.ZstdCompressor(level=1)
        return compressor.compress(raw), 1
    return zlib.compress(raw, level=1), 2


def _decompress_bytes(raw: bytes, comp_flag: int) -> bytes:
    if comp_flag == 0:
        return raw
    if comp_flag == 1:
        if _zstd is None:
            raise RuntimeError("Received zstd-compressed payload but zstandard is not installed.")
        decompressor = _zstd.ZstdDecompressor()
        return decompressor.decompress(raw)
    if comp_flag == 2:
        return zlib.decompress(raw)
    raise ValueError(f"Unknown compression flag: {comp_flag}")


def _tensor_to_raw_bytes(t: torch.Tensor) -> bytes:
    cpu_t = t.detach().contiguous().cpu()
    if cpu_t.numel() == 0:
        return b""
    # Always view raw storage bytes via uint8 so bfloat16 and float8 work without numpy issues.
    return bytes(memoryview(cpu_t.view(torch.uint8).numpy()))


def _raw_bytes_to_tensor(raw: bytes, dtype: torch.dtype, numel: int) -> torch.Tensor:
    if numel == 0:
        return torch.empty((0,), dtype=dtype)
    byte_buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    return byte_buf.view(dtype)[:numel].clone()


def _pack_meta(
    effective_codec: WireCodec,
    original_dtype: torch.dtype,
    shape: tuple[int, ...],
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    comp_flag: int = 0,
    scales_bytes: bytes = b"",
) -> bytes:
    dtype_id = _DTYPE_TO_ID[original_dtype]
    codec_id = CODEC_TO_ID[effective_codec]
    ndim = len(shape)
    header = struct.pack(
        "!BBBBI",
        codec_id,
        dtype_id,
        ndim,
        comp_flag,
        block_size,
    )
    dims = struct.pack(f"!{ndim}Q", *shape) if ndim > 0 else b""
    scales_hdr = struct.pack("!I", len(scales_bytes))
    return header + dims + scales_hdr + scales_bytes


def _unpack_meta(meta: bytes) -> tuple[WireCodec, torch.dtype, tuple[int, ...], int, int, bytes]:
    codec_id, dtype_id, ndim, comp_flag, block_size = struct.unpack_from("!BBBBI", meta, 0)
    offset = 8
    if ndim > 0:
        shape = tuple(struct.unpack_from(f"!{ndim}Q", meta, offset))
        offset += 8 * ndim
    else:
        shape = ()
    (scales_len,) = struct.unpack_from("!I", meta, offset)
    offset += 4
    scales_bytes = meta[offset : offset + scales_len]
    return (
        ID_TO_CODEC[codec_id],
        _ID_TO_DTYPE[dtype_id],
        shape,
        comp_flag,
        block_size,
        scales_bytes,
    )


def _quantize_blockwise(
    flat_f32: torch.Tensor,
    *,
    block_size: int,
    max_val: float,
    target_dtype: torch.dtype,
) -> tuple[bytes, bytes]:
    numel = flat_f32.numel()
    if numel == 0:
        return b"", b""
    pad = (block_size - (numel % block_size)) % block_size
    if pad:
        padded = torch.nn.functional.pad(flat_f32, (0, pad), value=0.0)
    else:
        padded = flat_f32
    blocks = padded.view(-1, block_size)
    absmax = blocks.abs().amax(dim=1)
    scales = torch.where(absmax > 0, absmax / max_val, torch.ones_like(absmax))
    # Store scales in fp32 if values exceed fp16 range; fp16 otherwise?
    # Using float32 scales adds only 4 bytes per 128 elements (3.1% overhead) and prevents underflow!
    scales_f32 = scales.to(torch.float32)
    normed = (blocks / scales_f32.unsqueeze(1)).clamp(-max_val, max_val)
    if target_dtype == torch.int8:
        quant = torch.round(normed).to(torch.int8)
    else:
        quant = normed.to(target_dtype)
    return _tensor_to_raw_bytes(quant), _tensor_to_raw_bytes(scales_f32)


def _dequantize_blockwise(
    raw: bytes,
    scales_bytes: bytes,
    *,
    numel: int,
    block_size: int,
    quant_dtype: torch.dtype,
) -> torch.Tensor:
    if numel == 0:
        return torch.empty((0,), dtype=torch.float32)
    pad = (block_size - (numel % block_size)) % block_size
    padded_numel = numel + pad
    quant = _raw_bytes_to_tensor(raw, quant_dtype, padded_numel).view(-1, block_size)
    scales = _raw_bytes_to_tensor(scales_bytes, torch.float32, quant.shape[0]).unsqueeze(1)
    deq = quant.to(torch.float32) * scales
    return deq.reshape(-1)[:numel]


def encode_tensor(
    tensor: torch.Tensor,
    codec: WireCodec = "bf16_raw",
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    force_no_fp8: bool = False,
) -> EncodedTensor:
    """Encode a PyTorch tensor into compact wire bytes using the negotiated adaptive codec."""
    orig_dtype = tensor.dtype
    shape = tuple(int(s) for s in tensor.shape)
    cpu_t = tensor.detach().contiguous().cpu()

    # Non-floating tensors (e.g., token IDs / attention masks) always transmit losslessly via raw bytes.
    if not cpu_t.is_floating_point():
        raw = _tensor_to_raw_bytes(cpu_t)
        meta = _pack_meta("fp32_raw", orig_dtype, shape, block_size=block_size, comp_flag=0)
        return EncodedTensor(
            codec=codec,
            effective_codec="fp32_raw",
            original_dtype=orig_dtype,
            shape=shape,
            meta=meta,
            payload=raw,
        )

    effective: WireCodec = codec
    if codec == "fp8_e4m3_block" and (force_no_fp8 or not _HAS_FP8_E4M3):
        effective = "int8_block"
    elif codec == "fp8_e5m2_block" and (force_no_fp8 or not _HAS_FP8_E5M2):
        effective = "int8_block"
    elif codec == "fp8_zstd" and (force_no_fp8 or not _HAS_FP8_E4M3):
        effective = "int8_zstd"

    if effective == "bf16_raw":
        payload = _tensor_to_raw_bytes(cpu_t.to(torch.bfloat16))
        meta = _pack_meta(effective, orig_dtype, shape, block_size=block_size)
    elif effective == "fp16_raw":
        payload = _tensor_to_raw_bytes(cpu_t.to(torch.float16))
        meta = _pack_meta(effective, orig_dtype, shape, block_size=block_size)
    elif effective == "fp32_raw":
        payload = _tensor_to_raw_bytes(cpu_t.to(torch.float32))
        meta = _pack_meta(effective, orig_dtype, shape, block_size=block_size)
    elif effective == "fp8_e4m3_block":
        flat_f32 = cpu_t.reshape(-1).to(torch.float32)
        payload, scales_bytes = _quantize_blockwise(
            flat_f32, block_size=block_size, max_val=_FP8_E4M3_MAX, target_dtype=torch.float8_e4m3fn
        )
        meta = _pack_meta(
            effective, orig_dtype, shape, block_size=block_size, scales_bytes=scales_bytes
        )
    elif effective == "fp8_e5m2_block":
        flat_f32 = cpu_t.reshape(-1).to(torch.float32)
        payload, scales_bytes = _quantize_blockwise(
            flat_f32, block_size=block_size, max_val=_FP8_E5M2_MAX, target_dtype=torch.float8_e5m2
        )
        meta = _pack_meta(
            effective, orig_dtype, shape, block_size=block_size, scales_bytes=scales_bytes
        )
    elif effective == "int8_block":
        flat_f32 = cpu_t.reshape(-1).to(torch.float32)
        payload, scales_bytes = _quantize_blockwise(
            flat_f32, block_size=block_size, max_val=127.0, target_dtype=torch.int8
        )
        meta = _pack_meta(
            effective, orig_dtype, shape, block_size=block_size, scales_bytes=scales_bytes
        )
    elif effective == "int8_zstd":
        flat_f32 = cpu_t.reshape(-1).to(torch.float32)
        raw_q, scales_bytes = _quantize_blockwise(
            flat_f32, block_size=block_size, max_val=127.0, target_dtype=torch.int8
        )
        payload, comp_flag = _compress_bytes(raw_q)
        meta = _pack_meta(
            effective,
            orig_dtype,
            shape,
            block_size=block_size,
            comp_flag=comp_flag,
            scales_bytes=scales_bytes,
        )
    elif effective == "fp8_zstd":
        flat_f32 = cpu_t.reshape(-1).to(torch.float32)
        raw_q, scales_bytes = _quantize_blockwise(
            flat_f32, block_size=block_size, max_val=_FP8_E4M3_MAX, target_dtype=torch.float8_e4m3fn
        )
        payload, comp_flag = _compress_bytes(raw_q)
        meta = _pack_meta(
            effective,
            orig_dtype,
            shape,
            block_size=block_size,
            comp_flag=comp_flag,
            scales_bytes=scales_bytes,
        )
    else:
        raise ValueError(f"Unsupported wire codec: {codec!r}")

    return EncodedTensor(
        codec=codec,
        effective_codec=effective,
        original_dtype=orig_dtype,
        shape=shape,
        meta=meta,
        payload=payload,
    )


def decode_tensor(
    meta: bytes,
    payload: bytes,
    *,
    device: torch.device | str = "cpu",
    target_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Decode wire bytes back into a tensor on `device` with requested or original dtype."""
    effective, orig_dtype, shape, comp_flag, block_size, scales_bytes = _unpack_meta(meta)
    numel = 1
    for dim in shape:
        numel *= dim

    # Exact lossless path for integer / bool tensors.
    if orig_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        out = _raw_bytes_to_tensor(payload, orig_dtype, numel).reshape(shape)
        return out.to(device=device)

    raw = _decompress_bytes(payload, comp_flag)
    if effective == "bf16_raw":
        t = _raw_bytes_to_tensor(raw, torch.bfloat16, numel)
    elif effective == "fp16_raw":
        t = _raw_bytes_to_tensor(raw, torch.float16, numel)
    elif effective == "fp32_raw":
        t = _raw_bytes_to_tensor(raw, torch.float32, numel)
    elif effective == "fp8_e4m3_block" or effective == "fp8_zstd":
        if not _HAS_FP8_E4M3:
            raise RuntimeError("Received fp8_e4m3 payload on PyTorch build without float8_e4m3fn.")
        t = _dequantize_blockwise(
            raw,
            scales_bytes,
            numel=numel,
            block_size=block_size,
            quant_dtype=torch.float8_e4m3fn,
        )
    elif effective == "fp8_e5m2_block":
        if not _HAS_FP8_E5M2:
            raise RuntimeError("Received fp8_e5m2 payload on PyTorch build without float8_e5m2.")
        t = _dequantize_blockwise(
            raw,
            scales_bytes,
            numel=numel,
            block_size=block_size,
            quant_dtype=torch.float8_e5m2,
        )
    elif effective in ("int8_block", "int8_zstd"):
        t = _dequantize_blockwise(
            raw,
            scales_bytes,
            numel=numel,
            block_size=block_size,
            quant_dtype=torch.int8,
        )
    else:
        raise ValueError(f"Unsupported wire codec in header: {effective!r}")

    out_dtype = target_dtype if target_dtype is not None else orig_dtype
    return t.reshape(shape).to(device=device, dtype=out_dtype)


class TensorTransport(ABC):
    """Abstract transport plane for 1F1B activations/gradients and DiLoCo collectives."""

    @property
    @abstractmethod
    def rank(self) -> int:
        """Current node/stage rank (`0..world_size-1`)."""

    @property
    @abstractmethod
    def world_size(self) -> int:
        """Total participating transport ranks."""

    @abstractmethod
    def send_tensor(
        self,
        dst_rank: int,
        tensor: torch.Tensor,
        *,
        tag: str,
        step_id: int,
        microbatch_id: int = 0,
        channel: ChannelType = "FWD",
        codec: WireCodec | None = None,
    ) -> None:
        """Send a tensor to `dst_rank` under `(step_id, microbatch_id, channel, tag)`."""

    @abstractmethod
    def recv_tensor(
        self,
        src_rank: int,
        *,
        tag: str,
        step_id: int,
        microbatch_id: int = 0,
        channel: ChannelType = "FWD",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        timeout_sec: float = 120.0,
    ) -> torch.Tensor:
        """Receive a tensor from `src_rank` matching `(step_id, microbatch_id, channel, tag)`."""

    @abstractmethod
    def allreduce_scalar_f64(
        self,
        value: float,
        *,
        op: ReduceOp = "sum",
        step_id: int = 0,
        tag: str = "scalar",
    ) -> float:
        """Exact IEEE-754 FP64 scalar allreduce across all ranks."""

    @abstractmethod
    def broadcast_state_dict(
        self,
        state_dict: dict[str, torch.Tensor] | None,
        *,
        src_rank: int = 0,
        step_id: int = 0,
        codec: WireCodec | None = None,
        device: torch.device | str | None = None,
    ) -> dict[str, torch.Tensor]:
        """Broadcast a named tensor dictionary from `src_rank` to all ranks."""

    @abstractmethod
    def gather_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        dst_rank: int = 0,
        step_id: int = 0,
        codec: WireCodec | None = None,
        device: torch.device | str | None = None,
    ) -> dict[int, dict[str, torch.Tensor]] | None:
        """Gather each rank's named tensor dictionary onto `dst_rank`."""

    def advance_step(self, step_id: int) -> None:
        """Advance step fence so frames older than `step_id` are dropped."""

    def abort_step(self, step_id: int, reason: str = "") -> None:
        """Signal coordinated step abort (e.g. recoverable OOM) across peers."""

    def is_step_aborted(self, step_id: int) -> bool:
        """Return True if `step_id` has been aborted locally or by any peer."""
        return False

    @abstractmethod
    def close(self) -> None:
        """Cleanly close sockets, streams, and background transport resources."""


__all__ = [
    "ChannelType",
    "ReduceOp",
    "DEFAULT_BLOCK_SIZE",
    "CODEC_TO_ID",
    "ID_TO_CODEC",
    "EncodedTensor",
    "PinnedBufferPool",
    "encode_tensor",
    "decode_tensor",
    "TensorTransport",
]
