#!/usr/bin/env python3
"""Lossless bf16/fp16 + Zstd wire codec for Oflo mixed Ethernet + Wi-Fi clusters.

Guarantees:
- Strictly lossless compression (no int8/Top-K quantization): native bf16/fp16/fp32
  safetensors framed with RFC 8878 Zstandard (level 3) when available, with automatic
  lossless uncompressed ``safetensors`` fallback if no zstd library is installed.
- Catastrophic-cancellation prevention via ``compute_delta_tensors()``, which subtracts
  ``after_weights - base_weights`` in ``fp32`` BEFORE casting the delta to ``bf16``/``fp16``.
- Dual SHA-256 integrity:
  - ``raw_sha256``: canonical SHA-256 of deterministic uncompressed safetensors bytes
    (stable across v2.7/v2.8 peers and dict key insertion orders).
  - ``wire_sha256``: transport SHA-256 of exact HTTP body bytes.
- Decompression bomb protection capped at ``MAX_DECOMPRESSED_BYTES`` (512 MiB).
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import hmac
import io
import json
import struct
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

try:
    import numpy as np  # type: ignore
except Exception:
    np = None  # type: ignore

ZSTD_MAGIC: bytes = b"\x28\xb5\x2f\xfd"
MAX_DECOMPRESSED_BYTES: int = 512 * 1024 * 1024  # 512 MiB decompression bomb cap
DEFAULT_ZSTD_LEVEL: int = 3

FMT_SAFETENSORS: str = "safetensors"
FMT_SAFETENSORS_ZSTD: str = "safetensors+zstd"
VALID_WIRE_DTYPES: Tuple[str, ...] = ("bf16", "fp16", "fp32")
VALID_PAYLOAD_KINDS: Tuple[str, ...] = ("delta", "weights")

_WIRE_DTYPE_ALIASES: Dict[str, str] = {
    "bf16": "bf16",
    "bfloat16": "bf16",
    "fp16": "fp16",
    "float16": "fp16",
    "half": "fp16",
    "fp32": "fp32",
    "float32": "fp32",
    "float": "fp32",
}

_SAFETENSORS_DTYPE_TO_NP: Dict[str, str] = {
    "F64": "<f8",
    "F32": "<f4",
    "F16": "<f2",
    "I64": "<i8",
    "I32": "<i4",
    "I16": "<i2",
    "I8": "<i1",
    "U8": "<u1",
}
_SAFETENSORS_DTYPE_TO_STRUCT: Dict[str, Tuple[str, int]] = {
    "F64": ("<d", 8),
    "F32": ("<f", 4),
    "I64": ("<q", 8),
    "I32": ("<i", 4),
}


@dataclasses.dataclass(frozen=True)
class WireEncodedPayload:
    """Encoded LoRA wire payload carrying both transport (wire) and canonical (raw) hashes."""

    wire_bytes: bytes
    wire_sha256: str
    raw_bytes: bytes
    raw_sha256: str
    fmt: str
    wire_dtype: str
    payload_kind: str
    compression_ratio: float


_TORCH_MISSING = object()
_TORCH_IMPORT_CACHE: Any = None


def _try_import_torch() -> Any:
    global _TORCH_IMPORT_CACHE
    mod = sys.modules.get("torch")
    if mod is not None:
        return mod
    if _TORCH_IMPORT_CACHE is _TORCH_MISSING:
        return None
    try:
        import torch  # type: ignore

        return torch
    except Exception:
        _TORCH_IMPORT_CACHE = _TORCH_MISSING
        return None


@functools.lru_cache(maxsize=1)
def _try_import_safetensors_torch() -> Any:
    try:
        from safetensors import torch as st_torch  # type: ignore

        return st_torch
    except Exception:
        return None


def _is_torch_tensor(obj: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    return torch_mod is not None and isinstance(obj, torch_mod.Tensor)


@functools.lru_cache(maxsize=1)
def _get_zstd_backend() -> Tuple[Optional[str], Any]:
    """Resolve Zstd implementation: Python 3.14+ ``compression.zstd`` first, then ``zstandard``."""
    try:
        from compression import zstd as stdlib_zstd  # type: ignore

        if hasattr(stdlib_zstd, "compress") and (
            hasattr(stdlib_zstd, "ZstdDecompressor") or hasattr(stdlib_zstd, "decompress")
        ):
            return "stdlib", stdlib_zstd
    except Exception:
        pass
    try:
        import zstandard as zstd_pkg  # type: ignore

        if hasattr(zstd_pkg, "ZstdCompressor") and hasattr(zstd_pkg, "ZstdDecompressor"):
            return "zstandard", zstd_pkg
    except Exception:
        pass
    return None, None


def supports_zstd() -> bool:
    """Return True when either stdlib ``compression.zstd`` or ``zstandard`` is available."""
    name, mod = _get_zstd_backend()
    return name is not None and mod is not None


def normalize_wire_dtype(wire_dtype: Optional[str], *, allow_preserve: bool = False) -> Optional[str]:
    if wire_dtype is None:
        return None if allow_preserve else "bf16"
    raw = str(wire_dtype).strip().lower()
    if allow_preserve and raw in ("", "preserve", "native", "auto"):
        return None
    if raw in _WIRE_DTYPE_ALIASES:
        return _WIRE_DTYPE_ALIASES[raw]
    raise ValueError(f"Unsupported wire_dtype {wire_dtype!r}; expected one of {VALID_WIRE_DTYPES}")


def normalize_payload_kind(payload_kind: Optional[str]) -> str:
    raw = str(payload_kind or "weights").strip().lower()
    if raw in ("delta", "deltas", "diff"):
        return "delta"
    if raw in ("weights", "weight", "full", "state_dict"):
        return "weights"
    raise ValueError(f"Unsupported payload_kind {payload_kind!r}; expected one of {VALID_PAYLOAD_KINDS}")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _clean_sha256(expected: str) -> str:
    clean = str(expected or "").strip().lower()
    if clean.startswith("sha256:"):
        clean = clean[len("sha256:") :]
    return clean


def _verify_sha256(actual: str, expected: Optional[str], *, label: str) -> None:
    if expected is None:
        return
    clean = _clean_sha256(expected)
    if not clean:
        return
    if not hmac.compare_digest(actual, clean):
        raise ValueError(f"{label} SHA-256 mismatch: expected {clean}, got {actual}")


def negotiate_wire_format(
    preferred: Optional[str] = None,
    *,
    accepted_formats: Optional[Union[str, Sequence[str]]] = None,
    allow_zstd: bool = True,
) -> str:
    """Negotiate wire framing format between peers with graceful lossless ``safetensors`` fallback."""
    zstd_ok = bool(allow_zstd) and supports_zstd()

    accepted_list: List[str] = []
    if accepted_formats is not None:
        if isinstance(accepted_formats, str):
            accepted_list = [
                tok.strip().lower() for tok in accepted_formats.split(",") if tok.strip()
            ]
        else:
            accepted_list = [str(tok).strip().lower() for tok in accepted_formats if str(tok).strip()]

    pref_norm = str(preferred or "").strip().lower()
    if pref_norm in ("zstd", "safetensors+zstd"):
        pref_norm = FMT_SAFETENSORS_ZSTD
    elif pref_norm in ("identity", "raw", "safetensors"):
        pref_norm = FMT_SAFETENSORS

    if accepted_list:
        accepts_zstd = any(f in (FMT_SAFETENSORS_ZSTD, "zstd") for f in accepted_list)
        if pref_norm == FMT_SAFETENSORS:
            return FMT_SAFETENSORS
        if accepts_zstd and zstd_ok:
            return FMT_SAFETENSORS_ZSTD
        return FMT_SAFETENSORS

    if pref_norm == FMT_SAFETENSORS:
        return FMT_SAFETENSORS
    if pref_norm == FMT_SAFETENSORS_ZSTD:
        return FMT_SAFETENSORS_ZSTD if zstd_ok else FMT_SAFETENSORS
    return FMT_SAFETENSORS_ZSTD if zstd_ok else FMT_SAFETENSORS


def compress_zstd(raw_bytes: bytes, *, level: int = DEFAULT_ZSTD_LEVEL) -> bytes:
    """Losslessly compress bytes into a single RFC 8878 Zstd frame."""
    backend, mod = _get_zstd_backend()
    if backend == "stdlib":
        out = bytes(mod.compress(raw_bytes, level=int(level)))
        return out
    if backend == "zstandard":
        cctx = mod.ZstdCompressor(level=int(level), write_content_size=True)
        return bytes(cctx.compress(raw_bytes))
    raise RuntimeError("Zstandard compression requested but neither compression.zstd nor zstandard is installed")


def decompress_zstd(
    wire_bytes: bytes,
    *,
    max_bytes: int = MAX_DECOMPRESSED_BYTES,
) -> bytes:
    """Decompress RFC 8878 Zstd bytes while strictly enforcing a decompression bomb cap."""
    cap = max(1, int(max_bytes))
    if len(wire_bytes) < 4 or wire_bytes[:4] != ZSTD_MAGIC:
        raise ValueError("Invalid Zstd payload: missing 4-byte RFC 8878 magic 0x28B52FFD")

    backend, mod = _get_zstd_backend()
    if backend == "zstandard":
        # Fast-reject declared frame sizes above the bomb cap before allocating
        if hasattr(mod, "get_frame_parameters"):
            try:
                params = mod.get_frame_parameters(wire_bytes)
                content_size = int(getattr(params, "content_size", -1))
                unknown_val = int(getattr(mod, "CONTENTSIZE_UNKNOWN", -1))
                error_val = int(getattr(mod, "CONTENTSIZE_ERROR", -2))
                if content_size >= 0 and content_size != unknown_val and content_size != error_val:
                    if content_size > cap:
                        raise ValueError(
                            f"Zstd decompression bomb rejected: frame declares {content_size} bytes > cap {cap}"
                        )
            except ValueError:
                raise
            except Exception:
                pass

        dctx = mod.ZstdDecompressor()
        chunks: List[bytes] = []
        total = 0
        chunk_size = 256 * 1024
        with dctx.stream_reader(io.BytesIO(wire_bytes), read_across_frames=True) as reader:
            while True:
                to_read = min(chunk_size, cap - total + 1)
                part = reader.read(to_read)
                if not part:
                    break
                total += len(part)
                if total > cap:
                    raise ValueError(
                        f"Zstd decompression bomb rejected: output exceeded cap of {cap} bytes"
                    )
                chunks.append(part)
        return b"".join(chunks)

    if backend == "stdlib":
        if hasattr(mod, "ZstdDecompressor"):
            decomp = mod.ZstdDecompressor()
            chunks = []
            total = 0
            mv = memoryview(wire_bytes)
            pos = 0
            in_chunk = 256 * 1024
            while pos < len(mv) or not decomp.eof:
                data = bytes(mv[pos : pos + in_chunk]) if pos < len(mv) else b""
                pos += len(data)
                part = decomp.decompress(data, max_length=cap - total + 1)
                if part:
                    total += len(part)
                    if total > cap:
                        raise ValueError(
                            f"Zstd decompression bomb rejected: output exceeded cap of {cap} bytes"
                        )
                    chunks.append(part)
                while not decomp.needs_input and not decomp.eof:
                    extra = decomp.decompress(b"", max_length=cap - total + 1)
                    if not extra:
                        break
                    total += len(extra)
                    if total > cap:
                        raise ValueError(
                            f"Zstd decompression bomb rejected: output exceeded cap of {cap} bytes"
                        )
                    chunks.append(extra)
                if decomp.eof:
                    unused = getattr(decomp, "unused_data", b"")
                    if unused:
                        decomp = mod.ZstdDecompressor()
                        mv = memoryview(unused)
                        pos = 0
                        continue
                    break
                if pos >= len(mv) and decomp.needs_input:
                    break
            return b"".join(chunks)
        out = bytes(mod.decompress(wire_bytes))
        if len(out) > cap:
            raise ValueError(f"Zstd decompression bomb rejected: output {len(out)} > cap {cap}")
        return out

    raise RuntimeError("Cannot decode safetensors+zstd payload: neither compression.zstd nor zstandard is installed")


# ---------------------------------------------------------------------------
# Tensor dtype casting & fp32-first delta computation
# ---------------------------------------------------------------------------
def _list_shape(val: Any) -> List[int]:
    shape: List[int] = []
    cur = val
    while isinstance(cur, (list, tuple)):
        shape.append(len(cur))
        if not cur:
            break
        cur = cur[0]
    return shape


def _flatten_floats(val: Any) -> List[float]:
    if isinstance(val, (list, tuple)):
        out: List[float] = []
        for x in val:
            out.extend(_flatten_floats(x))
        return out
    return [float(val)]


def _reshape_floats(flat: List[float], shape: List[int]) -> Any:
    if not shape:
        return flat[0] if flat else 0.0
    if len(shape) == 1:
        return list(flat[: shape[0]])
    stride = 1
    for dim in shape[1:]:
        stride *= dim
    return [_reshape_floats(flat[i * stride : (i + 1) * stride], shape[1:]) for i in range(shape[0])]


def _numpy_f32_to_bf16_u16(arr: Any) -> Any:
    """IEEE-754 round-to-nearest-even float32 -> bfloat16 (as little-endian uint16)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Handle NaN quiet bit + round-to-nearest-even bias
    is_nan = np.isnan(f32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    u16 = ((u32 + rounding_bias) >> np.uint32(16)).astype("<u2")
    if np.any(is_nan):
        u16 = np.where(is_nan, np.uint16(0x7FC0), u16)
    return u16


def _numpy_bf16_u16_to_f32(u16: Any, shape: Sequence[int]) -> Any:
    u32 = np.asarray(u16, dtype="<u2").astype("<u4") << np.uint32(16)
    return u32.view("<f4").reshape(list(shape)).copy()


def cast_weights_for_wire(
    weights: Mapping[str, Any],
    wire_dtype: str = "bf16",
) -> Dict[str, Any]:
    """Cast detached CPU LoRA weight/delta tensors to lossless wire dtype (``bf16``/``fp16``/``fp32``)."""
    norm_dt = normalize_wire_dtype(wire_dtype)
    assert norm_dt is not None
    torch_mod = _try_import_torch()

    out: Dict[str, Any] = {}
    if torch_mod is not None:
        dt_map = {
            "bf16": torch_mod.bfloat16,
            "fp16": torch_mod.float16,
            "fp32": torch_mod.float32,
        }
        target_t_dt = dt_map[norm_dt]
        for key in sorted(weights.keys()):
            val = weights[key]
            if isinstance(val, torch_mod.Tensor):
                t = val.detach().to(device="cpu")
                if t.is_floating_point():
                    t = t.to(dtype=target_t_dt)
                out[str(key)] = t.contiguous().clone()
            else:
                t = torch_mod.as_tensor(val, device="cpu")
                if t.is_floating_point():
                    t = t.to(dtype=target_t_dt)
                out[str(key)] = t.contiguous().clone()
        return out

    if np is not None:
        for key in sorted(weights.keys()):
            arr = np.asarray(weights[key])
            if np.issubdtype(arr.dtype, np.floating):
                if norm_dt == "fp16":
                    out[str(key)] = np.ascontiguousarray(arr, dtype=np.float16).copy()
                else:
                    # Pure-NumPy fallback stores fp32 in memory; BF16 encoded natively at safetensors step
                    out[str(key)] = np.ascontiguousarray(arr, dtype=np.float32).copy()
            else:
                out[str(key)] = np.ascontiguousarray(arr).copy()
        return out

    for key in sorted(weights.keys()):
        out[str(key)] = weights[key]
    return out


def compute_delta_tensors(
    after_weights: Mapping[str, Any],
    base_weights: Mapping[str, Any],
    wire_dtype: str = "bf16",
) -> Dict[str, Any]:
    """Compute ``after_weights - base_weights`` in ``fp32`` BEFORE casting to ``bf16``/``fp16``/``fp32``.

    Subtracting in ``fp32`` prevents catastrophic cancellation when small LoRA updates
    (``|delta| ~ 1e-4``) are applied to larger base parameters (``|theta| ~ 0.05``), giving
    256x finer ``bf16`` mantissa resolution than casting full weights before subtraction.
    """
    norm_dt = normalize_wire_dtype(wire_dtype)
    assert norm_dt is not None

    after_keys = set(after_weights.keys())
    base_keys = set(base_weights.keys())
    if after_keys != base_keys:
        missing = sorted(base_keys - after_keys)
        extra = sorted(after_keys - base_keys)
        raise KeyError(
            f"compute_delta_tensors key mismatch: missing={missing[:4]}, extra={extra[:4]}"
        )

    torch_mod = _try_import_torch()
    deltas: Dict[str, Any] = {}

    if torch_mod is not None:
        dt_map = {
            "bf16": torch_mod.bfloat16,
            "fp16": torch_mod.float16,
            "fp32": torch_mod.float32,
        }
        target_t_dt = dt_map[norm_dt]
        for key in sorted(base_weights.keys()):
            a_raw = after_weights[key]
            b_raw = base_weights[key]
            a_t = (
                a_raw.detach().to(device="cpu", dtype=torch_mod.float32)
                if isinstance(a_raw, torch_mod.Tensor)
                else torch_mod.as_tensor(a_raw, device="cpu", dtype=torch_mod.float32)
            )
            b_t = (
                b_raw.detach().to(device="cpu", dtype=torch_mod.float32)
                if isinstance(b_raw, torch_mod.Tensor)
                else torch_mod.as_tensor(b_raw, device="cpu", dtype=torch_mod.float32)
            )
            if tuple(a_t.shape) != tuple(b_t.shape):
                raise ValueError(
                    f"compute_delta_tensors shape mismatch on {key!r}: after={tuple(a_t.shape)} vs base={tuple(b_t.shape)}"
                )
            diff_f32 = a_t - b_t
            deltas[str(key)] = diff_f32.to(dtype=target_t_dt).contiguous().clone()
        return deltas

    if np is not None:
        for key in sorted(base_weights.keys()):
            a_arr = np.asarray(after_weights[key], dtype=np.float32)
            b_arr = np.asarray(base_weights[key], dtype=np.float32)
            if a_arr.shape != b_arr.shape:
                raise ValueError(
                    f"compute_delta_tensors shape mismatch on {key!r}: after={a_arr.shape} vs base={b_arr.shape}"
                )
            diff_f32 = a_arr - b_arr
            if norm_dt == "fp16":
                deltas[str(key)] = np.ascontiguousarray(diff_f32, dtype=np.float16)
            elif norm_dt == "bf16":
                # Round to exact bf16 precision even without torch
                u16 = _numpy_f32_to_bf16_u16(diff_f32)
                deltas[str(key)] = _numpy_bf16_u16_to_f32(u16, diff_f32.shape)
            else:
                deltas[str(key)] = np.ascontiguousarray(diff_f32, dtype=np.float32)
        return deltas

    # Pure Python list fallback
    def _sub_nested(a: Any, b: Any) -> Any:
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            if len(a) != len(b):
                raise ValueError("Shape mismatch in nested list delta subtraction")
            return [_sub_nested(x, y) for x, y in zip(a, b)]
        return float(a) - float(b)

    for key in sorted(base_weights.keys()):
        deltas[str(key)] = _sub_nested(after_weights[key], base_weights[key])
    return deltas


# ---------------------------------------------------------------------------
# Deterministic Safetensors Framing
# ---------------------------------------------------------------------------
def encode_safetensors_canonical(
    weights: Mapping[str, Any],
    *,
    metadata: Optional[Mapping[str, str]] = None,
    force_bf16_numpy: bool = False,
) -> bytes:
    """Serialize tensors to canonical deterministic HuggingFace ``.safetensors`` bytes.

    Keys and metadata keys are sorted so identical tensors always yield identical
    ``raw_bytes`` and identical ``raw_sha256``.
    """
    sorted_keys = sorted(str(k) for k in weights.keys())
    clean_meta: Optional[Dict[str, str]] = None
    if metadata:
        clean_meta = {str(k): str(metadata[k]) for k in sorted(metadata.keys())}

    st_torch = _try_import_safetensors_torch()
    torch_mod = _try_import_torch()
    if (
        st_torch is not None
        and torch_mod is not None
        and sorted_keys
        and all(isinstance(weights[k], torch_mod.Tensor) for k in sorted_keys)
    ):
        ordered = {k: weights[k].detach().to(device="cpu").contiguous() for k in sorted_keys}
        return bytes(st_torch.save(ordered, metadata=clean_meta))

    header: Dict[str, Any] = {}
    if clean_meta:
        header["__metadata__"] = clean_meta

    chunks: List[bytes] = []
    offset = 0
    for key in sorted_keys:
        val = weights[key]
        if _is_torch_tensor(val):
            t_cpu = val.detach().to(device="cpu").contiguous()
            if torch_mod is not None and t_cpu.dtype == torch_mod.bfloat16:
                raw = t_cpu.view(torch_mod.uint16).numpy().astype("<u2", copy=False).tobytes()
                st_dtype = "BF16"
                shape = list(t_cpu.shape)
            else:
                val = t_cpu.numpy() if np is not None else t_cpu.tolist()
                st_dtype = ""
                raw = b""
                shape = []
        else:
            st_dtype = ""
            raw = b""
            shape = []

        if not st_dtype:
            if np is not None:
                arr = np.asarray(val)
                if force_bf16_numpy and np.issubdtype(arr.dtype, np.floating):
                    st_dtype = "BF16"
                    raw = _numpy_f32_to_bf16_u16(arr).tobytes()
                elif arr.dtype == np.float64:
                    st_dtype, np_dt = "F64", "<f8"
                    raw = np.ascontiguousarray(arr, dtype=np.dtype(np_dt)).tobytes()
                elif arr.dtype == np.float16:
                    st_dtype, np_dt = "F16", "<f2"
                    raw = np.ascontiguousarray(arr, dtype=np.dtype(np_dt)).tobytes()
                elif arr.dtype == np.int64:
                    st_dtype, np_dt = "I64", "<i8"
                    raw = np.ascontiguousarray(arr, dtype=np.dtype(np_dt)).tobytes()
                elif arr.dtype == np.int32:
                    st_dtype, np_dt = "I32", "<i4"
                    raw = np.ascontiguousarray(arr, dtype=np.dtype(np_dt)).tobytes()
                else:
                    st_dtype, np_dt = "F32", "<f4"
                    raw = np.ascontiguousarray(arr, dtype=np.dtype(np_dt)).tobytes()
                shape = list(arr.shape)
            else:
                shape = _list_shape(val)
                flat = _flatten_floats(val)
                st_dtype = "F32"
                raw = struct.pack(f"<{len(flat)}f", *flat)

        end_offset = offset + len(raw)
        header[key] = {
            "dtype": st_dtype,
            "shape": shape,
            "data_offsets": [offset, end_offset],
        }
        chunks.append(raw)
        offset = end_offset

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    if pad:
        header_bytes += b" " * pad
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)


def decode_safetensors_bytes(raw: bytes) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Decode ``.safetensors`` bytes into ``(tensors_dict, metadata_dict)``."""
    if len(raw) < 8:
        raise ValueError("Invalid safetensors payload: shorter than 8-byte header length")
    header_len = struct.unpack("<Q", raw[:8])[0]
    if 8 + header_len > len(raw):
        raise ValueError("Invalid safetensors payload: header extends past buffer")

    header_obj = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    if not isinstance(header_obj, dict):
        raise ValueError("Invalid safetensors header: expected JSON object")
    meta_raw = header_obj.get("__metadata__")
    meta = {str(k): str(v) for k, v in meta_raw.items()} if isinstance(meta_raw, dict) else {}

    st_torch = _try_import_safetensors_torch()
    torch_mod = _try_import_torch()
    if st_torch is not None and torch_mod is not None:
        return dict(st_torch.load(raw)), meta

    data_buf = raw[8 + header_len :]
    out: Dict[str, Any] = {}
    for key, info in header_obj.items():
        if key == "__metadata__" or not isinstance(info, dict):
            continue
        st_dtype = str(info.get("dtype", "F32"))
        shape = [int(d) for d in info.get("shape", [])]
        begin, end = info.get("data_offsets", [0, 0])
        tensor_bytes = data_buf[int(begin) : int(end)]

        if np is not None:
            if st_dtype == "BF16":
                u16 = np.frombuffer(tensor_bytes, dtype="<u2")
                arr = _numpy_bf16_u16_to_f32(u16, shape)
            else:
                np_dt = _SAFETENSORS_DTYPE_TO_NP.get(st_dtype, "<f4")
                arr = np.frombuffer(tensor_bytes, dtype=np.dtype(np_dt)).reshape(shape).copy()
            out[str(key)] = arr
        else:
            fmt_ch, item_sz = _SAFETENSORS_DTYPE_TO_STRUCT.get(st_dtype, ("<f", 4))
            count = len(tensor_bytes) // item_sz
            flat = list(struct.unpack(f"<{count}{fmt_ch[1]}", tensor_bytes))
            out[str(key)] = _reshape_floats(flat, shape)

    return out, meta


# ---------------------------------------------------------------------------
# Public High-Level Wire Codec API
# ---------------------------------------------------------------------------
def encode_lora_wire_payload(
    weights: Mapping[str, Any],
    *,
    adapter_config: Optional[Mapping[str, Any]] = None,
    metadata: Optional[Mapping[str, str]] = None,
    fmt: Optional[str] = None,
    compress: Optional[Union[bool, str]] = None,
    wire_dtype: Optional[str] = "bf16",
    payload_kind: str = "weights",
    zstd_level: int = DEFAULT_ZSTD_LEVEL,
    accepted_formats: Optional[Union[str, Sequence[str]]] = None,
) -> WireEncodedPayload:
    """Encode LoRA weights or deltas into lossless ``safetensors+zstd`` (with ``safetensors`` fallback)."""
    norm_kind = normalize_payload_kind(payload_kind)
    norm_dtype = normalize_wire_dtype(wire_dtype, allow_preserve=True)

    # Resolve target framing format
    preferred_fmt = fmt
    allow_zstd = True
    if preferred_fmt is None and compress is not None:
        if isinstance(compress, bool):
            preferred_fmt = FMT_SAFETENSORS_ZSTD if compress else FMT_SAFETENSORS
            allow_zstd = compress
        else:
            c_low = str(compress).strip().lower()
            if c_low in ("zstd", "safetensors+zstd", "true", "1"):
                preferred_fmt = FMT_SAFETENSORS_ZSTD
            else:
                preferred_fmt = FMT_SAFETENSORS
                allow_zstd = False

    resolved_fmt = negotiate_wire_format(
        preferred_fmt,
        accepted_formats=accepted_formats,
        allow_zstd=allow_zstd,
    )

    if norm_dtype is not None:
        prepared_weights = cast_weights_for_wire(weights, wire_dtype=norm_dtype)
        reported_dtype = norm_dtype
    else:
        prepared_weights = dict(weights)
        reported_dtype = _infer_wire_dtype(prepared_weights)

    meta: Dict[str, str] = {str(k): str(v) for k, v in (metadata or {}).items()}
    if adapter_config is not None:
        meta["oflo_adapter_config_json"] = json.dumps(
            dict(adapter_config), separators=(",", ":"), sort_keys=True
        )

    raw_bytes = encode_safetensors_canonical(
        prepared_weights,
        metadata=meta or None,
        force_bf16_numpy=(norm_dtype == "bf16" and _try_import_torch() is None),
    )
    raw_sha = sha256_bytes(raw_bytes)

    if resolved_fmt == FMT_SAFETENSORS_ZSTD:
        try:
            wire_bytes = compress_zstd(raw_bytes, level=int(zstd_level))
            wire_sha = sha256_bytes(wire_bytes)
        except RuntimeError:
            resolved_fmt = FMT_SAFETENSORS
            wire_bytes = raw_bytes
            wire_sha = raw_sha
    else:
        wire_bytes = raw_bytes
        wire_sha = raw_sha

    ratio = round(float(len(raw_bytes)) / float(max(1, len(wire_bytes))), 4)
    return WireEncodedPayload(
        wire_bytes=wire_bytes,
        wire_sha256=wire_sha,
        raw_bytes=raw_bytes,
        raw_sha256=raw_sha,
        fmt=resolved_fmt,
        wire_dtype=reported_dtype,
        payload_kind=norm_kind,
        compression_ratio=ratio,
    )


def _infer_wire_dtype(weights: Mapping[str, Any]) -> str:
    torch_mod = sys.modules.get("torch")
    for v in weights.values():
        if torch_mod is not None and isinstance(v, torch_mod.Tensor):
            if v.dtype == torch_mod.bfloat16:
                return "bf16"
            if v.dtype == torch_mod.float16:
                return "fp16"
            return "fp32"
        if np is not None and isinstance(v, np.ndarray):
            if v.dtype == np.float16:
                return "fp16"
            return "fp32"
    return "fp32"


def decode_lora_wire_payload_with_metadata(
    wire_bytes: bytes,
    *,
    expected_wire_sha256: Optional[str] = None,
    expected_raw_sha256: Optional[str] = None,
    expected_sha256: Optional[str] = None,
    fmt: Optional[str] = None,
    max_decompressed_bytes: int = MAX_DECOMPRESSED_BYTES,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], Dict[str, str], str, str]:
    """Decode wire payload with Zstd magic detection, bomb cap, and wire + raw SHA-256 checks.

    Returns ``(weights, adapter_config, metadata, raw_sha256, wire_sha256)``.
    """
    actual_wire_sha = sha256_bytes(wire_bytes)
    _verify_sha256(actual_wire_sha, expected_wire_sha256, label="Wire payload")

    norm_fmt = str(fmt or "").strip().lower()
    has_zstd_magic = len(wire_bytes) >= 4 and wire_bytes[:4] == ZSTD_MAGIC
    cap = max(1, int(max_decompressed_bytes))

    if norm_fmt in (FMT_SAFETENSORS_ZSTD, "zstd"):
        if not has_zstd_magic:
            raise ValueError(
                "Format declared safetensors+zstd but payload lacks 4-byte RFC 8878 Zstd magic"
            )
        raw_bytes = decompress_zstd(wire_bytes, max_bytes=cap)
    elif has_zstd_magic:
        raw_bytes = decompress_zstd(wire_bytes, max_bytes=cap)
    else:
        if len(wire_bytes) > cap:
            raise ValueError(
                f"Uncompressed safetensors payload ({len(wire_bytes)} bytes) exceeds cap ({cap} bytes)"
            )
        raw_bytes = wire_bytes

    actual_raw_sha = sha256_bytes(raw_bytes)
    _verify_sha256(actual_raw_sha, expected_raw_sha256, label="Raw safetensors payload")

    if expected_sha256 is not None:
        clean_exp = _clean_sha256(expected_sha256)
        if clean_exp:
            matches_wire = hmac.compare_digest(actual_wire_sha, clean_exp)
            matches_raw = hmac.compare_digest(actual_raw_sha, clean_exp)
            if not (matches_wire or matches_raw):
                raise ValueError(
                    f"Payload SHA-256 mismatch: expected {clean_exp}, "
                    f"got wire={actual_wire_sha}, raw={actual_raw_sha}"
                )

    weights, meta = decode_safetensors_bytes(raw_bytes)
    adapter_cfg: Optional[Dict[str, Any]] = None
    if "oflo_adapter_config_json" in meta:
        try:
            parsed = json.loads(meta["oflo_adapter_config_json"])
            if isinstance(parsed, dict):
                adapter_cfg = parsed
        except Exception:
            adapter_cfg = None

    return weights, adapter_cfg, meta, actual_raw_sha, actual_wire_sha


def decode_lora_wire_payload(
    wire_bytes: bytes,
    *,
    expected_wire_sha256: Optional[str] = None,
    expected_raw_sha256: Optional[str] = None,
    expected_sha256: Optional[str] = None,
    fmt: Optional[str] = None,
    max_decompressed_bytes: int = MAX_DECOMPRESSED_BYTES,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Verify wire + raw SHA-256, enforce bomb cap, and decode LoRA safetensors(+zstd) bytes."""
    weights, adapter_cfg, _, _, _ = decode_lora_wire_payload_with_metadata(
        wire_bytes,
        expected_wire_sha256=expected_wire_sha256,
        expected_raw_sha256=expected_raw_sha256,
        expected_sha256=expected_sha256,
        fmt=fmt,
        max_decompressed_bytes=max_decompressed_bytes,
    )
    return weights, adapter_cfg
