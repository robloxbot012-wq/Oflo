"""Generalized Strata 3-tier (VRAM + Pinned RAM + Direct Async NVMe) MoE/FFN training offload engine."""

from __future__ import annotations

import copy
import ctypes
import errno
import hashlib
import inspect
import math
import mmap
import os
import struct
import sys
import threading
import time
import zlib
from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import bitsandbytes as _bnb  # type: ignore[import-untyped]
except Exception:  # pragma: no cover
    _bnb = None

try:
    from safetensors import safe_open
except Exception:  # pragma: no cover
    safe_open = None  # type: ignore[assignment]

ExpertKey = tuple[int, int]
ExpertLayoutKind = Literal[
    "fused_3d_out_in",
    "fused_3d_in_out_sparse",
    "fused_3d_in_out_dense_bmm",
    "module_list_2d",
    "dense_ffn",
]
GatingKind = Literal[
    "swiglu_split",
    "swiglu_interleaved_clamped",
    "geglu_split",
    "ungated",
    "custom",
]

_SECTOR_BYTES = 4096
_ALIGN16 = 16
_ARENA_MAGIC = b"OFLST002"
_ARENA_VERSION = 2
_ARENA_FIXED_HDR_FMT = "<8sIIIIIIIQQI"
_ARENA_FIXED_HDR_SIZE = struct.calcsize(_ARENA_FIXED_HDR_FMT)
_MB = float(1024 * 1024)
_GROUPED_MM_SUPPORT_CACHE: dict[tuple[str, int, torch.dtype], bool] = {}


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def _hash_u64(text: str) -> int:
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return struct.unpack("<Q", digest)[0]


def _get_free_ram_mb() -> int:
    if sys.platform == "win32":
        class _MEMSTAT(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_uint32),
                ("dwMemoryLoad", ctypes.c_uint32),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        st = _MEMSTAT()
        st.dwLength = ctypes.sizeof(_MEMSTAT)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return max(256, int(st.ullAvailPhys // (1024 * 1024)))
    else:
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        return max(256, int(line.split()[1]) // 1024)
        except OSError:
            pass
    return 8192


def _get_gpu_l2_bytes(device: torch.device) -> int:
    if device.type != "cuda":
        return 0
    try:
        props = torch.cuda.get_device_properties(device)
        l2 = int(getattr(props, "L2_cache_size", 0) or getattr(props, "l2_cache_size", 0) or 0)
        if l2 > 0:
            return l2
    except Exception:
        pass
    return 64 * 1024 * 1024


def _supports_grouped_mm(device: torch.device, dtype: torch.dtype) -> bool:
    if device.type != "cuda" or not hasattr(F, "grouped_mm"):
        return False
    if dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    key = (device.type, device.index or 0, dtype)
    cached = _GROUPED_MM_SUPPORT_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        a = torch.zeros((2, 16), device=device, dtype=dtype)
        b = torch.zeros((2, 16, 16), device=device, dtype=dtype)
        offs = torch.tensor([1, 2], device=device, dtype=torch.int32)
        _ = F.grouped_mm(a, b, offs=offs)
        _GROUPED_MM_SUPPORT_CACHE[key] = True
    except Exception:
        _GROUPED_MM_SUPPORT_CACHE[key] = False
    return _GROUPED_MM_SUPPORT_CACHE[key]


def _get_shared_nf4_code(device: torch.device) -> torch.Tensor:
    if _bnb is None:
        raise RuntimeError("bitsandbytes is required for Flat-NF4 Strata quantization.")
    fn = getattr(_bnb.functional, "get_4bit_type", None)
    if callable(fn):
        return fn("nf4", device=device).to(device=device, dtype=torch.float32).contiguous()
    probe = torch.zeros((8, 8), device=device, dtype=torch.bfloat16)
    _, qs = _bnb.functional.quantize_4bit(
        probe, blocksize=64, compress_statistics=False, quant_type="nf4"
    )
    return qs.code.detach().to(device=device, dtype=torch.float32).contiguous()


def _dequantize_fp8_with_scale(weight: torch.Tensor, scale: torch.Tensor | None) -> torch.Tensor:
    if weight.dtype not in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e5m2", None),
        getattr(torch, "float8_e4m3fnuz", None),
        getattr(torch, "float8_e5m2fnuz", None),
    ):
        return weight
    wf = weight.to(torch.float32)
    if scale is None:
        return wf.to(torch.bfloat16)
    sf = scale.to(device=wf.device, dtype=torch.float32)
    if sf.ndim == 0 or sf.numel() == 1:
        return (wf * sf).to(torch.bfloat16)
    if sf.shape == wf.shape:
        return (wf * sf).to(torch.bfloat16)
    if wf.ndim == 2 and sf.ndim == 2:
        r_blk = max(1, (wf.shape[0] + sf.shape[0] - 1) // sf.shape[0])
        c_blk = max(1, (wf.shape[1] + sf.shape[1] - 1) // sf.shape[1])
        s_exp = sf.repeat_interleave(r_blk, dim=0).repeat_interleave(c_blk, dim=1)
        s_exp = s_exp[: wf.shape[0], : wf.shape[1]]
        return (wf * s_exp).to(torch.bfloat16)
    return (wf * sf).to(torch.bfloat16)


@dataclass(frozen=True)
class MoELayerTopology:
    """Zero-allowlist structural descriptor for an offloaded MoE or dense FFN layer."""

    layer_idx: int
    module_path: str
    layout: ExpertLayoutKind
    num_experts: int
    top_k: int
    hidden_size: int
    intermediate_size: int
    has_gate: bool = True
    has_bias: bool = False
    has_post_expert_norm: bool = False
    is_transposed_3d: bool = False
    gating_kind: GatingKind = "swiglu_split"
    act_fn_name: str = "silu"
    gate_alpha: float = 1.702
    gate_limit: float = 7.0
    is_hash_moe: bool = False
    param_count_per_expert: int = 0
    total_expert_params: int = 0
    gate_up_param_name: str = "gate_up_proj"
    up_param_name: str | None = None
    down_param_name: str = "down_proj"
    gate_up_bias_name: str | None = None
    down_bias_name: str | None = None
    expert_param_prefixes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExpertSlotLayout:
    """Fixed 4096-byte-aligned binary slab layout (Flat-NF4 or raw BF16/FP32)."""

    hidden_size: int
    intermediate_size: int
    has_gate: bool
    has_bias: bool
    quantization_mode: Literal["nf4", "none"]
    compute_dtype: torch.dtype
    blocksize: int
    gu_out: int
    gu_in: int
    dn_out: int
    dn_in: int
    off_q_gu: int
    sz_q_gu: int
    off_am_gu: int
    sz_am_gu: int
    off_q_dn: int
    sz_q_dn: int
    off_am_dn: int
    sz_am_dn: int
    off_b_gu: int
    sz_b_gu: int
    off_b_dn: int
    sz_b_dn: int
    raw_bytes: int
    slot_bytes: int

    @classmethod
    def from_topology(
        cls,
        topo: MoELayerTopology,
        *,
        quantization_mode: Literal["nf4", "none"],
        compute_dtype: torch.dtype,
        blocksize: int = 64,
    ) -> ExpertSlotLayout:
        H = topo.hidden_size
        I = topo.intermediate_size
        gu_out = (2 * I) if topo.has_gate else I
        gu_in = H
        dn_out = H
        dn_in = I
        gu_numel = gu_out * gu_in
        dn_numel = dn_out * dn_in

        eff_quant: Literal["nf4", "none"] = quantization_mode
        if eff_quant == "nf4" and (
            _bnb is None
            or gu_numel % blocksize != 0
            or dn_numel % blocksize != 0
            or gu_numel < blocksize
            or dn_numel < blocksize
        ):
            eff_quant = "none"

        elem_bytes = torch.empty((), dtype=compute_dtype).element_size()
        cursor = 0

        if eff_quant == "nf4":
            off_q_gu = cursor
            sz_q_gu = gu_numel // 2
            cursor = _align_up(cursor + sz_q_gu, _ALIGN16)

            off_am_gu = cursor
            sz_am_gu = (gu_numel // blocksize) * 4
            cursor = _align_up(cursor + sz_am_gu, _ALIGN16)

            off_q_dn = cursor
            sz_q_dn = dn_numel // 2
            cursor = _align_up(cursor + sz_q_dn, _ALIGN16)

            off_am_dn = cursor
            sz_am_dn = (dn_numel // blocksize) * 4
            cursor = _align_up(cursor + sz_am_dn, _ALIGN16)
        else:
            off_q_gu = cursor
            sz_q_gu = gu_numel * elem_bytes
            cursor = _align_up(cursor + sz_q_gu, _ALIGN16)
            off_am_gu = cursor
            sz_am_gu = 0

            off_q_dn = cursor
            sz_q_dn = dn_numel * elem_bytes
            cursor = _align_up(cursor + sz_q_dn, _ALIGN16)
            off_am_dn = cursor
            sz_am_dn = 0

        if topo.has_bias:
            off_b_gu = cursor
            sz_b_gu = gu_out * elem_bytes
            cursor = _align_up(cursor + sz_b_gu, _ALIGN16)

            off_b_dn = cursor
            sz_b_dn = dn_out * elem_bytes
            cursor = _align_up(cursor + sz_b_dn, _ALIGN16)
        else:
            off_b_gu = cursor
            sz_b_gu = 0
            off_b_dn = cursor
            sz_b_dn = 0

        raw_bytes = cursor
        slot_bytes = _align_up(max(_SECTOR_BYTES, raw_bytes), _SECTOR_BYTES)

        return cls(
            hidden_size=H,
            intermediate_size=I,
            has_gate=topo.has_gate,
            has_bias=topo.has_bias,
            quantization_mode=eff_quant,
            compute_dtype=compute_dtype,
            blocksize=blocksize,
            gu_out=gu_out,
            gu_in=gu_in,
            dn_out=dn_out,
            dn_in=dn_in,
            off_q_gu=off_q_gu,
            sz_q_gu=sz_q_gu,
            off_am_gu=off_am_gu,
            sz_am_gu=sz_am_gu,
            off_q_dn=off_q_dn,
            sz_q_dn=sz_q_dn,
            off_am_dn=off_am_dn,
            sz_am_dn=sz_am_dn,
            off_b_gu=off_b_gu,
            sz_b_gu=sz_b_gu,
            off_b_dn=off_b_dn,
            sz_b_dn=sz_b_dn,
            raw_bytes=raw_bytes,
            slot_bytes=slot_bytes,
        )

    def pack_into_slot(
        self,
        dst_u8: torch.Tensor,
        w_gu: torch.Tensor,
        w_dn: torch.Tensor,
        b_gu: torch.Tensor | None = None,
        b_dn: torch.Tensor | None = None,
        *,
        quant_device: torch.device | None = None,
    ) -> None:
        """Pack one expert `(w_gu [gu_out, H], w_dn [H, I])` into a 4K-aligned uint8 slot."""
        dst = dst_u8[: self.slot_bytes]
        if self.quantization_mode == "nf4":
            assert _bnb is not None
            qdev = quant_device if (quant_device is not None and quant_device.type == "cuda") else torch.device("cuda")
            w_gu_dev = w_gu.to(device=qdev, dtype=self.compute_dtype).contiguous()
            q_gu, qs_gu = _bnb.functional.quantize_4bit(
                w_gu_dev,
                blocksize=self.blocksize,
                compress_statistics=False,
                quant_type="nf4",
            )
            dst[self.off_q_gu : self.off_q_gu + self.sz_q_gu].copy_(q_gu.reshape(-1).to("cpu"))
            dst[self.off_am_gu : self.off_am_gu + self.sz_am_gu].copy_(
                qs_gu.absmax.detach().to(device="cpu", dtype=torch.float32).contiguous().view(torch.uint8)
            )

            w_dn_dev = w_dn.to(device=qdev, dtype=self.compute_dtype).contiguous()
            q_dn, qs_dn = _bnb.functional.quantize_4bit(
                w_dn_dev,
                blocksize=self.blocksize,
                compress_statistics=False,
                quant_type="nf4",
            )
            dst[self.off_q_dn : self.off_q_dn + self.sz_q_dn].copy_(q_dn.reshape(-1).to("cpu"))
            dst[self.off_am_dn : self.off_am_dn + self.sz_am_dn].copy_(
                qs_dn.absmax.detach().to(device="cpu", dtype=torch.float32).contiguous().view(torch.uint8)
            )
        else:
            w_gu_c = w_gu.to(device="cpu", dtype=self.compute_dtype).contiguous()
            dst[self.off_q_gu : self.off_q_gu + self.sz_q_gu].copy_(w_gu_c.view(torch.uint8).reshape(-1))
            w_dn_c = w_dn.to(device="cpu", dtype=self.compute_dtype).contiguous()
            dst[self.off_q_dn : self.off_q_dn + self.sz_q_dn].copy_(w_dn_c.view(torch.uint8).reshape(-1))

        if self.has_bias:
            bg = (
                b_gu.to(device="cpu", dtype=self.compute_dtype).contiguous()
                if b_gu is not None
                else torch.zeros((self.gu_out,), dtype=self.compute_dtype)
            )
            bd = (
                b_dn.to(device="cpu", dtype=self.compute_dtype).contiguous()
                if b_dn is not None
                else torch.zeros((self.dn_out,), dtype=self.compute_dtype)
            )
            dst[self.off_b_gu : self.off_b_gu + self.sz_b_gu].copy_(bg.view(torch.uint8).reshape(-1))
            dst[self.off_b_dn : self.off_b_dn + self.sz_b_dn].copy_(bd.view(torch.uint8).reshape(-1))

        if self.raw_bytes < self.slot_bytes:
            dst[self.raw_bytes : self.slot_bytes].zero_()

    def dequantize_into(
        self,
        slab_u8: torch.Tensor,
        nf4_code: torch.Tensor | None,
        out_w_gu: torch.Tensor,
        out_w_dn: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Dequantize one slab directly into static `(out_w_gu, out_w_dn)` with zero weight allocs."""
        if self.quantization_mode == "nf4":
            assert _bnb is not None and nf4_code is not None
            q_gu = slab_u8[self.off_q_gu : self.off_q_gu + self.sz_q_gu]
            am_gu = slab_u8[self.off_am_gu : self.off_am_gu + self.sz_am_gu].view(torch.float32)
            qs_gu = _bnb.functional.QuantState(
                absmax=am_gu,
                shape=torch.Size((self.gu_out, self.gu_in)),
                code=nf4_code,
                blocksize=self.blocksize,
                quant_type="nf4",
                dtype=self.compute_dtype,
            )
            _bnb.functional.dequantize_4bit(q_gu, quant_state=qs_gu, out=out_w_gu)

            q_dn = slab_u8[self.off_q_dn : self.off_q_dn + self.sz_q_dn]
            am_dn = slab_u8[self.off_am_dn : self.off_am_dn + self.sz_am_dn].view(torch.float32)
            qs_dn = _bnb.functional.QuantState(
                absmax=am_dn,
                shape=torch.Size((self.dn_out, self.dn_in)),
                code=nf4_code,
                blocksize=self.blocksize,
                quant_type="nf4",
                dtype=self.compute_dtype,
            )
            _bnb.functional.dequantize_4bit(q_dn, quant_state=qs_dn, out=out_w_dn)
        else:
            w_gu = (
                slab_u8[self.off_q_gu : self.off_q_gu + self.sz_q_gu]
                .view(self.compute_dtype)
                .view(self.gu_out, self.gu_in)
            )
            w_dn = (
                slab_u8[self.off_q_dn : self.off_q_dn + self.sz_q_dn]
                .view(self.compute_dtype)
                .view(self.dn_out, self.dn_in)
            )
            out_w_gu.copy_(w_gu)
            out_w_dn.copy_(w_dn)

        if self.has_bias:
            b_gu = slab_u8[self.off_b_gu : self.off_b_gu + self.sz_b_gu].view(self.compute_dtype)
            b_dn = slab_u8[self.off_b_dn : self.off_b_dn + self.sz_b_dn].view(self.compute_dtype)
            return b_gu, b_dn
        return None, None


# ---------------------------------------------------------------------------
# Zero-Allowlist Structural Discovery
# ---------------------------------------------------------------------------


def _infer_gating_kind(mod: nn.Module, has_gate: bool) -> tuple[GatingKind, str, float, float]:
    act_fn = getattr(mod, "act_fn", None)
    act_name = type(act_fn).__name__.lower() if act_fn is not None else "silu"
    if not has_gate:
        return ("ungated", act_name, 1.0, 0.0)
    if hasattr(mod, "alpha") and hasattr(mod, "limit"):
        return (
            "swiglu_interleaved_clamped",
            act_name,
            float(getattr(mod, "alpha", 1.702)),
            float(getattr(mod, "limit", 7.0)),
        )
    if "silu" in act_name:
        return ("swiglu_split", act_name, 1.0, 0.0)
    if "gelu" in act_name:
        return ("geglu_split", act_name, 1.0, 0.0)
    return ("custom", act_name, 1.0, 0.0)


def _infer_top_k(parent_mod: nn.Module | None, config: Any | None, num_experts: int) -> int:
    for owner in (parent_mod, config):
        if owner is None:
            continue
        for attr in (
            "num_experts_per_tok",
            "top_k",
            "num_selected_experts",
            "moe_top_k",
            "experts_per_token",
        ):
            val = getattr(owner, attr, None)
            if isinstance(val, int) and 1 <= val <= num_experts:
                return val
        if parent_mod is owner:
            router = getattr(owner, "gate", None) or getattr(owner, "router", None)
            if router is not None:
                for attr in ("top_k", "num_experts_per_tok"):
                    val = getattr(router, attr, None)
                    if isinstance(val, int) and 1 <= val <= num_experts:
                        return val
    return min(2, num_experts)


def _detect_is_hash_moe(layer: nn.Module, parent_mod: nn.Module | None) -> bool:
    for owner in (parent_mod, layer):
        if owner is None:
            continue
        for name, _ in owner.named_buffers():
            if "tid2eid" in name.lower():
                return True
        for name, _ in owner.named_parameters():
            if "tid2eid" in name.lower():
                return True
        for _, child in owner.named_modules():
            if hasattr(child, "tid2eid"):
                return True
    return False


def is_router_module(
    mod_name: str,
    mod: nn.Module,
    hidden_size: int,
    known_expert_counts: set[int] | None = None,
) -> bool:
    """Detect MoE router gates structurally (including non-nn.Linear TopKRouter modules)."""
    leaf = mod_name.rsplit(".", 1)[-1].lower()
    if "shared_expert" in mod_name.lower():
        return False
    if "gate_proj" in leaf:
        return False
    w = getattr(mod, "weight", None)
    if isinstance(w, nn.Parameter) and w.ndim == 2:
        out_f, in_f = int(w.shape[0]), int(w.shape[1])
        if in_f == hidden_size and leaf in ("gate", "router", "moe_gate", "routing"):
            return True
        if known_expert_counts and in_f == hidden_size and out_f in known_expert_counts:
            if "router" in type(mod).__name__.lower() or leaf in ("gate", "router"):
                return True
    return False


def _inspect_fused_3d_module(
    layer_idx: int,
    mod_path: str,
    mod: nn.Module,
    parent_mod: nn.Module | None,
    layer: nn.Module,
    *,
    hidden_size: int,
    config: Any | None,
    layers_prefix: str,
) -> MoELayerTopology | None:
    params_3d = {
        name: p
        for name, p in mod.named_parameters(recurse=False)
        if p.ndim == 3 and int(p.shape[0]) >= 2
    }
    if len(params_3d) < 2:
        return None

    E = int(next(iter(params_3d.values())).shape[0])
    if any(int(p.shape[0]) != E for p in params_3d.values()):
        return None

    gu_name: str | None = None
    up_name: str | None = None
    dn_name: str | None = None
    for name in params_3d:
        low = name.lower()
        if "gate_up" in low or "w1_w3" in low or "wi" in low:
            gu_name = name
        elif "down" in low or low == "w2" or "wo" in low:
            dn_name = name
        elif "gate" in low or low == "w1":
            gu_name = gu_name or name
        elif "up" in low or low == "w3":
            up_name = name

    if gu_name is None and up_name is not None:
        gu_name = up_name
        up_name = None

    if gu_name is None or dn_name is None:
        ordered = list(params_3d.keys())
        if len(ordered) == 2:
            up_name = None
            p0, p1 = params_3d[ordered[0]], params_3d[ordered[1]]
            if p0.numel() >= p1.numel():
                gu_name, dn_name = ordered[0], ordered[1]
            else:
                gu_name, dn_name = ordered[1], ordered[0]
        elif len(ordered) == 3:
            gu_name, up_name, dn_name = ordered[0], ordered[1], ordered[2]
        else:
            return None

    gu_p = params_3d[gu_name]
    dn_p = params_3d[dn_name]
    H = hidden_size

    # Infer (E, out, in) vs (E, in, out) purely from tensor geometry + signature
    gu_d1, gu_d2 = int(gu_p.shape[1]), int(gu_p.shape[2])
    dn_d1, dn_d2 = int(dn_p.shape[1]), int(dn_p.shape[2])

    is_transposed = False
    if gu_d2 == H and dn_d1 == H:
        is_transposed = False
        gu_out = gu_d1
        I = dn_d2
    elif gu_d1 == H and dn_d2 == H:
        is_transposed = True
        gu_out = gu_d2
        I = dn_d1
    else:
        # Square edge case (H == I or H == 2*I): inspect forward source safely
        src = ""
        try:
            src = inspect.getsource(type(mod))
        except Exception:
            pass
        if "is_transposed=True" in src or "torch.bmm(" in src:
            is_transposed = True
            gu_out = gu_d2
            I = dn_d1
        else:
            is_transposed = False
            gu_out = gu_d1
            I = dn_d2

    has_gate = (up_name is not None) or (gu_out == 2 * I)
    if up_name is not None:
        gu_out = 2 * I

    params_2d = {
        name: p
        for name, p in mod.named_parameters(recurse=False)
        if p.ndim == 2 and int(p.shape[0]) == E
    }
    b_gu_name: str | None = None
    b_dn_name: str | None = None
    for name, p in params_2d.items():
        low = name.lower()
        if "bias" in low:
            if "down" in low or "w2" in low or int(p.shape[1]) == H and ("gate" not in low and "up" not in low):
                b_dn_name = name
            else:
                b_gu_name = name
    has_bias = b_gu_name is not None or b_dn_name is not None

    # Determine forward contract structurally
    sig = inspect.signature(mod.forward)
    pos_params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if is_transposed:
        if len(pos_params) <= 1:
            layout: ExpertLayoutKind = "fused_3d_in_out_dense_bmm"
        else:
            layout = "fused_3d_in_out_sparse"
    else:
        layout = "fused_3d_out_in"

    gating_kind, act_name, alpha, limit = _infer_gating_kind(mod, has_gate)
    has_post_norm = any(
        "norm" in cname.lower()
        for cname, _ in mod.named_children()
    ) or hasattr(mod, "post_expert_norm")
    top_k = _infer_top_k(parent_mod, config, E)
    total_params = sum(p.numel() for p in mod.parameters())
    per_exp = total_params // max(1, E)
    prefix = f"{layers_prefix}.{layer_idx}.{mod_path}"

    return MoELayerTopology(
        layer_idx=layer_idx,
        module_path=mod_path,
        layout=layout,
        num_experts=E,
        top_k=top_k,
        hidden_size=H,
        intermediate_size=I,
        has_gate=has_gate,
        has_bias=has_bias,
        has_post_expert_norm=has_post_norm,
        is_transposed_3d=is_transposed,
        gating_kind=gating_kind,
        act_fn_name=act_name,
        gate_alpha=alpha,
        gate_limit=limit,
        is_hash_moe=_detect_is_hash_moe(layer, parent_mod),
        param_count_per_expert=per_exp,
        total_expert_params=total_params,
        gate_up_param_name=gu_name,
        up_param_name=up_name,
        down_param_name=dn_name,
        gate_up_bias_name=b_gu_name,
        down_bias_name=b_dn_name,
        expert_param_prefixes=(prefix,),
    )


def _inspect_module_list_2d(
    layer_idx: int,
    mod_path: str,
    mod_list: nn.ModuleList,
    parent_mod: nn.Module | None,
    layer: nn.Module,
    *,
    hidden_size: int,
    config: Any | None,
    layers_prefix: str,
) -> MoELayerTopology | None:
    E = len(mod_list)
    if E < 2:
        return None
    exp0 = mod_list[0]
    linears = {
        name: m
        for name, m in exp0.named_modules()
        if isinstance(m, nn.Linear)
    }
    if len(linears) < 2:
        return None

    gate_n: str | None = None
    up_n: str | None = None
    dn_n: str | None = None
    for name in linears:
        leaf = name.rsplit(".", 1)[-1].lower()
        if leaf in ("gate_proj", "w1", "gate_up_proj"):
            gate_n = name
        elif leaf in ("up_proj", "w3", "fc1"):
            up_n = name
        elif leaf in ("down_proj", "w2", "fc2"):
            dn_n = name

    if dn_n is None:
        for name, lin in linears.items():
            if lin.out_features == hidden_size and name != gate_n and name != up_n:
                dn_n = name
                break
    if gate_n is None and up_n is not None and dn_n is not None:
        gate_n, up_n = up_n, None
    if gate_n is None or dn_n is None:
        return None

    dn_lin = linears[dn_n]
    gu_lin = linears[gate_n]
    I = int(dn_lin.in_features)
    H = int(dn_lin.out_features)
    has_gate = (up_n is not None) or (int(gu_lin.out_features) == 2 * I)
    has_bias = (gu_lin.bias is not None) or (dn_lin.bias is not None)
    if up_n is not None and linears[up_n].bias is not None:
        has_bias = True

    gating_kind, act_name, alpha, limit = _infer_gating_kind(exp0, has_gate)
    top_k = _infer_top_k(parent_mod, config, E)
    total_params = sum(p.numel() for p in mod_list.parameters())
    per_exp = total_params // max(1, E)
    prefix = f"{layers_prefix}.{layer_idx}.{mod_path}"

    return MoELayerTopology(
        layer_idx=layer_idx,
        module_path=mod_path,
        layout="module_list_2d",
        num_experts=E,
        top_k=top_k,
        hidden_size=H,
        intermediate_size=I,
        has_gate=has_gate,
        has_bias=has_bias,
        has_post_expert_norm=any("norm" in cname.lower() for cname, _ in exp0.named_children()),
        is_transposed_3d=False,
        gating_kind=gating_kind,
        act_fn_name=act_name,
        gate_alpha=alpha,
        gate_limit=limit,
        is_hash_moe=_detect_is_hash_moe(layer, parent_mod),
        param_count_per_expert=per_exp,
        total_expert_params=total_params,
        gate_up_param_name=gate_n,
        up_param_name=up_n,
        down_param_name=dn_n,
        expert_param_prefixes=(prefix,),
    )


def discover_model_moe_topologies(
    layers: Sequence[nn.Module],
    *,
    hidden_size: int,
    config: Any | None,
    layers_prefix: str,
) -> list[MoELayerTopology]:
    """Scan EVERY decoder layer structurally (zero model-name checks) for MoE routed expert banks."""
    topologies: list[MoELayerTopology] = []
    for layer_idx, layer in enumerate(layers):
        found_in_layer: MoELayerTopology | None = None
        parent_map: dict[str, nn.Module] = {"": layer}
        for name, mod in layer.named_modules():
            if not name:
                continue
            parent_path = name.rsplit(".", 1)[0] if "." in name else ""
            parent_mod = parent_map.get(parent_path, layer)
            parent_map[name] = mod

            low = name.lower()
            if "shared_expert" in low or "attn" in low or "attention" in low:
                continue

            if isinstance(mod, nn.ModuleList):
                topo = _inspect_module_list_2d(
                    layer_idx,
                    name,
                    mod,
                    parent_mod,
                    layer,
                    hidden_size=hidden_size,
                    config=config,
                    layers_prefix=layers_prefix,
                )
                if topo is not None:
                    found_in_layer = topo
                    break
            else:
                topo = _inspect_fused_3d_module(
                    layer_idx,
                    name,
                    mod,
                    parent_mod,
                    layer,
                    hidden_size=hidden_size,
                    config=config,
                    layers_prefix=layers_prefix,
                )
                if topo is not None:
                    found_in_layer = topo
                    break
        if found_in_layer is not None:
            topologies.append(found_in_layer)
    return topologies


def discover_dense_ffn_topologies(
    layers: Sequence[nn.Module],
    *,
    hidden_size: int,
    layers_prefix: str,
    exclude_layer_indices: set[int] | None = None,
) -> list[MoELayerTopology]:
    """Discover dense MLP/FFN blocks (`E=1, top_k=1`) for oversized dense model Strata offload."""
    excluded = exclude_layer_indices or set()
    topologies: list[MoELayerTopology] = []
    for layer_idx, layer in enumerate(layers):
        if layer_idx in excluded:
            continue
        for cname, child in layer.named_children():
            low = cname.lower()
            if low not in ("mlp", "feed_forward", "ffn", "block_sparse_moe"):
                continue
            linears = {
                n: m for n, m in child.named_modules() if isinstance(m, nn.Linear)
            }
            gate_n = next((n for n in linears if n.rsplit(".", 1)[-1] in ("gate_proj", "w1", "gate_up_proj")), None)
            up_n = next((n for n in linears if n.rsplit(".", 1)[-1] in ("up_proj", "w3", "fc1")), None)
            dn_n = next((n for n in linears if n.rsplit(".", 1)[-1] in ("down_proj", "w2", "fc2")), None)
            if gate_n is None and up_n is not None:
                gate_n, up_n = up_n, None
            if gate_n is None or dn_n is None:
                continue
            dn_lin = linears[dn_n]
            gu_lin = linears[gate_n]
            I = int(dn_lin.in_features)
            H = int(dn_lin.out_features)
            if H != hidden_size:
                continue
            has_gate = (up_n is not None) or (int(gu_lin.out_features) == 2 * I)
            has_bias = (gu_lin.bias is not None) or (dn_lin.bias is not None)
            if up_n is not None and linears[up_n].bias is not None:
                has_bias = True
            gating_kind, act_name, alpha, limit = _infer_gating_kind(child, has_gate)
            total_params = sum(p.numel() for p in child.parameters())
            prefix = f"{layers_prefix}.{layer_idx}.{cname}"
            topologies.append(
                MoELayerTopology(
                    layer_idx=layer_idx,
                    module_path=cname,
                    layout="dense_ffn",
                    num_experts=1,
                    top_k=1,
                    hidden_size=H,
                    intermediate_size=I,
                    has_gate=has_gate,
                    has_bias=has_bias,
                    gating_kind=gating_kind,
                    act_fn_name=act_name,
                    gate_alpha=alpha,
                    gate_limit=limit,
                    param_count_per_expert=total_params,
                    total_expert_params=total_params,
                    gate_up_param_name=gate_n,
                    up_param_name=up_n,
                    down_param_name=dn_n,
                    expert_param_prefixes=(prefix,),
                )
            )
            break
    return topologies


# ---------------------------------------------------------------------------
# WeightRenaming & ExpertDiskLocator
# ---------------------------------------------------------------------------


def extract_weight_renamings(meta_model: nn.Module | None) -> list[tuple[str, str]]:
    """Extract `(source_pattern, target_pattern)` string renamings from transformers 5.x mapping."""
    if meta_model is None:
        return []
    pairs: list[tuple[str, str]] = []
    try:
        from transformers.conversion_mapping import get_model_conversion_mapping

        mappings = get_model_conversion_mapping(meta_model)
        for m in mappings:
            src_pats = getattr(m, "source_patterns", None)
            tgt_pats = getattr(m, "target_patterns", None)
            if (
                isinstance(src_pats, (list, tuple))
                and isinstance(tgt_pats, (list, tuple))
                and len(src_pats) == 1
                and len(tgt_pats) == 1
                and isinstance(src_pats[0], str)
                and isinstance(tgt_pats[0], str)
                and "*" not in src_pats[0]
                and "*" not in tgt_pats[0]
            ):
                pairs.append((src_pats[0], tgt_pats[0]))
    except Exception:
        pass
    return pairs


def resolve_disk_key_with_renamings(
    target_key: str,
    weight_map: dict[str, str],
    renamings: Sequence[tuple[str, str]],
) -> str | None:
    """Resolve a target model key against a safetensors weight_map honoring transformers WeightRenaming."""
    if target_key in weight_map:
        return target_key
    for src_pat, tgt_pat in renamings:
        if tgt_pat and tgt_pat in target_key:
            cand = target_key.replace(tgt_pat, src_pat)
            if cand in weight_map:
                return cand
    return None


class ExpertDiskLocator:
    """Lazy zero-RAM single-expert tensor loader from safetensors shards or in-memory source models."""

    def __init__(
        self,
        topologies: dict[int, MoELayerTopology],
        *,
        model_dir: Path | None = None,
        safetensors_weight_map: dict[str, str] | None = None,
        hf_repo_id: str | None = None,
        hf_revision: str | None = None,
        layers_prefix: str = "model.layers",
        renamings: Sequence[tuple[str, str]] = (),
        source_model: nn.Module | None = None,
        seed: int = 42,
    ) -> None:
        self.topologies = topologies
        self.model_dir = model_dir
        self.weight_map = dict(safetensors_weight_map or {})
        self.hf_repo_id = hf_repo_id
        self.hf_revision = hf_revision
        self.layers_prefix = layers_prefix
        self.renamings = list(renamings)
        self.source_model = source_model
        self.seed = int(seed)
        self._open_lock = threading.Lock()
        self._shard_paths: dict[str, Path] = {}

    def _resolve_shard(self, shard_name: str) -> Path:
        cached = self._shard_paths.get(shard_name)
        if cached is not None:
            return cached
        if self.model_dir is not None:
            cand = self.model_dir / shard_name
            if cand.is_file():
                self._shard_paths[shard_name] = cand
                return cand
        if self.hf_repo_id:
            from huggingface_hub import hf_hub_download

            dl = Path(
                hf_hub_download(
                    repo_id=self.hf_repo_id,
                    filename=shard_name,
                    revision=self.hf_revision,
                )
            )
            self._shard_paths[shard_name] = dl
            return dl
        raise FileNotFoundError(f"Safetensors shard '{shard_name}' not found under {self.model_dir}")

    def _find_fp8_scale_key(self, key: str) -> str | None:
        for cand in (
            f"{key}_scale_inv",
            key.replace(".weight", ".weight_scale_inv"),
            key.replace(".weight", ".scale"),
        ):
            if cand != key and cand in self.weight_map:
                return cand
        return None

    def _read_tensor_or_slice(self, key: str, slice_idx: int | None = None) -> torch.Tensor:
        assert safe_open is not None
        shard_name = self.weight_map[key]
        shard_path = self._resolve_shard(shard_name)
        with safe_open(str(shard_path), framework="pt", device="cpu") as fh:
            if slice_idx is not None:
                t = fh.get_slice(key)[slice_idx]
            else:
                t = fh.get_tensor(key)
        scale_key = self._find_fp8_scale_key(key)
        scale: torch.Tensor | None = None
        if scale_key is not None:
            s_shard = self._resolve_shard(self.weight_map[scale_key])
            with safe_open(str(s_shard), framework="pt", device="cpu") as sfh:
                if slice_idx is not None:
                    s_raw = sfh.get_slice(scale_key)
                    s_shape = s_raw.get_shape()
                    scale = s_raw[slice_idx] if (len(s_shape) >= 3) else sfh.get_tensor(scale_key)
                else:
                    scale = sfh.get_tensor(scale_key)
        return _dequantize_fp8_with_scale(t, scale)

    def _candidate_prefixes(self, base_prefix: str) -> list[str]:
        out = [base_prefix]
        for src_pat, tgt_pat in self.renamings:
            if tgt_pat and tgt_pat in base_prefix:
                alt = base_prefix.replace(tgt_pat, src_pat)
                if alt not in out:
                    out.append(alt)
        if ".mlp." in base_prefix:
            alt = base_prefix.replace(".mlp.", ".block_sparse_moe.")
            if alt not in out:
                out.append(alt)
        return out

    def _load_from_source_model(
        self, layer_idx: int, expert_idx: int, topo: MoELayerTopology
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None:
        if self.source_model is None:
            return None
        target_path = f"{self.layers_prefix}.{layer_idx}.{topo.module_path}"
        cur: Any = self.source_model
        for part in target_path.split("."):
            if not hasattr(cur, part):
                return None
            cur = getattr(cur, part)

        if topo.layout == "module_list_2d":
            exp_mod = cur[expert_idx]
            gu_mod = _get_nested_attr(exp_mod, topo.gate_up_param_name)
            dn_mod = _get_nested_attr(exp_mod, topo.down_param_name)
            if topo.up_param_name is not None:
                up_mod = _get_nested_attr(exp_mod, topo.up_param_name)
                w_gu = torch.cat([gu_mod.weight.detach(), up_mod.weight.detach()], dim=0)
                b_gu = (
                    torch.cat([gu_mod.bias.detach(), up_mod.bias.detach()], dim=0)
                    if (gu_mod.bias is not None and up_mod.bias is not None)
                    else None
                )
            else:
                w_gu = gu_mod.weight.detach()
                b_gu = gu_mod.bias.detach() if gu_mod.bias is not None else None
            w_dn = dn_mod.weight.detach()
            b_dn = dn_mod.bias.detach() if dn_mod.bias is not None else None
            return w_gu.cpu(), w_dn.cpu(), (b_gu.cpu() if b_gu is not None else None), (b_dn.cpu() if b_dn is not None else None)

        if topo.layout == "dense_ffn":
            gu_mod = _get_nested_attr(cur, topo.gate_up_param_name)
            dn_mod = _get_nested_attr(cur, topo.down_param_name)
            if topo.up_param_name is not None:
                up_mod = _get_nested_attr(cur, topo.up_param_name)
                w_gu = torch.cat([gu_mod.weight.detach(), up_mod.weight.detach()], dim=0)
                b_gu = (
                    torch.cat([gu_mod.bias.detach(), up_mod.bias.detach()], dim=0)
                    if (gu_mod.bias is not None and up_mod.bias is not None)
                    else None
                )
            else:
                w_gu = gu_mod.weight.detach()
                b_gu = gu_mod.bias.detach() if gu_mod.bias is not None else None
            w_dn = dn_mod.weight.detach()
            b_dn = dn_mod.bias.detach() if dn_mod.bias is not None else None
            return w_gu.cpu(), w_dn.cpu(), (b_gu.cpu() if b_gu is not None else None), (b_dn.cpu() if b_dn is not None else None)

        # Fused 3D parameter bank
        p_gu = getattr(cur, topo.gate_up_param_name).detach()[expert_idx]
        p_dn = getattr(cur, topo.down_param_name).detach()[expert_idx]
        if topo.up_param_name is not None:
            p_up = getattr(cur, topo.up_param_name).detach()[expert_idx]
            if topo.is_transposed_3d:
                p_gu = torch.cat([p_gu, p_up], dim=-1)
            else:
                p_gu = torch.cat([p_gu, p_up], dim=0)
        if topo.is_transposed_3d:
            p_gu = p_gu.transpose(0, 1).contiguous()
            p_dn = p_dn.transpose(0, 1).contiguous()
        b_gu = (
            getattr(cur, topo.gate_up_bias_name).detach()[expert_idx].cpu()
            if topo.gate_up_bias_name and hasattr(cur, topo.gate_up_bias_name)
            else None
        )
        b_dn = (
            getattr(cur, topo.down_bias_name).detach()[expert_idx].cpu()
            if topo.down_bias_name and hasattr(cur, topo.down_bias_name)
            else None
        )
        return p_gu.cpu(), p_dn.cpu(), b_gu, b_dn

    def load_expert_weights(
        self, layer_idx: int, expert_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Return `(w_gu [gu_out, H], w_dn [H, I], b_gu, b_dn)` in canonical `(out, in)` CPU layout."""
        topo = self.topologies[layer_idx]
        from_mem = self._load_from_source_model(layer_idx, expert_idx, topo)
        if from_mem is not None:
            return from_mem

        base_prefix = f"{self.layers_prefix}.{layer_idx}.{topo.module_path}"
        if self.weight_map and safe_open is not None:
            for pfx in self._candidate_prefixes(base_prefix):
                # 1. Direct fused 3D keys
                k_gu_3d = f"{pfx}.{topo.gate_up_param_name}"
                k_dn_3d = f"{pfx}.{topo.down_param_name}"
                if k_gu_3d in self.weight_map and k_dn_3d in self.weight_map and topo.layout != "dense_ffn":
                    w_gu = self._read_tensor_or_slice(k_gu_3d, slice_idx=expert_idx)
                    w_dn = self._read_tensor_or_slice(k_dn_3d, slice_idx=expert_idx)
                    if topo.up_param_name:
                        k_up_3d = f"{pfx}.{topo.up_param_name}"
                        if k_up_3d in self.weight_map:
                            w_up = self._read_tensor_or_slice(k_up_3d, slice_idx=expert_idx)
                            w_gu = torch.cat([w_gu, w_up], dim=-1 if topo.is_transposed_3d else 0)
                    if topo.is_transposed_3d:
                        w_gu = w_gu.transpose(0, 1).contiguous()
                        w_dn = w_dn.transpose(0, 1).contiguous()
                    b_gu = (
                        self._read_tensor_or_slice(f"{pfx}.{topo.gate_up_bias_name}", slice_idx=expert_idx)
                        if topo.gate_up_bias_name and f"{pfx}.{topo.gate_up_bias_name}" in self.weight_map
                        else None
                    )
                    b_dn = (
                        self._read_tensor_or_slice(f"{pfx}.{topo.down_bias_name}", slice_idx=expert_idx)
                        if topo.down_bias_name and f"{pfx}.{topo.down_bias_name}" in self.weight_map
                        else None
                    )
                    return w_gu, w_dn, b_gu, b_dn

                # 2. Split 2D per-expert keys (e.g. Mixtral w1/w3/w2 or Qwen/Deepseek gate_proj/up_proj/down_proj)
                epfx = pfx if topo.layout == "dense_ffn" else f"{pfx}.{expert_idx}"
                for g_s, u_s, d_s in (
                    ("gate_proj", "up_proj", "down_proj"),
                    ("w1", "w3", "w2"),
                    ("gate_up_proj", None, "down_proj"),
                    ("fc1", None, "fc2"),
                    (topo.gate_up_param_name, topo.up_param_name, topo.down_param_name),
                ):
                    kg = f"{epfx}.{g_s}.weight"
                    kd = f"{epfx}.{d_s}.weight"
                    if kg in self.weight_map and kd in self.weight_map:
                        wg = self._read_tensor_or_slice(kg)
                        wd = self._read_tensor_or_slice(kd)
                        bg = self._read_tensor_or_slice(f"{epfx}.{g_s}.bias") if f"{epfx}.{g_s}.bias" in self.weight_map else None
                        bd = self._read_tensor_or_slice(f"{epfx}.{d_s}.bias") if f"{epfx}.{d_s}.bias" in self.weight_map else None
                        if u_s is not None and f"{epfx}.{u_s}.weight" in self.weight_map:
                            wu = self._read_tensor_or_slice(f"{epfx}.{u_s}.weight")
                            wg = torch.cat([wg, wu], dim=0)
                            if bg is not None and f"{epfx}.{u_s}.bias" in self.weight_map:
                                bu = self._read_tensor_or_slice(f"{epfx}.{u_s}.bias")
                                bg = torch.cat([bg, bu], dim=0)
                        return wg, wd, bg, bd

        # 3. Deterministic synthetic fallback (calibration Pass 3 / synthetic meta models)
        gen = torch.Generator(device="cpu")
        gen.manual_seed((self.seed * 1000003 + layer_idx * 4099 + expert_idx * 131) & 0x7FFFFFFF)
        gu_out = (2 * topo.intermediate_size) if topo.has_gate else topo.intermediate_size
        w_gu = torch.randn((gu_out, topo.hidden_size), generator=gen, dtype=torch.float32) * 0.02
        w_dn = torch.randn((topo.hidden_size, topo.intermediate_size), generator=gen, dtype=torch.float32) * 0.02
        b_gu = torch.zeros((gu_out,), dtype=torch.float32) if topo.has_bias else None
        b_dn = torch.zeros((topo.hidden_size,), dtype=torch.float32) if topo.has_bias else None
        return w_gu, w_dn, b_gu, b_dn


def _get_nested_attr(obj: Any, dotted: str) -> Any:
    cur = obj
    for part in dotted.split("."):
        cur = getattr(cur, part)
    return cur


# ---------------------------------------------------------------------------
# Direct Async NVMe Arena I/O (Embedded 4 KiB CRC32 Header + Completion Bitmap)
# ---------------------------------------------------------------------------


def _alloc_4k_aligned_cpu_buffer(total_bytes: int, *, pin_memory: bool) -> tuple[torch.Tensor, Any]:
    """Allocate a 4096-byte-aligned 1D CPU uint8 tensor, pinned if requested with safe fallback."""
    aligned_bytes = _align_up(max(_SECTOR_BYTES, total_bytes), _SECTOR_BYTES)
    if pin_memory and torch.cuda.is_available():
        try:
            raw = torch.empty((aligned_bytes + _SECTOR_BYTES,), dtype=torch.uint8, pin_memory=True)
            rem = raw.data_ptr() % _SECTOR_BYTES
            off = (_SECTOR_BYTES - rem) % _SECTOR_BYTES
            return raw[off : off + aligned_bytes], raw
        except RuntimeError:
            pass
    mm = mmap.mmap(-1, aligned_bytes)
    t = torch.frombuffer(mm, dtype=torch.uint8)
    return t, mm


class _Win32Overlapped(ctypes.Structure):
    _fields_ = [
        ("Internal", ctypes.c_size_t),
        ("InternalHigh", ctypes.c_size_t),
        ("Offset", ctypes.c_uint32),
        ("OffsetHigh", ctypes.c_uint32),
        ("hEvent", ctypes.c_void_p),
    ]


class _Win32DirectArenaFile:
    """Windows 11 Direct Overlapped Async I/O (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`)."""

    GENERIC_READ = 0x80000000
    GENERIC_WRITE = 0x40000000
    FILE_SHARE_READ = 0x00000001
    FILE_SHARE_WRITE = 0x00000002
    OPEN_ALWAYS = 4
    FILE_FLAG_OVERLAPPED = 0x40000000
    FILE_FLAG_NO_BUFFERING = 0x20000000
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    ERROR_IO_PENDING = 997
    WAIT_FAILED = 0xFFFFFFFF
    INFINITE = 0xFFFFFFFF

    def __init__(self, path: Path, total_size: int, *, queue_depth: int = 8) -> None:
        self.path = path
        self.total_size = _align_up(total_size, _SECTOR_BYTES)
        self.queue_depth = max(1, min(int(queue_depth), 16))
        self.direct_io = False
        self._lock = threading.Lock()
        self._k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._bind_win32_apis()

        path.parent.mkdir(parents=True, exist_ok=True)
        handle = self._k32.CreateFileW(
            str(path),
            self.GENERIC_READ | self.GENERIC_WRITE,
            self.FILE_SHARE_READ | self.FILE_SHARE_WRITE,
            None,
            self.OPEN_ALWAYS,
            self.FILE_FLAG_NO_BUFFERING | self.FILE_FLAG_OVERLAPPED,
            None,
        )
        if handle == self.INVALID_HANDLE_VALUE or not handle:
            handle = self._k32.CreateFileW(
                str(path),
                self.GENERIC_READ | self.GENERIC_WRITE,
                self.FILE_SHARE_READ | self.FILE_SHARE_WRITE,
                None,
                self.OPEN_ALWAYS,
                self.FILE_FLAG_OVERLAPPED,
                None,
            )
            if handle == self.INVALID_HANDLE_VALUE or not handle:
                err = ctypes.get_last_error()
                raise OSError(err, f"CreateFileW failed for {path}")
            self.direct_io = False
        else:
            self.direct_io = True

        self._handle = handle
        self._events = [
            self._k32.CreateEventW(None, True, False, None) for _ in range(self.queue_depth)
        ]
        self._ensure_file_size(self.total_size)

    def _bind_win32_apis(self) -> None:
        k = self._k32
        k.CreateFileW.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        k.CreateFileW.restype = ctypes.c_void_p
        k.CreateEventW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p]
        k.CreateEventW.restype = ctypes.c_void_p
        k.ResetEvent.argtypes = [ctypes.c_void_p]
        k.ResetEvent.restype = ctypes.c_int
        k.ReadFile.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(_Win32Overlapped),
        ]
        k.ReadFile.restype = ctypes.c_int
        k.WriteFile.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(_Win32Overlapped),
        ]
        k.WriteFile.restype = ctypes.c_int
        k.GetOverlappedResult.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_Win32Overlapped),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int,
        ]
        k.GetOverlappedResult.restype = ctypes.c_int
        k.WaitForMultipleObjects.argtypes = [
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
            ctypes.c_uint32,
        ]
        k.WaitForMultipleObjects.restype = ctypes.c_uint32
        k.GetFileSizeEx.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64)]
        k.GetFileSizeEx.restype = ctypes.c_int
        k.SetFilePointerEx.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_uint32,
        ]
        k.SetFilePointerEx.restype = ctypes.c_int
        k.SetEndOfFile.argtypes = [ctypes.c_void_p]
        k.SetEndOfFile.restype = ctypes.c_int
        k.FlushFileBuffers.argtypes = [ctypes.c_void_p]
        k.FlushFileBuffers.restype = ctypes.c_int
        k.CloseHandle.argtypes = [ctypes.c_void_p]
        k.CloseHandle.restype = ctypes.c_int

    def _ensure_file_size(self, target_size: int) -> None:
        cur_sz = ctypes.c_int64(0)
        if self._k32.GetFileSizeEx(self._handle, ctypes.byref(cur_sz)) and cur_sz.value >= target_size:
            return
        new_pos = ctypes.c_int64(0)
        if not self._k32.SetFilePointerEx(self._handle, target_size, ctypes.byref(new_pos), 0):
            raise OSError(ctypes.get_last_error(), f"SetFilePointerEx failed for {self.path}")
        if not self._k32.SetEndOfFile(self._handle):
            raise OSError(ctypes.get_last_error(), f"SetEndOfFile failed for {self.path}")

    def read_batch_into_ptrs(self, items: Sequence[tuple[int, int, int]]) -> None:
        """Issue QD-batched async overlapped ReadFile directly into 4K-aligned `(offset, ptr, nbytes)`."""
        if not items:
            return
        with self._lock:
            for start in range(0, len(items), self.queue_depth):
                chunk = items[start : start + self.queue_depth]
                pending: list[tuple[int, _Win32Overlapped, int]] = []
                for idx, (offset, ptr, nbytes) in enumerate(chunk):
                    ev = self._events[idx]
                    self._k32.ResetEvent(ev)
                    ov = _Win32Overlapped()
                    ov.Offset = offset & 0xFFFFFFFF
                    ov.OffsetHigh = (offset >> 32) & 0xFFFFFFFF
                    ov.hEvent = ev
                    nread = ctypes.c_uint32(0)
                    ok = self._k32.ReadFile(
                        self._handle,
                        ctypes.c_void_p(ptr),
                        nbytes,
                        ctypes.byref(nread),
                        ctypes.byref(ov),
                    )
                    if not ok:
                        err = ctypes.get_last_error()
                        if err != self.ERROR_IO_PENDING:
                            raise OSError(err, f"ReadFile failed on {self.path} at offset={offset}")
                        pending.append((idx, ov, nbytes))
                if pending:
                    ev_arr = (ctypes.c_void_p * len(pending))(*(self._events[i] for i, _, _ in pending))
                    res = self._k32.WaitForMultipleObjects(len(pending), ev_arr, 1, self.INFINITE)
                    if res == self.WAIT_FAILED:
                        raise OSError(ctypes.get_last_error(), f"WaitForMultipleObjects failed on {self.path}")
                    for _, ov, nbytes in pending:
                        transferred = ctypes.c_uint32(0)
                        if not self._k32.GetOverlappedResult(
                            self._handle, ctypes.byref(ov), ctypes.byref(transferred), 1
                        ):
                            raise OSError(ctypes.get_last_error(), f"GetOverlappedResult failed on {self.path}")
                        if transferred.value != nbytes:
                            raise IOError(f"Short direct read on {self.path}: {transferred.value} != {nbytes}")

    def write_from_ptr(self, offset: int, ptr: int, nbytes: int) -> None:
        with self._lock:
            ev = self._events[0]
            self._k32.ResetEvent(ev)
            ov = _Win32Overlapped()
            ov.Offset = offset & 0xFFFFFFFF
            ov.OffsetHigh = (offset >> 32) & 0xFFFFFFFF
            ov.hEvent = ev
            nwritten = ctypes.c_uint32(0)
            ok = self._k32.WriteFile(
                self._handle,
                ctypes.c_void_p(ptr),
                nbytes,
                ctypes.byref(nwritten),
                ctypes.byref(ov),
            )
            if not ok:
                err = ctypes.get_last_error()
                if err != self.ERROR_IO_PENDING:
                    raise OSError(err, f"WriteFile failed on {self.path} at offset={offset}")
                transferred = ctypes.c_uint32(0)
                if not self._k32.GetOverlappedResult(
                    self._handle, ctypes.byref(ov), ctypes.byref(transferred), 1
                ):
                    raise OSError(ctypes.get_last_error(), f"WriteFile GetOverlappedResult failed on {self.path}")
                if transferred.value != nbytes:
                    raise IOError(f"Short direct write on {self.path}: {transferred.value} != {nbytes}")

    def flush(self) -> None:
        with self._lock:
            if self._handle:
                self._k32.FlushFileBuffers(self._handle)

    def close(self) -> None:
        with self._lock:
            if getattr(self, "_handle", None):
                self._k32.CloseHandle(self._handle)
                self._handle = None
            for ev in getattr(self, "_events", ()):
                if ev:
                    self._k32.CloseHandle(ev)
            self._events = []

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


_LIBC_PREAD: Any = None
_LIBC_PWRITE: Any = None


def _load_posix_libc_io() -> bool:
    """Bind libc pread/pwrite so O_DIRECT can use 4 KiB-aligned caller buffers."""
    global _LIBC_PREAD, _LIBC_PWRITE
    if _LIBC_PREAD is False or _LIBC_PWRITE is False:
        return False
    if callable(_LIBC_PREAD) and callable(_LIBC_PWRITE):
        return True
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        pread = libc.pread
        pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_longlong]
        pread.restype = ctypes.c_ssize_t
        pwrite = libc.pwrite
        pwrite.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_longlong]
        pwrite.restype = ctypes.c_ssize_t
        _LIBC_PREAD = pread
        _LIBC_PWRITE = pwrite
        return True
    except Exception:
        _LIBC_PREAD = False
        _LIBC_PWRITE = False
        return False


def _posix_pread_into_ptr(fd: int, ptr: int, nbytes: int, offset: int) -> int:
    if _load_posix_libc_io():
        got = 0
        while got < nbytes:
            n = int(_LIBC_PREAD(fd, ptr + got, nbytes - got, offset + got))
            if n < 0:
                err = ctypes.get_errno()
                if err == errno.EINTR:
                    continue
                raise OSError(err, os.strerror(err))
            if n == 0:
                break
            got += n
        return got
    data = os.pread(fd, nbytes, offset)
    ctypes.memmove(ptr, data, len(data))
    return len(data)


def _posix_pwrite_from_ptr(fd: int, ptr: int, nbytes: int, offset: int) -> int:
    if _load_posix_libc_io():
        wrote = 0
        while wrote < nbytes:
            n = int(_LIBC_PWRITE(fd, ptr + wrote, nbytes - wrote, offset + wrote))
            if n < 0:
                err = ctypes.get_errno()
                if err == errno.EINTR:
                    continue
                raise OSError(err, os.strerror(err))
            if n == 0:
                break
            wrote += n
        return wrote
    buf = (ctypes.c_char * nbytes).from_address(ptr)
    return int(os.pwrite(fd, bytes(buf), offset))


class _PosixDirectArenaFile:
    """POSIX O_DIRECT + pread/pwrite direct arena file."""

    def __init__(self, path: Path, total_size: int, *, queue_depth: int = 8) -> None:
        self.path = path
        self.total_size = _align_up(total_size, _SECTOR_BYTES)
        self.queue_depth = queue_depth
        self.direct_io = False
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        o_direct = getattr(os, "O_DIRECT", 0)
        flags = os.O_RDWR | os.O_CREAT
        libc_ok = _load_posix_libc_io()
        try:
            if o_direct and libc_ok:
                self._fd = os.open(str(path), flags | o_direct, 0o644)
                self.direct_io = True
            else:
                self._fd = os.open(str(path), flags, 0o644)
                self.direct_io = False
        except OSError:
            self._fd = os.open(str(path), flags, 0o644)
            self.direct_io = False
        st = os.fstat(self._fd)
        if st.st_size < self.total_size:
            os.ftruncate(self._fd, self.total_size)

    def read_batch_into_ptrs(self, items: Sequence[tuple[int, int, int]]) -> None:
        for offset, ptr, nbytes in items:
            got = _posix_pread_into_ptr(self._fd, ptr, nbytes, offset)
            if got != nbytes:
                raise IOError(f"Short pread on {self.path}: {got} != {nbytes}")

    def write_from_ptr(self, offset: int, ptr: int, nbytes: int) -> None:
        written = _posix_pwrite_from_ptr(self._fd, ptr, nbytes, offset)
        if written != nbytes:
            raise IOError(f"Short pwrite on {self.path}: {written} != {nbytes}")

    def flush(self) -> None:
        if self._fd is not None:
            os.fsync(self._fd)

    def close(self) -> None:
        if getattr(self, "_fd", None) is not None:
            os.close(self._fd)
            self._fd = None  # type: ignore[assignment]


class StrataLayerArena:
    """Single-file per-layer NVMe arena with embedded 4 KiB CRC32 header + completion bitmap."""

    def __init__(
        self,
        path: Path,
        *,
        layer_idx: int,
        num_experts: int,
        slot_bytes: int,
        quant_mode_id: int,
        dtype_id: int,
        model_hash_u64: int,
        queue_depth: int = 8,
    ) -> None:
        self.path = path
        self.layer_idx = layer_idx
        self.num_experts = num_experts
        self.slot_bytes = _align_up(slot_bytes, _SECTOR_BYTES)
        self.quant_mode_id = quant_mode_id
        self.dtype_id = dtype_id
        self.model_hash_u64 = model_hash_u64
        self.bitmap_bytes = (num_experts + 7) // 8
        self.header_bytes = _align_up(_ARENA_FIXED_HDR_SIZE + self.bitmap_bytes, _SECTOR_BYTES)
        self.total_bytes = self.header_bytes + num_experts * self.slot_bytes

        self._hdr_buf, self._hdr_owner = _alloc_4k_aligned_cpu_buffer(self.header_bytes, pin_memory=False)
        self._hdr_ptr = self._hdr_buf.data_ptr()
        self._io_lock = threading.Lock()

        existed = path.is_file() and path.stat().st_size >= self.total_bytes
        if sys.platform == "win32":
            self._file: _Win32DirectArenaFile | _PosixDirectArenaFile = _Win32DirectArenaFile(
                path, self.total_bytes, queue_depth=queue_depth
            )
        else:
            self._file = _PosixDirectArenaFile(path, self.total_bytes, queue_depth=queue_depth)

        self.present = bytearray(self.bitmap_bytes)
        self._present_count = 0
        self._created_ts = int(time.time())
        self._dirty_header = False

        if existed and self._try_load_header():
            pass
        else:
            self.present = bytearray(self.bitmap_bytes)
            self._present_count = 0
            self.commit_header(flush=True)

    @property
    def direct_io(self) -> bool:
        return self._file.direct_io

    @property
    def present_count(self) -> int:
        return self._present_count

    def has_expert(self, expert_idx: int) -> bool:
        return bool(self.present[expert_idx >> 3] & (1 << (expert_idx & 7)))

    def _set_present(self, expert_idx: int) -> None:
        byte_idx = expert_idx >> 3
        mask = 1 << (expert_idx & 7)
        if not (self.present[byte_idx] & mask):
            self.present[byte_idx] |= mask
            self._present_count += 1
            self._dirty_header = True

    def _try_load_header(self) -> bool:
        try:
            self._file.read_batch_into_ptrs([(0, self._hdr_ptr, self.header_bytes)])
            raw = bytes(self._hdr_buf[: self.header_bytes].numpy())
            (
                magic,
                version,
                layer_idx,
                num_experts,
                slot_bytes,
                header_bytes,
                quant_mode_id,
                dtype_id,
                model_hash_u64,
                created_ts,
                stored_crc,
            ) = struct.unpack_from(_ARENA_FIXED_HDR_FMT, raw, 0)
            if (
                magic != _ARENA_MAGIC
                or version != _ARENA_VERSION
                or layer_idx != self.layer_idx
                or num_experts != self.num_experts
                or slot_bytes != self.slot_bytes
                or header_bytes != self.header_bytes
                or quant_mode_id != self.quant_mode_id
                or dtype_id != self.dtype_id
                or model_hash_u64 != self.model_hash_u64
            ):
                return False
            crc_payload = raw[: _ARENA_FIXED_HDR_SIZE - 4] + raw[_ARENA_FIXED_HDR_SIZE : _ARENA_FIXED_HDR_SIZE + self.bitmap_bytes]
            calc_crc = zlib.crc32(crc_payload) & 0xFFFFFFFF
            if calc_crc != stored_crc:
                return False
            self.present = bytearray(raw[_ARENA_FIXED_HDR_SIZE : _ARENA_FIXED_HDR_SIZE + self.bitmap_bytes])
            self._present_count = sum(bin(b).count("1") for b in self.present)
            self._created_ts = created_ts
            self._dirty_header = False
            return True
        except Exception:
            return False

    def commit_header(self, *, flush: bool = False) -> None:
        with self._io_lock:
            prefix = struct.pack(
                _ARENA_FIXED_HDR_FMT[:-1],
                _ARENA_MAGIC,
                _ARENA_VERSION,
                self.layer_idx,
                self.num_experts,
                self.slot_bytes,
                self.header_bytes,
                self.quant_mode_id,
                self.dtype_id,
                self.model_hash_u64,
                self._created_ts,
            )
            crc = zlib.crc32(prefix + bytes(self.present)) & 0xFFFFFFFF
            hdr = prefix + struct.pack("<I", crc) + bytes(self.present)
            self._hdr_buf.zero_()
            self._hdr_buf[: len(hdr)].copy_(torch.frombuffer(bytearray(hdr), dtype=torch.uint8))
            self._file.write_from_ptr(0, self._hdr_ptr, self.header_bytes)
            if flush:
                self._file.flush()
            self._dirty_header = False

    def write_slot_from_ptr(self, expert_idx: int, ptr: int, *, commit: bool = True) -> None:
        offset = self.header_bytes + expert_idx * self.slot_bytes
        with self._io_lock:
            self._file.write_from_ptr(offset, ptr, self.slot_bytes)
            self._set_present(expert_idx)
        if commit:
            self.commit_header(flush=False)

    def read_slots_into_ptrs(self, items: Sequence[tuple[int, int]]) -> int:
        """Read `(expert_idx, dst_4k_aligned_ptr)` batch directly via Direct Async I/O. Returns bytes read."""
        if not items:
            return 0
        req = [
            (self.header_bytes + e * self.slot_bytes, ptr, self.slot_bytes)
            for e, ptr in items
        ]
        self._file.read_batch_into_ptrs(req)
        return len(items) * self.slot_bytes

    def flush(self) -> None:
        if self._dirty_header:
            self.commit_header(flush=True)
        else:
            self._file.flush()

    def close(self) -> None:
        try:
            self.flush()
        except Exception:
            pass
        self._file.close()


def enforce_nvme_cache_cap(cache_root: Path, active_dir: Path, cap_gb: int) -> None:
    """Prune oldest unused sibling model cache directories when total size exceeds `cap_gb`."""
    if not cache_root.is_dir() or cap_gb <= 0:
        return
    cap_bytes = int(cap_gb) * 1024 * 1024 * 1024
    entries: list[tuple[float, int, Path]] = []
    total = 0
    active_res = active_dir.resolve()
    for child in cache_root.iterdir():
        if not child.is_dir():
            continue
        sz = sum(f.stat().st_size for f in child.rglob("*") if f.is_file())
        total += sz
        if child.resolve() == active_res:
            continue
        stamp = child / ".last_used"
        mtime = stamp.stat().st_mtime if stamp.is_file() else child.stat().st_mtime
        entries.append((mtime, sz, child))
    if total <= cap_bytes:
        return
    entries.sort(key=lambda x: x[0])
    import shutil

    for _, sz, dpath in entries:
        if total <= cap_bytes:
            break
        try:
            shutil.rmtree(dpath, ignore_errors=True)
            total -= sz
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Opt-in Routed Expert LoRA Bank + FP32-Master SparseCpuPagedAdamW
# ---------------------------------------------------------------------------


@dataclass
class _CpuExpertLoraEntry:
    a_gu: torch.Tensor
    b_gu: torch.Tensor
    a_dn: torch.Tensor
    b_dn: torch.Tensor
    g_a_gu: torch.Tensor | None = None
    g_b_gu: torch.Tensor | None = None
    g_a_dn: torch.Tensor | None = None
    g_b_dn: torch.Tensor | None = None
    m_a_gu: torch.Tensor | None = None
    v_a_gu: torch.Tensor | None = None
    m_b_gu: torch.Tensor | None = None
    v_b_gu: torch.Tensor | None = None
    m_a_dn: torch.Tensor | None = None
    v_a_dn: torch.Tensor | None = None
    m_b_dn: torch.Tensor | None = None
    v_b_dn: torch.Tensor | None = None
    last_step: int = 0
    adam_step: int = 0

    def all_weights(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (self.a_gu, self.b_gu, self.a_dn, self.b_dn)

    def all_grads(self) -> tuple[torch.Tensor | None, ...]:
        return (self.g_a_gu, self.g_b_gu, self.g_a_dn, self.g_b_dn)


class RoutedExpertLoraBank:
    """CPU FP32-master routed-expert LoRA parameter & gradient bank (0 MB GPU optimizer VRAM)."""

    def __init__(
        self,
        topologies: dict[int, MoELayerTopology],
        *,
        r: int,
        alpha: int,
        use_rslora: bool = True,
        layers_prefix: str = "model.layers",
        seed: int = 1337,
    ) -> None:
        self.topologies = topologies
        self.r = max(1, int(r))
        self.alpha = max(1, int(alpha))
        self.use_rslora = bool(use_rslora)
        self.scaling = float(self.alpha) / (math.sqrt(self.r) if self.use_rslora else float(self.r))
        self.layers_prefix = layers_prefix
        self.seed = int(seed)
        self.entries: dict[ExpertKey, _CpuExpertLoraEntry] = {}
        self.dirty_step: set[ExpertKey] = set()
        self.dirty_diloco: set[ExpertKey] = set()
        self._lock = threading.Lock()

    def get_or_init(self, layer_idx: int, expert_idx: int) -> _CpuExpertLoraEntry:
        key = (layer_idx, expert_idx)
        entry = self.entries.get(key)
        if entry is not None:
            return entry
        with self._lock:
            entry = self.entries.get(key)
            if entry is not None:
                return entry
            topo = self.topologies[layer_idx]
            gu_out = (2 * topo.intermediate_size) if topo.has_gate else topo.intermediate_size
            H = topo.hidden_size
            I = topo.intermediate_size
            gen = torch.Generator(device="cpu")
            gen.manual_seed((self.seed * 65537 + layer_idx * 1009 + expert_idx * 37) & 0x7FFFFFFF)
            a_gu = torch.empty((self.r, H), dtype=torch.float32)
            a_dn = torch.empty((self.r, I), dtype=torch.float32)
            nn.init.kaiming_uniform_(a_gu, a=math.sqrt(5.0), generator=gen)
            nn.init.kaiming_uniform_(a_dn, a=math.sqrt(5.0), generator=gen)
            entry = _CpuExpertLoraEntry(
                a_gu=a_gu,
                b_gu=torch.zeros((gu_out, self.r), dtype=torch.float32),
                a_dn=a_dn,
                b_dn=torch.zeros((H, self.r), dtype=torch.float32),
            )
            self.entries[key] = entry
            return entry

    def accumulate_grad(
        self,
        layer_idx: int,
        expert_idx: int,
        g_a_gu: torch.Tensor,
        g_b_gu: torch.Tensor,
        g_a_dn: torch.Tensor,
        g_b_dn: torch.Tensor,
    ) -> None:
        entry = self.get_or_init(layer_idx, expert_idx)
        ga_gu = g_a_gu.detach().to(device="cpu", dtype=torch.float32)
        gb_gu = g_b_gu.detach().to(device="cpu", dtype=torch.float32)
        ga_dn = g_a_dn.detach().to(device="cpu", dtype=torch.float32)
        gb_dn = g_b_dn.detach().to(device="cpu", dtype=torch.float32)
        if entry.g_a_gu is None:
            entry.g_a_gu = ga_gu
            entry.g_b_gu = gb_gu
            entry.g_a_dn = ga_dn
            entry.g_b_dn = gb_dn
        else:
            entry.g_a_gu.add_(ga_gu)
            assert entry.g_b_gu is not None and entry.g_a_dn is not None and entry.g_b_dn is not None
            entry.g_b_gu.add_(gb_gu)
            entry.g_a_dn.add_(ga_dn)
            entry.g_b_dn.add_(gb_dn)
        key = (layer_idx, expert_idx)
        self.dirty_step.add(key)
        self.dirty_diloco.add(key)

    def zero_grad(self) -> None:
        for key in list(self.dirty_step):
            e = self.entries.get(key)
            if e is not None:
                e.g_a_gu = e.g_b_gu = e.g_a_dn = e.g_b_dn = None
        self.dirty_step.clear()

    def grad_norm_sq_f64(self) -> float:
        total = 0.0
        for key in self.dirty_step:
            e = self.entries.get(key)
            if e is None:
                continue
            for g in e.all_grads():
                if g is not None:
                    total += float(g.double().pow(2).sum().item())
        return total

    def scale_grads_(self, coef: float) -> None:
        for key in self.dirty_step:
            e = self.entries.get(key)
            if e is None:
                continue
            for g in e.all_grads():
                if g is not None:
                    g.mul_(coef)

    def _entry_keys(self, layer_idx: int, expert_idx: int, canonical: bool) -> dict[str, str]:
        topo = self.topologies[layer_idx]
        pfx = f"{self.layers_prefix}.{layer_idx}.{topo.module_path}.{expert_idx}"
        if canonical:
            pfx = f"base_model.model.{pfx}"
        return {
            "a_gu": f"{pfx}.{topo.gate_up_param_name}.lora_A.weight",
            "b_gu": f"{pfx}.{topo.gate_up_param_name}.lora_B.weight",
            "a_dn": f"{pfx}.{topo.down_param_name}.lora_A.weight",
            "b_dn": f"{pfx}.{topo.down_param_name}.lora_B.weight",
        }

    def export_state_dict(
        self,
        *,
        canonical_peft_keys: bool = True,
        only_keys: Iterable[ExpertKey] | None = None,
    ) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        keys = sorted(self.entries.keys() if only_keys is None else only_keys)
        for layer_idx, expert_idx in keys:
            entry = self.entries.get((layer_idx, expert_idx))
            if entry is None:
                continue
            names = self._entry_keys(layer_idx, expert_idx, canonical_peft_keys)
            out[names["a_gu"]] = entry.a_gu.detach().clone()
            out[names["b_gu"]] = entry.b_gu.detach().clone()
            out[names["a_dn"]] = entry.a_dn.detach().clone()
            out[names["b_dn"]] = entry.b_dn.detach().clone()
        return out

    def load_state_dict(self, state_dict: dict[str, torch.Tensor]) -> int:
        loaded = 0
        key_lookup: dict[str, tuple[int, int, str]] = {}
        for layer_idx, topo in self.topologies.items():
            for e in range(topo.num_experts):
                for canonical in (True, False):
                    for attr, full_k in self._entry_keys(layer_idx, e, canonical).items():
                        key_lookup[full_k] = (layer_idx, e, attr)
        for incoming_k, tensor in state_dict.items():
            hit = key_lookup.get(incoming_k)
            if hit is None:
                continue
            layer_idx, e, attr = hit
            entry = self.get_or_init(layer_idx, e)
            dst = getattr(entry, attr)
            dst.copy_(tensor.detach().to(device="cpu", dtype=torch.float32))
            loaded += 1
        return loaded

    def snapshot_dirty(self) -> dict[ExpertKey, tuple[torch.Tensor, ...]]:
        snap: dict[ExpertKey, tuple[torch.Tensor, ...]] = {}
        for key in sorted(self.dirty_step | self.dirty_diloco):
            e = self.entries.get(key)
            if e is not None:
                snap[key] = tuple(t.clone() for t in e.all_weights())
        return snap

    def snapshot_all(self) -> dict[ExpertKey, tuple[torch.Tensor, ...]]:
        return {
            key: tuple(t.clone() for t in e.all_weights())
            for key, e in sorted(self.entries.items())
        }

    def restore_snapshot(self, snap: dict[ExpertKey, tuple[torch.Tensor, ...]]) -> None:
        for key, tensors in snap.items():
            e = self.get_or_init(key[0], key[1])
            e.a_gu.copy_(tensors[0])
            e.b_gu.copy_(tensors[1])
            e.a_dn.copy_(tensors[2])
            e.b_dn.copy_(tensors[3])


class SparseCpuPagedAdamW:
    """FP32-master CPU AdamW with exact schedule-aware lazy weight decay (`cum_log_wd`)."""

    def __init__(
        self,
        bank: RoutedExpertLoraBank,
        *,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        self.bank = bank
        self.lr = float(lr)
        self.betas = (float(betas[0]), float(betas[1]))
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.global_step: int = 0
        self.cum_log_wd: list[float] = [0.0]

    def _apply_lazy_wd(self, entry: _CpuExpertLoraEntry, up_to_step: int) -> None:
        if entry.last_step < up_to_step and self.weight_decay > 0.0:
            delta_log = self.cum_log_wd[up_to_step] - self.cum_log_wd[entry.last_step]
            if delta_log != 0.0:
                factor = math.exp(delta_log)
                entry.a_gu.mul_(factor)
                entry.b_gu.mul_(factor)
                entry.a_dn.mul_(factor)
                entry.b_dn.mul_(factor)
            entry.last_step = up_to_step

    def flush_lazy_weight_decay(self) -> None:
        """Apply pending cumulative decoupled weight decay to ALL allocated experts."""
        for entry in self.bank.entries.values():
            self._apply_lazy_wd(entry, self.global_step)

    def zero_grad(self) -> None:
        self.bank.zero_grad()

    def grad_norm_sq_f64(self) -> float:
        return self.bank.grad_norm_sq_f64()

    def scale_grads_(self, coef: float) -> None:
        self.bank.scale_grads_(coef)

    def step(self, lr: float | None = None) -> int:
        eff_lr = self.lr if lr is None else float(lr)
        self.lr = eff_lr
        prev_step = self.global_step
        self.global_step += 1
        step_decay_factor = max(1e-12, 1.0 - eff_lr * self.weight_decay)
        self.cum_log_wd.append(self.cum_log_wd[-1] + math.log(step_decay_factor))

        b1, b2 = self.betas
        updated = 0
        for key in sorted(self.bank.dirty_step):
            entry = self.bank.entries.get(key)
            if entry is None:
                continue
            # Catch up skipped steps' exact decoupled weight decay
            self._apply_lazy_wd(entry, prev_step)
            entry.adam_step += 1
            entry.last_step = self.global_step
            bc1 = 1.0 - (b1 ** entry.adam_step)
            bc2 = 1.0 - (b2 ** entry.adam_step)
            step_size = eff_lr / bc1
            denom_scale = math.sqrt(bc2)

            pairs = (
                ("a_gu", "g_a_gu", "m_a_gu", "v_a_gu"),
                ("b_gu", "g_b_gu", "m_b_gu", "v_b_gu"),
                ("a_dn", "g_a_dn", "m_a_dn", "v_a_dn"),
                ("b_dn", "g_b_dn", "m_b_dn", "v_b_dn"),
            )
            for p_attr, g_attr, m_attr, v_attr in pairs:
                g = getattr(entry, g_attr)
                if g is None:
                    continue
                p = getattr(entry, p_attr)
                if self.weight_decay > 0.0:
                    p.mul_(step_decay_factor)
                m = getattr(entry, m_attr)
                v = getattr(entry, v_attr)
                if m is None or v is None:
                    m = torch.zeros_like(p)
                    v = torch.zeros_like(p)
                    setattr(entry, m_attr, m)
                    setattr(entry, v_attr, v)
                m.mul_(b1).add_(g, alpha=1.0 - b1)
                v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                denom = (v.sqrt() / denom_scale).add_(self.eps)
                p.addcdiv_(m, denom, value=-step_size)
                setattr(entry, g_attr, None)
            updated += 1
        self.bank.dirty_step.clear()
        return updated

    def dirty_adapter_state_dict_f32(self, *, canonical_peft_keys: bool = True) -> dict[str, torch.Tensor]:
        for key in self.bank.dirty_diloco:
            entry = self.bank.entries.get(key)
            if entry is not None:
                self._apply_lazy_wd(entry, self.global_step)
        return self.bank.export_state_dict(
            canonical_peft_keys=canonical_peft_keys,
            only_keys=self.bank.dirty_diloco,
        )

    def reset_diloco_dirty(self) -> None:
        self.bank.dirty_diloco.clear()

    def snapshot_dirty(self) -> dict[str, Any]:
        return {
            "global_step": self.global_step,
            "cum_log_wd": list(self.cum_log_wd),
            "weights": self.bank.snapshot_all(),
        }

    def restore_snapshot(self, snap: dict[str, Any]) -> None:
        self.global_step = int(snap["global_step"])
        self.cum_log_wd = list(snap["cum_log_wd"])
        self.bank.restore_snapshot(snap["weights"])

    def state_dict(self) -> dict[str, Any]:
        self.flush_lazy_weight_decay()
        moments: dict[str, dict[str, Any]] = {}
        for (l_idx, e_idx), entry in sorted(self.bank.entries.items()):
            k = f"{l_idx}:{e_idx}"
            moments[k] = {
                "last_step": entry.last_step,
                "adam_step": entry.adam_step,
                "m_a_gu": entry.m_a_gu.clone() if entry.m_a_gu is not None else None,
                "v_a_gu": entry.v_a_gu.clone() if entry.v_a_gu is not None else None,
                "m_b_gu": entry.m_b_gu.clone() if entry.m_b_gu is not None else None,
                "v_b_gu": entry.v_b_gu.clone() if entry.v_b_gu is not None else None,
                "m_a_dn": entry.m_a_dn.clone() if entry.m_a_dn is not None else None,
                "v_a_dn": entry.v_a_dn.clone() if entry.v_a_dn is not None else None,
                "m_b_dn": entry.m_b_dn.clone() if entry.m_b_dn is not None else None,
                "v_b_dn": entry.v_b_dn.clone() if entry.v_b_dn is not None else None,
            }
        return {
            "lr": self.lr,
            "betas": self.betas,
            "eps": self.eps,
            "weight_decay": self.weight_decay,
            "global_step": self.global_step,
            "cum_log_wd": list(self.cum_log_wd),
            "moments": moments,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.lr = float(state.get("lr", self.lr))
        betas = state.get("betas", self.betas)
        self.betas = (float(betas[0]), float(betas[1]))
        self.eps = float(state.get("eps", self.eps))
        self.weight_decay = float(state.get("weight_decay", self.weight_decay))
        self.global_step = int(state.get("global_step", 0))
        self.cum_log_wd = list(state.get("cum_log_wd", [0.0]))
        for k, rec in state.get("moments", {}).items():
            l_s, e_s = k.split(":")
            entry = self.bank.get_or_init(int(l_s), int(e_s))
            entry.last_step = int(rec.get("last_step", self.global_step))
            entry.adam_step = int(rec.get("adam_step", 0))
            for attr in ("m_a_gu", "v_a_gu", "m_b_gu", "v_b_gu", "m_a_dn", "v_a_dn", "m_b_dn", "v_b_dn"):
                val = rec.get(attr)
                setattr(entry, attr, val.clone() if isinstance(val, torch.Tensor) else None)


class CompositeStrataOptimizer:
    """Unified optimizer coordinating GPU dense LoRA AdamW + optional CPU `SparseCpuPagedAdamW`."""

    def __init__(
        self,
        dense_opt: torch.optim.Optimizer,
        sparse_opt: SparseCpuPagedAdamW | None = None,
    ) -> None:
        self.dense_opt = dense_opt
        self.sparse_opt = sparse_opt

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self.dense_opt.param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.dense_opt.zero_grad(set_to_none=set_to_none)
        if self.sparse_opt is not None:
            self.sparse_opt.zero_grad()

    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        out = self.dense_opt.step(closure=closure) if closure is not None else self.dense_opt.step()
        if self.sparse_opt is not None:
            cur_lr = float(self.dense_opt.param_groups[0].get("lr", self.sparse_opt.lr)) if self.dense_opt.param_groups else self.sparse_opt.lr
            self.sparse_opt.step(lr=cur_lr)
        return out

    def grad_norm_sq_f64(self) -> float:
        total = 0.0
        for grp in self.dense_opt.param_groups:
            for p in grp["params"]:
                if p.grad is not None:
                    total += float(p.grad.detach().double().pow(2).sum().item())
        if self.sparse_opt is not None:
            total += self.sparse_opt.grad_norm_sq_f64()
        return total

    def scale_grads_(self, coef: float) -> None:
        for grp in self.dense_opt.param_groups:
            for p in grp["params"]:
                if p.grad is not None:
                    p.grad.mul_(coef)
        if self.sparse_opt is not None:
            self.sparse_opt.scale_grads_(coef)

    def flush_lazy_weight_decay(self) -> None:
        if self.sparse_opt is not None:
            self.sparse_opt.flush_lazy_weight_decay()

    def state_dict(self) -> dict[str, Any]:
        return {
            "dense": self.dense_opt.state_dict(),
            "sparse": self.sparse_opt.state_dict() if self.sparse_opt is not None else None,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "dense" in state:
            self.dense_opt.load_state_dict(state["dense"])
            if self.sparse_opt is not None and state.get("sparse") is not None:
                self.sparse_opt.load_state_dict(state["sparse"])
        else:
            self.dense_opt.load_state_dict(state)


def build_stage_optimizer(
    stage: Any,
    *,
    lr: float = 1e-4,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
) -> torch.optim.Optimizer | CompositeStrataOptimizer:
    """Build GPU AdamW (or CompositeStrataOptimizer when `routed_expert_lora=True`)."""
    dense_params = stage.trainable_parameters()
    dense_opt = torch.optim.AdamW(
        dense_params if dense_params else [nn.Parameter(torch.zeros(1), requires_grad=True)],
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
    )
    store = getattr(stage, "strata_store", None)
    if store is not None and store.lora_bank is not None:
        sparse_opt = SparseCpuPagedAdamW(
            store.lora_bank,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )
        store.sparse_optimizer = sparse_opt
        return CompositeStrataOptimizer(dense_opt, sparse_opt)
    return dense_opt


# ---------------------------------------------------------------------------
# Race-Free 3-Tier StrataExpertStore (Strict 3-Way CUDA Event Fences)
# ---------------------------------------------------------------------------


class StrataExpertStore:
    """Fixed-allocation 3-tier (`VRAM -> Pinned RAM -> Direct Async NVMe`) expert slab store."""

    def __init__(
        self,
        topologies: dict[int, MoELayerTopology],
        locator: ExpertDiskLocator,
        *,
        device: torch.device,
        compute_dtype: torch.dtype,
        quantization_mode: Literal["nf4", "none"] = "nf4",
        vram_cache_mb: int = 0,
        ram_cache_mb: int = 0,
        nvme_cache_dir: str | Path = "",
        nvme_cache_cap_gb: int = 96,
        model_hash: str = "default",
        routed_expert_lora: bool = False,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_use_rslora: bool = True,
        layers_prefix: str = "model.layers",
        fit_tier: str = "vram_ram_nvme_stream",
    ) -> None:
        self.topologies = dict(topologies)
        self.locator = locator
        self.device = torch.device(device)
        self.compute_dtype = compute_dtype
        self.quantization_mode: Literal["nf4", "none"] = (
            "nf4" if (quantization_mode == "nf4" and self.device.type == "cuda" and _bnb is not None) else "none"
        )
        self.model_hash = model_hash
        self.fit_tier = fit_tier
        self.routed_expert_lora = bool(routed_expert_lora)
        self.nvme_cache_cap_gb = int(nvme_cache_cap_gb)

        self.layouts: dict[int, ExpertSlotLayout] = {
            l_idx: ExpertSlotLayout.from_topology(
                topo,
                quantization_mode=self.quantization_mode,
                compute_dtype=compute_dtype,
            )
            for l_idx, topo in self.topologies.items()
        }
        self.stride_bytes = max(
            (_SECTOR_BYTES, *(lay.slot_bytes for lay in self.layouts.values()))
        )
        self.max_gu_out = max((lay.gu_out for lay in self.layouts.values()), default=1)
        self.max_h = max((lay.hidden_size for lay in self.layouts.values()), default=1)
        self.max_i = max((lay.intermediate_size for lay in self.layouts.values()), default=1)
        self.total_experts = sum(t.num_experts for t in self.topologies.values())

        # Resolve Tier-2 Pinned RAM budget: default min(40% free RAM, 12 GiB)
        if ram_cache_mb <= 0:
            free_mb = _get_free_ram_mb()
            resolved_ram_mb = max(4, min(int(free_mb * 0.40), 12288))
        else:
            resolved_ram_mb = max(1, int(ram_cache_mb))
        self.ram_cache_budget_bytes = resolved_ram_mb * 1024 * 1024
        self.n_ram_slots = max(2, min(self.total_experts, self.ram_cache_budget_bytes // self.stride_bytes))
        self.ram_cache_budget_bytes = self.n_ram_slots * self.stride_bytes

        # Allocate 4K-aligned Tier-2 RAM pool (pinned on CUDA with automatic halving/unpinned fallback)
        self._ram_flat, self._ram_owner = self._alloc_ram_pool(self.n_ram_slots)
        self.ram_pool = self._ram_flat.view(self.n_ram_slots, self.stride_bytes)
        self._ram_pinned = bool(self.ram_pool.is_pinned())

        # Tier-2 tracking & strict H2D completion events
        self._ram_key_to_slot: OrderedDict[ExpertKey, int] = OrderedDict()
        self._ram_slot_to_key: list[ExpertKey | None] = [None] * self.n_ram_slots
        self._ram_free: deque[int] = deque(range(self.n_ram_slots))
        self._ram_pin_count: list[int] = [0] * self.n_ram_slots
        self._ram_io_inflight: list[bool] = [False] * self.n_ram_slots
        self._ram_h2d_done_evt: list[torch.cuda.Event | None] = [None] * self.n_ram_slots
        self._ram_h2d_recorded: list[bool] = [False] * self.n_ram_slots

        # Dedicated 4K-aligned cold quantization write scratch
        self._write_scratch, self._write_scratch_owner = _alloc_4k_aligned_cpu_buffer(
            self.stride_bytes, pin_memory=False
        )

        # Tier-3 NVMe Per-Layer Arenas
        cache_root = Path(nvme_cache_dir) if str(nvme_cache_dir).strip() else (Path.cwd() / ".strata-train-cache")
        self.cache_root = cache_root
        self.active_cache_dir = cache_root / f"{self.model_hash}_{self.quantization_mode}"
        self.active_cache_dir.mkdir(parents=True, exist_ok=True)
        (self.active_cache_dir / ".last_used").write_text(str(time.time()), encoding="utf-8")
        enforce_nvme_cache_cap(cache_root, self.active_cache_dir, self.nvme_cache_cap_gb)

        q_id = 1 if self.quantization_mode == "nf4" else 0
        d_id = 0 if compute_dtype == torch.bfloat16 else (1 if compute_dtype == torch.float16 else 2)
        m_u64 = _hash_u64(f"{self.model_hash}:{self.quantization_mode}:{d_id}")
        self.arenas: dict[int, StrataLayerArena] = {
            l_idx: StrataLayerArena(
                self.active_cache_dir / f"layer_{l_idx:04d}.strata",
                layer_idx=l_idx,
                num_experts=topo.num_experts,
                slot_bytes=self.layouts[l_idx].slot_bytes,
                quant_mode_id=q_id,
                dtype_id=d_id,
                model_hash_u64=m_u64,
                queue_depth=min(8, max(2, self.n_ram_slots)),
            )
            for l_idx, topo in self.topologies.items()
        }

        # Tier-1 VRAM + Staging + L2-Aware Workspace configuration
        self.vram_cache_budget_bytes = max(0, int(vram_cache_mb) * 1024 * 1024)
        self.gpu_l2_bytes = _get_gpu_l2_bytes(self.device)
        elem_b = torch.empty((), dtype=compute_dtype).element_size()
        per_exp_bf16 = (self.max_gu_out * self.max_h + self.max_h * self.max_i) * elem_b
        tile_budget_bytes = (68 if (self.device.type == "cuda" and self.vram_cache_budget_bytes < 14000 * 1024 * 1024) else 140) * 1024 * 1024
        raw_b_tile = max(2, min(8, tile_budget_bytes // max(1, per_exp_bf16)))
        self.b_tile = max(1, min(raw_b_tile, max(1, self.n_ram_slots // 2) if self.n_ram_slots >= 2 else 1))

        self.n_vram_slots = 0
        self.vram_pool: torch.Tensor | None = None
        self.vram_stage: torch.Tensor | None = None
        self.w1_tile: torch.Tensor | None = None
        self.w2_tile: torch.Tensor | None = None
        self.nf4_code: torch.Tensor | None = None
        self.h2d_stream: torch.cuda.Stream | None = None
        self._stage_ready_evt: list[torch.cuda.Event] = []
        self._stage_free_evt: list[torch.cuda.Event] = []
        self._vram_use_evt: list[torch.cuda.Event] = []
        self._vram_ready_evt: list[torch.cuda.Event] = []
        self._vram_use_recorded: list[bool] = []
        self._vram_ready_recorded: list[bool] = []

        # 2Q LFU-LRU Tier-1 tracking
        self._vram_probation: OrderedDict[ExpertKey, int] = OrderedDict()
        self._vram_protected: OrderedDict[ExpertKey, int] = OrderedDict()
        self._vram_key_to_slot: dict[ExpertKey, int] = {}
        self._vram_slot_to_key: list[ExpertKey | None] = []
        self._vram_pin_count: list[int] = []
        self._vram_free: deque[int] = deque()
        self._freq: dict[ExpertKey, int] = {}

        # Optional CPU routed-expert LoRA bank
        self.lora_bank: RoutedExpertLoraBank | None = (
            RoutedExpertLoraBank(
                self.topologies,
                r=lora_r,
                alpha=lora_alpha,
                use_rslora=lora_use_rslora,
                layers_prefix=layers_prefix,
            )
            if self.routed_expert_lora
            else None
        )
        self.sparse_optimizer: SparseCpuPagedAdamW | None = None

        # Async prefetch + thread safety
        self._lock = threading.RLock()
        self._io_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="strata-nvme")
        self._prefetch_futures: list[Future[Any]] = []
        self._last_fwd_active: dict[int, list[int]] = {}

        # Telemetry counters
        self.hits_vram: int = 0
        self.hits_ram: int = 0
        self.hits_nvme: int = 0
        self.cold_quantizes: int = 0
        self.nvme_bytes_read: int = 0
        self.nvme_read_sec: float = 0.0
        self.h2d_tiles_overlapped: int = 0
        self.h2d_tiles_total: int = 0
        self.cache_oom_evictions: int = 0
        self.gpu_buffers_allocated: bool = False

        self.ensure_gpu_buffers()

    def _alloc_ram_pool(self, n_slots: int) -> tuple[torch.Tensor, Any]:
        total = n_slots * self.stride_bytes
        if self.device.type == "cuda":
            cur_slots = n_slots
            while cur_slots >= 2:
                try:
                    buf, owner = _alloc_4k_aligned_cpu_buffer(cur_slots * self.stride_bytes, pin_memory=True)
                    if buf.is_pinned():
                        self.n_ram_slots = cur_slots
                        self.ram_cache_budget_bytes = cur_slots * self.stride_bytes
                        return buf, owner
                    break
                except RuntimeError:
                    cur_slots //= 2
        return _alloc_4k_aligned_cpu_buffer(total, pin_memory=False)

    def ensure_gpu_buffers(self) -> None:
        if self.gpu_buffers_allocated:
            return
        with self._lock:
            if self.gpu_buffers_allocated:
                return
            if self.device.type == "cuda":
                if self.h2d_stream is None:
                    self.h2d_stream = torch.cuda.Stream(device=self.device)
                if self.quantization_mode == "nf4" and self.nf4_code is None:
                    self.nf4_code = _get_shared_nf4_code(self.device)

                n_vram = (
                    min(self.total_experts, self.vram_cache_budget_bytes // self.stride_bytes)
                    if self.vram_cache_budget_bytes > 0
                    else 0
                )
                self.n_vram_slots = max(0, int(n_vram))
                self.vram_pool = (
                    torch.empty((self.n_vram_slots, self.stride_bytes), dtype=torch.uint8, device=self.device)
                    if self.n_vram_slots > 0
                    else None
                )
                self.vram_stage = torch.empty(
                    (2, self.b_tile, self.stride_bytes), dtype=torch.uint8, device=self.device
                )
                self.w1_tile = torch.empty(
                    (self.b_tile, self.max_gu_out, self.max_h), dtype=self.compute_dtype, device=self.device
                )
                self.w2_tile = torch.empty(
                    (self.b_tile, self.max_h, self.max_i), dtype=self.compute_dtype, device=self.device
                )
                self._stage_ready_evt = [torch.cuda.Event() for _ in range(2)]
                self._stage_free_evt = [torch.cuda.Event() for _ in range(2)]
                self._vram_use_evt = [torch.cuda.Event() for _ in range(self.n_vram_slots)]
                self._vram_ready_evt = [torch.cuda.Event() for _ in range(self.n_vram_slots)]
                self._vram_use_recorded = [False] * self.n_vram_slots
                self._vram_ready_recorded = [False] * self.n_vram_slots
                self._ram_h2d_done_evt = [torch.cuda.Event() for _ in range(self.n_ram_slots)]
                self._ram_h2d_recorded = [False] * self.n_ram_slots
            else:
                self.n_vram_slots = 0
                self.vram_pool = None
                self.vram_stage = None
                self.w1_tile = torch.empty(
                    (self.b_tile, self.max_gu_out, self.max_h), dtype=self.compute_dtype, device=self.device
                )
                self.w2_tile = torch.empty(
                    (self.b_tile, self.max_h, self.max_i), dtype=self.compute_dtype, device=self.device
                )

            self._reset_vram_maps()
            self.gpu_buffers_allocated = True

    def _reset_vram_maps(self) -> None:
        self._vram_probation.clear()
        self._vram_protected.clear()
        self._vram_key_to_slot.clear()
        self._vram_slot_to_key = [None] * self.n_vram_slots
        self._vram_pin_count = [0] * self.n_vram_slots
        self._vram_free = deque(range(self.n_vram_slots))

    def use_grouped_mm_for_layer(self, layer_idx: int, tile_len: int) -> bool:
        """L2-aware adaptive dispatch: grouped_mm when full tile fits 75% GPU L2, else 1x-dequant F.linear."""
        if tile_len <= 1 or not _supports_grouped_mm(self.device, self.compute_dtype):
            return False
        lay = self.layouts[layer_idx]
        elem_b = torch.empty((), dtype=self.compute_dtype).element_size()
        per_exp_bytes = (lay.gu_out * lay.gu_in + lay.dn_out * lay.dn_in) * elem_b
        return (tile_len * per_exp_bytes) <= int(0.75 * max(1, self.gpu_l2_bytes))

    def build_tier_rank_lut(self, layer_idx: int, num_experts: int) -> tuple[torch.Tensor, list[int]]:
        """Build length-(E+1) GPU LUT placing Tier-1 hits first, cold misses second, sentinels last (0 D2H sync)."""
        lut = [num_experts + e for e in range(num_experts)] + [2 * num_experts + 1]
        with self._lock:
            for e in range(num_experts):
                if (layer_idx, e) in self._vram_key_to_slot:
                    lut[e] = e
        return torch.tensor(lut, device=self.device, dtype=torch.int64), lut[:num_experts]

    def _evict_ram_slot_locked(self, *, allow_none: bool = False) -> int | None:
        if self._ram_free:
            return self._ram_free.popleft()
        for victim_key, slot_idx in list(self._ram_key_to_slot.items()):
            if self._ram_pin_count[slot_idx] == 0 and not self._ram_io_inflight[slot_idx]:
                # Fence: never overwrite RAM slot while an async H2D copy is still reading it!
                evt = self._ram_h2d_done_evt[slot_idx]
                if evt is not None and self._ram_h2d_recorded[slot_idx] and not evt.query():
                    evt.synchronize()
                    self._ram_h2d_recorded[slot_idx] = False
                del self._ram_key_to_slot[victim_key]
                self._ram_slot_to_key[slot_idx] = None
                return slot_idx
        if allow_none:
            return None
        raise RuntimeError("No unpinned RAM cache slots available for Strata expert eviction.")

    def _ensure_experts_in_ram(self, layer_idx: int, expert_ids: Sequence[int], *, count_telemetry: bool = True) -> dict[int, int]:
        """Ensure requested `expert_ids` reside pinned in Tier-2 `ram_pool`; return `{e: ram_slot}`."""
        arena = self.arenas[layer_idx]
        lay = self.layouts[layer_idx]
        result: dict[int, int] = {}
        need_nvme: list[tuple[int, int]] = []
        need_cold: list[tuple[int, int]] = []
        is_prefetch = not count_telemetry

        for e in expert_ids:
            while True:
                with self._lock:
                    key = (layer_idx, e)
                    slot = self._ram_key_to_slot.get(key)
                    if slot is not None:
                        self._ram_key_to_slot.move_to_end(key)
                        self._ram_pin_count[slot] += 1
                        result[e] = slot
                        if count_telemetry:
                            self.hits_ram += 1
                        break

                    if is_prefetch:
                        # Reserve at least `b_tile` unpinned RAM slots for the main compute thread
                        unpinned = len(self._ram_free) + sum(
                            1
                            for s in range(self.n_ram_slots)
                            if self._ram_slot_to_key[s] is not None
                            and self._ram_pin_count[s] == 0
                            and not self._ram_io_inflight[s]
                        )
                        if unpinned <= self.b_tile:
                            break
                        evicted = self._evict_ram_slot_locked(allow_none=True)
                        if evicted is None:
                            break
                        slot = evicted
                    else:
                        evicted = self._evict_ram_slot_locked(allow_none=True)
                        if evicted is None:
                            # Drain concurrent background prefetches to reclaim their temporary RAM pins
                            pass
                        else:
                            slot = evicted

                    if slot is not None:
                        self._ram_pin_count[slot] += 1
                        self._ram_io_inflight[slot] = True
                        self._ram_key_to_slot[key] = slot
                        self._ram_slot_to_key[slot] = key
                        result[e] = slot
                        if arena.has_expert(e):
                            need_nvme.append((e, slot))
                        else:
                            need_cold.append((e, slot))
                        break

                if is_prefetch:
                    break
                # Wait for any background prefetch holding RAM pins, then retry once
                self.drain_prefetch()
                with self._lock:
                    slot_retry = self._evict_ram_slot_locked(allow_none=False)
                    assert slot_retry is not None
                    self._ram_pin_count[slot_retry] += 1
                    self._ram_io_inflight[slot_retry] = True
                    self._ram_key_to_slot[key] = slot_retry
                    self._ram_slot_to_key[slot_retry] = key
                    result[e] = slot_retry
                    if arena.has_expert(e):
                        need_nvme.append((e, slot_retry))
                    else:
                        need_cold.append((e, slot_retry))
                    break

        # Batch Direct Async NVMe reads outside the store lock
        if need_nvme:
            t0 = time.perf_counter()
            ptrs = [(e, self.ram_pool[slot].data_ptr()) for e, slot in need_nvme]
            nbytes = arena.read_slots_into_ptrs(ptrs)
            dt = max(1e-9, time.perf_counter() - t0)
            with self._lock:
                for _, slot in need_nvme:
                    self._ram_io_inflight[slot] = False
                if count_telemetry:
                    self.hits_nvme += len(need_nvme)
                    self.nvme_bytes_read += nbytes
                    self.nvme_read_sec += dt

        # Cold quantize missing experts lazily from safetensors -> RAM slot -> NVMe arena
        if need_cold:
            for e, slot in need_cold:
                w_gu, w_dn, b_gu, b_dn = self.locator.load_expert_weights(layer_idx, e)
                lay.pack_into_slot(
                    self.ram_pool[slot],
                    w_gu,
                    w_dn,
                    b_gu,
                    b_dn,
                    quant_device=self.device if self.device.type == "cuda" else None,
                )
                arena.write_slot_from_ptr(e, self.ram_pool[slot].data_ptr(), commit=False)
                with self._lock:
                    self._ram_io_inflight[slot] = False
                    if count_telemetry:
                        self.cold_quantizes += 1
            arena.commit_header(flush=False)

        return result

    def _unpin_ram_slots(self, slots: Iterable[int]) -> None:
        with self._lock:
            for s in slots:
                self._ram_pin_count[s] = max(0, self._ram_pin_count[s] - 1)

    def _try_promote_to_vram(self, key: ExpertKey, ram_slot: int) -> int | None:
        """Promote hot miss into Tier-1 2Q LFU-LRU `vram_pool` on `h2d_stream` if beneficial."""
        if self.n_vram_slots <= 0 or self.vram_pool is None or self.h2d_stream is None:
            return None
        with self._lock:
            if key in self._vram_key_to_slot:
                return self._vram_key_to_slot[key]
            freq = self._freq.get(key, 1)
            victim_slot: int | None = None
            if self._vram_free:
                victim_slot = self._vram_free.popleft()
            else:
                # Try evicting from probation queue first, then lowest-freq protected
                for q in (self._vram_probation, self._vram_protected):
                    for cand_k, cand_slot in list(q.items()):
                        if self._vram_pin_count[cand_slot] == 0:
                            if q is self._vram_protected and freq < self._freq.get(cand_k, 1):
                                continue
                            del q[cand_k]
                            del self._vram_key_to_slot[cand_k]
                            self._vram_slot_to_key[cand_slot] = None
                            victim_slot = cand_slot
                            break
                    if victim_slot is not None:
                        break
            if victim_slot is None:
                return None

            with torch.cuda.stream(self.h2d_stream):
                if self._vram_use_recorded[victim_slot]:
                    self.h2d_stream.wait_event(self._vram_use_evt[victim_slot])
                self.vram_pool[victim_slot].copy_(self.ram_pool[ram_slot], non_blocking=True)
                self._vram_ready_evt[victim_slot].record(self.h2d_stream)
                self._vram_ready_recorded[victim_slot] = True
                evt = self._ram_h2d_done_evt[ram_slot]
                if evt is not None:
                    evt.record(self.h2d_stream)
                    self._ram_h2d_recorded[ram_slot] = True

            self._vram_key_to_slot[key] = victim_slot
            self._vram_slot_to_key[victim_slot] = key
            self._vram_probation[key] = victim_slot
            return victim_slot

    def stage_tile(
        self,
        layer_idx: int,
        expert_ids: Sequence[int],
        bank: int,
    ) -> tuple[list[tuple[int, torch.Tensor, int | None, int | None]], list[int], bool]:
        """Stage a tile of up to `b_tile` experts into VRAM (`vram_pool` hit or `vram_stage[bank]`)."""
        self.ensure_gpu_buffers()
        slabs: list[tuple[int, torch.Tensor, int | None, int | None]] = []
        misses: list[int] = []
        vram_pinned: list[int] = []

        with self._lock:
            for e in expert_ids:
                key = (layer_idx, e)
                self._freq[key] = self._freq.get(key, 0) + 1
                vslot = self._vram_key_to_slot.get(key)
                if vslot is not None and self.vram_pool is not None:
                    # 2Q promotion probation -> protected
                    if key in self._vram_probation:
                        del self._vram_probation[key]
                        self._vram_protected[key] = vslot
                    elif key in self._vram_protected:
                        self._vram_protected.move_to_end(key)
                    self._vram_pin_count[vslot] += 1
                    vram_pinned.append(vslot)
                    self.hits_vram += 1
                    slabs.append((e, self.vram_pool[vslot], vslot, None))
                else:
                    misses.append(e)
                    slabs.append((e, torch.empty(0), None, None))

        used_stage = False
        ram_slots_to_unpin: list[int] = []
        if misses:
            ram_map = self._ensure_experts_in_ram(layer_idx, misses, count_telemetry=True)
            ram_slots_to_unpin = list(ram_map.values())
            if self.device.type == "cuda":
                assert self.vram_stage is not None and self.h2d_stream is not None
                used_stage = True
                self.h2d_tiles_total += 1
                if self._stage_free_evt[bank].query():
                    self.h2d_tiles_overlapped += 1
                with torch.cuda.stream(self.h2d_stream):
                    self.h2d_stream.wait_event(self._stage_free_evt[bank])
                    miss_j = 0
                    for idx_s, (e, _, vslot, _) in enumerate(slabs):
                        if vslot is not None:
                            continue
                        rslot = ram_map[e]
                        dst = self.vram_stage[bank, miss_j]
                        dst.copy_(self.ram_pool[rslot], non_blocking=True)
                        evt = self._ram_h2d_done_evt[rslot]
                        if evt is not None:
                            evt.record(self.h2d_stream)
                            self._ram_h2d_recorded[rslot] = True
                        slabs[idx_s] = (e, dst, None, rslot)
                        miss_j += 1
                    self._stage_ready_evt[bank].record(self.h2d_stream)
            else:
                for idx_s, (e, _, vslot, _) in enumerate(slabs):
                    if vslot is not None:
                        continue
                    rslot = ram_map[e]
                    slabs[idx_s] = (e, self.ram_pool[rslot], None, rslot)

        return slabs, ram_slots_to_unpin, used_stage

    def dequantize_tile(
        self,
        layer_idx: int,
        slabs: Sequence[tuple[int, torch.Tensor, int | None, int | None]],
        bank: int,
        used_stage: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor | None], list[torch.Tensor | None]]:
        """Wait on H2D events on compute stream, dequantize tile into static workspace, record free events."""
        assert self.w1_tile is not None and self.w2_tile is not None
        lay = self.layouts[layer_idx]
        b = len(slabs)
        compute_stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        if compute_stream is not None:
            if used_stage:
                compute_stream.wait_event(self._stage_ready_evt[bank])
            for _, _, vslot, _ in slabs:
                if vslot is not None and self._vram_ready_recorded[vslot]:
                    compute_stream.wait_event(self._vram_ready_evt[vslot])

        w1_view = self.w1_tile[:b, : lay.gu_out, : lay.gu_in]
        w2_view = self.w2_tile[:b, : lay.dn_out, : lay.dn_in]
        b_gu_list: list[torch.Tensor | None] = []
        b_dn_list: list[torch.Tensor | None] = []

        for j, (_, slab_u8, _, _) in enumerate(slabs):
            bg, bd = lay.dequantize_into(slab_u8, self.nf4_code, w1_view[j], w2_view[j])
            b_gu_list.append(bg)
            b_dn_list.append(bd)

        if compute_stream is not None:
            if used_stage:
                self._stage_free_evt[bank].record(compute_stream)
            for _, _, vslot, _ in slabs:
                if vslot is not None:
                    self._vram_use_evt[vslot].record(compute_stream)
                    self._vram_use_recorded[vslot] = True

        return w1_view, w2_view, b_gu_list, b_dn_list

    def finish_tile(
        self,
        layer_idx: int,
        slabs: Sequence[tuple[int, torch.Tensor, int | None, int | None]],
        ram_slots_to_unpin: Sequence[int],
    ) -> None:
        """Promote hot misses asynchronously and release Tier-1/Tier-2 pins."""
        for e, _, vslot, rslot in slabs:
            if vslot is None and rslot is not None:
                self._try_promote_to_vram((layer_idx, e), rslot)
        with self._lock:
            for _, _, vslot, _ in slabs:
                if vslot is not None and vslot < len(self._vram_pin_count):
                    self._vram_pin_count[vslot] = max(0, self._vram_pin_count[vslot] - 1)
        self._unpin_ram_slots(ram_slots_to_unpin)

    def record_forward_active(self, layer_idx: int, active_experts: list[int]) -> None:
        self._last_fwd_active[layer_idx] = list(active_experts)

    def prefetch_layer_to_ram_async(self, layer_idx: int, expert_ids: Sequence[int]) -> None:
        """Deterministic background NVMe -> RAM prefetch (never touches `vram_stage`)."""
        if layer_idx not in self.arenas or not expert_ids:
            return
        max_pf = max(0, self.n_ram_slots // 2)
        if max_pf <= 0:
            return
        unique_cold: list[int] = []
        with self._lock:
            for e in expert_ids:
                key = (layer_idx, e)
                if key in self._vram_key_to_slot or key in self._ram_key_to_slot:
                    continue
                if self.arenas[layer_idx].has_expert(e):
                    unique_cold.append(e)
                if len(unique_cold) >= max_pf:
                    break
        if not unique_cold:
            return

        def _worker() -> None:
            try:
                slots = self._ensure_experts_in_ram(layer_idx, unique_cold, count_telemetry=False)
                self._unpin_ram_slots(slots.values())
            except Exception:
                pass

        self._prefetch_futures = [f for f in self._prefetch_futures if not f.done()]
        self._prefetch_futures.append(self._io_pool.submit(_worker))

    def prefetch_prev_layer_backward(self, current_layer_idx: int) -> None:
        prev_l = current_layer_idx - 1
        prev_active = self._last_fwd_active.get(prev_l)
        if prev_active:
            self.prefetch_layer_to_ram_async(prev_l, prev_active)

    def prefetch_hash_moe_forward(
        self, layer_idx: int, input_ids: torch.Tensor, tid2eid: torch.Tensor
    ) -> None:
        """Oracle-exact forward NVMe prefetch for hash-routed MoE (e.g. DeepseekV4 tid2eid)."""
        if layer_idx not in self.arenas:
            return
        try:
            flat = input_ids.reshape(-1).clamp(0, tid2eid.shape[0] - 1)
            eids = tid2eid[flat].reshape(-1).unique().tolist()
            self.prefetch_layer_to_ram_async(layer_idx, [int(x) for x in eids])
        except Exception:
            pass

    def drain_prefetch(self) -> None:
        for fut in list(self._prefetch_futures):
            try:
                fut.result(timeout=10.0)
            except Exception:
                pass
        self._prefetch_futures.clear()

    def shrink_vram_cache(self, factor: float = 0.5) -> bool:
        """Level-1 OOM recovery: shrink Tier-1 `vram_pool` in place before stepping down microbatch."""
        if self.device.type != "cuda" or self.n_vram_slots <= 0:
            return False
        self.drain_prefetch()
        with self._lock:
            if self.h2d_stream is not None:
                self.h2d_stream.synchronize()
            torch.cuda.synchronize(self.device)
            new_n = int(self.n_vram_slots * max(0.0, min(0.9, factor)))
            if new_n == self.n_vram_slots:
                new_n = max(0, self.n_vram_slots - 1)
            self.vram_pool = None
            self.n_vram_slots = new_n
            self.vram_cache_budget_bytes = new_n * self.stride_bytes
            self._vram_use_evt = [torch.cuda.Event() for _ in range(new_n)]
            self._vram_ready_evt = [torch.cuda.Event() for _ in range(new_n)]
            self._vram_use_recorded = [False] * new_n
            self._vram_ready_recorded = [False] * new_n
            self._reset_vram_maps()
            torch.cuda.empty_cache()
            if new_n > 0:
                self.vram_pool = torch.empty((new_n, self.stride_bytes), dtype=torch.uint8, device=self.device)
            self.cache_oom_evictions += 1
            return True

    def release_all_gpu(self) -> None:
        """Release 100% of GPU cache/staging buffers on pause-for-query or stop (RAM + NVMe stay warm)."""
        self.drain_prefetch()
        with self._lock:
            if self.device.type == "cuda":
                if self.h2d_stream is not None:
                    self.h2d_stream.synchronize()
                torch.cuda.synchronize(self.device)
            self.vram_pool = None
            self.vram_stage = None
            self.w1_tile = None
            self.w2_tile = None
            self._reset_vram_maps()
            self.gpu_buffers_allocated = False
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def close(self) -> None:
        self.drain_prefetch()
        self._io_pool.shutdown(wait=True, cancel_futures=False)
        for arena in self.arenas.values():
            arena.close()
        self.release_all_gpu()

    def telemetry_snapshot(self, *, exported_gguf_lora_path: str | None = None) -> dict[str, Any]:
        total_lookups = max(1, self.hits_vram + self.hits_ram + self.hits_nvme + self.cold_quantizes)
        vram_used_mb = (
            (len(self._vram_key_to_slot) * self.stride_bytes) / _MB
            if self.gpu_buffers_allocated and self.vram_pool is not None
            else 0.0
        )
        ram_used_mb = (len(self._ram_key_to_slot) * self.stride_bytes) / _MB
        nvme_used_mb = sum(a.present_count * a.slot_bytes for a in self.arenas.values()) / _MB
        nvme_mbps = (self.nvme_bytes_read / _MB) / self.nvme_read_sec if self.nvme_read_sec > 1e-6 else 0.0
        h2d_overlap = (
            100.0 * self.h2d_tiles_overlapped / self.h2d_tiles_total if self.h2d_tiles_total > 0 else 100.0
        )
        return {
            "active": True,
            "fit_tier": self.fit_tier,
            "vram_hit_rate": round(self.hits_vram / total_lookups, 4),
            "ram_hit_rate": round(self.hits_ram / total_lookups, 4),
            "nvme_hit_rate": round((self.hits_nvme + self.cold_quantizes) / total_lookups, 4),
            "nvme_read_mbps": round(nvme_mbps, 2),
            "h2d_overlap_pct": round(min(100.0, max(0.0, h2d_overlap)), 2),
            "vram_cache_used_mb": round(vram_used_mb, 2),
            "vram_cache_budget_mb": round(self.vram_cache_budget_bytes / _MB, 2),
            "ram_cache_used_mb": round(ram_used_mb, 2),
            "ram_cache_budget_mb": round(self.ram_cache_budget_bytes / _MB, 2),
            "nvme_cache_used_mb": round(nvme_used_mb, 2),
            "cache_oom_evictions": int(self.cache_oom_evictions),
            "routed_expert_lora": bool(self.routed_expert_lora),
            "exported_gguf_lora_path": exported_gguf_lora_path,
        }


# ---------------------------------------------------------------------------
# Gating Math + Custom Autograd `_StrataRoutedExpertsFn` + Unified Proxy
# ---------------------------------------------------------------------------


def _apply_gating_fwd(
    gu: torch.Tensor,
    topo: MoELayerTopology,
    orig_gate_fn: Callable[[torch.Tensor], torch.Tensor] | None,
) -> torch.Tensor:
    if topo.gating_kind == "swiglu_split":
        g, u = gu.chunk(2, dim=-1)
        return F.silu(g) * u
    if topo.gating_kind == "swiglu_interleaved_clamped":
        gate = gu[..., ::2].clamp(min=None, max=topo.gate_limit)
        up = gu[..., 1::2].clamp(min=-topo.gate_limit, max=topo.gate_limit)
        return (up + 1.0) * (gate * torch.sigmoid(gate * topo.gate_alpha))
    if topo.gating_kind == "geglu_split":
        g, u = gu.chunk(2, dim=-1)
        return F.gelu(g) * u
    if orig_gate_fn is not None:
        return orig_gate_fn(gu)
    if topo.gating_kind == "ungated":
        return F.silu(gu) if "silu" in topo.act_fn_name else F.gelu(gu)
    g, u = gu.chunk(2, dim=-1)
    return F.silu(g) * u


def _apply_gating_fwd_and_bwd(
    gu: torch.Tensor,
    d_h: torch.Tensor,
    topo: MoELayerTopology,
    orig_gate_fn: Callable[[torch.Tensor], torch.Tensor] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if topo.gating_kind == "swiglu_split":
        g, u = gu.chunk(2, dim=-1)
        sig = torch.sigmoid(g)
        silu_g = g * sig
        h = silu_g * u
        du = d_h * silu_g
        dg = d_h * u * sig * (1.0 + g * (1.0 - sig))
        return h, torch.cat((dg, du), dim=-1)

    # Universal exact local elementwise autograd for GeGLU / GptOss clamped / ungated / custom
    with torch.enable_grad():
        gu_var = gu.detach().requires_grad_(True)
        h_var = _apply_gating_fwd(gu_var, topo, orig_gate_fn)
        (d_gu,) = torch.autograd.grad(h_var, gu_var, grad_outputs=d_h.to(h_var.dtype))
    return h_var.detach(), d_gu.detach()


def _run_tile_gemms_fwd(
    x_tile: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    b_gu_list: Sequence[torch.Tensor | None],
    b_dn_list: Sequence[torch.Tensor | None],
    tile_spans: Sequence[tuple[int, int, int]],
    topo: MoELayerTopology,
    orig_gate_fn: Callable[[torch.Tensor], torch.Tensor] | None,
    use_grouped: bool,
    lora_bank: RoutedExpertLoraBank | None,
    layer_idx: int,
    adapters_disabled: bool,
) -> torch.Tensor:
    b = len(tile_spans)
    device = x_tile.device
    dtype = x_tile.dtype

    if use_grouped:
        counts = [end - start for _, start, end in tile_spans]
        offs = torch.tensor(counts, device=device, dtype=torch.int32).cumsum(0, dtype=torch.int32)
        gu = F.grouped_mm(x_tile, w1.transpose(1, 2), offs=offs)
        if topo.has_bias or (lora_bank is not None and not adapters_disabled):
            rel = 0
            for j, (e, start, end) in enumerate(tile_spans):
                cnt = end - start
                seg = gu[rel : rel + cnt]
                if b_gu_list[j] is not None:
                    seg.add_(b_gu_list[j])
                if lora_bank is not None and not adapters_disabled:
                    ent = lora_bank.get_or_init(layer_idx, e)
                    a_gu = ent.a_gu.to(device=device, dtype=dtype)
                    b_gu = ent.b_gu.to(device=device, dtype=dtype)
                    seg.add_(F.linear(F.linear(x_tile[rel : rel + cnt], a_gu), b_gu), alpha=lora_bank.scaling)
                rel += cnt
        h = _apply_gating_fwd(gu, topo, orig_gate_fn)
        y = F.grouped_mm(h, w2.transpose(1, 2), offs=offs)
        if topo.has_bias or (lora_bank is not None and not adapters_disabled):
            rel = 0
            for j, (e, start, end) in enumerate(tile_spans):
                cnt = end - start
                seg = y[rel : rel + cnt]
                if b_dn_list[j] is not None:
                    seg.add_(b_dn_list[j])
                if lora_bank is not None and not adapters_disabled:
                    ent = lora_bank.get_or_init(layer_idx, e)
                    a_dn = ent.a_dn.to(device=device, dtype=dtype)
                    b_dn = ent.b_dn.to(device=device, dtype=dtype)
                    seg.add_(F.linear(F.linear(h[rel : rel + cnt], a_dn), b_dn), alpha=lora_bank.scaling)
                rel += cnt
        return y

    # L2-overflow / CPU static-scratch 1x-dequant F.linear path
    y_out = torch.empty_like(x_tile)
    rel = 0
    for j, (e, start, end) in enumerate(tile_spans):
        cnt = end - start
        xe = x_tile[rel : rel + cnt]
        gu = F.linear(xe, w1[j], b_gu_list[j])
        if lora_bank is not None and not adapters_disabled:
            ent = lora_bank.get_or_init(layer_idx, e)
            a_gu = ent.a_gu.to(device=device, dtype=dtype)
            b_gu = ent.b_gu.to(device=device, dtype=dtype)
            gu = gu + F.linear(F.linear(xe, a_gu), b_gu) * lora_bank.scaling
        he = _apply_gating_fwd(gu, topo, orig_gate_fn)
        ye = F.linear(he, w2[j], b_dn_list[j])
        if lora_bank is not None and not adapters_disabled:
            ent = lora_bank.get_or_init(layer_idx, e)
            a_dn = ent.a_dn.to(device=device, dtype=dtype)
            b_dn = ent.b_dn.to(device=device, dtype=dtype)
            ye = ye + F.linear(F.linear(he, a_dn), b_dn) * lora_bank.scaling
        y_out[rel : rel + cnt] = ye
        rel += cnt
    return y_out


def _run_tile_gemms_bwd(
    x_tile: torch.Tensor,
    w_ord_tile: torch.Tensor,
    d_out_tile: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    b_gu_list: Sequence[torch.Tensor | None],
    b_dn_list: Sequence[torch.Tensor | None],
    tile_spans: Sequence[tuple[int, int, int]],
    topo: MoELayerTopology,
    orig_gate_fn: Callable[[torch.Tensor], torch.Tensor] | None,
    use_grouped: bool,
    lora_bank: RoutedExpertLoraBank | None,
    layer_idx: int,
    adapters_disabled: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """1x-dequant analytic backward returning `(d_x_tile, d_w_ord_tile)` and accumulating CPU LoRA grads."""
    device = x_tile.device
    dtype = x_tile.dtype
    has_lora = lora_bank is not None and not adapters_disabled

    if use_grouped and not has_lora and not topo.has_bias:
        counts = [end - start for _, start, end in tile_spans]
        offs = torch.tensor(counts, device=device, dtype=torch.int32).cumsum(0, dtype=torch.int32)
        gu = F.grouped_mm(x_tile, w1.transpose(1, 2), offs=offs)
        h = _apply_gating_fwd(gu, topo, orig_gate_fn)
        y_raw = F.grouped_mm(h, w2.transpose(1, 2), offs=offs)

        d_w_tile = (y_raw * d_out_tile).sum(dim=-1, dtype=torch.float32)
        d_y_raw = d_out_tile * w_ord_tile.to(dtype).unsqueeze(-1)

        d_h = F.grouped_mm(d_y_raw, w2, offs=offs)
        _, d_gu = _apply_gating_fwd_and_bwd(gu, d_h, topo, orig_gate_fn)
        d_x_tile = F.grouped_mm(d_gu, w1, offs=offs)
        return d_x_tile, d_w_tile

    # Exact per-expert path supporting biases, routed LoRA, and L2-overflow static scratch
    d_x_tile = torch.empty_like(x_tile)
    d_w_tile = torch.empty((x_tile.shape[0],), device=device, dtype=torch.float32)
    rel = 0
    for j, (e, start, end) in enumerate(tile_spans):
        cnt = end - start
        xe = x_tile[rel : rel + cnt]
        do_e = d_out_tile[rel : rel + cnt]
        wo_e = w_ord_tile[rel : rel + cnt]

        a_gu = b_gu = a_dn = b_dn = None
        gu = F.linear(xe, w1[j], b_gu_list[j])
        if has_lora:
            assert lora_bank is not None
            ent = lora_bank.get_or_init(layer_idx, e)
            a_gu = ent.a_gu.to(device=device, dtype=dtype)
            b_gu = ent.b_gu.to(device=device, dtype=dtype)
            a_dn = ent.a_dn.to(device=device, dtype=dtype)
            b_dn = ent.b_dn.to(device=device, dtype=dtype)
            z_gu = F.linear(xe, a_gu)
            gu = gu + F.linear(z_gu, b_gu) * lora_bank.scaling

        h_e = _apply_gating_fwd(gu, topo, orig_gate_fn)
        y_raw = F.linear(h_e, w2[j], b_dn_list[j])
        if has_lora:
            assert lora_bank is not None and a_dn is not None and b_dn is not None
            z_dn = F.linear(h_e, a_dn)
            y_raw = y_raw + F.linear(z_dn, b_dn) * lora_bank.scaling

        d_w_tile[rel : rel + cnt] = (y_raw * do_e).sum(dim=-1, dtype=torch.float32)
        d_y_raw = do_e * wo_e.to(dtype).unsqueeze(-1)

        d_h = F.linear(d_y_raw, w2[j].transpose(0, 1))
        if has_lora:
            assert lora_bank is not None and a_dn is not None and b_dn is not None
            s = lora_bank.scaling
            dy_f = d_y_raw.float()
            he_f = h_e.float()
            adn_f = a_dn.float()
            bdn_f = b_dn.float()
            z_dn_f = he_f @ adn_f.T
            g_b_dn = (dy_f.T @ z_dn_f) * s
            d_z_dn = (dy_f @ bdn_f) * s
            g_a_dn = d_z_dn.T @ he_f
            d_h = d_h + (d_z_dn @ adn_f).to(dtype)

        _, d_gu = _apply_gating_fwd_and_bwd(gu, d_h, topo, orig_gate_fn)
        d_xe = F.linear(d_gu, w1[j].transpose(0, 1))

        if has_lora:
            assert lora_bank is not None and a_gu is not None and b_gu is not None
            s = lora_bank.scaling
            dgu_f = d_gu.float()
            xe_f = xe.float()
            agu_f = a_gu.float()
            bgu_f = b_gu.float()
            z_gu_f = xe_f @ agu_f.T
            g_b_gu = (dgu_f.T @ z_gu_f) * s
            d_z_gu = (dgu_f @ bgu_f) * s
            g_a_gu = d_z_gu.T @ xe_f
            d_xe = d_xe + (d_z_gu @ agu_f).to(dtype)
            lora_bank.accumulate_grad(layer_idx, e, g_a_gu, g_b_gu, g_a_dn, g_b_dn)

        d_x_tile[rel : rel + cnt] = d_xe
        rel += cnt

    return d_x_tile, d_w_tile


class _StrataRoutedExpertsFn(torch.autograd.Function):
    """Activation-checkpointed Strata MoE autograd with single-sync sort & 1x-dequant backward."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        store: StrataExpertStore,
        topo: MoELayerTopology,
        orig_gate_fn: Callable[[torch.Tensor], torch.Tensor] | None,
        adapters_disabled: bool,
    ) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        work_dtype = store.compute_dtype
        x = hidden_states.to(work_dtype)
        T, H = x.shape
        E = topo.num_experts
        K = int(top_k_index.shape[1])

        # Sentinel guard: map invalid (< 0 or >= E) indices safely to sentinel bucket E
        flat_e_raw = top_k_index.reshape(-1).to(torch.int64)
        valid_mask = (flat_e_raw >= 0) & (flat_e_raw < E)
        flat_e_safe = torch.where(valid_mask, flat_e_raw, torch.full_like(flat_e_raw, E))

        rank_lut, rank_cpu = store.build_tier_rank_lut(topo.layer_idx, E)
        ranked = rank_lut[flat_e_safe]
        perm = torch.argsort(ranked, stable=False)
        counts = torch.bincount(flat_e_safe, minlength=E + 1)
        counts_cpu = counts[:E].tolist()

        # Reconstruct sorted expert order matching `rank_lut` (Tier-1 hits first, cold second)
        tier1_list: list[tuple[int, int]] = []
        cold_list: list[tuple[int, int]] = []
        for e, c in enumerate(counts_cpu):
            if c > 0:
                if rank_cpu[e] < E:
                    tier1_list.append((e, c))
                else:
                    cold_list.append((e, c))
        ordered_ec = tier1_list + cold_list

        active_spans: list[tuple[int, int, int]] = []
        cursor = 0
        for e, c in ordered_ec:
            active_spans.append((e, cursor, cursor + c))
            cursor += c
        valid_total = cursor

        if valid_total == 0:
            ctx.save_for_backward(hidden_states, top_k_weights)
            ctx.empty = True
            return torch.zeros_like(hidden_states)

        perm_valid = perm[:valid_total]
        tok_ids = torch.div(perm_valid, K, rounding_mode="floor")
        x_sorted = x.index_select(0, tok_ids)
        w_flat = top_k_weights.reshape(-1)
        w_sorted = w_flat.index_select(0, perm_valid)

        store.record_forward_active(topo.layer_idx, [e for e, _, _ in active_spans])

        y_sorted = torch.empty((valid_total, H), device=x.device, dtype=work_dtype)
        b_tile = store.b_tile
        tiles = [active_spans[i : i + b_tile] for i in range(0, len(active_spans), b_tile)]

        for t_idx, tile in enumerate(tiles):
            bank = t_idx & 1
            tile_eids = [e for e, _, _ in tile]
            slabs, ram_unpin, used_stage = store.stage_tile(topo.layer_idx, tile_eids, bank)
            w1, w2, b_gu_list, b_dn_list = store.dequantize_tile(topo.layer_idx, slabs, bank, used_stage)

            s0 = tile[0][1]
            s1 = tile[-1][2]
            use_g = store.use_grouped_mm_for_layer(topo.layer_idx, len(tile))
            y_tile = _run_tile_gemms_fwd(
                x_sorted[s0:s1],
                w1,
                w2,
                b_gu_list,
                b_dn_list,
                tile,
                topo,
                orig_gate_fn,
                use_g,
                store.lora_bank,
                topo.layer_idx,
                adapters_disabled,
            )
            y_sorted[s0:s1] = y_tile
            store.finish_tile(topo.layer_idx, slabs, ram_unpin)

        y_weighted = (y_sorted.float() * w_sorted.float().unsqueeze(-1)).to(orig_dtype)
        out = torch.zeros((T, H), device=x.device, dtype=orig_dtype)
        out.index_add_(0, tok_ids, y_weighted)

        ctx.empty = False
        ctx.save_for_backward(hidden_states, top_k_weights, tok_ids, perm_valid)
        ctx.store = store
        ctx.topo = topo
        ctx.orig_gate_fn = orig_gate_fn
        ctx.adapters_disabled = adapters_disabled
        ctx.active_spans = active_spans
        ctx.valid_total = valid_total
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        if ctx.empty:
            hidden_states, top_k_weights = ctx.saved_tensors
            return (
                torch.zeros_like(hidden_states),
                None,
                torch.zeros_like(top_k_weights),
                None,
                None,
                None,
                None,
            )

        hidden_states, top_k_weights, tok_ids, perm_valid = ctx.saved_tensors
        store: StrataExpertStore = ctx.store
        topo: MoELayerTopology = ctx.topo
        active_spans: list[tuple[int, int, int]] = ctx.active_spans

        # Deterministic reverse-order NVMe prefetch for layer L-1 into RAM
        store.prefetch_prev_layer_backward(topo.layer_idx)

        orig_dtype = hidden_states.dtype
        work_dtype = store.compute_dtype
        x = hidden_states.to(work_dtype)
        x_sorted = x.index_select(0, tok_ids)
        w_sorted = top_k_weights.reshape(-1).index_select(0, perm_valid)
        d_out_sorted = grad_output.to(work_dtype).index_select(0, tok_ids)

        d_x_sorted = torch.empty_like(x_sorted)
        d_w_sorted = torch.empty((ctx.valid_total,), device=x.device, dtype=torch.float32)

        b_tile = store.b_tile
        tiles = [active_spans[i : i + b_tile] for i in range(0, len(active_spans), b_tile)]

        for t_idx, tile in enumerate(tiles):
            bank = t_idx & 1
            tile_eids = [e for e, _, _ in tile]
            slabs, ram_unpin, used_stage = store.stage_tile(topo.layer_idx, tile_eids, bank)
            w1, w2, b_gu_list, b_dn_list = store.dequantize_tile(topo.layer_idx, slabs, bank, used_stage)

            s0 = tile[0][1]
            s1 = tile[-1][2]
            use_g = store.use_grouped_mm_for_layer(topo.layer_idx, len(tile))
            dx_tile, dw_tile = _run_tile_gemms_bwd(
                x_sorted[s0:s1],
                w_sorted[s0:s1],
                d_out_sorted[s0:s1],
                w1,
                w2,
                b_gu_list,
                b_dn_list,
                tile,
                topo,
                ctx.orig_gate_fn,
                use_g,
                store.lora_bank,
                topo.layer_idx,
                ctx.adapters_disabled,
            )
            d_x_sorted[s0:s1] = dx_tile
            d_w_sorted[s0:s1] = dw_tile
            store.finish_tile(topo.layer_idx, slabs, ram_unpin)

        d_hidden = torch.zeros_like(hidden_states)
        d_hidden.index_add_(0, tok_ids, d_x_sorted.to(orig_dtype))

        d_w_flat = torch.zeros(
            (top_k_weights.numel(),), device=top_k_weights.device, dtype=top_k_weights.dtype
        )
        d_w_flat.scatter_(0, perm_valid, d_w_sorted.to(top_k_weights.dtype))
        d_top_k_weights = d_w_flat.view_as(top_k_weights)

        return (d_hidden, None, d_top_k_weights, None, None, None, None)


class _StrataSingleExpertView(nn.Module):
    """Lightweight view returned by `StrataOffloadProxy[e]` for `module_list_2d` MoEs."""

    def __init__(self, proxy: StrataOffloadProxy, expert_idx: int) -> None:
        super().__init__()
        self._proxy = proxy
        self._expert_idx = expert_idx

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x2d = hidden_states.reshape(-1, orig_shape[-1])
        T = x2d.shape[0]
        if T == 0:
            return hidden_states
        idx = torch.full((T, 1), self._expert_idx, device=x2d.device, dtype=torch.int64)
        w = torch.ones((T, 1), device=x2d.device, dtype=x2d.dtype)
        out = _StrataRoutedExpertsFn.apply(
            x2d,
            idx,
            w,
            self._proxy.store,
            self._proxy.topo,
            self._proxy.orig_gate_fn,
            self._proxy.adapters_disabled,
        )
        return out.reshape(orig_shape)


class StrataOffloadProxy(nn.Module):
    """Single unified proxy replacing any HF MoE expert bank or dense FFN with 3-tier Strata."""

    def __init__(
        self,
        topo: MoELayerTopology,
        store: StrataExpertStore,
        *,
        orig_gate_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.topo = topo
        self.store = store
        self.orig_gate_fn = orig_gate_fn
        self.adapters_disabled: bool = False
        self.num_experts = topo.num_experts
        self.hidden_size = topo.hidden_size
        self.intermediate_size = topo.intermediate_size
        self._views: list[_StrataSingleExpertView] | None = (
            [_StrataSingleExpertView(self, e) for e in range(topo.num_experts)]
            if topo.layout == "module_list_2d"
            else None
        )

    def __len__(self) -> int:
        return self.topo.num_experts

    def __getitem__(self, idx: int) -> _StrataSingleExpertView:
        if self._views is None:
            self._views = [_StrataSingleExpertView(self, e) for e in range(self.topo.num_experts)]
        return self._views[idx]

    def __iter__(self):
        if self._views is None:
            self._views = [_StrataSingleExpertView(self, e) for e in range(self.topo.num_experts)]
        return iter(self._views)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor | None = None,
        top_k_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.topo.layout == "dense_ffn":
            orig_shape = hidden_states.shape
            x2d = hidden_states.reshape(-1, orig_shape[-1])
            T = x2d.shape[0]
            idx = torch.zeros((T, 1), device=x2d.device, dtype=torch.int64)
            w = torch.ones((T, 1), device=x2d.device, dtype=x2d.dtype)
            out = _StrataRoutedExpertsFn.apply(
                x2d, idx, w, self.store, self.topo, self.orig_gate_fn, self.adapters_disabled
            )
            return out.reshape(orig_shape)

        if self.topo.layout == "fused_3d_in_out_dense_bmm":
            # Llama4TextExperts: input shape (E * T, H) or (E, T, H)
            E = self.topo.num_experts
            H = self.topo.hidden_size
            orig_shape = hidden_states.shape
            x_et = hidden_states.reshape(E, -1, H)
            T_per = x_et.shape[1]
            flat_x = x_et.reshape(E * T_per, H)

            if not self.topo.has_bias and self.topo.has_gate:
                # Zero-row compaction: 100% mathematically exact in fwd & bwd for unbiased SwiGLU/GeGLU
                with torch.no_grad():
                    nz_mask = flat_x.abs().amax(dim=-1) > 0
                    nz_pos = nz_mask.nonzero(as_tuple=False).squeeze(-1)
                if nz_pos.numel() == 0:
                    return torch.zeros_like(hidden_states)
                x_nz = flat_x.index_select(0, nz_pos)
                e_nz = torch.div(nz_pos, T_per, rounding_mode="floor").unsqueeze(1)
                w_nz = torch.ones((nz_pos.numel(), 1), device=flat_x.device, dtype=flat_x.dtype)
                y_nz = _StrataRoutedExpertsFn.apply(
                    x_nz, e_nz, w_nz, self.store, self.topo, self.orig_gate_fn, self.adapters_disabled
                )
                out_flat = torch.zeros_like(flat_x)
                out_flat.index_copy_(0, nz_pos, y_nz)
                return out_flat.reshape(orig_shape)

            e_all = torch.arange(E, device=flat_x.device, dtype=torch.int64).repeat_interleave(T_per).unsqueeze(1)
            w_all = torch.ones((E * T_per, 1), device=flat_x.device, dtype=flat_x.dtype)
            out_flat = _StrataRoutedExpertsFn.apply(
                flat_x, e_all, w_all, self.store, self.topo, self.orig_gate_fn, self.adapters_disabled
            )
            return out_flat.reshape(orig_shape)

        assert top_k_index is not None and top_k_weights is not None
        orig_shape = hidden_states.shape
        x2d = hidden_states.reshape(-1, orig_shape[-1])
        idx2d = top_k_index.reshape(x2d.shape[0], -1)

        # Handle both sparse (T, K) weights (Mixtral/Qwen/Deepseek) and dense (T, E) weights (GptOss)
        if top_k_weights.ndim == 2 and top_k_weights.shape == idx2d.shape:
            w2d = top_k_weights
        elif top_k_weights.ndim == 2 and top_k_weights.shape[1] == self.topo.num_experts and top_k_weights.shape[0] == x2d.shape[0]:
            safe_idx = idx2d.clamp(0, self.topo.num_experts - 1)
            w2d = top_k_weights.gather(1, safe_idx)
        else:
            w2d = top_k_weights.reshape(x2d.shape[0], -1)

        out = _StrataRoutedExpertsFn.apply(
            x2d,
            idx2d,
            w2d,
            self.store,
            self.topo,
            self.orig_gate_fn,
            self.adapters_disabled,
        )
        return out.reshape(orig_shape)


def attach_strata_proxies_to_stage_layers(
    layers_dict: nn.ModuleDict,
    topologies: Sequence[MoELayerTopology],
    store: StrataExpertStore,
) -> list[StrataOffloadProxy]:
    """Replace target expert modules inside `layers_dict` with unified `StrataOffloadProxy` instances."""
    proxies: list[StrataOffloadProxy] = []
    for topo in topologies:
        layer_key = str(topo.layer_idx)
        if layer_key not in layers_dict:
            continue
        layer = layers_dict[layer_key]
        parts = topo.module_path.split(".")
        parent: nn.Module = layer
        for p in parts[:-1]:
            parent = getattr(parent, p)
        leaf = parts[-1]
        orig_mod = getattr(parent, leaf)

        orig_gate_fn: Callable[[torch.Tensor], torch.Tensor] | None = None
        if topo.gating_kind in ("swiglu_interleaved_clamped", "custom"):
            if hasattr(orig_mod, "_apply_gate") and callable(orig_mod._apply_gate):
                orig_gate_fn = orig_mod._apply_gate
            elif hasattr(orig_mod, "act_fn") and callable(orig_mod.act_fn):
                act = copy.deepcopy(orig_mod.act_fn)
                if topo.has_gate:
                    def _make_gate(a: Callable[[torch.Tensor], torch.Tensor]) -> Callable[[torch.Tensor], torch.Tensor]:
                        return lambda gu: a(gu.chunk(2, dim=-1)[0]) * gu.chunk(2, dim=-1)[1]
                    orig_gate_fn = _make_gate(act)
                else:
                    orig_gate_fn = act

        proxy = StrataOffloadProxy(topo, store, orig_gate_fn=orig_gate_fn)
        setattr(parent, leaf, proxy)
        proxies.append(proxy)
    return proxies


__all__ = [
    "ExpertKey",
    "ExpertLayoutKind",
    "GatingKind",
    "MoELayerTopology",
    "ExpertSlotLayout",
    "is_router_module",
    "discover_model_moe_topologies",
    "discover_dense_ffn_topologies",
    "extract_weight_renamings",
    "resolve_disk_key_with_renamings",
    "ExpertDiskLocator",
    "StrataLayerArena",
    "enforce_nvme_cache_cap",
    "RoutedExpertLoraBank",
    "SparseCpuPagedAdamW",
    "CompositeStrataOptimizer",
    "build_stage_optimizer",
    "StrataExpertStore",
    "StrataOffloadProxy",
    "attach_strata_proxies_to_stage_layers",
]
