"""Unified DeviceBackend ABC, hardware discovery, and cross-vendor precision negotiation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch

from oflo_train.schemas import (
    BackendType,
    ComputeDtype,
    DeviceDescriptor,
    DeviceTelemetry,
    LinkClass,
    QuantizationMode,
    WireCodec,
)


@dataclass(frozen=True)
class BlockingProcess:
    """Process currently occupying compute/VRAM on a device."""

    pid: int
    name: str
    mem_mb: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"pid": self.pid, "name": self.name, "mem_mb": self.mem_mb}


@dataclass(frozen=True)
class BackendProbeResult:
    """Result of executing a live compute, quantization, and allocator probe on a device."""

    ok: bool
    backend: BackendType
    device_index: int
    supports_bf16: bool
    supports_fp8: bool
    supports_nf4: bool
    allocator_features: dict[str, bool] = field(default_factory=dict)
    error: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PrecisionNegotiation:
    """Cluster-wide compute precision, quantization, and wire codec agreement."""

    compute_dtype: ComputeDtype
    quantization_mode: QuantizationMode
    fwd_codec: WireCodec
    bwd_codec: WireCodec
    coll_codec: WireCodec
    mixed_vendor: bool
    notes: tuple[str, ...] = ()


class DeviceBackend(ABC):
    """Hardware-agnostic interface over CUDA, ROCm, Intel XPU, Apple MPS, and CPU."""

    backend_type: BackendType

    @abstractmethod
    def is_available(self) -> bool:
        """Return True when this hardware backend is usable in the current process."""

    @abstractmethod
    def device_count(self) -> int:
        """Return number of local devices exposed by this backend."""

    @abstractmethod
    def torch_device(self, device_index: int = 0) -> torch.device:
        """Return the PyTorch device object for `device_index`."""

    @abstractmethod
    def get_device_descriptor(self, device_index: int = 0) -> DeviceDescriptor:
        """Return static + current free memory capabilities for `device_index`."""

    @abstractmethod
    def get_device_telemetry(self, device_index: int = 0) -> DeviceTelemetry:
        """Sample live utilization, memory, temperature, and power for `device_index`."""

    @abstractmethod
    def get_blocking_processes(self, device_index: int = 0) -> list[BlockingProcess]:
        """List external processes occupying memory/compute on `device_index`."""

    @abstractmethod
    def probe_device(self, device_index: int = 0) -> BackendProbeResult:
        """Execute real kernel/allocator/quantization probes on `device_index`."""

    @abstractmethod
    def configure_allocator(self, device_index: int = 0) -> dict[str, bool]:
        """Configure backend allocator options and report active feature flags."""

    @abstractmethod
    def empty_cache(self, device_index: int = 0) -> None:
        """Release cached unused allocator blocks back to the device runtime."""

    @abstractmethod
    def synchronize(self, device_index: int = 0) -> None:
        """Block until queued work on `device_index` finishes."""

    @abstractmethod
    def memory_stats_mb(self, device_index: int = 0) -> tuple[int, int, int]:
        """Return `(used_mb, free_mb, total_mb)` for `device_index`."""

    @abstractmethod
    def mem_ceiling_ratio(self, device_index: int = 0) -> float:
        """Return recommended safe peak memory utilization fraction."""

    def create_comm_stream(self, device_index: int = 0) -> Any | None:
        """Return an async communication stream if supported, else None."""
        return None


def _all_backend_instances() -> list[DeviceBackend]:
    from oflo_train.backends.cpu import CpuBackend
    from oflo_train.backends.cuda import CudaBackend
    from oflo_train.backends.mps import MpsBackend
    from oflo_train.backends.rocm import RocmBackend
    from oflo_train.backends.xpu import XpuBackend

    # Check ROCm before CUDA because ROCm builds also set torch.cuda.is_available() == True
    # while distinguishing themselves via torch.version.hip.
    return [RocmBackend(), CudaBackend(), XpuBackend(), MpsBackend(), CpuBackend()]


def get_backend(backend_type: BackendType) -> DeviceBackend:
    """Instantiate a specific DeviceBackend by type."""
    from oflo_train.backends.cpu import CpuBackend
    from oflo_train.backends.cuda import CudaBackend
    from oflo_train.backends.mps import MpsBackend
    from oflo_train.backends.rocm import RocmBackend
    from oflo_train.backends.xpu import XpuBackend

    mapping: dict[BackendType, type[DeviceBackend]] = {
        "cuda": CudaBackend,
        "rocm": RocmBackend,
        "xpu": XpuBackend,
        "mps": MpsBackend,
        "cpu": CpuBackend,
    }
    return mapping[backend_type]()


def detect_best_backend() -> DeviceBackend:
    """Detect the highest-priority usable hardware backend on this host."""
    for backend in _all_backend_instances():
        if backend.is_available() and backend.device_count() > 0:
            return backend
    from oflo_train.backends.cpu import CpuBackend

    return CpuBackend()


def detect_all_local_devices(*, include_cpu_when_gpu_present: bool = False) -> list[DeviceDescriptor]:
    """Enumerate all available local accelerator devices (falling back to CPU)."""
    accel_descriptors: list[DeviceDescriptor] = []
    for backend in _all_backend_instances():
        if backend.backend_type == "cpu":
            continue
        if backend.is_available():
            for idx in range(backend.device_count()):
                accel_descriptors.append(backend.get_device_descriptor(idx))
    if accel_descriptors and not include_cpu_when_gpu_present:
        return accel_descriptors
    from oflo_train.backends.cpu import CpuBackend

    cpu = CpuBackend()
    return accel_descriptors + [cpu.get_device_descriptor(0)]


def negotiate_pair_codecs(
    src: DeviceDescriptor,
    dst: DeviceDescriptor,
    *,
    compute_dtype: ComputeDtype = "bf16",
    goodput_mbps: float = 1000.0,
    link_class: LinkClass = "lan_ethernet",
) -> tuple[WireCodec, WireCodec, WireCodec]:
    """Select optimal `(fwd_codec, bwd_codec, coll_codec)` for a peer-to-peer link."""
    same_vendor = src.backend == dst.backend
    both_fp8 = src.supports_fp8 and dst.supports_fp8 and same_vendor

    raw_codec: WireCodec = (
        "bf16_raw"
        if compute_dtype == "bf16"
        else ("fp16_raw" if compute_dtype == "fp16" else "fp32_raw")
    )

    if goodput_mbps >= 1800.0 and link_class == "direct_ethernet":
        return (raw_codec, raw_codec, "fp8_zstd" if both_fp8 else "int8_zstd")

    if link_class in ("wifi", "mixed_lan") or goodput_mbps < 500.0:
        if both_fp8:
            return ("fp8_zstd", "fp8_e5m2_block", "fp8_zstd")
        return ("int8_zstd", "int8_zstd", "int8_zstd")

    if both_fp8:
        return ("fp8_e4m3_block", "fp8_e5m2_block", "fp8_zstd")

    return ("int8_block", "int8_block", "int8_zstd")


def negotiate_cluster_precision(
    devices: Sequence[DeviceDescriptor],
    *,
    prefer_qlora: bool = False,
    goodput_mbps: float = 1000.0,
    link_class: LinkClass = "lan_ethernet",
) -> PrecisionNegotiation:
    """Negotiate safe compute dtype, quantization, and wire codecs across heterogeneous nodes."""
    if not devices:
        raise ValueError("Cannot negotiate precision across an empty device list.")

    backends = {d.backend for d in devices}
    mixed_vendor = len(backends) > 1
    notes: list[str] = []

    all_bf16 = all(d.supports_bf16 for d in devices)
    all_fp8 = all(d.supports_fp8 for d in devices) and not mixed_vendor
    all_nf4 = all(d.supports_nf4 for d in devices)
    has_cpu = "cpu" in backends

    if all_bf16:
        compute_dtype: ComputeDtype = "bf16"
    elif not has_cpu:
        compute_dtype = "fp16"
        notes.append("Downgraded cluster compute_dtype to fp16 because at least one GPU lacks bf16.")
    else:
        compute_dtype = "fp32"
        notes.append("Selected fp32 compute_dtype for mixed/CPU cluster without universal bf16.")

    if prefer_qlora:
        if all_nf4:
            quantization_mode: QuantizationMode = "nf4"
        else:
            quantization_mode = "none"
            missing_nf4 = sorted({f"{d.backend}:{d.arch_tag}" for d in devices if not d.supports_nf4})
            notes.append(
                f"Disabled NF4 QLoRA (falling back to LoRA) because devices lack NF4 kernels: {missing_nf4}."
            )
    else:
        quantization_mode = "none"

    if mixed_vendor:
        notes.append(f"Mixed-vendor cluster detected ({sorted(backends)}); using portable wire codecs.")

    raw_codec: WireCodec = (
        "bf16_raw"
        if compute_dtype == "bf16"
        else ("fp16_raw" if compute_dtype == "fp16" else "fp32_raw")
    )

    if goodput_mbps >= 1800.0 and link_class == "direct_ethernet":
        fwd_codec: WireCodec = raw_codec
        bwd_codec: WireCodec = raw_codec
        coll_codec: WireCodec = "fp8_zstd" if all_fp8 else "int8_zstd"
    elif link_class in ("wifi", "mixed_lan") or goodput_mbps < 500.0:
        if all_fp8:
            fwd_codec = "fp8_zstd"
            bwd_codec = "fp8_e5m2_block"
            coll_codec = "fp8_zstd"
        else:
            fwd_codec = "int8_zstd"
            bwd_codec = "int8_zstd"
            coll_codec = "int8_zstd"
    elif all_fp8:
        fwd_codec = "fp8_e4m3_block"
        bwd_codec = "fp8_e5m2_block"
        coll_codec = "fp8_zstd"
    else:
        fwd_codec = "int8_block"
        bwd_codec = "int8_block"
        coll_codec = "int8_zstd"

    return PrecisionNegotiation(
        compute_dtype=compute_dtype,
        quantization_mode=quantization_mode,
        fwd_codec=fwd_codec,
        bwd_codec=bwd_codec,
        coll_codec=coll_codec,
        mixed_vendor=mixed_vendor,
        notes=tuple(notes),
    )


__all__ = [
    "BlockingProcess",
    "BackendProbeResult",
    "PrecisionNegotiation",
    "DeviceBackend",
    "get_backend",
    "detect_best_backend",
    "detect_all_local_devices",
    "negotiate_pair_codecs",
    "negotiate_cluster_precision",
]
