"""Apple Silicon MPS DeviceBackend enforcing 70-78% unified memory ceiling."""

from __future__ import annotations

import platform

import psutil
import torch

from oflo_train.backends.base import BackendProbeResult, BlockingProcess, DeviceBackend
from oflo_train.schemas import BackendType, DeviceDescriptor, DeviceTelemetry

APPLE_MPS_MIN_CEILING = 0.70
APPLE_MPS_DEFAULT_CEILING = 0.75
APPLE_MPS_MAX_CEILING = 0.78


class MpsBackend(DeviceBackend):
    """Apple Silicon Metal Performance Shaders backend (M1-M4 unified memory)."""

    backend_type: BackendType = "mps"

    def __init__(self, mem_ceiling: float = APPLE_MPS_DEFAULT_CEILING) -> None:
        if not (APPLE_MPS_MIN_CEILING <= mem_ceiling <= APPLE_MPS_MAX_CEILING):
            raise ValueError(
                f"Apple MPS unified memory ceiling must be within [{APPLE_MPS_MIN_CEILING}, "
                f"{APPLE_MPS_MAX_CEILING}], got {mem_ceiling}."
            )
        self._mem_ceiling = mem_ceiling

    def is_available(self) -> bool:
        return bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())

    def device_count(self) -> int:
        return 1 if self.is_available() else 0

    def torch_device(self, device_index: int = 0) -> torch.device:
        return torch.device("mps")

    def memory_stats_mb(self, device_index: int = 0) -> tuple[int, int, int]:
        vm = psutil.virtual_memory()
        total_mb = max(1, int(vm.total // (1024 * 1024)))
        if self.is_available() and hasattr(torch, "mps") and hasattr(torch.mps, "recommended_max_memory"):
            try:
                rec_mb = int(torch.mps.recommended_max_memory() // (1024 * 1024))
                if rec_mb > 0:
                    total_mb = min(total_mb, rec_mb)
            except Exception:
                pass
        free_mb = min(total_mb, int(vm.available // (1024 * 1024)))
        used_mb = max(0, total_mb - free_mb)
        return used_mb, free_mb, total_mb

    def mem_ceiling_ratio(self, device_index: int = 0) -> float:
        return self._mem_ceiling

    def _supports_mps_bf16(self) -> bool:
        if not self.is_available():
            return False
        try:
            x = torch.randn(16, 16, device="mps", dtype=torch.bfloat16)
            y = x @ x
            torch.mps.synchronize()
            return bool(torch.isfinite(y).all().item())
        except Exception:
            return False

    def get_device_descriptor(self, device_index: int = 0) -> DeviceDescriptor:
        if not self.is_available():
            raise RuntimeError("Apple MPS backend is not available.")
        _, free_mb, total_mb = self.memory_stats_mb(device_index)
        chip = platform.processor() or platform.machine() or "apple_silicon"
        return DeviceDescriptor(
            device_index=0,
            backend="mps",
            device_name=f"Apple Silicon MPS ({chip})",
            device_uuid=f"mps-0-{platform.node()}",
            arch_tag=f"mps_{platform.machine().lower()}",
            mem_total_mb=total_mb,
            mem_free_mb=free_mb,
            supports_bf16=self._supports_mps_bf16(),
            supports_fp8=False,
            supports_nf4=False,
            mem_ceiling_ratio=self._mem_ceiling,
        )

    def get_device_telemetry(self, device_index: int = 0) -> DeviceTelemetry:
        used_mb, _, total_mb = self.memory_stats_mb(device_index)
        mem_pct = max(0.0, min(100.0, (used_mb / max(1, total_mb)) * 100.0))
        return DeviceTelemetry(
            device_index=0,
            backend="mps",
            device_name="Apple Silicon MPS",
            utilization_pct=0.0,
            mem_used_mb=used_mb,
            mem_total_mb=total_mb,
            mem_pct=mem_pct,
            temp_c=None,
            power_w=None,
        )

    def get_blocking_processes(self, device_index: int = 0) -> list[BlockingProcess]:
        return []

    def configure_allocator(self, device_index: int = 0) -> dict[str, bool]:
        return {"unified_memory_ceiling": True, "expandable_segments": False}

    def probe_device(self, device_index: int = 0) -> BackendProbeResult:
        if not self.is_available():
            return BackendProbeResult(
                ok=False,
                backend="mps",
                device_index=0,
                supports_bf16=False,
                supports_fp8=False,
                supports_nf4=False,
                error="Apple MPS backend is not available.",
            )
        try:
            x = torch.randn(32, 32, device="mps", dtype=torch.float16)
            y = x @ x
            self.synchronize(0)
            if not bool(torch.isfinite(y).all().item()):
                raise RuntimeError("MPS FP16 matmul probe produced non-finite output.")
            bf16_ok = self._supports_mps_bf16()
            self.empty_cache(0)
            return BackendProbeResult(
                ok=True,
                backend="mps",
                device_index=0,
                supports_bf16=bf16_ok,
                supports_fp8=False,
                supports_nf4=False,
                allocator_features=self.configure_allocator(0),
                details={"mem_ceiling_ratio": self._mem_ceiling},
            )
        except Exception as exc:
            return BackendProbeResult(
                ok=False,
                backend="mps",
                device_index=0,
                supports_bf16=False,
                supports_fp8=False,
                supports_nf4=False,
                error=f"Apple MPS probe failed: {exc}",
            )

    def empty_cache(self, device_index: int = 0) -> None:
        if self.is_available() and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()

    def synchronize(self, device_index: int = 0) -> None:
        if self.is_available() and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()


__all__ = [
    "APPLE_MPS_MIN_CEILING",
    "APPLE_MPS_DEFAULT_CEILING",
    "APPLE_MPS_MAX_CEILING",
    "MpsBackend",
]
