"""Universal CPU DeviceBackend via psutil telemetry."""

from __future__ import annotations

import platform

import psutil
import torch

from oflo_train.backends.base import BackendProbeResult, BlockingProcess, DeviceBackend
from oflo_train.schemas import BackendType, DeviceDescriptor, DeviceTelemetry


class CpuBackend(DeviceBackend):
    """Cross-platform CPU fallback and CI backend."""

    backend_type: BackendType = "cpu"

    def is_available(self) -> bool:
        return True

    def device_count(self) -> int:
        return 1

    def torch_device(self, device_index: int = 0) -> torch.device:
        return torch.device("cpu")

    def memory_stats_mb(self, device_index: int = 0) -> tuple[int, int, int]:
        vm = psutil.virtual_memory()
        total_mb = max(1, int(vm.total // (1024 * 1024)))
        free_mb = min(total_mb, int(vm.available // (1024 * 1024)))
        used_mb = max(0, total_mb - free_mb)
        return used_mb, free_mb, total_mb

    def mem_ceiling_ratio(self, device_index: int = 0) -> float:
        return 0.75

    def _supports_cpu_bf16(self) -> bool:
        try:
            x = torch.randn(16, 16, dtype=torch.bfloat16)
            y = x @ x
            return bool(torch.isfinite(y).all().item())
        except Exception:
            return False

    def get_device_descriptor(self, device_index: int = 0) -> DeviceDescriptor:
        _, free_mb, total_mb = self.memory_stats_mb(0)
        arch = platform.machine().lower() or "unknown"
        cpu_name = platform.processor() or f"CPU ({arch}, {psutil.cpu_count(logical=True)}T)"
        return DeviceDescriptor(
            device_index=0,
            backend="cpu",
            device_name=cpu_name,
            device_uuid=f"cpu-0-{platform.node()}",
            arch_tag=f"cpu_{arch}",
            mem_total_mb=total_mb,
            mem_free_mb=free_mb,
            supports_bf16=self._supports_cpu_bf16(),
            supports_fp8=False,
            supports_nf4=False,
            mem_ceiling_ratio=self.mem_ceiling_ratio(0),
        )

    def get_device_telemetry(self, device_index: int = 0) -> DeviceTelemetry:
        used_mb, _, total_mb = self.memory_stats_mb(0)
        util = max(0.0, min(100.0, float(psutil.cpu_percent(interval=None))))
        mem_pct = max(0.0, min(100.0, (used_mb / max(1, total_mb)) * 100.0))
        return DeviceTelemetry(
            device_index=0,
            backend="cpu",
            device_name=platform.processor() or "CPU",
            utilization_pct=util,
            mem_used_mb=used_mb,
            mem_total_mb=total_mb,
            mem_pct=mem_pct,
            temp_c=None,
            power_w=None,
        )

    def get_blocking_processes(self, device_index: int = 0) -> list[BlockingProcess]:
        return []

    def configure_allocator(self, device_index: int = 0) -> dict[str, bool]:
        return {"expandable_segments": False}

    def probe_device(self, device_index: int = 0) -> BackendProbeResult:
        try:
            x = torch.randn(32, 32, dtype=torch.float32)
            y = x @ x
            if not bool(torch.isfinite(y).all().item()):
                raise RuntimeError("CPU FP32 matmul probe produced non-finite output.")
            bf16_ok = self._supports_cpu_bf16()
            return BackendProbeResult(
                ok=True,
                backend="cpu",
                device_index=0,
                supports_bf16=bf16_ok,
                supports_fp8=False,
                supports_nf4=False,
                allocator_features=self.configure_allocator(0),
            )
        except Exception as exc:
            return BackendProbeResult(
                ok=False,
                backend="cpu",
                device_index=0,
                supports_bf16=False,
                supports_fp8=False,
                supports_nf4=False,
                error=f"CPU probe failed: {exc}",
            )

    def empty_cache(self, device_index: int = 0) -> None:
        return None

    def synchronize(self, device_index: int = 0) -> None:
        return None


__all__ = ["CpuBackend"]
