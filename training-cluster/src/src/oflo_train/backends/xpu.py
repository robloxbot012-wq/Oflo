"""Intel XPU DeviceBackend via torch.xpu and Linux DRM sysfs fallback."""

from __future__ import annotations

from pathlib import Path

import torch

from oflo_train.backends.base import BackendProbeResult, BlockingProcess, DeviceBackend
from oflo_train.schemas import BackendType, DeviceDescriptor, DeviceTelemetry


class XpuBackend(DeviceBackend):
    """Intel Arc / Data Center GPU backend via PyTorch `torch.xpu`."""

    backend_type: BackendType = "xpu"

    def is_available(self) -> bool:
        return bool(hasattr(torch, "xpu") and torch.xpu.is_available())

    def device_count(self) -> int:
        if not self.is_available():
            return 0
        return int(torch.xpu.device_count())

    def torch_device(self, device_index: int = 0) -> torch.device:
        return torch.device("xpu", device_index)

    def memory_stats_mb(self, device_index: int = 0) -> tuple[int, int, int]:
        if not self.is_available():
            return 0, 0, 1
        props = torch.xpu.get_device_properties(device_index)
        total = max(1, int(props.total_memory // (1024 * 1024)))
        used = int(torch.xpu.memory_allocated(device_index) // (1024 * 1024))
        free = max(0, total - used)
        return used, free, total

    def mem_ceiling_ratio(self, device_index: int = 0) -> float:
        return 0.85

    def _read_sysfs_temp(self, device_index: int) -> float | None:
        hwmon_root = Path(f"/sys/class/drm/card{device_index}/device/hwmon")
        if not hwmon_root.exists():
            return None
        for temp_file in hwmon_root.glob("hwmon*/temp1_input"):
            try:
                return float(temp_file.read_text(encoding="utf-8").strip()) / 1000.0
            except (OSError, ValueError):
                continue
        return None

    def get_device_descriptor(self, device_index: int = 0) -> DeviceDescriptor:
        if not self.is_available():
            raise RuntimeError("Intel XPU backend is not available.")
        props = torch.xpu.get_device_properties(device_index)
        _, free_mb, total_mb = self.memory_stats_mb(device_index)
        return DeviceDescriptor(
            device_index=device_index,
            backend="xpu",
            device_name=str(getattr(props, "name", f"Intel XPU {device_index}")),
            device_uuid=f"xpu-{device_index}-{getattr(props, 'name', 'intel')}",
            arch_tag="xpu",
            mem_total_mb=total_mb,
            mem_free_mb=free_mb,
            supports_bf16=True,
            supports_fp8=False,
            supports_nf4=False,
            mem_ceiling_ratio=self.mem_ceiling_ratio(device_index),
        )

    def get_device_telemetry(self, device_index: int = 0) -> DeviceTelemetry:
        used_mb, _, total_mb = self.memory_stats_mb(device_index)
        props = torch.xpu.get_device_properties(device_index) if self.is_available() else None
        name = str(getattr(props, "name", f"Intel XPU {device_index}"))
        mem_pct = max(0.0, min(100.0, (used_mb / max(1, total_mb)) * 100.0))
        return DeviceTelemetry(
            device_index=device_index,
            backend="xpu",
            device_name=name,
            utilization_pct=0.0,
            mem_used_mb=used_mb,
            mem_total_mb=total_mb,
            mem_pct=mem_pct,
            temp_c=self._read_sysfs_temp(device_index),
            power_w=None,
        )

    def get_blocking_processes(self, device_index: int = 0) -> list[BlockingProcess]:
        return []

    def configure_allocator(self, device_index: int = 0) -> dict[str, bool]:
        return {"expandable_segments": False}

    def probe_device(self, device_index: int = 0) -> BackendProbeResult:
        if not self.is_available():
            return BackendProbeResult(
                ok=False,
                backend="xpu",
                device_index=device_index,
                supports_bf16=False,
                supports_fp8=False,
                supports_nf4=False,
                error="Intel XPU backend is not available.",
            )
        try:
            dev = self.torch_device(device_index)
            x = torch.randn(32, 32, device=dev, dtype=torch.bfloat16)
            y = x @ x
            self.synchronize(device_index)
            bf16_ok = bool(torch.isfinite(y).all().item())
            self.empty_cache(device_index)
            return BackendProbeResult(
                ok=True,
                backend="xpu",
                device_index=device_index,
                supports_bf16=bf16_ok,
                supports_fp8=False,
                supports_nf4=False,
                allocator_features=self.configure_allocator(device_index),
            )
        except Exception as exc:
            return BackendProbeResult(
                ok=False,
                backend="xpu",
                device_index=device_index,
                supports_bf16=False,
                supports_fp8=False,
                supports_nf4=False,
                error=f"Intel XPU probe failed: {exc}",
            )

    def empty_cache(self, device_index: int = 0) -> None:
        if self.is_available() and hasattr(torch.xpu, "empty_cache"):
            torch.xpu.empty_cache()

    def synchronize(self, device_index: int = 0) -> None:
        if self.is_available() and hasattr(torch.xpu, "synchronize"):
            torch.xpu.synchronize(device_index)


__all__ = ["XpuBackend"]
