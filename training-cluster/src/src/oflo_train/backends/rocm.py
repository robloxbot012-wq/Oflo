"""AMD ROCm DeviceBackend with amdsmi / rocm-smi telemetry and PID reporting."""

from __future__ import annotations

import json
import os
import subprocess
from typing import Any

import torch

from oflo_train.backends.base import BackendProbeResult, BlockingProcess, DeviceBackend
from oflo_train.schemas import BackendType, DeviceDescriptor, DeviceTelemetry

try:
    import amdsmi as _amdsmi
except ImportError:  # pragma: no cover - optional on non-ROCm hosts
    _amdsmi = None


class RocmBackend(DeviceBackend):
    """AMD ROCm backend (RDNA 2/3/4 and CDNA) via HIP-enabled PyTorch + amdsmi/rocm-smi."""

    backend_type: BackendType = "rocm"

    def is_available(self) -> bool:
        return bool(torch.cuda.is_available() and getattr(torch.version, "hip", None) is not None)

    def device_count(self) -> int:
        if not self.is_available():
            return 0
        return int(torch.cuda.device_count())

    def torch_device(self, device_index: int = 0) -> torch.device:
        # PyTorch ROCm exposes HIP devices under the "cuda" device namespace.
        return torch.device("cuda", device_index)

    def _query_amdsmi(self, device_index: int) -> dict[str, Any] | None:
        if _amdsmi is None:
            return None
        try:
            _amdsmi.amdsmi_init()
            handles = _amdsmi.amdsmi_get_processor_handles()
            if device_index >= len(handles):
                return None
            handle = handles[device_index]
            asic = _amdsmi.amdsmi_get_gpu_asic_info(handle)
            vram_total = _amdsmi.amdsmi_get_gpu_memory_total(handle, _amdsmi.AmdSmiMemoryType.VRAM)
            vram_used = _amdsmi.amdsmi_get_gpu_memory_usage(handle, _amdsmi.AmdSmiMemoryType.VRAM)
            activity = _amdsmi.amdsmi_get_gpu_activity(handle)
            total_mb = max(1, int(vram_total // (1024 * 1024)))
            used_mb = min(total_mb, int(vram_used // (1024 * 1024)))
            return {
                "name": str(asic.get("market_name", f"AMD ROCm GPU {device_index}")),
                "uuid": str(asic.get("asic_serial", f"rocm-{device_index}")),
                "mem_total_mb": total_mb,
                "mem_used_mb": used_mb,
                "mem_free_mb": max(0, total_mb - used_mb),
                "utilization_pct": float(activity.get("gfx_activity", 0.0)),
                "temp_c": None,
                "power_w": None,
            }
        except Exception:
            return None

    def _query_rocm_smi(self, device_index: int) -> dict[str, Any] | None:
        try:
            proc = subprocess.run(
                ["rocm-smi", "-d", str(device_index), "--showmeminfo", "vram", "--showuse", "--showtemp", "--json"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return None
            data = json.loads(proc.stdout)
            card = next(iter(data.values()), {})
            total_b = int(card.get("VRAM Total Memory (B)", 0))
            used_b = int(card.get("VRAM Total Used Memory (B)", 0))
            total_mb = max(1, total_b // (1024 * 1024)) if total_b > 0 else 0
            used_mb = min(total_mb, used_b // (1024 * 1024)) if total_mb > 0 else 0
            util_str = str(card.get("GPU use (%)", "0")).strip().rstrip("%")
            temp_val: float | None = None
            for k, v in card.items():
                if "temperature" in k.lower():
                    try:
                        temp_val = float(v)
                        break
                    except (TypeError, ValueError):
                        pass
            return {
                "mem_total_mb": total_mb or None,
                "mem_used_mb": used_mb if total_mb else None,
                "mem_free_mb": max(0, total_mb - used_mb) if total_mb else None,
                "utilization_pct": float(util_str) if util_str else 0.0,
                "temp_c": temp_val,
                "power_w": None,
            }
        except Exception:
            return None

    def memory_stats_mb(self, device_index: int = 0) -> tuple[int, int, int]:
        info = self._query_amdsmi(device_index) or self._query_rocm_smi(device_index)
        if info and info.get("mem_total_mb"):
            total = int(info["mem_total_mb"])
            used = int(info["mem_used_mb"] or 0)
            free = int(info["mem_free_mb"] if info.get("mem_free_mb") is not None else max(0, total - used))
            return used, min(free, total), total
        free_b, total_b = torch.cuda.mem_get_info(device_index)
        total = max(1, int(total_b // (1024 * 1024)))
        free = min(total, int(free_b // (1024 * 1024)))
        return max(0, total - free), free, total

    def mem_ceiling_ratio(self, device_index: int = 0) -> float:
        return 0.86

    def get_device_descriptor(self, device_index: int = 0) -> DeviceDescriptor:
        if not self.is_available():
            raise RuntimeError("ROCm backend is not available.")
        props = torch.cuda.get_device_properties(device_index)
        gcn_arch = str(getattr(props, "gcnArchName", "gfx_unknown")).split(":")[0]
        _, free_mb, total_mb = self.memory_stats_mb(device_index)
        info = self._query_amdsmi(device_index) or {}
        supports_fp8 = gcn_arch.startswith(("gfx94", "gfx95", "gfx12")) and hasattr(
            torch, "float8_e4m3fn"
        )
        try:
            import bitsandbytes as bnb  # noqa: F401

            has_bnb = True
        except Exception:
            has_bnb = False

        return DeviceDescriptor(
            device_index=device_index,
            backend="rocm",
            device_name=str(info.get("name") or props.name),
            device_uuid=str(info.get("uuid") or f"rocm-{device_index}-{gcn_arch}"),
            arch_tag=gcn_arch,
            mem_total_mb=total_mb,
            mem_free_mb=free_mb,
            supports_bf16=bool(torch.cuda.is_bf16_supported()),
            supports_fp8=supports_fp8,
            supports_nf4=has_bnb,
            mem_ceiling_ratio=self.mem_ceiling_ratio(device_index),
        )

    def get_device_telemetry(self, device_index: int = 0) -> DeviceTelemetry:
        info = self._query_amdsmi(device_index) or self._query_rocm_smi(device_index) or {}
        used_mb, _, total_mb = self.memory_stats_mb(device_index)
        name = info.get("name") or (
            torch.cuda.get_device_name(device_index) if self.is_available() else f"rocm:{device_index}"
        )
        util = max(0.0, min(100.0, float(info.get("utilization_pct") or 0.0)))
        mem_pct = max(0.0, min(100.0, (used_mb / max(1, total_mb)) * 100.0))
        return DeviceTelemetry(
            device_index=device_index,
            backend="rocm",
            device_name=str(name),
            utilization_pct=util,
            mem_used_mb=used_mb,
            mem_total_mb=total_mb,
            mem_pct=mem_pct,
            temp_c=info.get("temp_c"),
            power_w=info.get("power_w"),
        )

    def get_blocking_processes(self, device_index: int = 0) -> list[BlockingProcess]:
        my_pid = os.getpid()
        results: list[BlockingProcess] = []
        try:
            proc = subprocess.run(
                ["rocm-smi", "--showpids"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    tokens = line.split()
                    if len(tokens) >= 2 and tokens[0].isdigit():
                        pid = int(tokens[0])
                        if pid != my_pid:
                            results.append(BlockingProcess(pid=pid, name=tokens[1], mem_mb=None))
        except (OSError, subprocess.SubprocessError):
            pass
        return results

    def configure_allocator(self, device_index: int = 0) -> dict[str, bool]:
        current = os.environ.get("PYTORCH_HIP_ALLOC_CONF", "")
        if "expandable_segments:true" not in current.lower():
            os.environ["PYTORCH_HIP_ALLOC_CONF"] = (
                f"{current},expandable_segments:True" if current else "expandable_segments:True"
            )
        return {"expandable_segments": True}

    def probe_device(self, device_index: int = 0) -> BackendProbeResult:
        if not self.is_available():
            return BackendProbeResult(
                ok=False,
                backend="rocm",
                device_index=device_index,
                supports_bf16=False,
                supports_fp8=False,
                supports_nf4=False,
                error="ROCm backend is not available.",
            )
        try:
            dev = self.torch_device(device_index)
            alloc = self.configure_allocator(device_index)
            x = torch.randn(32, 32, device=dev, dtype=torch.float16)
            y = x @ x
            torch.cuda.synchronize(device_index)
            if not bool(torch.isfinite(y).all().item()):
                raise RuntimeError("ROCm matmul probe produced non-finite output.")
            desc = self.get_device_descriptor(device_index)
            self.empty_cache(device_index)
            return BackendProbeResult(
                ok=True,
                backend="rocm",
                device_index=device_index,
                supports_bf16=desc.supports_bf16,
                supports_fp8=desc.supports_fp8,
                supports_nf4=desc.supports_nf4,
                allocator_features=alloc,
                details={"arch_tag": desc.arch_tag},
            )
        except Exception as exc:
            return BackendProbeResult(
                ok=False,
                backend="rocm",
                device_index=device_index,
                supports_bf16=False,
                supports_fp8=False,
                supports_nf4=False,
                error=f"ROCm probe failed: {exc}",
            )

    def empty_cache(self, device_index: int = 0) -> None:
        if self.is_available():
            with torch.cuda.device(device_index):
                torch.cuda.empty_cache()

    def synchronize(self, device_index: int = 0) -> None:
        if self.is_available():
            torch.cuda.synchronize(device_index)

    def create_comm_stream(self, device_index: int = 0) -> torch.cuda.Stream | None:
        if not self.is_available():
            return None
        return torch.cuda.Stream(device=self.torch_device(device_index))


__all__ = ["RocmBackend"]
