"""NVIDIA CUDA DeviceBackend with pynvml/nvidia-smi telemetry, PID reporting, and capability probes."""

from __future__ import annotations

import os
import platform
import subprocess
from typing import Any

import torch

from oflo_train.backends.base import BackendProbeResult, BlockingProcess, DeviceBackend
from oflo_train.schemas import BackendType, DeviceDescriptor, DeviceTelemetry

try:
    import pynvml as _pynvml
except ImportError:  # pragma: no cover - optional when nvidia-smi fallback is active
    _pynvml = None


def _parse_optional_float(val: str) -> float | None:
    s = val.strip()
    if not s or s.upper() in ("[N/A]", "N/A", "NONE", "[NOT SUPPORTED]"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_optional_int(val: str) -> int | None:
    f = _parse_optional_float(val)
    return int(round(f)) if f is not None else None


def compute_cuda_arch_flags(major: int, minor: int) -> tuple[str, bool, bool, bool]:
    """Return `(arch_tag, supports_bf16, supports_fp8, supports_nf4_arch)` for CUDA SM version."""
    arch_tag = f"sm_{major}{minor}"
    supports_bf16 = major >= 8
    supports_fp8 = major > 8 or (major == 8 and minor >= 9)  # Ada sm_89, Hopper sm_90, Blackwell sm_120
    supports_nf4_arch = major > 7 or (major == 7 and minor >= 5)  # Turing sm_75+
    return arch_tag, supports_bf16, supports_fp8, supports_nf4_arch


def recommend_cuda_mem_ceiling(total_mb: int) -> float:
    """Return safe discrete VRAM ceiling within [0.82, 0.91] scaled by GPU capacity."""
    if total_mb <= 8192:
        return 0.85
    if total_mb <= 16800:
        return 0.88
    return 0.90


class CudaBackend(DeviceBackend):
    """NVIDIA CUDA backend supporting sm_75 through sm_120+ with NVML & nvidia-smi fallback."""

    backend_type: BackendType = "cuda"

    def __init__(self) -> None:
        self._nvml_ready = False

    def _ensure_nvml(self) -> Any | None:
        if _pynvml is None:
            return None
        if not self._nvml_ready:
            try:
                _pynvml.nvmlInit()
                self._nvml_ready = True
            except Exception:
                return None
        return _pynvml

    def is_available(self) -> bool:
        return bool(torch.cuda.is_available() and getattr(torch.version, "hip", None) is None)

    def device_count(self) -> int:
        if not self.is_available():
            return 0
        return int(torch.cuda.device_count())

    def torch_device(self, device_index: int = 0) -> torch.device:
        return torch.device("cuda", device_index)

    def _query_nvidia_smi_gpu(self, device_index: int) -> dict[str, Any] | None:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    f"--id={device_index}",
                    "--query-gpu=uuid,name,memory.total,memory.free,memory.used,utilization.gpu,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 8:
            return None
        return {
            "uuid": parts[0],
            "name": parts[1],
            "mem_total_mb": _parse_optional_int(parts[2]),
            "mem_free_mb": _parse_optional_int(parts[3]),
            "mem_used_mb": _parse_optional_int(parts[4]),
            "utilization_pct": _parse_optional_float(parts[5]),
            "temp_c": _parse_optional_float(parts[6]),
            "power_w": _parse_optional_float(parts[7]),
        }

    def _query_nvml_gpu(self, device_index: int) -> dict[str, Any] | None:
        nvml = self._ensure_nvml()
        if nvml is None:
            return None
        try:
            handle = nvml.nvmlDeviceGetHandleByIndex(device_index)
            uuid_raw = nvml.nvmlDeviceGetUUID(handle)
            uuid = uuid_raw.decode("utf-8") if isinstance(uuid_raw, bytes) else str(uuid_raw)
            name_raw = nvml.nvmlDeviceGetName(handle)
            name = name_raw.decode("utf-8") if isinstance(name_raw, bytes) else str(name_raw)
            mem = nvml.nvmlDeviceGetMemoryInfo(handle)
            util = nvml.nvmlDeviceGetUtilizationRates(handle)
            temp_c: float | None = None
            power_w: float | None = None
            try:
                temp_c = float(nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU))
            except Exception:
                pass
            try:
                power_w = float(nvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0
            except Exception:
                pass
            return {
                "uuid": uuid,
                "name": name,
                "mem_total_mb": int(mem.total // (1024 * 1024)),
                "mem_free_mb": int(mem.free // (1024 * 1024)),
                "mem_used_mb": int(mem.used // (1024 * 1024)),
                "utilization_pct": float(util.gpu),
                "temp_c": temp_c,
                "power_w": power_w,
            }
        except Exception:
            return None

    def memory_stats_mb(self, device_index: int = 0) -> tuple[int, int, int]:
        info = self._query_nvml_gpu(device_index) or self._query_nvidia_smi_gpu(device_index)
        if info and info.get("mem_total_mb"):
            total = int(info["mem_total_mb"])
            free = int(info["mem_free_mb"] or 0)
            used = int(info["mem_used_mb"] if info.get("mem_used_mb") is not None else max(0, total - free))
            return used, min(free, total), total

        free_b, total_b = torch.cuda.mem_get_info(device_index)
        total = max(1, int(total_b // (1024 * 1024)))
        free = min(total, int(free_b // (1024 * 1024)))
        used = max(0, total - free)
        return used, free, total

    def mem_ceiling_ratio(self, device_index: int = 0) -> float:
        _, _, total_mb = self.memory_stats_mb(device_index)
        return recommend_cuda_mem_ceiling(total_mb)

    def _probe_linear4bit_available(self, device_index: int, run_kernel: bool = False) -> bool:
        try:
            import bitsandbytes as bnb
        except Exception:
            return False
        if not run_kernel:
            return hasattr(bnb, "nn") and hasattr(bnb.nn, "Linear4bit")
        try:
            major, _ = torch.cuda.get_device_capability(device_index)
            dtype = torch.bfloat16 if (major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
            dev = self.torch_device(device_index)
            layer = bnb.nn.Linear4bit(
                64,
                64,
                bias=False,
                compute_dtype=dtype,
                quant_type="nf4",
            ).to(dev)
            x = torch.randn(2, 64, device=dev, dtype=dtype)
            with torch.no_grad():
                out = layer(x)
            ok = bool(torch.isfinite(out).all().item())
            del layer, x, out
            torch.cuda.empty_cache()
            return ok
        except Exception:
            return False

    def get_device_descriptor(self, device_index: int = 0) -> DeviceDescriptor:
        if not self.is_available():
            raise RuntimeError("CUDA backend is not available.")
        props = torch.cuda.get_device_properties(device_index)
        major, minor = int(props.major), int(props.minor)
        arch_tag, bf16_arch, fp8_arch, nf4_arch = compute_cuda_arch_flags(major, minor)
        info = self._query_nvml_gpu(device_index) or self._query_nvidia_smi_gpu(device_index) or {}
        _, free_mb, total_mb = self.memory_stats_mb(device_index)
        uuid = info.get("uuid") or f"cuda-{device_index}-{props.name}"
        name = info.get("name") or str(props.name)

        supports_bf16 = bool(bf16_arch and torch.cuda.is_bf16_supported())
        supports_fp8 = bool(
            fp8_arch and hasattr(torch, "float8_e4m3fn") and hasattr(torch, "float8_e5m2")
        )
        supports_nf4 = bool(nf4_arch and self._probe_linear4bit_available(device_index, run_kernel=False))

        return DeviceDescriptor(
            device_index=device_index,
            backend="cuda",
            device_name=name,
            device_uuid=str(uuid),
            arch_tag=arch_tag,
            mem_total_mb=total_mb,
            mem_free_mb=free_mb,
            supports_bf16=supports_bf16,
            supports_fp8=supports_fp8,
            supports_nf4=supports_nf4,
            mem_ceiling_ratio=recommend_cuda_mem_ceiling(total_mb),
        )

    def get_device_telemetry(self, device_index: int = 0) -> DeviceTelemetry:
        info = self._query_nvml_gpu(device_index) or self._query_nvidia_smi_gpu(device_index) or {}
        used_mb, _, total_mb = self.memory_stats_mb(device_index)
        name = info.get("name") or (
            torch.cuda.get_device_name(device_index) if self.is_available() else f"cuda:{device_index}"
        )
        util = float(info.get("utilization_pct") or 0.0)
        util = max(0.0, min(100.0, util))
        mem_pct = max(0.0, min(100.0, (used_mb / max(1, total_mb)) * 100.0))
        return DeviceTelemetry(
            device_index=device_index,
            backend="cuda",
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
        seen_pids: set[int] = set()

        nvml = self._ensure_nvml()
        if nvml is not None:
            try:
                handle = nvml.nvmlDeviceGetHandleByIndex(device_index)
                procs = list(nvml.nvmlDeviceGetComputeRunningProcesses(handle))
                for p in procs:
                    pid = int(p.pid)
                    if pid == my_pid or pid in seen_pids:
                        continue
                    seen_pids.add(pid)
                    mem_mb: int | None = None
                    if getattr(p, "usedGpuMemory", None) not in (None, 0):
                        # NVML returns 0xFFFFFFFFFFFFFFFF when unavailable on WDDM.
                        raw_mem = int(p.usedGpuMemory)
                        if raw_mem < (1 << 60):
                            mem_mb = raw_mem // (1024 * 1024)
                    proc_name = f"pid-{pid}"
                    try:
                        raw_name = nvml.nvmlSystemGetProcessName(pid)
                        proc_name = (
                            raw_name.decode("utf-8", errors="replace")
                            if isinstance(raw_name, bytes)
                            else str(raw_name)
                        )
                    except Exception:
                        pass
                    results.append(BlockingProcess(pid=pid, name=proc_name, mem_mb=mem_mb))
                return results
            except Exception:
                pass

        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    f"--id={device_index}",
                    "--query-compute-apps=pid,process_name,used_gpu_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) < 2:
                        continue
                    pid_val = _parse_optional_int(parts[0])
                    if pid_val is None or pid_val == my_pid or pid_val in seen_pids:
                        continue
                    seen_pids.add(pid_val)
                    mem_val = _parse_optional_int(parts[2]) if len(parts) > 2 else None
                    results.append(BlockingProcess(pid=pid_val, name=parts[1], mem_mb=mem_val))
        except (OSError, subprocess.SubprocessError):
            pass

        return results

    def configure_allocator(self, device_index: int = 0) -> dict[str, bool]:
        # CUDA expandable_segments uses cuMem* VMM APIs supported on Linux; Windows WDDM ignores it.
        is_linux = platform.system().lower() == "linux"
        current_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
        expandable_active = "expandable_segments:true" in current_conf.lower()
        if is_linux and not expandable_active:
            new_conf = (
                f"{current_conf},expandable_segments:True"
                if current_conf
                else "expandable_segments:True"
            )
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = new_conf
            expandable_active = True
        return {
            "expandable_segments": expandable_active,
            "sdpa_flash": bool(
                hasattr(torch.backends.cuda, "flash_sdp_enabled")
                and torch.backends.cuda.flash_sdp_enabled()
            ),
        }

    def probe_device(self, device_index: int = 0) -> BackendProbeResult:
        if not self.is_available():
            return BackendProbeResult(
                ok=False,
                backend="cuda",
                device_index=device_index,
                supports_bf16=False,
                supports_fp8=False,
                supports_nf4=False,
                error="CUDA runtime is not available.",
            )
        try:
            dev = self.torch_device(device_index)
            major, minor = torch.cuda.get_device_capability(device_index)
            arch_tag, bf16_arch, fp8_arch, nf4_arch = compute_cuda_arch_flags(major, minor)
            alloc_features = self.configure_allocator(device_index)

            # 1. Core compute kernel probe.
            a = torch.randn(64, 64, device=dev, dtype=torch.float16)
            b = torch.randn(64, 64, device=dev, dtype=torch.float16)
            c = a @ b
            torch.cuda.synchronize(device_index)
            if not bool(torch.isfinite(c).all().item()):
                raise RuntimeError("CUDA FP16 matmul probe produced non-finite output.")

            # 2. BF16 live probe.
            supports_bf16 = False
            if bf16_arch and torch.cuda.is_bf16_supported():
                ab = torch.randn(32, 32, device=dev, dtype=torch.bfloat16)
                cb = ab @ ab
                torch.cuda.synchronize(device_index)
                supports_bf16 = bool(torch.isfinite(cb).all().item())

            # 3. FP8 live probe (sm_89 / sm_90 / sm_120).
            supports_fp8 = False
            if fp8_arch and hasattr(torch, "float8_e4m3fn") and hasattr(torch, "float8_e5m2"):
                xf = torch.randn(64, device=dev, dtype=torch.float32)
                e4 = xf.to(torch.float8_e4m3fn).to(torch.float32)
                e5 = xf.to(torch.float8_e5m2).to(torch.float32)
                torch.cuda.synchronize(device_index)
                supports_fp8 = bool(
                    torch.isfinite(e4).all().item() and torch.isfinite(e5).all().item()
                )

            # 4. Linear4bit NF4 live probe.
            supports_nf4 = bool(
                nf4_arch and self._probe_linear4bit_available(device_index, run_kernel=True)
            )
            alloc_features["linear4bit"] = supports_nf4
            alloc_features["fp8"] = supports_fp8

            self.empty_cache(device_index)
            return BackendProbeResult(
                ok=True,
                backend="cuda",
                device_index=device_index,
                supports_bf16=supports_bf16,
                supports_fp8=supports_fp8,
                supports_nf4=supports_nf4,
                allocator_features=alloc_features,
                details={"arch_tag": arch_tag, "nvml_active": self._ensure_nvml() is not None},
            )
        except Exception as exc:
            return BackendProbeResult(
                ok=False,
                backend="cuda",
                device_index=device_index,
                supports_bf16=False,
                supports_fp8=False,
                supports_nf4=False,
                error=f"CUDA probe failed on cuda:{device_index}: {exc}",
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


__all__ = ["CudaBackend", "compute_cuda_arch_flags", "recommend_cuda_mem_ceiling"]
