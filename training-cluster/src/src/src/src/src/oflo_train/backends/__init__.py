"""Hardware-agnostic DeviceBackend implementations."""

from oflo_train.backends.base import (
    BackendProbeResult,
    BlockingProcess,
    DeviceBackend,
    PrecisionNegotiation,
    detect_all_local_devices,
    detect_best_backend,
    get_backend,
    negotiate_cluster_precision,
    negotiate_pair_codecs,
)
from oflo_train.backends.cpu import CpuBackend
from oflo_train.backends.cuda import CudaBackend, compute_cuda_arch_flags, recommend_cuda_mem_ceiling
from oflo_train.backends.mps import (
    APPLE_MPS_DEFAULT_CEILING,
    APPLE_MPS_MAX_CEILING,
    APPLE_MPS_MIN_CEILING,
    MpsBackend,
)
from oflo_train.backends.rocm import RocmBackend
from oflo_train.backends.xpu import XpuBackend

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
    "CudaBackend",
    "compute_cuda_arch_flags",
    "recommend_cuda_mem_ceiling",
    "RocmBackend",
    "XpuBackend",
    "MpsBackend",
    "APPLE_MPS_MIN_CEILING",
    "APPLE_MPS_DEFAULT_CEILING",
    "APPLE_MPS_MAX_CEILING",
    "CpuBackend",
]
