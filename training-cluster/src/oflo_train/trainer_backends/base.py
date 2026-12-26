"""Pluggable open-source TrainerBackend abstraction and registry."""
from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from oflo_train.schemas import BackendType, ParallelismMode, TrainerBackendName, WorkloadType


class BackendUnsupportedError(RuntimeError):
    """Raised when a requested TrainerBackend cannot run on the chosen topology/device."""


@dataclasses.dataclass(frozen=True)
class TrainerBackendCapabilities:
    """Declares what workloads, topologies, and hardware backends a trainer supports."""

    name: TrainerBackendName
    workloads: frozenset[WorkloadType]
    parallelism_modes: frozenset[ParallelismMode]
    device_backends: frozenset[BackendType]
    requires_external_cli: bool = False
    description: str = ""


@dataclasses.dataclass
class TrainerRoundConfig:
    """Configuration for a single training run or Weighted DiLoCo inner round (H_sync steps)."""

    model_id_or_path: str
    dataset_path: str
    output_dir: Path
    workload: WorkloadType = "sft"
    parallelism_mode: ParallelismMode = "solo"
    device_backend: BackendType = "cpu"
    steps: int = 10
    learning_rate: float = 2e-4
    max_seq_len: int = 2048
    micro_batch_size: int = 1
    grad_accum_steps: int = 1
    lora_r: int = 16
    lora_alpha: float = 32.0
    use_rslora: bool = True
    lora_target_modules: Tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    dpo_beta: float = 0.1
    grpo_group_size: int = 4
    grpo_kl_beta: float = 0.04
    round_index: int = 0
    extra: Dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class TrainerRoundResult:
    """Outcome of a single local round, carrying canonical PEFT weights & deltas for DiLoCo."""

    backend_name: str
    steps_completed: int
    loss: float
    tokens_processed: int
    adapter_dir: Optional[Path] = None
    adapter_state_dict: Optional[Dict[str, torch.Tensor]] = None
    delta_state_dict: Optional[Dict[str, torch.Tensor]] = None
    workload_metrics: Dict[str, float] = dataclasses.field(default_factory=dict)
    command_executed: Optional[List[str]] = None
    config_path: Optional[Path] = None


class TrainerBackend(ABC):
    """Abstract interface for free open-source training engines plugged into Oflo."""

    name: TrainerBackendName

    @abstractmethod
    def capabilities(self) -> TrainerBackendCapabilities:
        """Return static capability flags for this trainer backend."""

    @abstractmethod
    def is_available(self) -> Tuple[bool, str]:
        """Return ``(available, reason_or_version)`` for the current Python/OS environment."""

    def validate_plan(
        self,
        workload: WorkloadType,
        parallelism_mode: ParallelismMode,
        device_backend: BackendType,
    ) -> None:
        """Fail loudly if the requested workload/topology/hardware combination is invalid."""
        caps = self.capabilities()
        if workload not in caps.workloads:
            raise BackendUnsupportedError(
                f"TrainerBackend {self.name!r} does not support workload {workload!r} "
                f"(supported: {sorted(caps.workloads)})."
            )
        if parallelism_mode not in caps.parallelism_modes:
            raise BackendUnsupportedError(
                f"TrainerBackend {self.name!r} does not support parallelism_mode {parallelism_mode!r} "
                f"(supported: {sorted(caps.parallelism_modes)}). Use 'native' for pipeline_1f1b or "
                f"'weighted_diloco' for multi-node external frameworks."
            )
        if device_backend not in caps.device_backends:
            raise BackendUnsupportedError(
                f"TrainerBackend {self.name!r} does not support device backend {device_backend!r} "
                f"(supported: {sorted(caps.device_backends)}). Switch to 'native' or 'trl'."
            )

    @abstractmethod
    def run_round(
        self,
        config: TrainerRoundConfig,
        *,
        initial_adapter_state: Optional[Mapping[str, torch.Tensor]] = None,
        model: Optional[torch.nn.Module] = None,
        tokenizer: Optional[Any] = None,
        batches: Optional[Sequence[Any]] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ) -> TrainerRoundResult:
        """Execute one local round (``config.steps`` steps) and emit canonical PEFT state/delta."""


_REGISTRY: Dict[str, Callable[[], TrainerBackend]] = {}


def register_trainer_backend(name: TrainerBackendName, factory: Callable[[], TrainerBackend]) -> None:
    _REGISTRY[name] = factory


def get_trainer_backend(name: str) -> TrainerBackend:
    key = name.strip().lower()
    if key not in _REGISTRY:
        raise KeyError(
            f"Unknown trainer backend {name!r}. Available: {sorted(_REGISTRY.keys())}"
        )
    return _REGISTRY[key]()


def list_trainer_backends() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for key in sorted(_REGISTRY.keys()):
        inst = _REGISTRY[key]()
        avail, detail = inst.is_available()
        caps = inst.capabilities()
        rows.append(
            {
                "name": caps.name,
                "available": avail,
                "detail": detail,
                "workloads": sorted(caps.workloads),
                "parallelism_modes": sorted(caps.parallelism_modes),
                "device_backends": sorted(caps.device_backends),
                "requires_external_cli": caps.requires_external_cli,
            }
        )
    return rows
