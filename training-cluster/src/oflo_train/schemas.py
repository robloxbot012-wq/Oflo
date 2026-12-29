"""Hardware-agnostic Pydantic v2 schemas, invariants, and RunStateMachine."""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from oflo_train import (
    DEFAULT_COLLECTIVE_PORT,
    DEFAULT_CONTROL_PORT,
    DEFAULT_DATA_PORT,
    DEFAULT_TELEMETRY_PORT,
)
from oflo_train.security import validate_private_lan_ip

BackendType = Literal["cuda", "rocm", "xpu", "mps", "cpu"]
OsFamily = Literal["linux", "windows11", "windows10", "macos"]
RuntimeMode = Literal["docker_nat", "docker_host", "native"]
LinkClass = Literal["direct_ethernet", "lan_ethernet", "mixed_lan", "wifi"]
StrataOffloadMode = Literal["auto", "off"]
StrataFitTier = Literal[
    "vram_only",
    "vram_ram_hybrid",
    "vram_ram_nvme_stream",
    "cluster_pooled_vram",
    "cluster_strata_1f1b",
    "cluster_strata_diloco",
]
WorkloadType = Literal["sft", "dpo", "grpo"]
ParallelismMode = Literal["solo", "pipeline_1f1b", "weighted_diloco"]
ComputeDtype = Literal["bf16", "fp16", "fp32"]
QuantizationMode = Literal["none", "nf4", "fp8"]
WireCodec = Literal[
    "bf16_raw",
    "fp16_raw",
    "fp32_raw",
    "fp8_e4m3_block",
    "fp8_e5m2_block",
    "int8_block",
    "int8_zstd",
    "fp8_zstd",
]
TransportMode = Literal["nat_tcp", "collective_fast"]
CollectiveBackend = Literal["none", "nccl", "rccl"]
TrainerBackendName = Literal[
    "native",
    "trl",
    "unsloth",
    "llama_factory",
    "axolotl",
    "torchtune",
]
RunState = Literal[
    "idle",
    "starting",
    "preflight",
    "calibrating",
    "ready",
    "running",
    "syncing",
    "evaluating",
    "exporting",
    "paused",
    "recovering",
    "degraded_solo",
    "stopping",
    "completed",
    "failed",
]
LoopHealth = Literal[
    "healthy",
    "recovering",
    "paused",
    "circuit_open",
    "degraded",
]


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class DiagnosticError(BaseModel):
    """Structured fail-loud error surfaced across control plane, SSE, and Oflo.exe."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str = Field(min_length=1)
    stage: str = Field(min_length=1)
    node_id: str = Field(min_length=1)
    message: str = Field(min_length=1)
    remediation: str = Field(default="")
    blocking_pids: list[dict[str, Any]] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)
    timestamp_utc: str = Field(default_factory=utc_now_iso)

    def to_cluster_error_string(self) -> str:
        """Render a single actionable summary suitable for Oflo.exe clusterError."""
        parts = [f"[{self.code}] ({self.stage} @ {self.node_id}) {self.message}"]
        if self.blocking_pids:
            pid_desc = ", ".join(
                f"{p.get('name', 'unknown')}(pid={p.get('pid')}, mem={p.get('mem_mb', 'N/A')}MB)"
                for p in self.blocking_pids[:6]
            )
            parts.append(f"Blocking processes: {pid_desc}")
        if self.remediation:
            parts.append(f"Remediation: {self.remediation}")
        return " | ".join(parts)


class DeviceDescriptor(BaseModel):
    """Immutable hardware descriptor for a single compute device on a node."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    device_index: int = Field(ge=0)
    backend: BackendType
    device_name: str = Field(min_length=1)
    device_uuid: str = Field(min_length=1)
    arch_tag: str = Field(min_length=1)
    mem_total_mb: int = Field(gt=0)
    mem_free_mb: int = Field(ge=0)
    supports_bf16: bool
    supports_fp8: bool = False
    supports_nf4: bool = False
    mem_ceiling_ratio: float = Field(gt=0.0, le=0.95)

    @model_validator(mode="after")
    def _validate_device_invariants(self) -> DeviceDescriptor:
        if self.mem_free_mb > self.mem_total_mb:
            raise ValueError(
                f"mem_free_mb ({self.mem_free_mb}) cannot exceed mem_total_mb ({self.mem_total_mb})."
            )
        if self.backend == "mps" and not (0.50 <= self.mem_ceiling_ratio <= 0.78):
            raise ValueError(
                f"Apple MPS unified-memory ceiling must be within [0.50, 0.78], got {self.mem_ceiling_ratio}."
            )
        if self.backend in ("cuda", "rocm", "xpu") and self.mem_ceiling_ratio > 0.91:
            raise ValueError(
                f"Discrete GPU memory ceiling cannot exceed 0.91, got {self.mem_ceiling_ratio}."
            )
        if self.backend == "cpu" and self.mem_ceiling_ratio > 0.85:
            raise ValueError(
                f"CPU RAM ceiling cannot exceed 0.85, got {self.mem_ceiling_ratio}."
            )
        return self


class AdvertisedEndpoint(BaseModel):
    """Private-LAN validated network endpoint advertised by a cluster node."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ip: str = Field(min_length=1)
    port: int = Field(default=DEFAULT_DATA_PORT, ge=1024, le=65535)
    link_class: LinkClass
    nic_name: str = Field(min_length=1)
    link_speed_mbps: float = Field(gt=0.0)
    rtt_ms: float | None = Field(default=None, ge=0.0)
    goodput_mbps: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def _validate_endpoint_ip(self) -> AdvertisedEndpoint:
        validate_private_lan_ip(self.ip, self.nic_name, reject_bridge=True)
        return self


class NodeCapability(BaseModel):
    """Static + probe-time hardware and runtime capability report for a node."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    node_id: str = Field(min_length=1)
    hostname: str = Field(min_length=1)
    role: Literal["coordinator", "worker"] = "worker"
    os_family: OsFamily
    runtime_mode: RuntimeMode
    devices: list[DeviceDescriptor] = Field(min_length=1)
    ram_total_mb: int = Field(gt=0)
    ram_free_mb: int = Field(ge=0)
    advertised_endpoints: list[AdvertisedEndpoint] = Field(min_length=1)
    container_image_digest: str = Field(min_length=1)
    torch_version: str = Field(min_length=1)
    allocator_features: dict[str, bool] = Field(default_factory=dict)
    control_port: int = Field(default=DEFAULT_CONTROL_PORT, ge=1024, le=65535)
    data_port: int = Field(default=DEFAULT_DATA_PORT, ge=1024, le=65535)
    nvme_cache_dir: str | None = None
    nvme_read_mbps: float = Field(default=0.0, ge=0.0)
    nvme_free_gb: float = Field(default=0.0, ge=0.0)
    is_server_pc: bool = False

    @model_validator(mode="after")
    def _validate_node_invariants(self) -> NodeCapability:
        if self.ram_free_mb > self.ram_total_mb:
            raise ValueError("ram_free_mb cannot exceed ram_total_mb.")
        seen_keys: set[tuple[str, int]] = set()
        for dev in self.devices:
            key = (dev.backend, dev.device_index)
            if key in seen_keys:
                raise ValueError(f"Duplicate device entry for backend={dev.backend} index={dev.device_index}.")
            seen_keys.add(key)
        return self

    @property
    def primary_device(self) -> DeviceDescriptor:
        return self.devices[0]

    @property
    def total_device_mem_mb(self) -> int:
        return sum(d.mem_total_mb for d in self.devices)

    @property
    def total_free_device_mem_mb(self) -> int:
        return sum(d.mem_free_mb for d in self.devices)


class ModelParityDigest(BaseModel):
    """Exact cross-node model, tokenizer, LoRA, and container image parity digest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str = Field(min_length=1)
    weights_manifest_sha256: str = Field(min_length=16)
    config_sha256: str = Field(min_length=16)
    tokenizer_sha256: str = Field(min_length=16)
    chat_template_sha256: str = Field(min_length=16)
    lora_config_sha256: str = Field(min_length=16)
    container_image_digest: str = Field(min_length=1)
    num_hidden_layers: int = Field(ge=1)
    hidden_size: int = Field(ge=1)
    vocab_size: int = Field(ge=1)
    tie_word_embeddings: bool = False

    def diff(self, other: ModelParityDigest) -> list[str]:
        """Return names of every parity field that differs between two nodes."""
        mismatches: list[str] = []
        for field_name in type(self).model_fields:
            if getattr(self, field_name) != getattr(other, field_name):
                mismatches.append(field_name)
        return mismatches


class LoraConfigSpec(BaseModel):
    """Immutable LoRA / rsLoRA specification embedded in ClusterPlan."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    r: int = Field(default=16, ge=1, le=512)
    alpha: int = Field(default=32, ge=1)
    dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    use_rslora: bool = True
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    bias: Literal["none", "all", "lora_only"] = "none"

    def canonical_sha256(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class NodeAssignment(BaseModel):
    """Per-device execution assignment for Solo, 1F1B stage, or DiLoCo replica."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    node_id: str = Field(min_length=1)
    device_index: int = Field(ge=0)
    backend: BackendType
    stage_index: int = Field(ge=0)
    layer_start: int = Field(ge=0)
    layer_end: int = Field(ge=0)
    has_embedding: bool = False
    has_lm_head: bool = False
    grad_checkpointing: bool = True
    micro_batch_size: int = Field(default=1, ge=1)
    grad_accum_steps: int = Field(default=1, ge=1)
    calibrated_tps: float = Field(default=1.0, gt=0.0)
    shard_weight: float = Field(default=1.0, gt=0.0, le=1.0)
    vram_budget_mb: int = Field(gt=0)
    kv_cache_budget_mb: int = Field(default=0, ge=0)
    strata_active: bool = False
    strata_vram_cache_mb: int = Field(default=0, ge=0)
    strata_ram_cache_mb: int = Field(default=0, ge=0)
    strata_nvme_cache_dir: str = ""

    @model_validator(mode="after")
    def _validate_layers(self) -> NodeAssignment:
        if self.layer_end < self.layer_start:
            raise ValueError(
                f"layer_end ({self.layer_end}) must be >= layer_start ({self.layer_start})."
            )
        return self

    @property
    def num_layers(self) -> int:
        return self.layer_end - self.layer_start

    @property
    def effective_local_batch(self) -> int:
        return self.micro_batch_size * self.grad_accum_steps


class TransportConfig(BaseModel):
    """Immutable transport configuration covering NAT TCP and gated collective fast-path."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: TransportMode = "nat_tcp"
    control_port: int = Field(default=DEFAULT_CONTROL_PORT, ge=1024, le=65535)
    data_port: int = Field(default=DEFAULT_DATA_PORT, ge=1024, le=65535)
    nvme_cache_dir: str | None = None
    nvme_read_mbps: float = Field(default=0.0, ge=0.0)
    nvme_free_gb: float = Field(default=0.0, ge=0.0)
    is_server_pc: bool = False
    telemetry_port: int = Field(default=DEFAULT_TELEMETRY_PORT, ge=1024, le=65535)
    collective_port: int = Field(default=DEFAULT_COLLECTIVE_PORT, ge=1024, le=65535)
    fwd_codec: WireCodec = "bf16_raw"
    bwd_codec: WireCodec = "bf16_raw"
    coll_codec: WireCodec = "int8_zstd"
    chunk_size_bytes: int = Field(default=8 * 1024 * 1024, ge=65536, le=64 * 1024 * 1024)
    replay_ring_max_bytes: int = Field(default=256 * 1024 * 1024, ge=1024 * 1024)
    replay_ring_min_frames: int = Field(default=4, ge=2)
    worker_outbound_only: bool = True
    active_link_class: LinkClass = "lan_ethernet"
    measured_rtt_ms: float = Field(default=1.0, ge=0.0)
    measured_goodput_mbps: float = Field(default=1000.0, gt=0.0)
    collective_backend: CollectiveBackend = "none"

    @model_validator(mode="after")
    def _validate_transport_invariants(self) -> TransportConfig:
        ports = {
            self.control_port,
            self.data_port,
            self.telemetry_port,
            self.collective_port,
        }
        if len(ports) != 4:
            raise ValueError(
                "control_port, data_port, telemetry_port, and collective_port must all be distinct."
            )
        if self.mode == "collective_fast" and self.collective_backend == "none":
            raise ValueError("collective_fast transport requires collective_backend='nccl' or 'rccl'.")
        if self.mode == "nat_tcp" and self.collective_backend != "none":
            raise ValueError("nat_tcp transport must have collective_backend='none'.")
        return self


class StrataOffloadConfig(BaseModel):
    """Strata 3-tier (VRAM + Pinned RAM + Direct Async NVMe) expert-offload configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: StrataOffloadMode = "auto"
    active: bool = False
    fit_tier: StrataFitTier = "vram_only"
    vram_cache_mb: int = Field(default=0, ge=0)
    ram_cache_mb: int = Field(default=0, ge=0)
    nvme_cache_dir: str = ""
    nvme_cache_cap_gb: int = Field(default=96, ge=1, le=4096)
    routed_expert_lora: bool = False
    offload_dense_ffn: bool = False
    auto_export_gguf_lora: bool = True
    hot_reload_strata_inference: bool = True


class StrataNodeTelemetry(BaseModel):
    """Real-time Strata 3-tier cache hit-rate, NVMe streaming, and GGUF LoRA export telemetry."""

    model_config = ConfigDict(extra="forbid")

    active: bool = False
    fit_tier: StrataFitTier = "vram_only"
    vram_hit_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    ram_hit_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    nvme_hit_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    nvme_read_mbps: float = Field(default=0.0, ge=0.0)
    h2d_overlap_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    vram_cache_used_mb: float = Field(default=0.0, ge=0.0)
    vram_cache_budget_mb: float = Field(default=0.0, ge=0.0)
    ram_cache_used_mb: float = Field(default=0.0, ge=0.0)
    ram_cache_budget_mb: float = Field(default=0.0, ge=0.0)
    nvme_cache_used_mb: float = Field(default=0.0, ge=0.0)
    cache_oom_evictions: int = Field(default=0, ge=0)
    routed_expert_lora: bool = False
    exported_gguf_lora_path: str | None = None


class ClusterPlan(BaseModel):
    """Frozen, validated execution plan shared identically by coordinator and workers."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    plan_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    workload: WorkloadType = "sft"
    trainer_backend: TrainerBackendName = "native"
    parallelism_mode: ParallelismMode
    compute_dtype: ComputeDtype = "bf16"
    quantization_mode: QuantizationMode = "none"
    transport: TransportConfig
    parity: ModelParityDigest
    device_assignments: list[NodeAssignment] = Field(min_length=1)
    expected_nodes: int = Field(ge=1, le=8)
    allow_degraded: bool = False
    degraded_reason: str | None = None
    global_batch_size: int = Field(ge=1)
    num_microbatches: int = Field(ge=1)
    max_seq_len: int = Field(ge=32)
    diloco_sync_steps: int = Field(default=20, ge=1)
    lora_config: LoraConfigSpec = Field(default_factory=LoraConfigSpec)
    strata_offload: StrataOffloadConfig = Field(default_factory=StrataOffloadConfig)
    verified_preflight: bool = False
    created_utc: str = Field(default_factory=utc_now_iso)

    @model_validator(mode="after")
    def _validate_hard_invariants(self) -> ClusterPlan:
        unique_nodes = {a.node_id for a in self.device_assignments}
        if len(unique_nodes) < self.expected_nodes:
            if not self.allow_degraded:
                raise ValueError(
                    f"Silent degradation blocked: {len(unique_nodes)} participating node(s) "
                    f"< expected_nodes ({self.expected_nodes}) without allow_degraded=True."
                )
            if not self.degraded_reason or not self.degraded_reason.strip():
                raise ValueError(
                    "degraded_reason must be non-empty when allow_degraded=True with missing nodes."
                )

        if self.workload == "grpo":
            for assignment in self.device_assignments:
                if assignment.kv_cache_budget_mb <= 0:
                    raise ValueError(
                        f"GRPO workload requires kv_cache_budget_mb > 0 on stage {assignment.stage_index} "
                        f"(node={assignment.node_id})."
                    )

        backends = {a.backend for a in self.device_assignments}
        if self.transport.mode == "collective_fast":
            if len(backends) != 1 or not backends.issubset({"cuda", "rocm"}):
                raise ValueError(
                    f"collective_fast requires homogeneous cuda or rocm cluster, got backends={sorted(backends)}."
                )

        total_layers = self.parity.num_hidden_layers
        if self.parallelism_mode == "solo":
            if len(self.device_assignments) != 1:
                raise ValueError("solo parallelism_mode requires exactly 1 device_assignment.")
            a = self.device_assignments[0]
            if a.stage_index != 0 or a.layer_start != 0 or a.layer_end != total_layers:
                raise ValueError("solo assignment must span full model layers [0, num_hidden_layers).")
            if not (a.has_embedding and a.has_lm_head):
                raise ValueError("solo assignment must own both embedding and lm_head.")

        elif self.parallelism_mode == "pipeline_1f1b":
            if self.strata_offload.active and self.transport.active_link_class in ("wifi", "mixed_lan"):
                raise ValueError(
                    f"pipeline_1f1b with Strata offload is forbidden on link_class={self.transport.active_link_class!r}; "
                    "use weighted_diloco with local Strata replicas so zero expert or activation stalls cross Wi-Fi."
                )
            if self.trainer_backend != "native":
                raise ValueError(
                    f"pipeline_1f1b requires trainer_backend='native' (got {self.trainer_backend!r}); "
                    "external trainer frameworks run under solo or weighted_diloco."
                )
            num_stages = len(self.device_assignments)
            if num_stages < 2:
                raise ValueError("pipeline_1f1b requires at least 2 pipeline stages.")
            ordered = sorted(self.device_assignments, key=lambda x: x.stage_index)
            expected_indices = list(range(num_stages))
            if [a.stage_index for a in ordered] != expected_indices:
                raise ValueError("pipeline_1f1b stage_index values must be contiguous 0..P-1.")
            cursor = 0
            for idx, stage in enumerate(ordered):
                if stage.layer_end <= stage.layer_start:
                    raise ValueError(f"Stage {idx} must own at least 1 layer.")
                if stage.layer_start != cursor:
                    raise ValueError(
                        f"Stage {idx} layer_start ({stage.layer_start}) breaks contiguity at layer {cursor}."
                    )
                cursor = stage.layer_end
            if cursor != total_layers:
                raise ValueError(
                    f"Pipeline stages cover {cursor} layers, expected {total_layers}."
                )
            if not ordered[0].has_embedding:
                raise ValueError("Stage 0 must set has_embedding=True.")
            if not ordered[-1].has_lm_head:
                raise ValueError("Final pipeline stage must set has_lm_head=True.")
            min_microbatches = 4 * num_stages
            if self.num_microbatches < min_microbatches:
                raise ValueError(
                    f"pipeline_1f1b requires num_microbatches >= 4 * P ({min_microbatches}), "
                    f"got {self.num_microbatches}."
                )
            if self.transport.replay_ring_min_frames < 2 * num_stages:
                raise ValueError(
                    f"transport.replay_ring_min_frames ({self.transport.replay_ring_min_frames}) "
                    f"must be >= 2 * P ({2 * num_stages})."
                )

        elif self.parallelism_mode == "weighted_diloco":
            if len(self.device_assignments) < 2 and not self.allow_degraded:
                raise ValueError("weighted_diloco requires at least 2 device assignments.")
            for replica in self.device_assignments:
                if replica.layer_start != 0 or replica.layer_end != total_layers:
                    raise ValueError(
                        f"weighted_diloco replica on {replica.node_id} must own full layers [0, {total_layers})."
                    )
                if not (replica.has_embedding and replica.has_lm_head):
                    raise ValueError(
                        f"weighted_diloco replica on {replica.node_id} must own embedding and lm_head."
                    )
            weight_sum = sum(r.shard_weight for r in self.device_assignments)
            if abs(weight_sum - 1.0) > 1e-4:
                raise ValueError(
                    f"weighted_diloco shard_weight sum must equal 1.0 (got {weight_sum:.6f})."
                )

        return self


class DeviceTelemetry(BaseModel):
    """Real-time per-device utilization, memory, thermal, and power telemetry."""

    model_config = ConfigDict(extra="forbid")

    device_index: int = Field(ge=0)
    backend: BackendType
    device_name: str = Field(min_length=1)
    utilization_pct: float = Field(ge=0.0, le=100.0)
    mem_used_mb: int = Field(ge=0)
    mem_total_mb: int = Field(gt=0)
    mem_pct: float = Field(ge=0.0, le=100.0)
    temp_c: float | None = None
    power_w: float | None = None


class NodeTelemetry(BaseModel):
    """Live per-node telemetry piggybacked on 1 Hz control-plane heartbeats."""

    model_config = ConfigDict(extra="forbid")

    node_id: str = Field(min_length=1)
    hostname: str = Field(min_length=1)
    role: Literal["coordinator", "worker"] = "worker"
    os_family: OsFamily = "linux"
    backend: BackendType = "cpu"
    device_name: str = ""
    utilization_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    mem_used_mb: int = Field(default=0, ge=0)
    mem_total_mb: int = Field(default=0, ge=0)
    temp_c: float | None = None
    power_w: float | None = None
    healthy: bool = True
    error: str | None = None
    last_heartbeat_utc: str = Field(default_factory=utc_now_iso)
    link_class: LinkClass = "lan_ethernet"
    rtt_ms: float | None = Field(default=None, ge=0.0)
    goodput_mbps: float | None = Field(default=None, gt=0.0)
    devices: list[DeviceTelemetry] = Field(default_factory=list)
    ram_used_mb: int = Field(default=0, ge=0)
    ram_total_mb: int = Field(default=0, ge=0)
    stage_index: int | None = None
    layer_range: list[int] | None = None
    tokens_per_sec: float = Field(default=0.0, ge=0.0)
    oom_stepdowns: int = Field(default=0, ge=0)
    wire_resets_recovered: int = Field(default=0, ge=0)
    strata_training: StrataNodeTelemetry | None = None

    @model_validator(mode="after")
    def _sync_primary_device_summary(self) -> NodeTelemetry:
        if self.devices and not self.device_name:
            primary = self.devices[0]
            self.backend = primary.backend
            self.device_name = primary.device_name
            self.utilization_pct = primary.utilization_pct
            self.mem_used_mb = sum(d.mem_used_mb for d in self.devices)
            self.mem_total_mb = sum(d.mem_total_mb for d in self.devices)
            self.temp_c = primary.temp_c
            self.power_w = primary.power_w
        return self


class TelemetrySnapshot(BaseModel):
    """Authoritative live run snapshot exposed over :29520 HTTP/SSE and bridged to Oflo."""

    model_config = ConfigDict(extra="forbid")

    timestamp_utc: str = Field(default_factory=utc_now_iso)
    run_id: str = Field(min_length=1)
    state: RunState = "idle"
    workload: WorkloadType = "sft"
    trainer_backend: TrainerBackendName = "native"
    parallelism_mode: ParallelismMode = "solo"
    step: int = Field(default=0, ge=0)
    total_steps: int = Field(default=0, ge=0)
    sync_round: int = Field(default=0, ge=0)
    loss: float | None = None
    eval_loss: float | None = None
    grad_norm: float | None = None
    learning_rate: float | None = None
    tokens_per_sec: float = Field(default=0.0, ge=0.0)
    workload_metrics: dict[str, float | int | str | None] = Field(default_factory=dict)
    nodes: list[NodeTelemetry] = Field(default_factory=list)
    cluster_error: str | None = None
    cluster_error_detail: DiagnosticError | None = None
    degraded_solo_reason: str | None = None
    host_pid: int | None = None
    continuous_enabled: bool = False
    round: int = Field(default=0, ge=0)
    completed_rounds: int = Field(default=0, ge=0)
    loop_health: LoopHealth = "healthy"
    pause_reason: str | None = None
    best_eval_loss: float | None = None
    best_adapter_version: str | None = None
    rollback_count: int = Field(default=0, ge=0)
    consecutive_failures: int = Field(default=0, ge=0)
    consecutive_rejections: int = Field(default=0, ge=0)
    promoted_count: int = Field(default=0, ge=0)
    strata_training: StrataNodeTelemetry | None = None
    exported_gguf_lora_path: str | None = None

    @model_validator(mode="after")
    def _sync_error_summary(self) -> TelemetrySnapshot:
        if self.cluster_error_detail is not None and not self.cluster_error:
            self.cluster_error = self.cluster_error_detail.to_cluster_error_string()
        return self


class InvalidStateTransitionError(RuntimeError):
    """Raised when RunStateMachine receives an illegal transition."""


_LEGAL_TRANSITIONS: dict[RunState, frozenset[RunState]] = {
    "idle": frozenset({"starting", "preflight", "stopping", "failed"}),
    "starting": frozenset({"preflight", "stopping", "failed"}),
    "preflight": frozenset({"calibrating", "degraded_solo", "recovering", "stopping", "failed"}),
    "calibrating": frozenset({"ready", "running", "degraded_solo", "recovering", "stopping", "failed"}),
    "ready": frozenset({"running", "paused", "recovering", "stopping", "failed"}),
    "degraded_solo": frozenset({"calibrating", "ready", "running", "paused", "recovering", "stopping", "failed"}),
    "running": frozenset({"syncing", "evaluating", "exporting", "paused", "recovering", "stopping", "completed", "failed"}),
    "syncing": frozenset({"running", "evaluating", "paused", "recovering", "stopping", "failed"}),
    "evaluating": frozenset({"running", "exporting", "paused", "recovering", "stopping", "completed", "failed"}),
    "exporting": frozenset({"running", "paused", "completed", "stopping", "failed"}),
    "paused": frozenset({"running", "evaluating", "exporting", "recovering", "stopping", "completed", "failed"}),
    "recovering": frozenset({"preflight", "calibrating", "ready", "running", "paused", "stopping", "failed"}),
    "stopping": frozenset({"completed", "failed"}),
    "completed": frozenset(),
    "failed": frozenset(),
}


class RunStateMachine:
    """Thread-safe finite state machine for a distributed training run."""

    def __init__(self, initial_state: RunState = "idle") -> None:
        self._lock = threading.RLock()
        self._state: RunState = initial_state
        self._error: DiagnosticError | None = None
        self._history: list[tuple[str, RunState, str]] = [(utc_now_iso(), initial_state, "init")]

    @property
    def state(self) -> RunState:
        with self._lock:
            return self._state

    @property
    def error(self) -> DiagnosticError | None:
        with self._lock:
            return self._error

    @property
    def is_terminal(self) -> bool:
        with self._lock:
            return self._state in ("completed", "failed")

    @property
    def history(self) -> list[tuple[str, RunState, str]]:
        with self._lock:
            return list(self._history)

    def can_transition(self, target: RunState) -> bool:
        with self._lock:
            return target in _LEGAL_TRANSITIONS[self._state]

    def transition(
        self,
        target: RunState,
        *,
        reason: str = "",
        error: DiagnosticError | None = None,
    ) -> RunState:
        with self._lock:
            if target not in _LEGAL_TRANSITIONS[self._state]:
                raise InvalidStateTransitionError(
                    f"Illegal run state transition {self._state} -> {target}."
                )
            if target == "failed" and error is not None:
                self._error = error
            self._state = target
            self._history.append((utc_now_iso(), target, reason))
            return self._state


__all__ = [
    "BackendType",
    "OsFamily",
    "RuntimeMode",
    "LinkClass",
    "StrataOffloadMode",
    "StrataFitTier",
    "WorkloadType",
    "ParallelismMode",
    "ComputeDtype",
    "QuantizationMode",
    "WireCodec",
    "TransportMode",
    "CollectiveBackend",
    "TrainerBackendName",
    "RunState",
    "LoopHealth",
    "utc_now_iso",
    "DiagnosticError",
    "DeviceDescriptor",
    "AdvertisedEndpoint",
    "NodeCapability",
    "ModelParityDigest",
    "LoraConfigSpec",
    "NodeAssignment",
    "TransportConfig",
    "StrataOffloadConfig",
    "StrataNodeTelemetry",
    "ClusterPlan",
    "DeviceTelemetry",
    "NodeTelemetry",
    "TelemetrySnapshot",
    "InvalidStateTransitionError",
    "RunStateMachine",
]
