"""Hardware-agnostic 3-pass closed-loop empirical calibrator with 1D DP & OOM step-down/up."""

from __future__ import annotations

import copy
import math
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable, Literal, Sequence

import torch
import torch.nn as nn

from oflo_train.backends.base import DeviceBackend, negotiate_cluster_precision
from oflo_train.model.introspect import ModelArchitectureSpec
from oflo_train.model.stage_loader import (
    chunked_causal_lm_loss,
    load_pipeline_stage,
)
from oflo_train.schemas import (
    BackendType,
    ClusterPlan,
    ComputeDtype,
    DeviceDescriptor,
    DiagnosticError,
    LinkClass,
    LoraConfigSpec,
    ModelParityDigest,
    NodeAssignment,
    NodeCapability,
    ParallelismMode,
    QuantizationMode,
    StrataFitTier,
    StrataOffloadConfig,
    StrataOffloadMode,
    TrainerBackendName,
    TransportConfig,
    WorkloadType,
)

RequestedParallelism = Literal["auto", "solo", "pipeline_1f1b", "weighted_diloco"]

_MB = 1024 * 1024
_CHUNKED_CE_CHUNK_SIZE = 512


@dataclass(frozen=True)
class DeviceSlot:
    """Flattened `(node_id, device_index)` compute unit across 1..N nodes x 1..G_i devices."""

    node_id: str
    role: Literal["coordinator", "worker"]
    descriptor: DeviceDescriptor
    ram_free_mb: int = 8192
    nvme_read_mbps: float = 3500.0
    nvme_cache_dir: str = ""
    is_server_pc: bool = False

    @property
    def slot_key(self) -> tuple[str, int]:
        return (self.node_id, self.descriptor.device_index)

    @property
    def usable_mem_mb(self) -> int:
        # Respect both total device ceiling and currently free post-drain device memory.
        cap_from_total = int(self.descriptor.mem_total_mb * self.descriptor.mem_ceiling_ratio)
        cap_from_free = int(self.descriptor.mem_free_mb * self.descriptor.mem_ceiling_ratio)
        return max(128, min(cap_from_total, cap_from_free))


@dataclass(frozen=True)
class DeviceProbeProfile:
    """Pass 1 live 2-layer empirical (or analytical fallback) hardware profile for one device."""

    node_id: str
    device_index: int
    backend: BackendType
    usable_mem_mb: int
    layer_weight_mb: float
    embed_mb: float
    lm_head_mb: float
    chunked_ce_workspace_mb: float
    runtime_overhead_mb: float
    act_mb_per_layer_per_token_no_ckpt: float
    act_mb_per_layer_per_token_ckpt: float
    layer_ms_no_ckpt: float
    layer_ms_ckpt: float
    measured_tps: float
    empirical: bool = False
    resident_layer_weight_mb: float = 0.0
    routed_expert_layer_mb: float = 0.0
    strata_tile_workspace_mb: float = 0.0
    ram_free_mb: int = 8192
    nvme_read_mbps: float = 3500.0
    nvme_cache_dir: str = ""
    is_server_pc: bool = False


@dataclass(frozen=True)
class StageCalibrationDetail:
    """Solved per-stage partition metrics produced by Pass 2 DP."""

    stage_index: int
    node_id: str
    device_index: int
    backend: BackendType
    layer_start: int
    layer_end: int
    grad_checkpointing: bool
    micro_batch_size: int
    grad_accum_steps: int
    estimated_mem_mb: float
    usable_mem_mb: int
    kv_cache_budget_mb: int
    estimated_stage_ms: float
    strata_vram_cache_mb: int = 0


@dataclass
class CalibrationReport:
    """Complete output of the 3-pass empirical calibrator."""

    plan: ClusterPlan
    probe_profiles: list[DeviceProbeProfile]
    stage_details: list[StageCalibrationDetail]
    pass3_verified: bool = False
    pass3_retries: int = 0
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class OomRecoveryDecision:
    """Action taken by `OomRecoveryController` on OOM step-down or clean step-up."""

    action: Literal["none", "step_down", "step_up"]
    grad_checkpointing: bool
    micro_batch_size: int
    num_microbatches: int
    grad_accum_steps: int
    max_seq_len: int
    global_batch_size: int
    reason: str = ""
    strata_cache_shrunk: bool = False


class OomRecoveryController:
    """Runtime OOM step-down (preserving global_batch_size) + 25-step step-up recovery controller."""

    def __init__(
        self,
        *,
        global_batch_size: int,
        micro_batch_size: int,
        num_microbatches: int,
        grad_accum_steps: int,
        grad_checkpointing: bool,
        max_seq_len: int,
        num_stages: int = 1,
        parallelism_mode: ParallelismMode = "solo",
        step_up_interval: int = 25,
        step_up_mem_threshold: float = 0.78,
        min_seq_len: int = 64,
        strata_vram_cache_shrink_cb: Callable[[float], bool] | None = None,
        max_strata_cache_shrinks: int = 3,
    ) -> None:
        self.global_batch_size = max(1, int(global_batch_size))
        self.target_micro_batch_size = max(1, int(micro_batch_size))
        self.target_grad_checkpointing = bool(grad_checkpointing)
        self.target_max_seq_len = max(min_seq_len, int(max_seq_len))

        self.micro_batch_size = self.target_micro_batch_size
        self.num_microbatches = max(1, int(num_microbatches))
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.grad_checkpointing = self.target_grad_checkpointing
        self.max_seq_len = self.target_max_seq_len

        self.num_stages = max(1, int(num_stages))
        self.parallelism_mode = parallelism_mode
        self.base_step_up_interval = max(1, int(step_up_interval))
        self.step_up_interval = self.base_step_up_interval
        self.step_up_mem_threshold = float(step_up_mem_threshold)
        self.min_seq_len = int(min_seq_len)

        self.stable_steps_since_oom = 0
        self.total_stepdowns = 0
        self.total_stepups = 0
        self._just_stepped_up = False
        self.strata_vram_cache_shrink_cb = strata_vram_cache_shrink_cb
        self.max_strata_cache_shrinks = max(0, int(max_strata_cache_shrinks))
        self.strata_cache_shrinks = 0

    def _recompute_counts_preserving_global_batch(self, new_m: int) -> tuple[int, int]:
        """Keep `new_m * count == global_batch_size` (and `>= 4*P` in 1F1B)."""
        if self.parallelism_mode == "pipeline_1f1b":
            min_m_batches = 4 * self.num_stages
            new_M = max(min_m_batches, int(math.ceil(self.global_batch_size / new_m)))
            self.global_batch_size = new_m * new_M
            return new_M, 1
        new_ga = max(1, int(math.ceil(self.global_batch_size / new_m)))
        self.global_batch_size = new_m * new_ga
        return new_ga, new_ga

    def on_oom(self, step: int) -> OomRecoveryDecision:
        """Step down memory footprint while strictly preserving `global_batch_size`."""
        self.stable_steps_since_oom = 0
        self.total_stepdowns += 1

        if self._just_stepped_up:
            # Anti-thrash backoff if OOM occurs right after stepping up
            self.step_up_interval = min(self.step_up_interval * 2, 200)
            self._just_stepped_up = False

        if (
            self.strata_vram_cache_shrink_cb is not None
            and self.strata_cache_shrinks < self.max_strata_cache_shrinks
        ):
            if self.strata_vram_cache_shrink_cb(0.5):
                self.strata_cache_shrinks += 1
                return OomRecoveryDecision(
                    action="step_down",
                    grad_checkpointing=self.grad_checkpointing,
                    micro_batch_size=self.micro_batch_size,
                    num_microbatches=self.num_microbatches,
                    grad_accum_steps=self.grad_accum_steps,
                    max_seq_len=self.max_seq_len,
                    global_batch_size=self.global_batch_size,
                    reason=(
                        f"step {step}: Level-1 Strata VRAM cache shrunk 50% "
                        f"(#{self.strata_cache_shrinks}) preserving micro_batch_size={self.micro_batch_size}"
                    ),
                    strata_cache_shrunk=True,
                )

        if not self.grad_checkpointing:
            self.grad_checkpointing = True
            return OomRecoveryDecision(
                action="step_down",
                grad_checkpointing=self.grad_checkpointing,
                micro_batch_size=self.micro_batch_size,
                num_microbatches=self.num_microbatches,
                grad_accum_steps=self.grad_accum_steps,
                max_seq_len=self.max_seq_len,
                global_batch_size=self.global_batch_size,
                reason=f"step {step}: enabled grad_checkpointing on OOM",
            )

        if self.micro_batch_size > 1:
            # Find largest divisor <= micro_batch_size // 2 to keep global_batch_size exact
            candidate = self.micro_batch_size // 2
            while candidate > 1 and (self.global_batch_size % candidate != 0):
                candidate -= 1
            self.micro_batch_size = max(1, candidate)
            self.num_microbatches, self.grad_accum_steps = self._recompute_counts_preserving_global_batch(
                self.micro_batch_size
            )
            return OomRecoveryDecision(
                action="step_down",
                grad_checkpointing=self.grad_checkpointing,
                micro_batch_size=self.micro_batch_size,
                num_microbatches=self.num_microbatches,
                grad_accum_steps=self.grad_accum_steps,
                max_seq_len=self.max_seq_len,
                global_batch_size=self.global_batch_size,
                reason=(
                    f"step {step}: reduced micro_batch_size->{self.micro_batch_size}, "
                    f"num_microbatches->{self.num_microbatches} (global_batch={self.global_batch_size} preserved)"
                ),
            )

        if self.max_seq_len > self.min_seq_len:
            self.max_seq_len = max(self.min_seq_len, self.max_seq_len // 2)
            return OomRecoveryDecision(
                action="step_down",
                grad_checkpointing=self.grad_checkpointing,
                micro_batch_size=self.micro_batch_size,
                num_microbatches=self.num_microbatches,
                grad_accum_steps=self.grad_accum_steps,
                max_seq_len=self.max_seq_len,
                global_batch_size=self.global_batch_size,
                reason=f"step {step}: reduced max_seq_len->{self.max_seq_len} at micro_batch=1",
            )

        raise RuntimeError(
            f"Unrecoverable OOM at step {step}: already at micro_batch_size=1, "
            f"grad_checkpointing=True, max_seq_len={self.max_seq_len}."
        )

    def on_step_success(
        self,
        step: int,
        *,
        peak_mem_ratio: float | None = None,
    ) -> OomRecoveryDecision:
        """After `step_up_interval` (default 25) stable steps with headroom, step back up."""
        self.stable_steps_since_oom += 1
        self._just_stepped_up = False

        at_target = (
            self.micro_batch_size >= self.target_micro_batch_size
            and self.grad_checkpointing == self.target_grad_checkpointing
            and self.max_seq_len >= self.target_max_seq_len
        )
        if at_target or self.stable_steps_since_oom < self.step_up_interval:
            return OomRecoveryDecision(
                action="none",
                grad_checkpointing=self.grad_checkpointing,
                micro_batch_size=self.micro_batch_size,
                num_microbatches=self.num_microbatches,
                grad_accum_steps=self.grad_accum_steps,
                max_seq_len=self.max_seq_len,
                global_batch_size=self.global_batch_size,
            )

        if peak_mem_ratio is not None and peak_mem_ratio > self.step_up_mem_threshold:
            return OomRecoveryDecision(
                action="none",
                grad_checkpointing=self.grad_checkpointing,
                micro_batch_size=self.micro_batch_size,
                num_microbatches=self.num_microbatches,
                grad_accum_steps=self.grad_accum_steps,
                max_seq_len=self.max_seq_len,
                global_batch_size=self.global_batch_size,
            )

        self.stable_steps_since_oom = 0
        self.total_stepups += 1
        self._just_stepped_up = True

        if self.max_seq_len < self.target_max_seq_len:
            self.max_seq_len = min(self.target_max_seq_len, self.max_seq_len * 2)
            reason = f"step {step}: restored max_seq_len->{self.max_seq_len} after stable window"
        elif self.micro_batch_size < self.target_micro_batch_size:
            candidate = min(self.target_micro_batch_size, self.micro_batch_size * 2)
            while candidate > self.micro_batch_size and (self.global_batch_size % candidate != 0):
                candidate -= 1
            if candidate > self.micro_batch_size:
                self.micro_batch_size = candidate
                self.num_microbatches, self.grad_accum_steps = self._recompute_counts_preserving_global_batch(
                    self.micro_batch_size
                )
            reason = (
                f"step {step}: stepped up micro_batch_size->{self.micro_batch_size}, "
                f"num_microbatches->{self.num_microbatches}"
            )
        else:
            self.grad_checkpointing = self.target_grad_checkpointing
            reason = f"step {step}: restored grad_checkpointing->{self.grad_checkpointing}"

        return OomRecoveryDecision(
            action="step_up",
            grad_checkpointing=self.grad_checkpointing,
            micro_batch_size=self.micro_batch_size,
            num_microbatches=self.num_microbatches,
            grad_accum_steps=self.grad_accum_steps,
            max_seq_len=self.max_seq_len,
            global_batch_size=self.global_batch_size,
            reason=reason,
        )


def compute_stage_kv_cache_mb(
    spec: ModelArchitectureSpec,
    *,
    num_layers_on_stage: int,
    compute_dtype: ComputeDtype,
    max_seq_len: int,
    grpo_decode_microbatch: int = 2,
    grpo_max_gen_tokens: int = 256,
) -> int:
    """Compute explicit stage-local KV-cache VRAM budget (MB) for GRPO pipelined decode waves."""
    if num_layers_on_stage <= 0:
        return 0
    elem_bytes = 4 if compute_dtype == "fp32" else 2
    total_seq = max(max_seq_len, max_seq_len + grpo_max_gen_tokens)
    # 2 (K + V) * n_layers * B_decode * H_kv * head_dim * total_seq * elem_bytes * 1.15 headroom
    raw_bytes = (
        2
        * num_layers_on_stage
        * max(1, grpo_decode_microbatch)
        * spec.num_key_value_heads
        * spec.head_dim
        * total_seq
        * elem_bytes
        * 1.15
    )
    return max(1, int(math.ceil(raw_bytes / _MB)))


def _bytes_per_weight_param(
    compute_dtype: ComputeDtype,
    quantization_mode: QuantizationMode,
) -> float:
    if quantization_mode == "nf4":
        # 4-bit weights + double-quantization absmax scales/overhead (~0.5625 bytes/param)
        return 0.58
    if quantization_mode == "fp8":
        return 1.05
    return 4.0 if compute_dtype == "fp32" else 2.0


def _estimate_relative_device_speed(desc: DeviceDescriptor) -> float:
    """Hardware-agnostic baseline relative throughput estimate when a live Pass 1 probe isn't supplied."""
    # Never hardcode specific GPU names; derive solely from backend, arch features, and VRAM scale.
    if desc.backend == "cpu":
        return 0.12
    base = 1.0
    if desc.backend == "mps":
        base = 0.55
    elif desc.backend == "xpu":
        base = 0.70
    elif desc.backend == "rocm":
        base = 1.05
    elif desc.backend == "cuda":
        base = 1.0
        if desc.supports_fp8:
            base *= 1.45
        elif desc.supports_bf16:
            base *= 1.15
        else:
            base *= 0.72
    # Scale smoothly with memory tier (correlates with memory bandwidth & SM count)
    mem_factor = max(0.5, min(2.5, (desc.mem_total_mb / 16384.0) ** 0.55))
    return base * mem_factor


def estimate_probe_from_device_spec(
    spec: ModelArchitectureSpec,
    slot: DeviceSlot,
    *,
    compute_dtype: ComputeDtype,
    quantization_mode: QuantizationMode,
    lora_config: LoraConfigSpec,
) -> DeviceProbeProfile:
    """Analytical fallback profile matching the exact geometry of Pass 1's live 2-layer probe."""
    desc = slot.descriptor
    elem_bytes = 4.0 if compute_dtype == "fp32" else 2.0
    w_bytes = _bytes_per_weight_param(compute_dtype, quantization_mode)

    avg_layer_params = (
        sum(spec.per_layer_param_counts) / max(1, spec.num_layers)
        if spec.per_layer_param_counts
        else float(spec.hidden_size * spec.hidden_size * 12)
    )
    # LoRA weights + AdamW FP32 master + m + v (~16 bytes per LoRA param)
    lora_params_per_layer = len(lora_config.target_modules) * 2 * spec.hidden_size * lora_config.r
    lora_opt_bytes_per_layer = lora_params_per_layer * 16.0

    layer_weight_mb = (avg_layer_params * w_bytes + lora_opt_bytes_per_layer) / _MB

    # Strata resident-only vs offloaded expert breakdown
    if spec.moe_topologies:
        offload_params_total = sum(spec.routed_expert_per_layer_param_counts)
    elif spec.dense_ffn_topologies:
        offload_params_total = sum(t.total_expert_params for t in spec.dense_ffn_topologies)
    else:
        offload_params_total = 0
    avg_offload_params = offload_params_total / max(1, spec.num_layers)
    avg_resident_params = max(0.0, avg_layer_params - avg_offload_params)
    flat_nf4_b = 0.5625 if (quantization_mode == "nf4" and desc.supports_nf4) else elem_bytes
    resident_layer_weight_mb = (avg_resident_params * w_bytes + lora_opt_bytes_per_layer) / _MB
    routed_expert_layer_mb = (avg_offload_params * flat_nf4_b) / _MB

    sample_topo = (spec.moe_topologies[0] if spec.moe_topologies else (spec.dense_ffn_topologies[0] if spec.dense_ffn_topologies else None))
    if sample_topo is not None:
        gu_out = (2 * sample_topo.intermediate_size) if sample_topo.has_gate else sample_topo.intermediate_size
        per_exp_bf16_mb = ((gu_out * sample_topo.hidden_size + sample_topo.hidden_size * sample_topo.intermediate_size) * elem_bytes) / _MB
        per_exp_slab_mb = (sample_topo.param_count_per_expert * flat_nf4_b) / _MB
        b_tile = 4 if slot.usable_mem_mb < 16000 else 8
        strata_tile_workspace_mb = min(180.0, max(4.0, (2 * b_tile * per_exp_slab_mb) + (b_tile * per_exp_bf16_mb)))
    else:
        strata_tile_workspace_mb = 0.0
    embed_mb = (spec.embed_param_count * elem_bytes) / _MB
    lm_head_mb = (spec.lm_head_param_count * elem_bytes + spec.norm_param_count * elem_bytes) / _MB
    # 512-token chunked FP32 cross-entropy workspace (~2 * chunk_size * vocab_size * 4 bytes)
    chunked_ce_workspace_mb = max(4.0, (2.0 * _CHUNKED_CE_CHUNK_SIZE * spec.vocab_size * 4.0) / _MB)

    # Backend runtime & allocator scratchpad overhead (bounded by usable headroom so post-context
    # free VRAM is not double-counted against small models or tight shared GPUs)
    if desc.backend == "cpu":
        runtime_overhead_mb = min(64.0, slot.usable_mem_mb * 0.10)
    elif desc.backend == "mps":
        runtime_overhead_mb = min(512.0, desc.mem_total_mb * 0.04, slot.usable_mem_mb * 0.20)
    else:
        runtime_overhead_mb = min(768.0, max(64.0, desc.mem_total_mb * 0.035), slot.usable_mem_mb * 0.20)

    # Per-layer, per-token activation footprint (bytes):
    # No ckpt saves attention QKV/probs + MLP intermediates (~10*H + 2*I) * elem_bytes
    # With ckpt saves layer boundary tensor (~2*H) * elem_bytes
    act_no_ckpt_mb = ((10.0 * spec.hidden_size + 2.0 * spec.intermediate_size) * elem_bytes) / _MB
    act_ckpt_mb = ((2.2 * spec.hidden_size) * elem_bytes) / _MB

    rel_speed = _estimate_relative_device_speed(desc)
    # Estimate layer fwd+bwd ms for 1 microbatch of 512 tokens scaled by FLOPs
    flops_proxy = max(1e6, avg_layer_params * 6.0 * 512.0)
    base_ms = (flops_proxy / 40e12) * 1000.0 / max(0.05, rel_speed)
    if quantization_mode == "nf4":
        base_ms *= 1.18  # dequantization kernel factor
    layer_ms_no_ckpt = max(0.15, base_ms)
    layer_ms_ckpt = layer_ms_no_ckpt * 1.32

    total_step_sec = max(1e-4, (spec.num_layers * layer_ms_ckpt) / 1000.0)
    measured_tps = 512.0 / total_step_sec

    return DeviceProbeProfile(
        node_id=slot.node_id,
        device_index=desc.device_index,
        backend=desc.backend,
        usable_mem_mb=slot.usable_mem_mb,
        layer_weight_mb=layer_weight_mb,
        embed_mb=embed_mb,
        lm_head_mb=lm_head_mb,
        chunked_ce_workspace_mb=chunked_ce_workspace_mb,
        runtime_overhead_mb=runtime_overhead_mb,
        act_mb_per_layer_per_token_no_ckpt=act_no_ckpt_mb,
        act_mb_per_layer_per_token_ckpt=act_ckpt_mb,
        layer_ms_no_ckpt=layer_ms_no_ckpt,
        layer_ms_ckpt=layer_ms_ckpt,
        measured_tps=measured_tps,
        empirical=False,
        resident_layer_weight_mb=resident_layer_weight_mb,
        routed_expert_layer_mb=routed_expert_layer_mb,
        strata_tile_workspace_mb=strata_tile_workspace_mb,
        ram_free_mb=slot.ram_free_mb,
        nvme_read_mbps=slot.nvme_read_mbps,
        nvme_cache_dir=slot.nvme_cache_dir,
        is_server_pc=slot.is_server_pc,
    )


def run_pass1_two_layer_probe(
    spec: ModelArchitectureSpec,
    slot: DeviceSlot,
    backend: DeviceBackend,
    *,
    compute_dtype: ComputeDtype,
    quantization_mode: QuantizationMode,
    lora_config: LoraConfigSpec,
    probe_seq_len: int = 128,
) -> DeviceProbeProfile:
    """Pass 1: Live 2-layer empirical forward+backward memory and timing probe on actual hardware."""
    analytical = estimate_probe_from_device_spec(
        spec,
        slot,
        compute_dtype=compute_dtype,
        quantization_mode=quantization_mode,
        lora_config=lora_config,
    )
    device_index = slot.descriptor.device_index
    device = backend.torch_device(device_index)
    n_probe_layers = min(2, spec.num_layers)
    seq_len = max(16, min(int(probe_seq_len), spec.max_position_embeddings))

    # Build a miniature 2-layer config clone for fast empirical hardware probing
    mini_cfg = copy.deepcopy(spec.config)
    for attr in ("num_hidden_layers", "n_layer", "num_layers"):
        if hasattr(mini_cfg, attr):
            setattr(mini_cfg, attr, n_probe_layers)
    if hasattr(mini_cfg, "layer_types") and isinstance(mini_cfg.layer_types, (list, tuple)):
        mini_cfg.layer_types = list(mini_cfg.layer_types)[:n_probe_layers]

    # Pass 1 OOM guard: clamp huge MoE expert banks when 2-layer un-offloaded probe > 45% usable VRAM
    est_probe_w_mb = n_probe_layers * analytical.layer_weight_mb + analytical.embed_mb + analytical.lm_head_mb
    if spec.is_moe and est_probe_w_mb > (0.45 * float(slot.usable_mem_mb)):
        top_k = max(
            1,
            int(
                getattr(mini_cfg, "num_experts_per_tok", None)
                or getattr(mini_cfg, "top_k", None)
                or getattr(mini_cfg, "num_selected_experts", None)
                or 2
            ),
        )
        for e_attr in ("num_local_experts", "num_experts", "n_routed_experts", "moe_num_experts"):
            cur_e = getattr(mini_cfg, e_attr, None)
            if isinstance(cur_e, int) and cur_e > max(top_k * 2, 4):
                clamped_e = min(cur_e, max(top_k * 2, 4))
                setattr(mini_cfg, e_attr, clamped_e)
                # Reconcile DeepSeek-V3/V4 grouped-routing invariants (`n_routed_experts % n_group == 0`).
                n_grp = getattr(mini_cfg, "n_group", None)
                if isinstance(n_grp, int) and n_grp > 1:
                    new_grp = math.gcd(n_grp, clamped_e) or 1
                    setattr(mini_cfg, "n_group", new_grp)
                    topk_grp = getattr(mini_cfg, "topk_group", None)
                    if isinstance(topk_grp, int) and topk_grp > new_grp:
                        setattr(mini_cfg, "topk_group", new_grp)

    backend.empty_cache(device_index)
    backend.synchronize(device_index)
    mem_before_mb, _, _ = backend.memory_stats_mb(device_index)

    mini_spec = copy.copy(spec)
    mini_spec.config = mini_cfg
    mini_spec.num_layers = n_probe_layers
    mini_spec.model_dir = None
    mini_spec.safetensors_weight_map = {}

    stage = load_pipeline_stage(
        mini_spec,
        stage_index=0,
        num_stages=1,
        layer_start=0,
        layer_end=n_probe_layers,
        device=device,
        compute_dtype=compute_dtype,
        quantization_mode=quantization_mode,
        lora_config=lora_config,
        grad_checkpointing=False,
        backend=backend,
    )
    stage.train()
    backend.synchronize(device_index)
    mem_after_weights_mb, _, _ = backend.memory_stats_mb(device_index)

    input_ids = torch.randint(0, max(2, spec.vocab_size), (1, seq_len), device=device, dtype=torch.long)
    labels = input_ids.clone()
    opt = torch.optim.AdamW(stage.trainable_parameters(), lr=1e-4)

    def _measure_mode(use_ckpt: bool) -> tuple[float, float]:
        stage.set_gradient_checkpointing(use_ckpt)
        backend.empty_cache(device_index)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        # Warmup
        opt.zero_grad(set_to_none=True)
        out = stage(input_ids=input_ids, labels=labels, chunk_size=_CHUNKED_CE_CHUNK_SIZE)
        assert out.loss is not None
        out.loss.backward()
        opt.zero_grad(set_to_none=True)
        backend.synchronize(device_index)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        out = stage(input_ids=input_ids, labels=labels, chunk_size=_CHUNKED_CE_CHUNK_SIZE)
        assert out.loss is not None
        out.loss.backward()
        backend.synchronize(device_index)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        opt.zero_grad(set_to_none=True)

        if device.type == "cuda":
            peak_mb = torch.cuda.max_memory_allocated(device) / _MB
        else:
            used_now, _, _ = backend.memory_stats_mb(device_index)
            peak_mb = float(max(0, used_now - mem_before_mb))
        return elapsed_ms, peak_mb

    try:
        ms_no_ckpt, peak_no_ckpt_mb = _measure_mode(False)
        ms_ckpt, peak_ckpt_mb = _measure_mode(True)
    finally:
        del opt, stage, input_ids, labels
        backend.empty_cache(device_index)

    measured_layer_ms_no_ckpt = max(0.05, ms_no_ckpt / max(1, n_probe_layers))
    measured_layer_ms_ckpt = max(measured_layer_ms_no_ckpt * 1.05, ms_ckpt / max(1, n_probe_layers))

    # Blend empirical activation delta with analytical floor (protects against allocator caching noise)
    weight_delta_mb = max(0.0, float(mem_after_weights_mb - mem_before_mb))
    act_delta_no_ckpt = max(0.0, peak_no_ckpt_mb - weight_delta_mb)
    act_delta_ckpt = max(0.0, peak_ckpt_mb - weight_delta_mb)
    emp_act_no_ckpt = act_delta_no_ckpt / max(1, n_probe_layers * seq_len)
    emp_act_ckpt = act_delta_ckpt / max(1, n_probe_layers * seq_len)

    act_no_ckpt = max(analytical.act_mb_per_layer_per_token_no_ckpt, emp_act_no_ckpt)
    act_ckpt = max(analytical.act_mb_per_layer_per_token_ckpt, min(act_no_ckpt, emp_act_ckpt))

    total_est_sec = max(1e-4, (spec.num_layers * measured_layer_ms_ckpt) / 1000.0)
    measured_tps = float(seq_len) / total_est_sec

    # Pass 1 already initialized the backend context; only reserve modest allocator fragmentation margin
    emp_runtime_overhead_mb = min(analytical.runtime_overhead_mb, max(16.0, slot.usable_mem_mb * 0.10))

    return DeviceProbeProfile(
        node_id=slot.node_id,
        device_index=device_index,
        backend=slot.descriptor.backend,
        usable_mem_mb=slot.usable_mem_mb,
        layer_weight_mb=analytical.layer_weight_mb,
        embed_mb=analytical.embed_mb,
        lm_head_mb=analytical.lm_head_mb,
        chunked_ce_workspace_mb=analytical.chunked_ce_workspace_mb,
        runtime_overhead_mb=emp_runtime_overhead_mb,
        act_mb_per_layer_per_token_no_ckpt=act_no_ckpt,
        act_mb_per_layer_per_token_ckpt=act_ckpt,
        layer_ms_no_ckpt=measured_layer_ms_no_ckpt,
        layer_ms_ckpt=measured_layer_ms_ckpt,
        measured_tps=measured_tps,
        empirical=True,
        resident_layer_weight_mb=analytical.resident_layer_weight_mb,
        routed_expert_layer_mb=analytical.routed_expert_layer_mb,
        strata_tile_workspace_mb=analytical.strata_tile_workspace_mb,
        ram_free_mb=analytical.ram_free_mb,
        nvme_read_mbps=analytical.nvme_read_mbps,
        nvme_cache_dir=analytical.nvme_cache_dir,
        is_server_pc=analytical.is_server_pc,
    )


def _zipf_tier_miss_rates(
    vram_cache_mb: float,
    ram_cache_mb: float,
    stage_expert_mb: float,
    *,
    num_experts_total: int,
    zipf_s: float = 0.78,
) -> tuple[float, float, float]:
    """Closed-form Zipf CDF returning `(vram_hit_frac, ram_hit_frac, nvme_miss_frac)`."""
    if stage_expert_mb <= 1e-6 or num_experts_total <= 0:
        return (1.0, 0.0, 0.0)
    k_vram = min(num_experts_total, int(math.floor(max(0.0, vram_cache_mb) / max(1e-6, stage_expert_mb) * num_experts_total)))
    k_ram_end = min(
        num_experts_total,
        k_vram + int(math.floor(max(0.0, ram_cache_mb) / max(1e-6, stage_expert_mb) * num_experts_total)),
    )
    if k_vram >= num_experts_total:
        return (1.0, 0.0, 0.0)
    # Fast generalized harmonic approximation H(k, s)
    def _harm(k: int) -> float:
        if k <= 0:
            return 0.0
        if k <= 64:
            return sum((i ** (-zipf_s)) for i in range(1, k + 1))
        return ((k ** (1.0 - zipf_s)) - 1.0) / (1.0 - zipf_s) + 0.5 + 0.5 * (k ** (-zipf_s))

    h_tot = max(1e-9, _harm(num_experts_total))
    v_hit = min(1.0, _harm(k_vram) / h_tot)
    vr_hit = min(1.0, _harm(k_ram_end) / h_tot)
    r_hit = max(0.0, vr_hit - v_hit)
    n_miss = max(0.0, 1.0 - vr_hit)
    return (v_hit, r_hit, n_miss)


def _stage_memory_and_time(
    spec: ModelArchitectureSpec,
    profile: DeviceProbeProfile,
    *,
    stage_index: int,
    num_stages: int,
    num_layers: int,
    grad_ckpt: bool,
    micro_batch_size: int,
    max_seq_len: int,
    workload: WorkloadType,
    compute_dtype: ComputeDtype,
    grpo_decode_microbatch: int,
    grpo_max_gen_tokens: int,
    goodput_mbps: float,
    rtt_ms: float,
    strata_active: bool = False,
    strata_ram_cache_mb_override: int = 0,
) -> tuple[float, float, int]:
    """Return `(estimated_mem_mb, estimated_stage_ms, kv_cache_budget_mb)` for a candidate stage slice."""
    is_first = stage_index == 0
    is_last = stage_index == num_stages - 1

    eff_layer_w = profile.resident_layer_weight_mb if strata_active else profile.layer_weight_mb
    strata_ws = profile.strata_tile_workspace_mb if strata_active else 0.0

    weights_mb = (
        num_layers * eff_layer_w
        + (profile.embed_mb if is_first else 0.0)
        + (profile.lm_head_mb + profile.chunked_ce_workspace_mb if is_last else 0.0)
        + profile.runtime_overhead_mb
        + strata_ws
    )
    # 1F1B holds up to (P - s) forward microbatch activations concurrently on stage s
    in_flight = num_stages - stage_index
    act_per_tok = (
        profile.act_mb_per_layer_per_token_ckpt
        if grad_ckpt
        else profile.act_mb_per_layer_per_token_no_ckpt
    )
    # DPO packs [chosen; rejected] pairs => 2x forward microbatch activation footprint
    workload_act_mult = 2.0 if workload == "dpo" else 1.0
    act_mb = in_flight * num_layers * micro_batch_size * max_seq_len * act_per_tok * workload_act_mult

    kv_mb = (
        compute_stage_kv_cache_mb(
            spec,
            num_layers_on_stage=num_layers,
            compute_dtype=compute_dtype,
            max_seq_len=max_seq_len,
            grpo_decode_microbatch=grpo_decode_microbatch,
            grpo_max_gen_tokens=grpo_max_gen_tokens,
        )
        if workload == "grpo"
        else 0
    )

    total_mem_mb = weights_mb + act_mb + float(kv_mb)

    # Compute time + inter-stage activation/grad communication time
    per_layer_ms = profile.layer_ms_ckpt if grad_ckpt else profile.layer_ms_no_ckpt
    seq_scale = max(0.25, float(max_seq_len) / 512.0)
    compute_ms = num_layers * per_layer_ms * micro_batch_size * seq_scale * workload_act_mult

    comm_ms = 0.0
    if num_stages > 1:
        # Activation bytes crossing one stage boundary (fwd + bwd)
        elem_bytes = 2 if compute_dtype != "fp32" else 4
        boundary_bytes = micro_batch_size * max_seq_len * spec.hidden_size * elem_bytes * workload_act_mult
        bytes_per_ms = max(1e-3, (goodput_mbps * 1e6 / 8.0) / 1000.0)
        comm_ms = (2.0 * boundary_bytes / bytes_per_ms) + rtt_ms

    strata_io_ms = 0.0
    if strata_active and profile.routed_expert_layer_mb > 0.0:
        vram_headroom_mb = max(0.0, float(profile.usable_mem_mb) - total_mem_mb)
        ram_cap_mb = (
            float(strata_ram_cache_mb_override)
            if strata_ram_cache_mb_override > 0
            else float(min(int(profile.ram_free_mb * 0.40), 12288))
        )
        stage_exp_mb = num_layers * profile.routed_expert_layer_mb
        e_per_layer = spec.moe_topologies[0].num_experts if spec.moe_topologies else 1
        top_k = spec.moe_topologies[0].top_k if spec.moe_topologies else 1
        _, ram_hit, nvme_miss = _zipf_tier_miss_rates(
            vram_headroom_mb,
            ram_cap_mb,
            stage_exp_mb,
            num_experts_total=max(1, num_layers * e_per_layer),
        )
        # Expected unique experts touched per layer per fwd+bwd microbatch
        active_frac = min(1.0, (micro_batch_size * max_seq_len * top_k) / max(1.0, float(e_per_layer * 4)))
        touched_mb = stage_exp_mb * max(0.05, active_frac) * 1.5
        nvme_bw = max(500.0, float(profile.nvme_read_mbps or 3500.0))
        pcie_bw = 16000.0
        # Non-linear Zipf NVMe + PCIe streaming cost (overlap factor 0.65 hides async H2D/NVMe behind GPU compute)
        nvme_ms = (touched_mb * nvme_miss / nvme_bw) * 1000.0
        h2d_ms = (touched_mb * (ram_hit + nvme_miss) / pcie_bw) * 1000.0
        strata_io_ms = 0.65 * (nvme_ms + h2d_ms)

    return total_mem_mb, compute_ms + comm_ms + strata_io_ms, kv_mb


def solve_1f1b_partition_dp(
    spec: ModelArchitectureSpec,
    profiles: Sequence[DeviceProbeProfile],
    *,
    micro_batch_size: int,
    max_seq_len: int,
    workload: WorkloadType,
    compute_dtype: ComputeDtype,
    grpo_decode_microbatch: int = 2,
    grpo_max_gen_tokens: int = 256,
    goodput_mbps: float = 1000.0,
    rtt_ms: float = 1.0,
    strata_active: bool = False,
    strata_ram_cache_mb_override: int = 0,
) -> list[StageCalibrationDetail] | None:
    """Pass 2 exact O(P * L^2) 1D DP joint memory+compute partitioner with per-stage `grad_ckpt_s`."""
    P = len(profiles)
    L = spec.num_layers
    if P < 1 or L < P:
        return None

    # dp[s][k] = (bottleneck_ms, total_ms, -min_headroom_ratio) for stages 0..s covering layers [0, k)
    inf = (float("inf"), float("inf"), float("inf"))
    dp: list[list[tuple[float, float, float]]] = [[inf] * (L + 1) for _ in range(P)]
    parent: list[list[tuple[int, bool, float, float, int] | None]] = [[None] * (L + 1) for _ in range(P)]

    def _best_ckpt_choice(
        s: int,
        n_layers: int,
    ) -> tuple[bool, float, float, int] | None:
        # Prefer grad_ckpt=False when it fits (higher throughput); fall back to grad_ckpt=True per stage
        for ckpt in (False, True):
            mem_mb, stage_ms, kv_mb = _stage_memory_and_time(
                spec,
                profiles[s],
                stage_index=s,
                num_stages=P,
                num_layers=n_layers,
                grad_ckpt=ckpt,
                micro_batch_size=micro_batch_size,
                max_seq_len=max_seq_len,
                workload=workload,
                compute_dtype=compute_dtype,
                grpo_decode_microbatch=grpo_decode_microbatch,
                grpo_max_gen_tokens=grpo_max_gen_tokens,
                goodput_mbps=goodput_mbps,
                rtt_ms=rtt_ms,
                strata_active=strata_active,
                strata_ram_cache_mb_override=strata_ram_cache_mb_override,
            )
            if mem_mb <= float(profiles[s].usable_mem_mb):
                return (ckpt, mem_mb, stage_ms, kv_mb)
        return None

    # Base case: stage 0 covers [0, k) for k in 1 .. L - (P - 1)
    for k in range(1, L - (P - 1) + 1):
        choice = _best_ckpt_choice(0, k)
        if choice is None:
            continue
        ckpt, mem_mb, stage_ms, kv_mb = choice
        headroom = (profiles[0].usable_mem_mb - mem_mb) / max(1.0, float(profiles[0].usable_mem_mb))
        dp[0][k] = (stage_ms, stage_ms, -headroom)
        parent[0][k] = (0, ckpt, mem_mb, stage_ms, kv_mb)

    # Transitions: stage s covers [prev_k, k)
    for s in range(1, P):
        min_k = s + 1
        max_k = L - (P - 1 - s)
        for k in range(min_k, max_k + 1):
            for prev_k in range(s, k):
                prev_cost = dp[s - 1][prev_k]
                if math.isinf(prev_cost[0]):
                    continue
                n_layers = k - prev_k
                choice = _best_ckpt_choice(s, n_layers)
                if choice is None:
                    continue
                ckpt, mem_mb, stage_ms, kv_mb = choice
                headroom = (profiles[s].usable_mem_mb - mem_mb) / max(1.0, float(profiles[s].usable_mem_mb))
                cand_cost = (
                    max(prev_cost[0], stage_ms),
                    prev_cost[1] + stage_ms,
                    max(prev_cost[2], -headroom),
                )
                if cand_cost < dp[s][k]:
                    dp[s][k] = cand_cost
                    parent[s][k] = (prev_k, ckpt, mem_mb, stage_ms, kv_mb)

    if math.isinf(dp[P - 1][L][0]):
        return None

    # Backtrack optimal stages
    details: list[StageCalibrationDetail] = []
    cursor = L
    for s in range(P - 1, -1, -1):
        rec = parent[s][cursor]
        assert rec is not None
        prev_k, ckpt, mem_mb, stage_ms, kv_mb = rec
        prof = profiles[s]
        details.append(
            StageCalibrationDetail(
                stage_index=s,
                node_id=prof.node_id,
                device_index=prof.device_index,
                backend=prof.backend,
                layer_start=prev_k,
                layer_end=cursor,
                grad_checkpointing=ckpt,
                micro_batch_size=micro_batch_size,
                grad_accum_steps=1,
                estimated_mem_mb=round(mem_mb, 2),
                usable_mem_mb=prof.usable_mem_mb,
                kv_cache_budget_mb=kv_mb,
                estimated_stage_ms=round(stage_ms, 3),
                strata_vram_cache_mb=max(0, int(prof.usable_mem_mb - mem_mb)) if strata_active else 0,
            )
        )
        cursor = prev_k
    details.reverse()
    return details


def _full_model_fits_single_device(
    spec: ModelArchitectureSpec,
    profile: DeviceProbeProfile,
    *,
    micro_batch_size: int,
    max_seq_len: int,
    workload: WorkloadType,
    compute_dtype: ComputeDtype,
    grpo_decode_microbatch: int,
    grpo_max_gen_tokens: int,
    strata_active: bool = False,
    strata_ram_cache_mb_override: int = 0,
) -> tuple[bool, bool, float, float, int]:
    """Return `(fits, grad_ckpt, est_mem_mb, est_ms, kv_mb)` for a full-model replica on one device."""
    for ckpt in (False, True):
        mem_mb, stage_ms, kv_mb = _stage_memory_and_time(
            spec,
            profile,
            stage_index=0,
            num_stages=1,
            num_layers=spec.num_layers,
            grad_ckpt=ckpt,
            micro_batch_size=micro_batch_size,
            max_seq_len=max_seq_len,
            workload=workload,
            compute_dtype=compute_dtype,
            grpo_decode_microbatch=grpo_decode_microbatch,
            grpo_max_gen_tokens=grpo_max_gen_tokens,
            goodput_mbps=10000.0,
            rtt_ms=0.0,
            strata_active=strata_active,
            strata_ram_cache_mb_override=strata_ram_cache_mb_override,
        )
        if mem_mb <= float(profile.usable_mem_mb):
            return (True, ckpt, mem_mb, stage_ms, kv_mb)
    return (False, True, float("inf"), float("inf"), 0)


def run_pass3_verification_dry_run(
    spec: ModelArchitectureSpec,
    assignment: NodeAssignment,
    backend: DeviceBackend,
    *,
    compute_dtype: ComputeDtype,
    quantization_mode: QuantizationMode,
    lora_config: LoraConfigSpec,
    max_seq_len: int,
    workload: WorkloadType,
    num_stages: int,
    source_model: nn.Module | None = None,
    strata_config: StrataOffloadConfig | None = None,
) -> tuple[bool, float, str]:
    """Pass 3: Full-stage 2-wave live forward+backward verification dry-run on real hardware."""
    device = backend.torch_device(assignment.device_index)
    backend.empty_cache(assignment.device_index)
    backend.synchronize(assignment.device_index)
    used_before_mb, _, _ = backend.memory_stats_mb(assignment.device_index)

    stage = load_pipeline_stage(
        spec,
        stage_index=assignment.stage_index,
        num_stages=num_stages,
        layer_start=assignment.layer_start,
        layer_end=assignment.layer_end,
        device=device,
        compute_dtype=compute_dtype,
        quantization_mode=quantization_mode,
        lora_config=lora_config,
        grad_checkpointing=assignment.grad_checkpointing,
        source_model=source_model,
        backend=backend,
        strata_config=strata_config if assignment.strata_active else None,
        strata_vram_cache_mb=assignment.strata_vram_cache_mb if assignment.strata_active else None,
        strata_ram_cache_mb=assignment.strata_ram_cache_mb if assignment.strata_active else None,
        strata_nvme_cache_dir=assignment.strata_nvme_cache_dir if assignment.strata_active else None,
    )
    stage.train()
    opt = torch.optim.AdamW(stage.trainable_parameters(), lr=1e-4)
    bsz = assignment.micro_batch_size
    seq_len = min(max_seq_len, spec.max_position_embeddings)

    try:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        # Execute 2 full waves matching 1F1B / replica forward+backward pressure
        saved_outputs: list[torch.Tensor] = []
        for _wave in range(2):
            if stage.is_first_stage:
                inp = torch.randint(0, max(2, spec.vocab_size), (bsz, seq_len), device=device, dtype=torch.long)
                labels = inp.clone() if stage.is_last_stage else None
                out = stage(input_ids=inp, labels=labels, chunk_size=_CHUNKED_CE_CHUNK_SIZE)
            else:
                h_in = torch.randn(
                    (bsz, seq_len, spec.hidden_size),
                    device=device,
                    dtype=stage.torch_dtype,
                    requires_grad=True,
                )
                labels = (
                    torch.randint(0, max(2, spec.vocab_size), (bsz, seq_len), device=device, dtype=torch.long)
                    if stage.is_last_stage
                    else None
                )
                out = stage(hidden_states=h_in, labels=labels, chunk_size=_CHUNKED_CE_CHUNK_SIZE)

            if stage.is_last_stage and out.loss is not None:
                out.loss.backward()
            else:
                saved_outputs.append(out.hidden_states)

        for h_out in saved_outputs:
            grad_dummy = torch.ones_like(h_out) * 1e-3
            h_out.backward(grad_dummy)

        # Verify stage-local KV decode wave when workload == "grpo"
        if workload == "grpo":
            stage.eval()
            with torch.no_grad():
                kv_cache = stage.create_kv_cache()
                if stage.is_first_stage:
                    p_ids = torch.randint(0, max(2, spec.vocab_size), (1, min(16, seq_len)), device=device)
                    stage(input_ids=p_ids, past_key_values=kv_cache, use_cache=True)
                    tok1 = torch.randint(0, max(2, spec.vocab_size), (1, 1), device=device)
                    stage(input_ids=tok1, past_key_values=kv_cache, use_cache=True)
                else:
                    h_pre = torch.randn((1, min(16, seq_len), spec.hidden_size), device=device, dtype=stage.torch_dtype)
                    stage(hidden_states=h_pre, past_key_values=kv_cache, use_cache=True)
                    h_dec = torch.randn((1, 1, spec.hidden_size), device=device, dtype=stage.torch_dtype)
                    stage(hidden_states=h_dec, past_key_values=kv_cache, use_cache=True)

        opt.zero_grad(set_to_none=True)
        backend.synchronize(assignment.device_index)
        if device.type == "cuda":
            peak_mb = torch.cuda.max_memory_allocated(device) / _MB
        elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
            peak_mb = float(torch.mps.current_allocated_memory()) / _MB
        else:
            used_after_mb, _, _ = backend.memory_stats_mb(assignment.device_index)
            peak_mb = float(max(0, used_after_mb - used_before_mb))
        return (peak_mb <= float(assignment.vram_budget_mb) * 1.05, peak_mb, "ok")
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        if "out of memory" in str(exc).lower():
            return (False, float(assignment.vram_budget_mb) * 1.2, f"oom: {exc}")
        raise
    finally:
        try:
            stage.close_strata()
        except Exception:
            pass
        del opt, stage
        backend.empty_cache(assignment.device_index)


def _flatten_device_slots(node_capabilities: Sequence[NodeCapability]) -> list[DeviceSlot]:
    """Flatten `1..N` nodes x `1..G_i` devices with Coordinator / Server PC devices placed first."""
    ordered_nodes = sorted(
        node_capabilities,
        key=lambda n: (0 if n.role == "coordinator" else 1, 0 if n.is_server_pc else 1, n.node_id),
    )
    slots: list[DeviceSlot] = []
    for node in ordered_nodes:
        for dev in sorted(node.devices, key=lambda d: d.device_index):
            slots.append(
                DeviceSlot(
                    node_id=node.node_id,
                    role=node.role,
                    descriptor=dev,
                    ram_free_mb=node.ram_free_mb,
                    nvme_read_mbps=node.nvme_read_mbps if node.nvme_read_mbps > 0 else 3500.0,
                    nvme_cache_dir=node.nvme_cache_dir or "",
                    is_server_pc=node.is_server_pc,
                )
            )
    return slots


def _compute_diloco_assignments(
    spec: ModelArchitectureSpec,
    profiles: Sequence[DeviceProbeProfile],
    *,
    global_batch_size: int,
    max_seq_len: int,
    workload: WorkloadType,
    compute_dtype: ComputeDtype,
    grpo_decode_microbatch: int,
    grpo_max_gen_tokens: int,
    strata_active: bool = False,
    strata_vram_cache_mb_override: int = 0,
    strata_ram_cache_mb_override: int = 0,
    strata_nvme_cache_dir_override: str = "",
) -> tuple[list[NodeAssignment], list[StageCalibrationDetail]] | None:
    """Plan Equal-H_sync Throughput-Weighted DiLoCo assignments across all devices."""
    n_dev = len(profiles)
    fits_info = []
    for prof in profiles:
        # Maximize local micro_batch_size that fits inside usable_mem_mb
        best_m = 0
        best_res = None
        for m in (8, 4, 2, 1):
            res = _full_model_fits_single_device(
                spec,
                prof,
                micro_batch_size=m,
                max_seq_len=max_seq_len,
                workload=workload,
                compute_dtype=compute_dtype,
                grpo_decode_microbatch=grpo_decode_microbatch,
                grpo_max_gen_tokens=grpo_max_gen_tokens,
                strata_active=strata_active,
                strata_ram_cache_mb_override=strata_ram_cache_mb_override,
            )
            if res[0]:
                best_m = m
                best_res = res
                break
        if best_res is None:
            return None
        fits_info.append((prof, best_m, best_res))

    # Throughput weights proportional to effective calibrated_tps (incorporating Strata NVMe speed when active)
    if strata_active:
        raw_tps = [
            max(1e-3, (float(max_seq_len * best_m) / max(1e-3, est_ms / 1000.0)))
            for _, best_m, (_, _, _, est_ms, _) in fits_info
        ]
    else:
        raw_tps = [max(1e-3, prof.measured_tps) for prof, _, _ in fits_info]
    total_tps = sum(raw_tps)
    weights = [t / total_tps for t in raw_tps]
    # Exact floating normalization so ClusterPlan's 1e-4 invariant always holds
    weights[-1] = max(1e-6, 1.0 - sum(weights[:-1]))

    # Allocate throughput-proportional local effective batch B_i = m_i * ga_i (identical H_sync!)
    assignments: list[NodeAssignment] = []
    details: list[StageCalibrationDetail] = []
    min_global = max(global_batch_size, n_dev)

    for idx, ((prof, best_m, (_, ckpt, est_mem_mb, est_ms, kv_mb)), w) in enumerate(
        zip(fits_info, weights)
    ):
        target_b_i = max(1, int(round(min_global * w)))
        max_m = min(best_m, target_b_i)
        m_i = max_m
        ga_i = max(1, int(math.ceil(target_b_i / m_i)))
        best_score = (m_i * ga_i - target_b_i, -m_i)
        for cand_m in range(max_m, 0, -1):
            cand_ga = max(1, int(math.ceil(target_b_i / cand_m)))
            score = (cand_m * cand_ga - target_b_i, -cand_m)
            if score < best_score:
                best_score = score
                m_i = cand_m
                ga_i = cand_ga
        v_cache = (
            (
                min(strata_vram_cache_mb_override, max(0, int(prof.usable_mem_mb - est_mem_mb)))
                if strata_vram_cache_mb_override > 0
                else max(0, int(prof.usable_mem_mb - est_mem_mb))
            )
            if strata_active
            else 0
        )
        r_cache = (
            (
                strata_ram_cache_mb_override
                if strata_ram_cache_mb_override > 0
                else min(int(prof.ram_free_mb * 0.40), 12288)
            )
            if strata_active
            else 0
        )
        nvme_dir = (strata_nvme_cache_dir_override or prof.nvme_cache_dir) if strata_active else ""
        assignments.append(
            NodeAssignment(
                node_id=prof.node_id,
                device_index=prof.device_index,
                backend=prof.backend,
                stage_index=idx,
                layer_start=0,
                layer_end=spec.num_layers,
                has_embedding=True,
                has_lm_head=True,
                grad_checkpointing=ckpt,
                micro_batch_size=m_i,
                grad_accum_steps=ga_i,
                calibrated_tps=round(raw_tps[idx], 3),
                shard_weight=w,
                vram_budget_mb=prof.usable_mem_mb,
                kv_cache_budget_mb=kv_mb,
                strata_active=strata_active,
                strata_vram_cache_mb=v_cache,
                strata_ram_cache_mb=r_cache,
                strata_nvme_cache_dir=nvme_dir,
            )
        )
        details.append(
            StageCalibrationDetail(
                stage_index=idx,
                node_id=prof.node_id,
                device_index=prof.device_index,
                backend=prof.backend,
                layer_start=0,
                layer_end=spec.num_layers,
                grad_checkpointing=ckpt,
                micro_batch_size=m_i,
                grad_accum_steps=ga_i,
                estimated_mem_mb=round(est_mem_mb, 2),
                usable_mem_mb=prof.usable_mem_mb,
                kv_cache_budget_mb=kv_mb,
                estimated_stage_ms=round(est_ms * ga_i, 3),
                strata_vram_cache_mb=v_cache,
            )
        )
    return assignments, details


def calibrate_cluster(
    spec: ModelArchitectureSpec,
    node_capabilities: Sequence[NodeCapability],
    *,
    parity: ModelParityDigest,
    workload: WorkloadType = "sft",
    trainer_backend: TrainerBackendName = "native",
    requested_parallelism: RequestedParallelism = "auto",
    max_seq_len: int = 2048,
    global_batch_size: int = 16,
    lora_config: LoraConfigSpec | None = None,
    prefer_qlora: bool = True,
    goodput_mbps: float = 1000.0,
    rtt_ms: float = 1.0,
    link_class: LinkClass = "lan_ethernet",
    diloco_sync_steps: int = 20,
    grpo_decode_microbatch: int = 2,
    grpo_max_gen_tokens: int = 256,
    expected_nodes: int | None = None,
    allow_degraded: bool = False,
    degraded_reason: str | None = None,
    run_id: str | None = None,
    verified_preflight: bool = True,
    probe_overrides: dict[tuple[str, int], DeviceProbeProfile] | None = None,
    local_backend: DeviceBackend | None = None,
    run_live_pass1: bool = False,
    run_live_pass3: bool = False,
    pass3_hook: Callable[[ClusterPlan], tuple[bool, str]] | None = None,
    source_model: nn.Module | None = None,
    strata_mode: StrataOffloadMode = "auto",
    strata_vram_cache_mb: int = 0,
    strata_ram_cache_mb: int = 0,
    strata_nvme_cache_dir: str = "",
    strata_nvme_cache_cap_gb: int = 96,
    routed_expert_lora: bool = False,
    auto_export_gguf_lora: bool = True,
    hot_reload_strata_inference: bool = True,
) -> CalibrationReport:
    """Execute full 3-pass hardware-agnostic calibration returning a frozen validated `ClusterPlan`."""
    if not node_capabilities:
        raise ValueError("node_capabilities cannot be empty.")

    resolved_lora = lora_config if lora_config is not None else LoraConfigSpec()
    slots = _flatten_device_slots(node_capabilities)
    unique_node_ids = {s.node_id for s in slots}
    resolved_expected = expected_nodes if expected_nodes is not None else len(unique_node_ids)

    if len(unique_node_ids) < resolved_expected and not allow_degraded:
        diag = DiagnosticError(
            code="CALIBRATION_MISSING_NODES",
            stage="calibrator",
            node_id=slots[0].node_id,
            message=(
                f"Expected {resolved_expected} node(s) but only {len(unique_node_ids)} reported "
                f"without allow_degraded=True."
            ),
            remediation="Verify all worker nodes joined :29500 or explicitly pass --allow-degraded.",
        )
        raise RuntimeError(diag.to_cluster_error_string())

    # Negotiate cross-vendor compute dtype, quantization, and wire codecs
    precision = negotiate_cluster_precision(
        [s.descriptor for s in slots],
        prefer_qlora=prefer_qlora,
        goodput_mbps=goodput_mbps,
        link_class=link_class,
    )
    notes: list[str] = list(precision.notes)

    # ---- PASS 1: Live 2-layer empirical device probe (or provided/analytical profile) ----
    profiles: list[DeviceProbeProfile] = []
    for slot in slots:
        if probe_overrides and slot.slot_key in probe_overrides:
            profiles.append(probe_overrides[slot.slot_key])
        elif run_live_pass1 and local_backend is not None and slot.role == "coordinator":
            profiles.append(
                run_pass1_two_layer_probe(
                    spec,
                    slot,
                    local_backend,
                    compute_dtype=precision.compute_dtype,
                    quantization_mode=precision.quantization_mode,
                    lora_config=resolved_lora,
                )
            )
        else:
            profiles.append(
                estimate_probe_from_device_spec(
                    spec,
                    slot,
                    compute_dtype=precision.compute_dtype,
                    quantization_mode=precision.quantization_mode,
                    lora_config=resolved_lora,
                )
            )

    # ---- PASS 2: Parallelism selection + exact 1D DP partitioning ----
    num_devices = len(profiles)

    def _build_candidate_plan(
        act_inflation: float = 1.0,
        force_max_m: int | None = None,
    ) -> tuple[ClusterPlan, list[StageCalibrationDetail]]:
        adj_profiles = [
            DeviceProbeProfile(
                node_id=p.node_id,
                device_index=p.device_index,
                backend=p.backend,
                usable_mem_mb=p.usable_mem_mb,
                layer_weight_mb=p.layer_weight_mb,
                embed_mb=p.embed_mb,
                lm_head_mb=p.lm_head_mb,
                chunked_ce_workspace_mb=p.chunked_ce_workspace_mb,
                runtime_overhead_mb=p.runtime_overhead_mb,
                act_mb_per_layer_per_token_no_ckpt=p.act_mb_per_layer_per_token_no_ckpt * act_inflation,
                act_mb_per_layer_per_token_ckpt=p.act_mb_per_layer_per_token_ckpt * act_inflation,
                layer_ms_no_ckpt=p.layer_ms_no_ckpt,
                layer_ms_ckpt=p.layer_ms_ckpt,
                measured_tps=p.measured_tps,
                empirical=p.empirical,
                resident_layer_weight_mb=p.resident_layer_weight_mb,
                routed_expert_layer_mb=p.routed_expert_layer_mb,
                strata_tile_workspace_mb=p.strata_tile_workspace_mb,
                ram_free_mb=p.ram_free_mb,
                nvme_read_mbps=p.nvme_read_mbps,
                nvme_cache_dir=p.nvme_cache_dir,
                is_server_pc=p.is_server_pc,
            )
            for p in profiles
        ]

        can_strata = (
            strata_mode == "auto"
            and (bool(spec.moe_topologies) or bool(spec.dense_ffn_topologies))
            and trainer_backend == "native"
        )
        offload_dense_ffn = (not bool(spec.moe_topologies)) and bool(spec.dense_ffn_topologies)
        is_wireless_or_slow = link_class in ("wifi", "mixed_lan") or rtt_ms > 5.0 or goodput_mbps < 200.0

        # Decide mode (native VRAM tried first -> zero overhead when model fits!)
        diloco_candidate = (
            _compute_diloco_assignments(
                spec,
                adj_profiles,
                global_batch_size=global_batch_size,
                max_seq_len=max_seq_len,
                workload=workload,
                compute_dtype=precision.compute_dtype,
                grpo_decode_microbatch=grpo_decode_microbatch,
                grpo_max_gen_tokens=grpo_max_gen_tokens,
                strata_active=False,
            )
            if num_devices >= 2
            else None
        )

        chosen_mode: ParallelismMode
        strata_active = False
        fit_tier: StrataFitTier = "vram_only"

        if num_devices == 1 or requested_parallelism == "solo":
            chosen_mode = "solo"
        elif trainer_backend != "native":
            chosen_mode = "weighted_diloco"
        elif requested_parallelism == "pipeline_1f1b":
            chosen_mode = "pipeline_1f1b"
        elif requested_parallelism == "weighted_diloco":
            chosen_mode = "weighted_diloco"
        else:
            if diloco_candidate is not None:
                chosen_mode = "weighted_diloco"
            elif is_wireless_or_slow and can_strata:
                chosen_mode = "weighted_diloco"
            else:
                chosen_mode = "pipeline_1f1b"

        assignments: list[NodeAssignment]
        stage_details: list[StageCalibrationDetail]
        num_microbatches: int
        resolved_global_batch = global_batch_size

        if chosen_mode == "solo":
            prof = adj_profiles[0]
            max_m_cap = force_max_m if force_max_m is not None else 8
            chosen_solo = None
            for try_strata in ((False, True) if can_strata else (False,)):
                for m in (8, 4, 2, 1):
                    if m > max_m_cap:
                        continue
                    res = _full_model_fits_single_device(
                        spec,
                        prof,
                        micro_batch_size=m,
                        max_seq_len=max_seq_len,
                        workload=workload,
                        compute_dtype=precision.compute_dtype,
                        grpo_decode_microbatch=grpo_decode_microbatch,
                        grpo_max_gen_tokens=grpo_max_gen_tokens,
                        strata_active=try_strata,
                        strata_ram_cache_mb_override=strata_ram_cache_mb,
                    )
                    if res[0]:
                        chosen_solo = (m, res, try_strata)
                        break
                if chosen_solo is not None:
                    break
            if chosen_solo is None:
                raise RuntimeError(
                    f"[CALIBRATION_OOM] Model ({spec.num_layers} layers) exceeds solo device memory "
                    f"({prof.usable_mem_mb} MB usable on {prof.node_id}:{prof.device_index})."
                )
            m_solo, (_, ckpt, est_mem_mb, est_ms, kv_mb), strata_active = chosen_solo
            v_cache = (
                (
                    min(strata_vram_cache_mb, max(0, int(prof.usable_mem_mb - est_mem_mb)))
                    if strata_vram_cache_mb > 0
                    else max(0, int(prof.usable_mem_mb - est_mem_mb))
                )
                if strata_active
                else 0
            )
            r_cache = (
                (strata_ram_cache_mb if strata_ram_cache_mb > 0 else min(int(prof.ram_free_mb * 0.40), 12288))
                if strata_active
                else 0
            )
            if strata_active:
                total_exp_mb = spec.num_layers * prof.routed_expert_layer_mb
                fit_tier = "vram_ram_hybrid" if (v_cache + r_cache) >= total_exp_mb else "vram_ram_nvme_stream"
            ga_solo = max(1, int(math.ceil(global_batch_size / m_solo)))
            resolved_global_batch = m_solo * ga_solo
            num_microbatches = ga_solo
            nvme_dir = (strata_nvme_cache_dir or prof.nvme_cache_dir) if strata_active else ""
            assignments = [
                NodeAssignment(
                    node_id=prof.node_id,
                    device_index=prof.device_index,
                    backend=prof.backend,
                    stage_index=0,
                    layer_start=0,
                    layer_end=spec.num_layers,
                    has_embedding=True,
                    has_lm_head=True,
                    grad_checkpointing=ckpt,
                    micro_batch_size=m_solo,
                    grad_accum_steps=ga_solo,
                    calibrated_tps=round(prof.measured_tps, 3),
                    shard_weight=1.0,
                    vram_budget_mb=prof.usable_mem_mb,
                    kv_cache_budget_mb=kv_mb,
                    strata_active=strata_active,
                    strata_vram_cache_mb=v_cache,
                    strata_ram_cache_mb=r_cache,
                    strata_nvme_cache_dir=nvme_dir,
                )
            ]
            stage_details = [
                StageCalibrationDetail(
                    stage_index=0,
                    node_id=prof.node_id,
                    device_index=prof.device_index,
                    backend=prof.backend,
                    layer_start=0,
                    layer_end=spec.num_layers,
                    grad_checkpointing=ckpt,
                    micro_batch_size=m_solo,
                    grad_accum_steps=ga_solo,
                    estimated_mem_mb=round(est_mem_mb, 2),
                    usable_mem_mb=prof.usable_mem_mb,
                    kv_cache_budget_mb=kv_mb,
                    estimated_stage_ms=round(est_ms, 3),
                    strata_vram_cache_mb=v_cache,
                )
            ]

        elif chosen_mode == "weighted_diloco":
            if diloco_candidate is None and can_strata:
                diloco_candidate = _compute_diloco_assignments(
                    spec,
                    adj_profiles,
                    global_batch_size=global_batch_size,
                    max_seq_len=max_seq_len,
                    workload=workload,
                    compute_dtype=precision.compute_dtype,
                    grpo_decode_microbatch=grpo_decode_microbatch,
                    grpo_max_gen_tokens=grpo_max_gen_tokens,
                    strata_active=True,
                    strata_vram_cache_mb_override=strata_vram_cache_mb,
                    strata_ram_cache_mb_override=strata_ram_cache_mb,
                    strata_nvme_cache_dir_override=strata_nvme_cache_dir,
                )
                if diloco_candidate is not None:
                    strata_active = True
                    fit_tier = "cluster_strata_diloco"
            if diloco_candidate is None:
                raise RuntimeError(
                    "[CALIBRATION_DILOCO_INFEASIBLE] Full model does not fit on every device for "
                    "weighted_diloco; select parallelism='pipeline_1f1b' or enable QLoRA NF4 / Strata offload."
                )
            assignments, stage_details = diloco_candidate
            if force_max_m is not None:
                updated_a: list[NodeAssignment] = []
                for a in assignments:
                    eff_b = a.effective_local_batch
                    new_m = min(a.micro_batch_size, force_max_m)
                    new_ga = max(1, int(math.ceil(eff_b / new_m)))
                    updated_a.append(
                        a.model_copy(
                            update={
                                "micro_batch_size": new_m,
                                "grad_accum_steps": new_ga,
                                "grad_checkpointing": True,
                            }
                        )
                    )
                assignments = updated_a
            resolved_global_batch = sum(a.effective_local_batch for a in assignments)
            num_microbatches = max(a.grad_accum_steps for a in assignments)

        else:
            # Asymmetric 1F1B Pipeline Parallelism (exact 1D DP, native pooled first -> Strata Zipf DP)
            max_m_cap = force_max_m if force_max_m is not None else 4
            solved: list[StageCalibrationDetail] | None = None
            chosen_m = 1
            for try_strata in ((False, True) if can_strata else (False,)):
                if try_strata and link_class in ("wifi", "mixed_lan"):
                    # Never run Strata 1F1B across Wi-Fi/MixedLAN; fall back to Strata DiLoCo if auto
                    if requested_parallelism == "auto":
                        diloco_fb = _compute_diloco_assignments(
                            spec,
                            adj_profiles,
                            global_batch_size=global_batch_size,
                            max_seq_len=max_seq_len,
                            workload=workload,
                            compute_dtype=precision.compute_dtype,
                            grpo_decode_microbatch=grpo_decode_microbatch,
                            grpo_max_gen_tokens=grpo_max_gen_tokens,
                            strata_active=True,
                            strata_vram_cache_mb_override=strata_vram_cache_mb,
                            strata_ram_cache_mb_override=strata_ram_cache_mb,
                            strata_nvme_cache_dir_override=strata_nvme_cache_dir,
                        )
                        if diloco_fb is not None:
                            chosen_mode = "weighted_diloco"
                            strata_active = True
                            fit_tier = "cluster_strata_diloco"
                            assignments, stage_details = diloco_fb
                            resolved_global_batch = sum(a.effective_local_batch for a in assignments)
                            num_microbatches = max(a.grad_accum_steps for a in assignments)
                            solved = stage_details
                            break
                    raise ValueError(
                        f"pipeline_1f1b with Strata offload is forbidden on link_class={link_class!r}; "
                        "use weighted_diloco with local Strata replicas."
                    )
                for m_try in (4, 2, 1):
                    if m_try > max_m_cap:
                        continue
                    cand = solve_1f1b_partition_dp(
                        spec,
                        adj_profiles,
                        micro_batch_size=m_try,
                        max_seq_len=max_seq_len,
                        workload=workload,
                        compute_dtype=precision.compute_dtype,
                        grpo_decode_microbatch=grpo_decode_microbatch,
                        grpo_max_gen_tokens=grpo_max_gen_tokens,
                        goodput_mbps=goodput_mbps,
                        rtt_ms=rtt_ms,
                        strata_active=try_strata,
                        strata_ram_cache_mb_override=strata_ram_cache_mb,
                    )
                    if cand is not None:
                        solved = cand
                        chosen_m = m_try
                        strata_active = try_strata
                        fit_tier = "cluster_strata_1f1b" if try_strata else "cluster_pooled_vram"
                        break
                if solved is not None:
                    break

            if solved is None:
                total_usable = sum(p.usable_mem_mb for p in adj_profiles)
                raise RuntimeError(
                    f"[CALIBRATION_1F1B_INFEASIBLE] Cannot partition {spec.num_layers} layers across "
                    f"{num_devices} devices (combined usable memory={total_usable} MB, "
                    f"workload={workload}, max_seq_len={max_seq_len}, quant={precision.quantization_mode})."
                )

            if chosen_mode == "pipeline_1f1b":
                P = len(solved)
                min_M = 4 * P
                num_microbatches = max(min_M, int(math.ceil(global_batch_size / chosen_m)))
                resolved_global_batch = num_microbatches * chosen_m
                stage_details = solved
                assignments = [
                    NodeAssignment(
                        node_id=d.node_id,
                        device_index=d.device_index,
                        backend=d.backend,
                        stage_index=d.stage_index,
                        layer_start=d.layer_start,
                        layer_end=d.layer_end,
                        has_embedding=(d.stage_index == 0),
                        has_lm_head=(d.stage_index == P - 1),
                        grad_checkpointing=d.grad_checkpointing,
                        micro_batch_size=chosen_m,
                        grad_accum_steps=1,
                        calibrated_tps=round(adj_profiles[d.stage_index].measured_tps, 3),
                        shard_weight=1.0 / P,
                        vram_budget_mb=d.usable_mem_mb,
                        kv_cache_budget_mb=d.kv_cache_budget_mb,
                        strata_active=strata_active,
                        strata_vram_cache_mb=(
                            min(strata_vram_cache_mb, d.strata_vram_cache_mb)
                            if (strata_active and strata_vram_cache_mb > 0)
                            else d.strata_vram_cache_mb
                        ),
                        strata_ram_cache_mb=(
                            (
                                strata_ram_cache_mb
                                if strata_ram_cache_mb > 0
                                else min(int(adj_profiles[d.stage_index].ram_free_mb * 0.40), 12288)
                            )
                            if strata_active
                            else 0
                        ),
                        strata_nvme_cache_dir=(
                            (strata_nvme_cache_dir or adj_profiles[d.stage_index].nvme_cache_dir)
                            if strata_active
                            else ""
                        ),
                    )
                    for d in solved
                ]

        P_plan = len(assignments)
        worker_outbound_only = (chosen_mode != "pipeline_1f1b") or (len(unique_node_ids) <= 2)
        chunk_bytes = (
            4 * 1024 * 1024
            if link_class == "direct_ethernet"
            else (2 * 1024 * 1024 if link_class == "lan_ethernet" else 512 * 1024)
        )
        transport_cfg = TransportConfig(
            mode="nat_tcp",
            fwd_codec=precision.fwd_codec,
            bwd_codec=precision.bwd_codec,
            coll_codec=precision.coll_codec,
            chunk_size_bytes=chunk_bytes,
            replay_ring_min_frames=max(4, 2 * P_plan),
            worker_outbound_only=worker_outbound_only,
            active_link_class=link_class,
            measured_rtt_ms=rtt_ms,
            measured_goodput_mbps=goodput_mbps,
            collective_backend="none",
        )
        strata_cfg = StrataOffloadConfig(
            mode=strata_mode,
            active=strata_active,
            fit_tier=fit_tier,
            vram_cache_mb=strata_vram_cache_mb,
            ram_cache_mb=strata_ram_cache_mb,
            nvme_cache_dir=strata_nvme_cache_dir,
            nvme_cache_cap_gb=strata_nvme_cache_cap_gb,
            routed_expert_lora=routed_expert_lora,
            offload_dense_ffn=offload_dense_ffn if strata_active else False,
            auto_export_gguf_lora=auto_export_gguf_lora,
            hot_reload_strata_inference=hot_reload_strata_inference,
        )

        plan = ClusterPlan(
            plan_id=f"plan-{uuid.uuid4().hex[:12]}",
            run_id=run_id or f"run-{uuid.uuid4().hex[:12]}",
            workload=workload,
            trainer_backend=trainer_backend,
            parallelism_mode=chosen_mode,
            compute_dtype=precision.compute_dtype,
            quantization_mode=precision.quantization_mode,
            transport=transport_cfg,
            parity=parity,
            device_assignments=assignments,
            expected_nodes=resolved_expected,
            allow_degraded=allow_degraded,
            degraded_reason=degraded_reason,
            global_batch_size=resolved_global_batch,
            num_microbatches=num_microbatches,
            max_seq_len=max_seq_len,
            diloco_sync_steps=diloco_sync_steps,
            lora_config=resolved_lora,
            strata_offload=strata_cfg,
            verified_preflight=verified_preflight,
        )
        return plan, stage_details

    # ---- PASS 3: Full-stage 2-wave verification dry-run with closed-loop step-down retries ----
    pass3_verified = False
    pass3_retries = 0
    act_inflation = 1.0
    force_max_m: int | None = None

    plan, stage_details = _build_candidate_plan(act_inflation=act_inflation, force_max_m=force_max_m)

    if pass3_hook is not None or (run_live_pass3 and local_backend is not None):
        for attempt in range(3):
            if pass3_hook is not None:
                ok, msg = pass3_hook(plan)
            else:
                assert local_backend is not None
                ok, peak_mb, msg = run_pass3_verification_dry_run(
                    spec,
                    plan.device_assignments[0],
                    local_backend,
                    compute_dtype=plan.compute_dtype,
                    quantization_mode=plan.quantization_mode,
                    lora_config=resolved_lora,
                    max_seq_len=plan.max_seq_len,
                    workload=plan.workload,
                    num_stages=len(plan.device_assignments) if plan.parallelism_mode == "pipeline_1f1b" else 1,
                    source_model=source_model,
                    strata_config=plan.strata_offload if plan.strata_offload.active else None,
                )
                notes.append(f"Pass 3 dry-run attempt {attempt + 1}: peak={peak_mb:.1f} MB ({msg})")

            if ok:
                pass3_verified = True
                break

            pass3_retries += 1
            notes.append(f"Pass 3 verification failed ({msg}); stepping down and replanning (retry {pass3_retries}).")
            act_inflation *= 1.5
            cur_m = max(a.micro_batch_size for a in plan.device_assignments)
            force_max_m = max(1, cur_m // 2)
            plan, stage_details = _build_candidate_plan(
                act_inflation=act_inflation,
                force_max_m=force_max_m,
            )

        if not pass3_verified:
            raise RuntimeError(
                f"[CALIBRATION_PASS3_FAILED] Dry-run verification failed after {pass3_retries} step-down retries."
            )

    return CalibrationReport(
        plan=plan,
        probe_profiles=profiles,
        stage_details=stage_details,
        pass3_verified=pass3_verified,
        pass3_retries=pass3_retries,
        notes=notes,
    )


__all__ = [
    "RequestedParallelism",
    "DeviceSlot",
    "DeviceProbeProfile",
    "StageCalibrationDetail",
    "CalibrationReport",
    "OomRecoveryDecision",
    "OomRecoveryController",
    "compute_stage_kv_cache_mb",
    "estimate_probe_from_device_spec",
    "run_pass1_two_layer_probe",
    "solve_1f1b_partition_dp",
    "run_pass3_verification_dry_run",
    "calibrate_cluster",
]
