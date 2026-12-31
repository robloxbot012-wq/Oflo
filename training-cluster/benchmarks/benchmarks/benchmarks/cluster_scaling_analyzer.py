"""First-principles empirical + theoretical multi-node scaling & N_max roofline model for oflo-train.

Models distributed LLM training across N = 1..64 consumer/prosumer devices over:
  - Switched LAN Ethernet (1 GbE, 2.5 GbE, 10 GbE) — full-duplex per-hop pipeline bandwidth
    AND Coordinator star-gather + star-broadcast NIC saturation in WeightedDiLoCo.
  - Direct Ethernet P2P (1 NIC, N<=2) & Daisy-Chain (2 NICs on interior nodes: 2.5 GbE, 10 GbE).
  - Wi-Fi 5 (150 Mbps AP), Wi-Fi 6 (450 Mbps AP), Wi-Fi 7 (900 Mbps AP) — shared half-duplex
    CSMA/CA wireless airtime contention, STA-AP-STA 2x relay penalty, and RTT/jitter inflation.
  - Mixed Topology (Wired Ethernet 1F1B Backbone + Wi-Fi DiLoCo Helpers).

Evaluates three parallelism strategies across 7B QLoRA, 14B QLoRA, 14B BF16, 32B QLoRA, and
70B QLoRA:
  1. `pipeline_1f1b` (Asymmetric 1F1B Pipeline Parallelism, exact bubble (P-1)/(M+P-1))
  2. `weighted_diloco` (Equal-H_sync Throughput-Weighted DiLoCo over NatTcpTransport)
  3. `hybrid_pp_plus_diloco` (Wired 1F1B islands synced via DiLoCo across islands)

Determines exact `N_max_efficient` (>= 70% scaling efficiency AND < 25% comm overhead) and
`N_max_ceiling` (exact inflection point where adding another device yields <= 0% net speedup
or hits Coordinator NIC / Wi-Fi airtime / layer count / fan-in saturation), and quantifies
architectural levers that raise `N_max`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

ParallelismStrategy = Literal["pipeline_1f1b", "weighted_diloco", "hybrid_pp_plus_diloco"]
CollectiveTopology = Literal["star", "tree", "ring"]
BroadcastCodecMode = Literal["fp32_raw", "bf16_raw", "int8_zstd"]
TopologyFamily = Literal["switched_lan", "direct_p2p", "direct_daisychain", "wifi", "mixed"]

DEFAULT_N_GRID: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64)
DEFAULT_SCAN_MAX_N: int = 64

# Current oflo_train.schemas.ClusterPlan.expected_nodes upper bound (soft schema lever).
CURRENT_SCHEMA_EXPECTED_NODES_CAP: int = 8

_MIB = 1024 * 1024
_CHUNKED_CE_TOKENS = 512


@dataclass(frozen=True)
class GpuSpec:
    """Consumer/prosumer accelerator hardware specification anchored to real silicon."""

    key: str
    name: str
    backend: Literal["cuda", "rocm", "mps", "xpu", "cpu"]
    arch_tag: str
    vram_mb: int
    mem_ceiling_ratio: float
    mem_bandwidth_gbps: float
    peak_bf16_tflops: float
    sustained_mfu_bf16: float
    sustained_mfu_qlora: float
    supports_bf16: bool
    supports_fp8: bool
    supports_nf4: bool
    tdp_w: int
    live_calibration_scale: float = 1.0

    @property
    def usable_vram_mb(self) -> int:
        return int(self.vram_mb * self.mem_ceiling_ratio)

    def effective_tflops(self, quantization: Literal["nf4", "none"]) -> float:
        mfu = self.sustained_mfu_qlora if quantization == "nf4" else self.sustained_mfu_bf16
        return max(0.5, self.peak_bf16_tflops * mfu * self.live_calibration_scale)

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["usable_vram_mb"] = self.usable_vram_mb
        return d


@dataclass(frozen=True)
class ModelProfile:
    """LLM architecture + LoRA/QLoRA memory and compute specification."""

    key: str
    name: str
    params_b: float
    num_layers: int
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    num_kv_heads: int
    head_dim: int
    quantization: Literal["nf4", "none"]
    compute_dtype: Literal["bf16", "fp16", "fp32"] = "bf16"
    lora_r: int = 16
    lora_target_modules: int = 7  # q, k, v, o, gate, up, down

    @property
    def total_params(self) -> float:
        return self.params_b * 1e9

    @property
    def lora_params_per_layer(self) -> int:
        h = self.hidden_size
        h_kv = self.num_kv_heads * self.head_dim
        inter = self.intermediate_size
        # A + B low-rank projections across q, k, v, o + SwiGLU gate, up, down
        attn = 2 * (h + h) + 2 * (h + h_kv)
        mlp = 3 * (h + inter)
        return self.lora_r * (attn + mlp)

    @property
    def total_lora_params(self) -> int:
        return self.num_layers * self.lora_params_per_layer

    def base_weight_bytes(self, effective_quant: Literal["nf4", "none"] | None = None) -> float:
        quant = self.quantization if effective_quant is None else effective_quant
        embed_params = 2.0 * self.vocab_size * self.hidden_size
        layer_params = max(0.0, self.total_params - embed_params)
        # Embeddings & lm_head stay in BF16/FP16 even in QLoRA NF4; transformer blocks use NF4 (~0.58 B/param)
        w_bytes = 0.58 if quant == "nf4" else (4.0 if self.compute_dtype == "fp32" else 2.0)
        e_bytes = 4.0 if self.compute_dtype == "fp32" else 2.0
        return layer_params * w_bytes + embed_params * e_bytes

    def lora_state_bytes_fp32(self) -> float:
        return float(self.total_lora_params) * 4.0

    def lora_delta_wire_bytes(self, codec: str) -> float:
        """Wire bytes for transmitting trainable LoRA parameters under an oflo_train codec."""
        n = float(self.total_lora_params)
        if codec == "fp32_raw":
            return n * 4.0
        if codec in ("bf16_raw", "fp16_raw"):
            return n * 2.0
        if codec in ("int8_block", "fp8_e4m3_block", "fp8_e5m2_block"):
            # 1 byte/param + 4-byte FP32 block scale per 128 elements = 1.03125 B/param
            return n * 1.03125
        if codec in ("int8_zstd", "fp8_zstd"):
            # 1.03125 B/param * ~0.82 zstd level-1 empirical compression on LoRA deltas
            return n * 0.85
        return n * 2.0

    def to_dict(self) -> dict[str, Any]:
        return {
            **dataclasses.asdict(self),
            "total_lora_params": self.total_lora_params,
            "lora_fp32_mb": round(self.lora_state_bytes_fp32() / _MIB, 2),
            "lora_int8_zstd_mb": round(self.lora_delta_wire_bytes("int8_zstd") / _MIB, 2),
            "base_weights_gb": round(self.base_weight_bytes() / (1024**3), 2),
        }


@dataclass(frozen=True)
class NetworkProfile:
    """Physical and MAC-layer network profile for a cluster interconnect."""

    key: str
    name: str
    family: TopologyFamily
    link_class: Literal["direct_ethernet", "lan_ethernet", "wifi"]
    line_rate_mbps: float
    goodput_mbps: float
    base_rtt_ms: float
    base_jitter_ms: float
    half_duplex: bool = False
    sta_to_sta_relay_factor: float = 1.0
    csma_alpha: float = 0.0
    csma_beta: float = 1.0
    rtt_contention_alpha: float = 0.03
    max_physical_nodes: int | None = None
    # Mixed Ethernet backbone + Wi-Fi helper fields
    wired_backbone_nodes: int = 0
    wired_goodput_mbps: float = 0.0
    wired_rtt_ms: float = 0.0
    wifi_ap_goodput_mbps: float = 0.0
    wifi_base_rtt_ms: float = 0.0
    wifi_base_jitter_ms: float = 0.0
    wifi_csma_alpha: float = 0.085
    wifi_csma_beta: float = 1.10
    straggler_sigma: float = 0.03
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class CalibrationAnchors:
    """Optional empirical calibration anchors loaded from live-2pc-proof.json."""

    source: str = "analytical_hardware_specs"
    direct_eth_goodput_mbps: float | None = None
    direct_eth_rtt_ms: float | None = None
    wifi_goodput_mbps: float | None = None
    wifi_rtt_ms: float | None = None
    gpu_scale_overrides: dict[str, float] = field(default_factory=dict)
    measured_2pc_diloco_speedup: float | None = None
    measured_2pc_diloco_efficiency_pct: float | None = None
    measured_2pc_1f1b_tps: float | None = None
    measured_2pc_wifi_diloco_tps: float | None = None
    measured_2pc_wifi_1f1b_tps: float | None = None
    measured_solo_rtx5080_4b_tps: float | None = None
    measured_solo_rtxpro4000_4b_tps: float | None = None
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "direct_eth_goodput_mbps": self.direct_eth_goodput_mbps,
            "direct_eth_rtt_ms": self.direct_eth_rtt_ms,
            "wifi_goodput_mbps": self.wifi_goodput_mbps,
            "wifi_rtt_ms": self.wifi_rtt_ms,
            "gpu_scale_overrides": dict(self.gpu_scale_overrides),
            "measured_2pc_diloco_speedup": self.measured_2pc_diloco_speedup,
            "measured_2pc_diloco_efficiency_pct": self.measured_2pc_diloco_efficiency_pct,
            "measured_2pc_1f1b_tps": self.measured_2pc_1f1b_tps,
            "measured_2pc_wifi_diloco_tps": self.measured_2pc_wifi_diloco_tps,
            "measured_2pc_wifi_1f1b_tps": self.measured_2pc_wifi_1f1b_tps,
            "measured_solo_rtx5080_4b_tps": self.measured_solo_rtx5080_4b_tps,
            "measured_solo_rtxpro4000_4b_tps": self.measured_solo_rtxpro4000_4b_tps,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class ScalingPoint:
    """Complete quantitative evaluation at a single (N, topology, model, strategy) point."""

    n_devices: int
    topology: str
    model: str
    strategy: ParallelismStrategy
    gpu_profile: str
    feasible: bool
    infeasible_reason: str
    pooled_vram_gb: float
    usable_vram_gb: float
    required_vram_gb: float
    min_devices_to_fit: int
    pipeline_stages: int
    diloco_islands: int
    num_microbatches: int
    h_sync: int
    bubble_pct: float
    inter_stage_hop_ms: float
    sync_time_ms: float
    compute_time_ms: float
    comm_overhead_pct: float
    straggler_overhead_pct: float
    effective_bw_per_flow_mbps: float
    csma_efficiency: float
    effective_rtt_ms: float
    effective_jitter_ms: float
    ideal_cluster_tps: float
    effective_cluster_tps: float
    speedup_vs_1dev: float
    scaling_efficiency_pct: float
    marginal_speedup_pct: float | None
    exceeds_current_schema_cap: bool
    bottleneck_driver: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class ScalingCeilingSummary:
    """Exact N_max_efficient and N_max_ceiling for a (topology, model, strategy) cell."""

    topology: str
    model: str
    strategy: ParallelismStrategy
    gpu_profile: str
    min_devices_to_fit: int
    n_max_efficient: int
    n_max_efficient_tps: float
    n_max_efficient_scaling_pct: float
    n_max_efficient_comm_pct: float
    n_max_ceiling: int
    n_max_ceiling_tps: float
    n_max_ceiling_scaling_pct: float
    n_max_ceiling_comm_pct: float
    ceiling_reason: str
    schema_capped_n_max_efficient: int
    schema_capped_n_max_ceiling: int

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class ArchitecturalLeverImpact:
    """Quantified N_max and throughput uplift from a concrete architectural lever."""

    lever_id: str
    lever_name: str
    topology: str
    model: str
    strategy: ParallelismStrategy
    baseline_n_max_efficient: int
    lever_n_max_efficient: int
    delta_n_max_efficient: int
    baseline_n_max_ceiling: int
    lever_n_max_ceiling: int
    delta_n_max_ceiling: int
    baseline_peak_tps: float
    lever_peak_tps: float
    peak_tps_gain_pct: float
    mechanism: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# ---------------------------------------------------------------------------
# Anchored Real Consumer & Prosumer Hardware Catalog
# ---------------------------------------------------------------------------

GPU_SPECS: dict[str, GpuSpec] = {
    "rtx_pro_4000_24gb": GpuSpec(
        key="rtx_pro_4000_24gb",
        name="NVIDIA RTX PRO 4000 Blackwell (24GB)",
        backend="cuda",
        arch_tag="sm_120",
        vram_mb=24467,
        mem_ceiling_ratio=0.90,
        mem_bandwidth_gbps=672.0,
        peak_bf16_tflops=120.0,
        sustained_mfu_bf16=0.38,
        sustained_mfu_qlora=0.26,
        supports_bf16=True,
        supports_fp8=True,
        supports_nf4=True,
        tdp_w=140,
    ),
    "rtx_5080_16gb": GpuSpec(
        key="rtx_5080_16gb",
        name="NVIDIA GeForce RTX 5080 (16GB)",
        backend="cuda",
        arch_tag="sm_120",
        vram_mb=16303,
        mem_ceiling_ratio=0.88,
        mem_bandwidth_gbps=960.0,
        peak_bf16_tflops=180.0,
        sustained_mfu_bf16=0.38,
        sustained_mfu_qlora=0.26,
        supports_bf16=True,
        supports_fp8=True,
        supports_nf4=True,
        tdp_w=360,
    ),
    "rtx_4090_24gb": GpuSpec(
        key="rtx_4090_24gb",
        name="NVIDIA GeForce RTX 4090 (24GB)",
        backend="cuda",
        arch_tag="sm_89",
        vram_mb=24564,
        mem_ceiling_ratio=0.90,
        mem_bandwidth_gbps=1008.0,
        peak_bf16_tflops=165.2,
        sustained_mfu_bf16=0.38,
        sustained_mfu_qlora=0.26,
        supports_bf16=True,
        supports_fp8=True,
        supports_nf4=True,
        tdp_w=450,
    ),
    "rtx_3090_24gb": GpuSpec(
        key="rtx_3090_24gb",
        name="NVIDIA GeForce RTX 3090 (24GB)",
        backend="cuda",
        arch_tag="sm_86",
        vram_mb=24576,
        mem_ceiling_ratio=0.90,
        mem_bandwidth_gbps=936.0,
        peak_bf16_tflops=71.0,
        sustained_mfu_bf16=0.35,
        sustained_mfu_qlora=0.24,
        supports_bf16=True,
        supports_fp8=False,
        supports_nf4=True,
        tdp_w=350,
    ),
    "rtx_4060_laptop_8gb": GpuSpec(
        key="rtx_4060_laptop_8gb",
        name="NVIDIA GeForce RTX 4060 Laptop (8GB)",
        backend="cuda",
        arch_tag="sm_89",
        vram_mb=8188,
        mem_ceiling_ratio=0.85,
        mem_bandwidth_gbps=256.0,
        peak_bf16_tflops=30.5,
        sustained_mfu_bf16=0.32,
        sustained_mfu_qlora=0.22,
        supports_bf16=True,
        supports_fp8=True,
        supports_nf4=True,
        tdp_w=115,
    ),
    "rx_7900_xtx_24gb": GpuSpec(
        key="rx_7900_xtx_24gb",
        name="AMD Radeon RX 7900 XTX (24GB)",
        backend="rocm",
        arch_tag="gfx1100",
        vram_mb=24576,
        mem_ceiling_ratio=0.86,
        mem_bandwidth_gbps=960.0,
        peak_bf16_tflops=122.8,
        sustained_mfu_bf16=0.28,
        sustained_mfu_qlora=0.18,
        supports_bf16=True,
        supports_fp8=False,
        supports_nf4=True,
        tdp_w=355,
    ),
    "apple_m3_max_64gb": GpuSpec(
        key="apple_m3_max_64gb",
        name="Apple M3 Max (64GB Unified)",
        backend="mps",
        arch_tag="mps_arm64",
        vram_mb=65536,
        mem_ceiling_ratio=0.75,
        mem_bandwidth_gbps=400.0,
        peak_bf16_tflops=28.4,
        sustained_mfu_bf16=0.22,
        sustained_mfu_qlora=0.14,
        supports_bf16=True,
        supports_fp8=False,
        supports_nf4=False,
        tdp_w=60,
    ),
}


# ---------------------------------------------------------------------------
# LLM Workload Profiles (7B QLoRA, 14B QLoRA/BF16, 32B QLoRA, 70B QLoRA)
# ---------------------------------------------------------------------------

MODEL_PROFILES: dict[str, ModelProfile] = {
    "7b_qlora": ModelProfile(
        key="7b_qlora",
        name="7B QLoRA (Qwen2.5-7B / Llama-3-8B NF4, r=16)",
        params_b=7.6,
        num_layers=28,
        hidden_size=3584,
        intermediate_size=18944,
        vocab_size=152064,
        num_kv_heads=4,
        head_dim=128,
        quantization="nf4",
        compute_dtype="bf16",
        lora_r=16,
    ),
    "14b_qlora": ModelProfile(
        key="14b_qlora",
        name="14B QLoRA (Qwen2.5-14B NF4, r=16)",
        params_b=14.7,
        num_layers=48,
        hidden_size=5120,
        intermediate_size=13824,
        vocab_size=152064,
        num_kv_heads=8,
        head_dim=128,
        quantization="nf4",
        compute_dtype="bf16",
        lora_r=16,
    ),
    "14b_bf16": ModelProfile(
        key="14b_bf16",
        name="14B BF16 LoRA (Qwen2.5-14B BF16, r=16)",
        params_b=14.7,
        num_layers=48,
        hidden_size=5120,
        intermediate_size=13824,
        vocab_size=152064,
        num_kv_heads=8,
        head_dim=128,
        quantization="none",
        compute_dtype="bf16",
        lora_r=16,
    ),
    "32b_qlora": ModelProfile(
        key="32b_qlora",
        name="32B QLoRA (Qwen2.5-32B NF4, r=16)",
        params_b=32.5,
        num_layers=64,
        hidden_size=5120,
        intermediate_size=27648,
        vocab_size=152064,
        num_kv_heads=8,
        head_dim=128,
        quantization="nf4",
        compute_dtype="bf16",
        lora_r=16,
    ),
    "70b_qlora": ModelProfile(
        key="70b_qlora",
        name="70B QLoRA (Llama-3.1-70B / Qwen2.5-72B NF4, r=16)",
        params_b=70.6,
        num_layers=80,
        hidden_size=8192,
        intermediate_size=28672,
        vocab_size=128256,
        num_kv_heads=8,
        head_dim=128,
        quantization="nf4",
        compute_dtype="bf16",
        lora_r=16,
    ),
}


# ---------------------------------------------------------------------------
# Network Topology Profiles
# ---------------------------------------------------------------------------

NETWORK_PROFILES: dict[str, NetworkProfile] = {
    "lan_1gbe": NetworkProfile(
        key="lan_1gbe",
        name="Switched Router LAN (1 GbE)",
        family="switched_lan",
        link_class="lan_ethernet",
        line_rate_mbps=1000.0,
        goodput_mbps=920.0,
        base_rtt_ms=0.80,
        base_jitter_ms=0.15,
        straggler_sigma=0.030,
        notes="Non-blocking full-duplex switch; Coordinator single 1GbE NIC saturates in DiLoCo star-gather/bcast.",
    ),
    "lan_2_5gbe": NetworkProfile(
        key="lan_2_5gbe",
        name="Switched Router LAN (2.5 GbE)",
        family="switched_lan",
        link_class="lan_ethernet",
        line_rate_mbps=2500.0,
        goodput_mbps=2300.0,
        base_rtt_ms=0.50,
        base_jitter_ms=0.10,
        straggler_sigma=0.028,
        notes="2.5GbE consumer/prosumer multi-gig switch; 2.5x wider Coordinator star NIC ceiling.",
    ),
    "lan_10gbe": NetworkProfile(
        key="lan_10gbe",
        name="Switched LAN (10 GbE)",
        family="switched_lan",
        link_class="lan_ethernet",
        line_rate_mbps=10000.0,
        goodput_mbps=9200.0,
        base_rtt_ms=0.25,
        base_jitter_ms=0.05,
        straggler_sigma=0.025,
        notes="10GbE SFP+/RJ45 switch; shifts bottleneck from wire bandwidth to Python serde & pipeline bubbles.",
    ),
    "direct_2_5gbe_p2p": NetworkProfile(
        key="direct_2_5gbe_p2p",
        name="Direct Ethernet P2P (2.5 GbE, 1 NIC/PC)",
        family="direct_p2p",
        link_class="direct_ethernet",
        line_rate_mbps=2500.0,
        goodput_mbps=2350.0,
        base_rtt_ms=0.30,
        base_jitter_ms=0.05,
        max_physical_nodes=2,
        straggler_sigma=0.022,
        notes="Zero-switch cable between 2 PCs with 1 onboard NIC each; physically capped at N=2.",
    ),
    "direct_2_5gbe_daisychain": NetworkProfile(
        key="direct_2_5gbe_daisychain",
        name="Direct Ethernet Daisy-Chain (2.5 GbE, 2 NICs interior)",
        family="direct_daisychain",
        link_class="direct_ethernet",
        line_rate_mbps=2500.0,
        goodput_mbps=2350.0,
        base_rtt_ms=0.30,
        base_jitter_ms=0.05,
        straggler_sigma=0.026,
        notes="Dual-NIC linear chain: dedicated 2.5GbE per 1F1B hop, but star-gather traverses multi-hop root link.",
    ),
    "direct_10gbe_daisychain": NetworkProfile(
        key="direct_10gbe_daisychain",
        name="Direct Ethernet Daisy-Chain (10 GbE, 2 NICs interior)",
        family="direct_daisychain",
        link_class="direct_ethernet",
        line_rate_mbps=10000.0,
        goodput_mbps=9400.0,
        base_rtt_ms=0.15,
        base_jitter_ms=0.03,
        straggler_sigma=0.024,
        notes="Dual-NIC 10GbE linear chain: dedicated 10GbE per 1F1B hop; multi-hop forwarding on star-gather.",
    ),
    "wifi_5": NetworkProfile(
        key="wifi_5",
        name="Wi-Fi 5 (802.11ac, 150 Mbps Shared AP)",
        family="wifi",
        link_class="wifi",
        line_rate_mbps=433.0,
        goodput_mbps=150.0,
        base_rtt_ms=18.0,
        base_jitter_ms=6.0,
        half_duplex=True,
        sta_to_sta_relay_factor=2.0,
        csma_alpha=0.140,
        csma_beta=1.15,
        rtt_contention_alpha=0.16,
        straggler_sigma=0.065,
        notes="Half-duplex CSMA/CA without UL-OFDMA; 2x STA-AP-STA relay; rapid airtime collapse as N grows.",
    ),
    "wifi_6": NetworkProfile(
        key="wifi_6",
        name="Wi-Fi 6 (802.11ax, 450 Mbps Shared AP)",
        family="wifi",
        link_class="wifi",
        line_rate_mbps=1201.0,
        goodput_mbps=450.0,
        base_rtt_ms=12.0,
        base_jitter_ms=4.0,
        half_duplex=True,
        sta_to_sta_relay_factor=2.0,
        csma_alpha=0.085,
        csma_beta=1.10,
        rtt_contention_alpha=0.12,
        straggler_sigma=0.055,
        notes="Half-duplex 802.11ax with OFDMA; 2x STA-AP-STA relay when all peers are wireless.",
    ),
    "wifi_7": NetworkProfile(
        key="wifi_7",
        name="Wi-Fi 7 (802.11be, 900 Mbps Shared AP)",
        family="wifi",
        link_class="wifi",
        line_rate_mbps=2882.0,
        goodput_mbps=900.0,
        base_rtt_ms=7.0,
        base_jitter_ms=2.5,
        half_duplex=True,
        sta_to_sta_relay_factor=2.0,
        csma_alpha=0.060,
        csma_beta=1.08,
        rtt_contention_alpha=0.09,
        straggler_sigma=0.045,
        notes="320MHz + MLO + multi-RU OFDMA; still half-duplex shared spectrum with 2x STA-AP-STA relay.",
    ),
    "mixed_eth_backbone_wifi_helpers": NetworkProfile(
        key="mixed_eth_backbone_wifi_helpers",
        name="Mixed (2x Wired 2.5GbE Backbone + Wi-Fi 6 Helpers)",
        family="mixed",
        link_class="lan_ethernet",
        line_rate_mbps=2500.0,
        goodput_mbps=2300.0,
        base_rtt_ms=0.50,
        base_jitter_ms=0.10,
        wired_backbone_nodes=2,
        wired_goodput_mbps=2300.0,
        wired_rtt_ms=0.50,
        wifi_ap_goodput_mbps=450.0,
        wifi_base_rtt_ms=12.0,
        wifi_base_jitter_ms=4.0,
        wifi_csma_alpha=0.085,
        wifi_csma_beta=1.10,
        rtt_contention_alpha=0.11,
        straggler_sigma=0.045,
        notes="Wired 2.5GbE backbone runs low-bubble 1F1B & eliminates STA-AP-STA 2x relay for Wi-Fi 6 helpers.",
    ),
}


# ---------------------------------------------------------------------------
# Pure Physics Helper Functions
# ---------------------------------------------------------------------------


def pipeline_bubble_fraction(num_stages: int, num_microbatches: int) -> float:
    """Exact 1F1B pipeline bubble fraction `(P - 1) / (M + P - 1)`."""
    p = max(1, int(num_stages))
    m = max(1, int(num_microbatches))
    if p <= 1:
        return 0.0
    return float(p - 1) / float(m + p - 1)


def compute_wifi_csma_efficiency(
    active_tx_nodes: int,
    *,
    alpha: float = 0.085,
    beta: float = 1.10,
) -> float:
    """Bianchi-derived monotonically decreasing 802.11 CSMA/CA channel efficiency in (0, 1]."""
    k = max(1, int(active_tx_nodes))
    if k <= 1:
        return 1.0
    return 1.0 / (1.0 + alpha * ((k - 1) ** beta))


def _straggler_barrier_multiplier(n_sync_peers: int, sigma: float) -> float:
    """Expected max-order-statistic straggler barrier slowdown `1 + sigma * sqrt(2 ln N)`."""
    n = max(1, int(n_sync_peers))
    if n <= 1 or sigma <= 0.0:
        return 1.0
    return 1.0 + sigma * math.sqrt(2.0 * math.log(float(n)))


def _effective_network_for_flows(
    net: NetworkProfile,
    *,
    active_tx_nodes: int,
    is_wifi_leg: bool = False,
    relay_override: float | None = None,
) -> tuple[float, float, float, float]:
    """Return `(effective_bw_per_flow_mbps, csma_eff, effective_rtt_ms, effective_jitter_ms)`."""
    k = max(1, int(active_tx_nodes))
    if net.family == "wifi" or is_wifi_leg:
        ap_bw = net.wifi_ap_goodput_mbps if net.family == "mixed" else net.goodput_mbps
        base_rtt = net.wifi_base_rtt_ms if net.family == "mixed" else net.base_rtt_ms
        base_jit = net.wifi_base_jitter_ms if net.family == "mixed" else net.base_jitter_ms
        alpha = net.wifi_csma_alpha if net.family == "mixed" else net.csma_alpha
        beta = net.wifi_csma_beta if net.family == "mixed" else net.csma_beta
        relay = (
            relay_override
            if relay_override is not None
            else (1.0 if net.family == "mixed" else net.sta_to_sta_relay_factor)
        )
        csma = compute_wifi_csma_efficiency(k, alpha=alpha, beta=beta)
        bw_per_flow = (ap_bw / max(1.0, relay)) * csma / float(k)
        eff_rtt = base_rtt * (1.0 + net.rtt_contention_alpha * ((k - 1) ** 1.25))
        eff_jit = base_jit * (1.0 + 0.35 * (k - 1))
        return bw_per_flow, csma, eff_rtt, eff_jit

    # Wired Ethernet (full-duplex switched or direct)
    incast_eff = 1.0 / (1.0 + 0.008 * max(0, k - 1) ** 1.15)
    bw_per_flow = (net.goodput_mbps * incast_eff) / float(k)
    eff_rtt = net.base_rtt_ms * (1.0 + net.rtt_contention_alpha * max(0, k - 1))
    eff_jit = net.base_jitter_ms * (1.0 + 0.12 * max(0, k - 1))
    return bw_per_flow, incast_eff, eff_rtt, eff_jit


def _select_activation_codec_bytes(
    net: NetworkProfile,
    *,
    all_fp8: bool = True,
    compute_dtype: str = "bf16",
    is_wifi_hop: bool = False,
) -> tuple[float, float]:
    """Match oflo_train.backends.base.negotiate_cluster_precision wire byte factor + serde overhead.

    Returns `(bytes_per_element, cpu_serde_ms_per_mb)`.
    """
    if is_wifi_hop or net.family == "wifi" or net.goodput_mbps < 500.0:
        # int8_zstd / fp8_zstd -> 0.85 B/elem, CPU zstd encode+decode ~2.2 ms/MB
        return 0.85, 2.2
    if net.link_class == "direct_ethernet" and net.goodput_mbps >= 1800.0:
        # bf16_raw / fp16_raw -> 2.0 B/elem, near-zero CPU serde
        return (4.0 if compute_dtype == "fp32" else 2.0), 0.15
    if all_fp8:
        # fp8_e4m3_block / fp8_e5m2_block -> 1.03125 B/elem, lightweight block quant
        return 1.03125, 0.45
    # int8_block -> 1.03125 B/elem
    return 1.03125, 0.55


# ---------------------------------------------------------------------------
# Live 2-PC Proof Calibration Ingestion
# ---------------------------------------------------------------------------


def calibrate_from_live_proof(proof_data: Mapping[str, Any]) -> CalibrationAnchors:
    """Extract empirical GPU throughput and physical link anchors from `live-2pc-proof.json`."""
    eth_bw: float | None = None
    eth_rtt: float | None = None
    wifi_bw: float | None = None
    wifi_rtt: float | None = None
    diloco_speedup: float | None = None
    diloco_eff_pct: float | None = None
    pipe_tps: float | None = None
    wifi_diloco_tps: float | None = None
    wifi_pipe_tps: float | None = None
    solo_5080_4b: float | None = None
    solo_pro4000_4b: float | None = None
    gpu_scales: dict[str, float] = {}
    notes: list[str] = []

    # 1. Structured extraction for real live-2pc-proof.json runs (skipping failed rc != 0 and solo loopbacks)
    def _extract_run_transport(run_obj: Any) -> tuple[str, float | None, float | None, float | None]:
        if not isinstance(run_obj, Mapping):
            return "", None, None, None
        if run_obj.get("coord_rc", 0) != 0 or run_obj.get("worker_rc", 0) != 0:
            return "", None, None, None
        cs = run_obj.get("coord_summary")
        if not isinstance(cs, Mapping):
            return "", None, None, None
        tps = cs.get("tokens_per_sec")
        plan = cs.get("plan")
        tr = plan.get("transport") if isinstance(plan, Mapping) else None
        if not isinstance(tr, Mapping):
            return "", None, None, float(tps) if isinstance(tps, (int, float)) else None
        lc = str(tr.get("active_link_class", "")).lower()
        bw = float(tr["measured_goodput_mbps"]) if isinstance(tr.get("measured_goodput_mbps"), (int, float)) else None
        rtt = float(tr["measured_rtt_ms"]) if isinstance(tr.get("measured_rtt_ms"), (int, float)) else None
        return lc, bw, rtt, float(tps) if isinstance(tps, (int, float)) else None

    if "run1_ethernet_pipeline_1f1b_12b" in proof_data:
        lc, bw, rtt, tps = _extract_run_transport(proof_data.get("run1_ethernet_pipeline_1f1b_12b"))
        if bw is not None and bw < 9500.0:
            eth_bw = bw
        if rtt is not None:
            eth_rtt = rtt
        if tps is not None and tps > 0:
            pipe_tps = tps

    if "run2_ethernet_weighted_diloco_4b" in proof_data:
        lc, bw, rtt, _tps = _extract_run_transport(proof_data.get("run2_ethernet_weighted_diloco_4b"))
        if eth_bw is None and bw is not None and bw < 9500.0:
            eth_bw = bw
        if eth_rtt is None and rtt is not None:
            eth_rtt = rtt

    if "run3a_wifi_weighted_diloco_4b" in proof_data:
        lc, bw, rtt, tps = _extract_run_transport(proof_data.get("run3a_wifi_weighted_diloco_4b"))
        if bw is not None and bw < 9500.0:
            wifi_bw = bw
        if rtt is not None:
            wifi_rtt = rtt
        if tps is not None and tps > 0:
            wifi_diloco_tps = tps

    if "run3b_wifi_pipeline_1f1b_12b" in proof_data:
        lc, bw, rtt, tps = _extract_run_transport(proof_data.get("run3b_wifi_pipeline_1f1b_12b"))
        if bw is not None and bw < 9500.0:
            wifi_bw = max(wifi_bw, bw) if wifi_bw is not None else bw
        if rtt is not None:
            wifi_rtt = min(wifi_rtt, rtt) if wifi_rtt is not None else rtt
        if tps is not None and tps > 0:
            wifi_pipe_tps = tps

    sp_block = proof_data.get("run2_speedup_analysis")
    if isinstance(sp_block, Mapping):
        if isinstance(sp_block.get("speedup_vs_faster_pc"), (int, float)) and sp_block["speedup_vs_faster_pc"] > 0:
            diloco_speedup = float(sp_block["speedup_vs_faster_pc"])
        if isinstance(sp_block.get("parallel_scaling_efficiency_pct"), (int, float)) and sp_block["parallel_scaling_efficiency_pct"] > 0:
            diloco_eff_pct = float(sp_block["parallel_scaling_efficiency_pct"])

    # Anchor real RTX 5080 and RTX PRO 4000 effective compute scales from live 4.78B BF16 solo runs!
    solo_block = proof_data.get("run2_solo_baselines")
    if isinstance(solo_block, Mapping):
        # 4.78B BF16 grad_ckpt=True => 6.2 * 4.78e9 = 29.636 GFLOPs/token
        flops_per_tok_4b = 6.2 * 4.78e9
        loc = solo_block.get("local_rtx5080")
        if isinstance(loc, Mapping) and loc.get("rc") == 0:
            tps = float(loc.get("steady_tokens_per_sec") or loc.get("last_step_tokens_per_sec") or 0.0)
            if tps > 0:
                solo_5080_4b = tps
                meas_tflops = (flops_per_tok_4b * tps) / 1e12
                base_tflops = GPU_SPECS["rtx_5080_16gb"].effective_tflops("none")
                scale = max(0.35, min(1.5, meas_tflops / max(1e-6, base_tflops)))
                gpu_scales["rtx_5080_16gb"] = round(scale, 4)
        rem = solo_block.get("remote_rtx_pro_4000")
        if isinstance(rem, Mapping) and rem.get("rc") == 0:
            tps = float(rem.get("steady_tokens_per_sec") or rem.get("last_step_tokens_per_sec") or 0.0)
            if tps > 0:
                solo_pro4000_4b = tps
                meas_tflops = (flops_per_tok_4b * tps) / 1e12
                base_tflops = GPU_SPECS["rtx_pro_4000_24gb"].effective_tflops("none")
                scale = max(0.35, min(1.5, meas_tflops / max(1e-6, base_tflops)))
                gpu_scales["rtx_pro_4000_24gb"] = round(scale, 4)

    # 2. Generic fallback walk for compact/mock proof dicts (ignoring solo loopback 10000 Mbps)
    def _walk_extract(obj: Any, path_hint: str = "") -> None:
        nonlocal eth_bw, eth_rtt, wifi_bw, wifi_rtt, diloco_speedup, pipe_tps
        if isinstance(obj, Mapping):
            low_hint = path_hint.lower()
            if "solo" in low_hint:
                return
            is_wifi = "wifi" in low_hint or str(obj.get("link_class", "")).lower() == "wifi"
            is_eth = (
                "eth" in low_hint
                or "direct" in low_hint
                or str(obj.get("link_class", "")).lower() == "direct_ethernet"
            )
            for k in ("goodput_mbps", "measured_goodput_mbps"):
                if k in obj and isinstance(obj[k], (int, float)) and 0 < obj[k] < 9500.0:
                    val = float(obj[k])
                    if is_wifi and wifi_bw is None:
                        wifi_bw = val
                    elif is_eth and eth_bw is None:
                        eth_bw = val
            for k in ("rtt_ms", "measured_rtt_ms"):
                if k in obj and isinstance(obj[k], (int, float)) and obj[k] >= 0:
                    val = float(obj[k])
                    if is_wifi and wifi_rtt is None:
                        wifi_rtt = val
                    elif is_eth and eth_rtt is None:
                        eth_rtt = val
            for k in ("speedup", "diloco_speedup", "speedup_vs_faster_solo", "speedup_vs_solo", "speedup_vs_faster_pc"):
                if k in obj and isinstance(obj[k], (int, float)) and obj[k] > 0:
                    if diloco_speedup is None:
                        diloco_speedup = float(obj[k])
            if ("1f1b" in low_hint or "pipeline" in low_hint) and pipe_tps is None:
                for k in ("cluster_tps", "tokens_per_sec", "mean_tokens_per_sec"):
                    if k in obj and isinstance(obj[k], (int, float)) and obj[k] > 0:
                        pipe_tps = float(obj[k])
                        break
            for k, v in obj.items():
                _walk_extract(v, f"{path_hint}.{k}")
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                _walk_extract(item, f"{path_hint}[{idx}]")

    _walk_extract(proof_data)

    # Optional explicit calibration block if supplied directly
    cal_block = proof_data.get("gpu_calibration_scales")
    if isinstance(cal_block, Mapping):
        for gkey, scale in cal_block.items():
            if gkey in GPU_SPECS and isinstance(scale, (int, float)) and 0.2 <= float(scale) <= 3.0:
                gpu_scales[gkey] = float(scale)

    if eth_bw is not None:
        notes.append(f"Anchored Direct Ethernet goodput={eth_bw:.1f} Mbps from live-2pc-proof.json")
    if eth_rtt is not None:
        notes.append(f"Observed Direct Ethernet HTTP-HMAC RTT={eth_rtt:.2f} ms (persistent TCP RTT kept sub-ms)")
    if wifi_bw is not None:
        notes.append(f"Anchored physical Wi-Fi goodput={wifi_bw:.1f} Mbps from live-2pc-proof.json")
    if wifi_rtt is not None:
        notes.append(f"Anchored physical Wi-Fi RTT={wifi_rtt:.2f} ms from live-2pc-proof.json")
    if solo_5080_4b is not None and solo_pro4000_4b is not None:
        notes.append(
            f"Anchored real silicon compute scales from live 4.78B BF16 solo runs: "
            f"RTX 5080={solo_5080_4b:.1f} tok/s (scale={gpu_scales.get('rtx_5080_16gb')}), "
            f"RTX PRO 4000={solo_pro4000_4b:.1f} tok/s (scale={gpu_scales.get('rtx_pro_4000_24gb')})"
        )
    if diloco_speedup is not None:
        notes.append(
            f"Observed live 2-PC WeightedDiLoCo speedup={diloco_speedup:.3f}x"
            + (f" ({diloco_eff_pct:.2f}% parallel eff)" if diloco_eff_pct is not None else "")
        )
    if pipe_tps is not None:
        notes.append(f"Observed live 2-PC 11.65B 1F1B Direct Eth throughput={pipe_tps:.1f} tok/s")
    if wifi_pipe_tps is not None:
        notes.append(f"Observed live 2-PC 11.65B 1F1B Wi-Fi throughput={wifi_pipe_tps:.1f} tok/s")

    return CalibrationAnchors(
        source="live-2pc-proof.json",
        direct_eth_goodput_mbps=eth_bw,
        direct_eth_rtt_ms=eth_rtt,
        wifi_goodput_mbps=wifi_bw,
        wifi_rtt_ms=wifi_rtt,
        gpu_scale_overrides=gpu_scales,
        measured_2pc_diloco_speedup=diloco_speedup,
        measured_2pc_diloco_efficiency_pct=diloco_eff_pct,
        measured_2pc_1f1b_tps=pipe_tps,
        measured_2pc_wifi_diloco_tps=wifi_diloco_tps,
        measured_2pc_wifi_1f1b_tps=wifi_pipe_tps,
        measured_solo_rtx5080_4b_tps=solo_5080_4b,
        measured_solo_rtxpro4000_4b_tps=solo_pro4000_4b,
        notes=tuple(notes),
    )


def load_live_calibration_file(proof_path: str | Path | None) -> CalibrationAnchors:
    """Load `live-2pc-proof.json` when present on disk; otherwise return analytical anchors."""
    if proof_path is None:
        return CalibrationAnchors()
    p = Path(proof_path)
    if not p.is_file():
        return CalibrationAnchors()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, Mapping):
            return calibrate_from_live_proof(raw)
    except Exception:
        pass
    return CalibrationAnchors()


# ---------------------------------------------------------------------------
# Core Roofline & Scaling Analyzer
# ---------------------------------------------------------------------------


class ClusterScalingAnalyzer:
    """First-principles distributed scaling & N_max roofline analyzer for oflo-train."""

    def __init__(
        self,
        *,
        calibration: CalibrationAnchors | None = None,
        seq_len: int = 2048,
        micro_batch_size: int = 1,
        default_num_microbatches: int = 32,
        default_h_sync: int = 20,
        diloco_local_batch_seqs: int = 1,
    ) -> None:
        self.calibration = calibration or CalibrationAnchors()
        self.seq_len = max(128, int(seq_len))
        self.micro_batch_size = max(1, int(micro_batch_size))
        self.default_num_microbatches = max(4, int(default_num_microbatches))
        self.default_h_sync = max(1, int(default_h_sync))
        self.diloco_local_batch_seqs = max(1, int(diloco_local_batch_seqs))

        # Apply live calibration overrides cleanly to copied GPU and Network catalogs
        self.gpu_specs: dict[str, GpuSpec] = {}
        for k, g in GPU_SPECS.items():
            scale = self.calibration.gpu_scale_overrides.get(k, g.live_calibration_scale)
            self.gpu_specs[k] = dataclasses.replace(g, live_calibration_scale=scale)

        self.network_profiles: dict[str, NetworkProfile] = dict(NETWORK_PROFILES)
        if self.calibration.direct_eth_goodput_mbps is not None:
            for k in ("direct_2_5gbe_p2p", "direct_2_5gbe_daisychain"):
                np = self.network_profiles[k]
                # Keep persistent TCP RTT realistic (<= 2.0ms) if probe measured HTTP-connection RTT (~15ms)
                cal_rtt = (
                    self.calibration.direct_eth_rtt_ms
                    if (self.calibration.direct_eth_rtt_ms is not None and self.calibration.direct_eth_rtt_ms <= 2.0)
                    else np.base_rtt_ms
                )
                self.network_profiles[k] = dataclasses.replace(
                    np,
                    goodput_mbps=self.calibration.direct_eth_goodput_mbps,
                    base_rtt_ms=cal_rtt,
                )
        if self.calibration.wifi_goodput_mbps is not None:
            w6 = self.network_profiles["wifi_6"]
            # Measured end-to-end 2-PC Wi-Fi goodput (~351 Mbps) with STA-AP-STA relay_factor=2.0 maps to
            # AP aggregate capacity within [350, 750] Mbps so Wi-Fi 5 (150) < Wi-Fi 6 < Wi-Fi 7 (900) holds!
            calibrated_ap = max(250.0, min(750.0, self.calibration.wifi_goodput_mbps * 1.8))
            cal_wifi_rtt = (
                max(8.0, min(16.0, self.calibration.wifi_rtt_ms))
                if self.calibration.wifi_rtt_ms is not None
                else w6.base_rtt_ms
            )
            self.network_profiles["wifi_6"] = dataclasses.replace(
                w6,
                goodput_mbps=calibrated_ap,
                base_rtt_ms=cal_wifi_rtt,
            )

    def resolve_gpu(self, gpu: str | GpuSpec) -> GpuSpec:
        return gpu if isinstance(gpu, GpuSpec) else self.gpu_specs[gpu]

    def resolve_model(self, model: str | ModelProfile) -> ModelProfile:
        return model if isinstance(model, ModelProfile) else MODEL_PROFILES[model]

    def resolve_network(self, network: str | NetworkProfile) -> NetworkProfile:
        return network if isinstance(network, NetworkProfile) else self.network_profiles[network]

    # ---- Memory & Single-Device Compute Roofline ----

    def estimate_replica_memory_mb(
        self,
        model: ModelProfile,
        gpu: GpuSpec,
        *,
        num_stages: int = 1,
        grad_checkpointing: bool = True,
        micro_batch_size: int | None = None,
        seq_len: int | None = None,
    ) -> dict[str, float]:
        """Compute exact VRAM footprint (MB) for a full replica (`P=1`) or worst-case stage (`P>1`)."""
        p = max(1, int(num_stages))
        m = self.micro_batch_size if micro_batch_size is None else int(micro_batch_size)
        s = self.seq_len if seq_len is None else int(seq_len)

        eff_quant: Literal["nf4", "none"] = (
            "nf4" if (model.quantization == "nf4" and gpu.supports_nf4) else "none"
        )
        elem_bytes = 4.0 if model.compute_dtype == "fp32" else 2.0
        w_bytes = 0.58 if eff_quant == "nf4" else elem_bytes

        embed_params = float(model.vocab_size * model.hidden_size)
        lm_head_params = float(model.vocab_size * model.hidden_size)
        layer_total_params = max(1.0, model.total_params - (embed_params + lm_head_params))
        params_per_layer = layer_total_params / float(model.num_layers)

        # Base weights + LoRA FP32 master + AdamW m & v (16 bytes/LoRA param)
        layer_weight_mb = (
            params_per_layer * w_bytes + float(model.lora_params_per_layer) * 16.0
        ) / _MIB
        embed_mb = (embed_params * elem_bytes) / _MIB
        lm_head_mb = (lm_head_params * elem_bytes) / _MIB
        # 512-token chunked FP32 cross-entropy workspace (matching calibrator.py)
        chunked_ce_mb = max(4.0, (2.0 * _CHUNKED_CE_TOKENS * model.vocab_size * 4.0) / _MIB)

        if gpu.backend == "mps":
            runtime_mb = min(512.0, gpu.vram_mb * 0.04)
        else:
            runtime_mb = min(768.0, max(128.0, gpu.vram_mb * 0.035))

        # Per-layer, per-token activation footprint (matching calibrator.py)
        if grad_checkpointing:
            act_per_layer_tok_mb = (2.2 * model.hidden_size * elem_bytes) / _MIB
            # One active layer recompute workspace
            recompute_scratch_mb = (
                (10.0 * model.hidden_size + 2.0 * model.intermediate_size) * m * s * elem_bytes
            ) / _MIB
        else:
            act_per_layer_tok_mb = (
                (10.0 * model.hidden_size + 2.0 * model.intermediate_size) * elem_bytes
            ) / _MIB
            recompute_scratch_mb = 0.0

        total_model_static_mb = (
            model.num_layers * layer_weight_mb + embed_mb + lm_head_mb + chunked_ce_mb
        )
        if p == 1:
            act_mb = model.num_layers * m * s * act_per_layer_tok_mb + recompute_scratch_mb
            total_mb = total_model_static_mb + act_mb + runtime_mb
            return {
                "total_cluster_required_mb": total_mb,
                "max_stage_required_mb": total_mb,
                "static_weights_mb": total_model_static_mb,
                "activations_mb": act_mb,
                "runtime_per_dev_mb": runtime_mb,
            }

        # For P-stage 1F1B, stage 0 holds up to P in-flight microbatches on ~L/P layers (with embed),
        # while last stage holds 1 in-flight microbatch + lm_head + chunked_ce.
        layers_per_stage = math.ceil(model.num_layers / float(p))
        stage0_act_mb = p * layers_per_stage * m * s * act_per_layer_tok_mb + recompute_scratch_mb
        stage0_mb = layers_per_stage * layer_weight_mb + embed_mb + stage0_act_mb + runtime_mb
        last_act_mb = 1 * layers_per_stage * m * s * act_per_layer_tok_mb + recompute_scratch_mb
        last_mb = (
            layers_per_stage * layer_weight_mb + lm_head_mb + chunked_ce_mb + last_act_mb + runtime_mb
        )
        # Asymmetric DP balances embed/lm_head by giving boundary stages fewer layers, so
        # cluster-wide feasibility requires pooled usable VRAM >= total static + total in-flight acts
        # AND no single non-divisible boundary (embed + 1 layer + acts) exceeds a single GPU.
        avg_in_flight = (p + 1) / 2.0
        total_act_cluster_mb = (
            avg_in_flight * model.num_layers * m * s * act_per_layer_tok_mb + p * recompute_scratch_mb
        )
        total_cluster_mb = total_model_static_mb + total_act_cluster_mb + p * runtime_mb
        min_boundary_stage_mb = (
            layer_weight_mb
            + max(embed_mb + p * m * s * act_per_layer_tok_mb, lm_head_mb + chunked_ce_mb)
            + recompute_scratch_mb
            + runtime_mb
        )
        return {
            "total_cluster_required_mb": total_cluster_mb,
            "max_stage_required_mb": max(min_boundary_stage_mb, total_cluster_mb / float(p)),
            "balanced_stage0_mb": stage0_mb,
            "balanced_last_mb": last_mb,
            "static_weights_mb": total_model_static_mb,
            "activations_mb": total_act_cluster_mb,
            "runtime_per_dev_mb": runtime_mb,
        }

    def min_devices_to_fit(self, model: ModelProfile, gpu: GpuSpec) -> int:
        """Smallest number of homogeneous devices P >= 1 needed to fit `model` in pooled VRAM."""
        usable = float(gpu.usable_vram_mb)
        for p in range(1, min(model.num_layers, 64) + 1):
            mem = self.estimate_replica_memory_mb(model, gpu, num_stages=p, grad_checkpointing=True)
            if (
                mem["total_cluster_required_mb"] <= p * usable
                and mem["max_stage_required_mb"] <= usable
            ):
                return p
        return model.num_layers + 1

    def estimate_single_device_step_ms(
        self,
        model: ModelProfile,
        gpu: GpuSpec,
        *,
        micro_batch_size: int | None = None,
        seq_len: int | None = None,
        grad_checkpointing: bool = True,
    ) -> float:
        """Roofline compute time (ms) for 1 forward+backward microbatch on 1 ideal device."""
        m = self.micro_batch_size if micro_batch_size is None else int(micro_batch_size)
        s = self.seq_len if seq_len is None else int(seq_len)
        tokens = float(m * s)

        eff_quant: Literal["nf4", "none"] = (
            "nf4" if (model.quantization == "nf4" and gpu.supports_nf4) else "none"
        )
        # LoRA training FLOPs/token: ~6.2 * N_params with grad_ckpt (fwd + recompute fwd + input bwd)
        flops_per_token = (6.2 if grad_checkpointing else 4.2) * model.total_params
        total_flops = flops_per_token * tokens

        eff_tflops = gpu.effective_tflops(eff_quant)
        t_compute_ms = (total_flops / (eff_tflops * 1e12)) * 1000.0

        # Memory-bandwidth roofline (weights read ~3x per fwd+recompute+bwd)
        weight_bytes = model.base_weight_bytes(eff_quant)
        bytes_moved = (3.0 if grad_checkpointing else 2.0) * weight_bytes
        eff_bw_gbps = gpu.mem_bandwidth_gbps * 0.72
        t_bw_ms = (bytes_moved / (eff_bw_gbps * 1e9)) * 1000.0

        return max(t_compute_ms, t_bw_ms)

    def ideal_single_device_tps(self, model: ModelProfile, gpu: GpuSpec) -> float:
        """Compute-roofline ideal tokens/sec for 1 device (assuming infinite VRAM)."""
        step_ms = self.estimate_single_device_step_ms(model, gpu, grad_checkpointing=True)
        tokens = float(self.micro_batch_size * self.seq_len)
        return tokens / max(1e-6, step_ms / 1000.0)

    # ---- Strategy Evaluators ----

    def evaluate_point(
        self,
        *,
        n_devices: int,
        topology: str | NetworkProfile,
        model: str | ModelProfile,
        strategy: ParallelismStrategy,
        gpu: str | GpuSpec = "rtx_5080_16gb",
        num_microbatches: int | None = None,
        h_sync: int | None = None,
        diloco_collective: CollectiveTopology = "star",
        diloco_bcast_codec: BroadcastCodecMode = "fp32_raw",
        island_size_override: int | None = None,
        prev_tps: float | None = None,
    ) -> ScalingPoint:
        """Evaluate exact throughput, comm overhead, bubble, and feasibility at `n_devices`."""
        n = max(1, int(n_devices))
        net = self.resolve_network(topology)
        mdl = self.resolve_model(model)
        dev = self.resolve_gpu(gpu)

        M = self.default_num_microbatches if num_microbatches is None else max(1, int(num_microbatches))
        H = self.default_h_sync if h_sync is None else max(1, int(h_sync))

        pooled_vram_gb = (n * dev.vram_mb) / 1024.0
        usable_vram_gb = (n * dev.usable_vram_mb) / 1024.0
        p_min = self.min_devices_to_fit(mdl, dev)
        tps_1 = self.ideal_single_device_tps(mdl, dev)
        ideal_tps = n * tps_1
        exceeds_schema = n > CURRENT_SCHEMA_EXPECTED_NODES_CAP

        def _infeasible(reason: str, req_gb: float, p_st: int, k_isl: int) -> ScalingPoint:
            return ScalingPoint(
                n_devices=n,
                topology=net.key,
                model=mdl.key,
                strategy=strategy,
                gpu_profile=dev.key,
                feasible=False,
                infeasible_reason=reason,
                pooled_vram_gb=round(pooled_vram_gb, 2),
                usable_vram_gb=round(usable_vram_gb, 2),
                required_vram_gb=round(req_gb, 2),
                min_devices_to_fit=p_min,
                pipeline_stages=p_st,
                diloco_islands=k_isl,
                num_microbatches=M,
                h_sync=H,
                bubble_pct=0.0,
                inter_stage_hop_ms=0.0,
                sync_time_ms=0.0,
                compute_time_ms=0.0,
                comm_overhead_pct=0.0,
                straggler_overhead_pct=0.0,
                effective_bw_per_flow_mbps=0.0,
                csma_efficiency=0.0,
                effective_rtt_ms=0.0,
                effective_jitter_ms=0.0,
                ideal_cluster_tps=round(ideal_tps, 2),
                effective_cluster_tps=0.0,
                speedup_vs_1dev=0.0,
                scaling_efficiency_pct=0.0,
                marginal_speedup_pct=None,
                exceeds_current_schema_cap=exceeds_schema,
                bottleneck_driver=reason,
            )

        # Physical topology cap (e.g., Direct Ethernet P2P single-NIC cable caps at N=2)
        if net.max_physical_nodes is not None and n > net.max_physical_nodes:
            return _infeasible(
                f"Physical topology limit: {net.name} supports max N={net.max_physical_nodes} devices.",
                req_gb=0.0,
                p_st=0,
                k_isl=0,
            )

        if strategy == "pipeline_1f1b":
            return self._eval_pipeline_1f1b(
                n=n,
                net=net,
                mdl=mdl,
                dev=dev,
                M=M,
                H=H,
                p_min=p_min,
                tps_1=tps_1,
                ideal_tps=ideal_tps,
                pooled_vram_gb=pooled_vram_gb,
                usable_vram_gb=usable_vram_gb,
                exceeds_schema=exceeds_schema,
                prev_tps=prev_tps,
                infeasible_fn=_infeasible,
            )

        if strategy == "weighted_diloco":
            return self._eval_weighted_diloco(
                n=n,
                net=net,
                mdl=mdl,
                dev=dev,
                M=M,
                H=H,
                p_min=p_min,
                tps_1=tps_1,
                ideal_tps=ideal_tps,
                pooled_vram_gb=pooled_vram_gb,
                usable_vram_gb=usable_vram_gb,
                exceeds_schema=exceeds_schema,
                collective=diloco_collective,
                bcast_codec=diloco_bcast_codec,
                prev_tps=prev_tps,
                infeasible_fn=_infeasible,
            )

        return self._eval_hybrid_pp_plus_diloco(
            n=n,
            net=net,
            mdl=mdl,
            dev=dev,
            M=M,
            H=H,
            p_min=p_min,
            tps_1=tps_1,
            ideal_tps=ideal_tps,
            pooled_vram_gb=pooled_vram_gb,
            usable_vram_gb=usable_vram_gb,
            exceeds_schema=exceeds_schema,
            collective=diloco_collective,
            bcast_codec=diloco_bcast_codec,
            island_size_override=island_size_override,
            prev_tps=prev_tps,
            infeasible_fn=_infeasible,
        )

    def _eval_pipeline_1f1b(
        self,
        *,
        n: int,
        net: NetworkProfile,
        mdl: ModelProfile,
        dev: GpuSpec,
        M: int,
        H: int,
        p_min: int,
        tps_1: float,
        ideal_tps: float,
        pooled_vram_gb: float,
        usable_vram_gb: float,
        exceeds_schema: bool,
        prev_tps: float | None,
        infeasible_fn: Any,
    ) -> ScalingPoint:
        p = n
        if p > mdl.num_layers:
            return infeasible_fn(
                f"Stage count P={p} exceeds transformer layer count L={mdl.num_layers}.",
                req_gb=0.0,
                p_st=p,
                k_isl=1,
            )

        mem = self.estimate_replica_memory_mb(mdl, dev, num_stages=p, grad_checkpointing=True)
        req_gb = mem["total_cluster_required_mb"] / 1024.0
        if p < p_min or mem["total_cluster_required_mb"] > n * dev.usable_vram_mb:
            return infeasible_fn(
                f"Insufficient pooled VRAM: need {req_gb:.1f} GB (min P={p_min}), have {usable_vram_gb:.1f} GB usable.",
                req_gb=req_gb,
                p_st=p,
                k_isl=1,
            )

        t_mb_full_ms = self.estimate_single_device_step_ms(mdl, dev, grad_checkpointing=True)
        t_stage_ms = t_mb_full_ms / float(p)
        bubble_frac = pipeline_bubble_fraction(p, M)

        if p == 1:
            eff_tps = tps_1
            return ScalingPoint(
                n_devices=1,
                topology=net.key,
                model=mdl.key,
                strategy="pipeline_1f1b",
                gpu_profile=dev.key,
                feasible=True,
                infeasible_reason="",
                pooled_vram_gb=round(pooled_vram_gb, 2),
                usable_vram_gb=round(usable_vram_gb, 2),
                required_vram_gb=round(req_gb, 2),
                min_devices_to_fit=p_min,
                pipeline_stages=1,
                diloco_islands=1,
                num_microbatches=M,
                h_sync=H,
                bubble_pct=0.0,
                inter_stage_hop_ms=0.0,
                sync_time_ms=0.0,
                compute_time_ms=round(M * t_stage_ms, 2),
                comm_overhead_pct=0.0,
                straggler_overhead_pct=0.0,
                effective_bw_per_flow_mbps=round(net.goodput_mbps, 2),
                csma_efficiency=1.0,
                effective_rtt_ms=round(net.base_rtt_ms, 3),
                effective_jitter_ms=round(net.base_jitter_ms, 3),
                ideal_cluster_tps=round(ideal_tps, 2),
                effective_cluster_tps=round(eff_tps, 2),
                speedup_vs_1dev=1.0,
                scaling_efficiency_pct=100.0,
                marginal_speedup_pct=None,
                exceeds_current_schema_cap=exceeds_schema,
                bottleneck_driver="compute_bound",
            )

        # Inter-stage hop physics:
        # - Switched LAN & Direct Daisy-Chain: full-duplex dedicated per-hop bandwidth!
        # - Wi-Fi: ALL 2*(P-1) bidirectional stage flows contend on the SAME shared half-duplex AP!
        # - Mixed: If P <= wired_backbone_nodes, all hops are 2.5GbE; if P > wired_backbone_nodes,
        #   (P - wired_backbone_nodes) hops traverse Wi-Fi 6 and bottleneck the pipeline!
        is_wifi_bottleneck = (net.family == "wifi") or (
            net.family == "mixed" and p > net.wired_backbone_nodes
        )
        if net.family == "wifi":
            # Every boundary carries FWD + BWD simultaneously across the shared AP
            active_flows = 2 * (p - 1)
            bw_per_flow, csma_eff, eff_rtt, eff_jit = _effective_network_for_flows(
                net, active_tx_nodes=active_flows, is_wifi_leg=True
            )
            overlap_eff = 0.15
        elif net.family == "mixed" and p > net.wired_backbone_nodes:
            wifi_hops = p - net.wired_backbone_nodes
            active_flows = 2 * wifi_hops
            # First Wi-Fi hop connects to wired backbone (1x air); deeper Wi-Fi hops are STA-to-STA (2x)
            relay = 1.0 if wifi_hops == 1 else 2.0
            bw_per_flow, csma_eff, eff_rtt, eff_jit = _effective_network_for_flows(
                net, active_tx_nodes=active_flows, is_wifi_leg=True, relay_override=relay
            )
            overlap_eff = 0.20
        else:
            # Switched Ethernet or Direct Daisy-Chain: 1 active FWD + 1 active BWD on full-duplex link
            bw_per_flow = net.goodput_mbps
            csma_eff = 1.0
            eff_rtt = net.base_rtt_ms
            eff_jit = net.base_jitter_ms
            overlap_eff = 0.65

        elem_bytes, serde_ms_per_mb = _select_activation_codec_bytes(
            net,
            all_fp8=dev.supports_fp8,
            compute_dtype=mdl.compute_dtype,
            is_wifi_hop=is_wifi_bottleneck,
        )
        act_bytes = float(self.micro_batch_size * self.seq_len * mdl.hidden_size) * elem_bytes
        act_mb = act_bytes / _MIB
        # Bidirectional hop cost (FWD activation + BWD gradient)
        one_way_tx_ms = (act_bytes * 8.0) / (max(1e-3, bw_per_flow) * 1e3)
        serde_ms = 2.0 * act_mb * serde_ms_per_mb
        # Propagation latency + jitter spike per hop
        hop_comm_ms = 2.0 * one_way_tx_ms + eff_rtt + 1.5 * eff_jit + serde_ms

        # Steady-state microbatch time on bottleneck stage:
        # Overlap `overlap_eff` of hop_comm_ms behind t_stage_ms; excess comm directly stalls pipeline!
        exposed_comm_per_mb_ms = max(
            hop_comm_ms * (1.0 - overlap_eff),
            hop_comm_ms - t_stage_ms * overlap_eff,
        )
        # End-of-step scalar allreduce_scalar_f64 (abort check + grad norm + loss + tokens = 4 star RTTs)
        # + warmup/cooldown propagation across (P - 1) hops
        step_scalar_sync_ms = 4.0 * (eff_rtt * (1.0 + 0.08 * (p - 1)) + eff_jit)
        # Slight layer-splitting imbalance (embed on stage 0 + lm_head/CE on stage P-1 + integer layers)
        imbalance_mult = 1.0 + 0.015 * math.log2(float(p))
        straggler_mult = _straggler_barrier_multiplier(p, net.straggler_sigma * 0.5)

        t_compute_ideal_step_ms = M * t_stage_ms
        t_bubble_ms = float(p - 1) * t_stage_ms * imbalance_mult
        t_comm_step_ms = (
            float(M + p - 1) * exposed_comm_per_mb_ms
            + float(p - 1) * (eff_rtt + eff_jit)
            + step_scalar_sync_ms
        )
        t_step_total_ms = (t_compute_ideal_step_ms * imbalance_mult + t_bubble_ms + t_comm_step_ms) * straggler_mult

        step_tokens = float(M * self.micro_batch_size * self.seq_len)
        eff_tps = step_tokens / max(1e-6, t_step_total_ms / 1000.0)
        comm_pct = 100.0 * (t_comm_step_ms * straggler_mult) / max(1e-6, t_step_total_ms)
        straggler_pct = 100.0 * (straggler_mult - 1.0) / straggler_mult
        scaling_eff = 100.0 * eff_tps / max(1e-6, ideal_tps)
        marg = None if prev_tps is None or prev_tps <= 0 else 100.0 * (eff_tps - prev_tps) / prev_tps

        if is_wifi_bottleneck and comm_pct >= 25.0:
            driver = "wifi_shared_airtime_and_jitter"
        elif comm_pct > bubble_frac * 100.0 and comm_pct >= 20.0:
            driver = "inter_stage_activation_bandwidth"
        elif bubble_frac >= 0.20:
            driver = "pipeline_bubble_P_over_M"
        else:
            driver = "compute_bound"

        return ScalingPoint(
            n_devices=n,
            topology=net.key,
            model=mdl.key,
            strategy="pipeline_1f1b",
            gpu_profile=dev.key,
            feasible=True,
            infeasible_reason="",
            pooled_vram_gb=round(pooled_vram_gb, 2),
            usable_vram_gb=round(usable_vram_gb, 2),
            required_vram_gb=round(req_gb, 2),
            min_devices_to_fit=p_min,
            pipeline_stages=p,
            diloco_islands=1,
            num_microbatches=M,
            h_sync=H,
            bubble_pct=round(bubble_frac * 100.0, 2),
            inter_stage_hop_ms=round(hop_comm_ms, 2),
            sync_time_ms=round(step_scalar_sync_ms, 2),
            compute_time_ms=round(t_compute_ideal_step_ms, 2),
            comm_overhead_pct=round(comm_pct, 2),
            straggler_overhead_pct=round(straggler_pct, 2),
            effective_bw_per_flow_mbps=round(bw_per_flow, 2),
            csma_efficiency=round(csma_eff, 4),
            effective_rtt_ms=round(eff_rtt, 3),
            effective_jitter_ms=round(eff_jit, 3),
            ideal_cluster_tps=round(ideal_tps, 2),
            effective_cluster_tps=round(eff_tps, 2),
            speedup_vs_1dev=round(eff_tps / max(1e-6, tps_1), 3),
            scaling_efficiency_pct=round(scaling_eff, 2),
            marginal_speedup_pct=None if marg is None else round(marg, 2),
            exceeds_current_schema_cap=exceeds_schema,
            bottleneck_driver=driver,
        )

    def _compute_diloco_sync_ms(
        self,
        *,
        num_peers: int,
        net: NetworkProfile,
        delta_gather_bytes: float,
        delta_bcast_bytes: float,
        lora_params: int,
        collective: CollectiveTopology,
        bcast_codec: BroadcastCodecMode,
        wired_peers_count: int = 0,
    ) -> tuple[float, float, float, float, float, str]:
        """Compute outer DiLoCo synchronization latency (ms) and effective link metrics.

        Returns `(sync_ms, bw_per_flow_mbps, csma_eff, eff_rtt_ms, eff_jit_ms, driver)`.
        """
        k_peers = max(1, int(num_peers))
        if k_peers <= 1:
            return 0.0, net.goodput_mbps, 1.0, net.base_rtt_ms, net.base_jitter_ms, "compute_bound"

        workers = k_peers - 1
        # CPU serde + FP32 outer Nesterov merge on Coordinator (star) or per-node (ring/tree)
        # Empirically ~18 ns/param for int8_zstd decode + FP32 accumulate + encode per peer stream
        serde_per_peer_ms = (float(lora_params) * 18e-9) * 1000.0
        bcast_encode_mult = 0.25 if bcast_codec == "fp32_raw" else (0.35 if bcast_codec == "bf16_raw" else 0.70)
        # Fixed-port control-plane heartbeat & scalar allreduce pressure on :29500/:29510
        fan_in_ctrl_ms = 2.0 * (workers ** 1.25)

        if net.family == "wifi":
            # All `workers` peers contend on the shared AP during gather and broadcast
            bw_per_flow, csma_eff, eff_rtt, eff_jit = _effective_network_for_flows(
                net, active_tx_nodes=workers, is_wifi_leg=True
            )
            agg_wifi_bw = bw_per_flow * float(workers)  # == (BW_AP / relay) * csma(workers)
            if collective == "star":
                wire_gather_ms = (workers * delta_gather_bytes * 8.0) / (max(1e-3, agg_wifi_bw) * 1e3)
                wire_bcast_ms = (workers * delta_bcast_bytes * 8.0) / (max(1e-3, agg_wifi_bw) * 1e3)
                cpu_ms = workers * serde_per_peer_ms * (1.0 + bcast_encode_mult)
                rtt_ms_total = (4.0 + 0.5 * workers) * (eff_rtt + eff_jit)
                driver = "wifi_ap_shared_airtime_star_saturation"
            elif collective == "tree":
                # Shared medium still serializes aggregate bytes across air, but halves hop fan-in contention
                depth = max(1.0, math.log2(float(k_peers)))
                bw_tree, csma_eff, eff_rtt, eff_jit = _effective_network_for_flows(
                    net, active_tx_nodes=max(1, min(workers, 4)), is_wifi_leg=True
                )
                agg_tree_bw = bw_tree * float(max(1, min(workers, 4)))
                wire_gather_ms = (workers * delta_gather_bytes * 8.0) / (max(1e-3, agg_tree_bw) * 1e3)
                wire_bcast_ms = (workers * delta_bcast_bytes * 8.0) / (max(1e-3, agg_tree_bw) * 1e3)
                cpu_ms = depth * serde_per_peer_ms * (1.0 + bcast_encode_mult)
                rtt_ms_total = 2.0 * depth * (eff_rtt + eff_jit)
                bw_per_flow = bw_tree
                driver = "wifi_ap_shared_airtime_tree"
            else:
                # Ring on shared Wi-Fi still moves 2*(N-1) chunks over the same shared AP radio
                wire_gather_ms = (workers * delta_gather_bytes * 8.0) / (max(1e-3, agg_wifi_bw) * 1e3)
                wire_bcast_ms = (workers * delta_gather_bytes * 8.0) / (max(1e-3, agg_wifi_bw) * 1e3)
                cpu_ms = 2.0 * serde_per_peer_ms
                rtt_ms_total = 2.0 * workers * (eff_rtt + eff_jit)
                driver = "wifi_ap_shared_airtime_ring"
            # Wi-Fi TCP RST / replay penalty probability increases at high airtime contention
            wifi_retransmit_mult = 1.0 + 0.015 * (workers ** 1.35)
            sync_ms = (wire_gather_ms + wire_bcast_ms + cpu_ms + rtt_ms_total + fan_in_ctrl_ms) * wifi_retransmit_mult
            return sync_ms, bw_per_flow, csma_eff, eff_rtt, eff_jit, driver

        if net.family == "mixed":
            n_wired = max(1, min(k_peers, wired_peers_count or net.wired_backbone_nodes))
            n_wifi = max(0, k_peers - n_wired)
            wired_workers = max(0, n_wired - 1)

            # Wired peers sync over 2.5GbE backbone
            wired_bw_flow, wired_eff, wired_rtt, wired_jit = _effective_network_for_flows(
                net, active_tx_nodes=max(1, wired_workers), is_wifi_leg=False
            )
            wired_agg = wired_bw_flow * float(max(1, wired_workers))
            wired_sync_ms = 0.0
            if wired_workers > 0:
                if collective == "ring":
                    ring_factor = 2.0 * float(n_wired - 1) / float(n_wired)
                    wired_sync_ms = (
                        ring_factor * delta_gather_bytes * 8.0 / (max(1e-3, net.wired_goodput_mbps) * 1e3)
                        + 2.0 * serde_per_peer_ms
                        + 2.0 * (n_wired - 1) * wired_rtt
                    )
                else:
                    wired_sync_ms = (
                        wired_workers * (delta_gather_bytes + delta_bcast_bytes) * 8.0 / (max(1e-3, wired_agg) * 1e3)
                        + wired_workers * serde_per_peer_ms * (1.0 + bcast_encode_mult)
                        + 4.0 * wired_rtt
                    )

            if n_wifi == 0:
                return wired_sync_ms + fan_in_ctrl_ms, wired_bw_flow, wired_eff, wired_rtt, wired_jit, "wired_backbone_sync"

            # Wi-Fi helpers sync directly to wired Coordinator (relay_factor=1.0, NO 2x STA-AP-STA penalty!)
            wifi_bw_flow, wifi_csma, wifi_rtt, wifi_jit = _effective_network_for_flows(
                net, active_tx_nodes=n_wifi, is_wifi_leg=True, relay_override=1.0
            )
            wifi_agg = wifi_bw_flow * float(n_wifi)
            wifi_wire_ms = (
                n_wifi * (delta_gather_bytes + delta_bcast_bytes) * 8.0 / (max(1e-3, wifi_agg) * 1e3)
            )
            wifi_cpu_ms = n_wifi * serde_per_peer_ms * (1.0 + bcast_encode_mult)
            wifi_rtt_total = (4.0 + 0.4 * n_wifi) * (wifi_rtt + wifi_jit)
            wifi_retransmit_mult = 1.0 + 0.010 * (n_wifi ** 1.25)
            wifi_sync_ms = (wifi_wire_ms + wifi_cpu_ms + wifi_rtt_total) * wifi_retransmit_mult
            # Wired sync overlaps partially with Wi-Fi sync on Coordinator, dominated by slower Wi-Fi leg
            total_ms = max(wired_sync_ms, wifi_sync_ms) + 0.25 * min(wired_sync_ms, wifi_sync_ms) + fan_in_ctrl_ms
            return total_ms, wifi_bw_flow, wifi_csma, wifi_rtt, wifi_jit, "mixed_wifi_helper_sync_bottleneck"

        # Switched Ethernet LAN or Direct Ethernet Daisy-Chain
        bw_per_flow, incast_eff, eff_rtt, eff_jit = _effective_network_for_flows(
            net, active_tx_nodes=workers, is_wifi_leg=False
        )
        agg_coord_bw = bw_per_flow * float(workers)  # == BW_coord * incast_eff(workers)

        if collective == "star":
            # Exact Coordinator star-gather + star-broadcast NIC saturation:
            # T_gather = (N - 1) * delta_gather / BW_coord_rx
            # T_bcast  = (N - 1) * delta_bcast  / BW_coord_tx
            wire_gather_ms = (workers * delta_gather_bytes * 8.0) / (max(1e-3, agg_coord_bw) * 1e3)
            wire_bcast_ms = (workers * delta_bcast_bytes * 8.0) / (max(1e-3, agg_coord_bw) * 1e3)
            cpu_ms = workers * serde_per_peer_ms * (1.0 + bcast_encode_mult)
            # Daisy-chain adds multi-hop store-and-forward latency across chain length
            hop_mult = float(workers) if net.family == "direct_daisychain" else 1.0
            rtt_ms_total = (4.0 + 0.25 * workers) * hop_mult * (eff_rtt + eff_jit)
            # Single-process Python GIL + socket fan-in contention superlinear tail past N=16
            fan_in_tail = 1.0 + 0.0025 * (workers ** 1.45)
            sync_ms = (wire_gather_ms + wire_bcast_ms + cpu_ms + rtt_ms_total + fan_in_ctrl_ms) * fan_in_tail
            driver = (
                "coordinator_cpu_serde_and_fanin"
                if cpu_ms > (wire_gather_ms + wire_bcast_ms)
                else "coordinator_nic_star_gather_bcast_saturation"
            )
            return sync_ms, bw_per_flow, incast_eff, eff_rtt, eff_jit, driver

        if collective == "tree":
            # Binary tree reduce + broadcast: smooth O(log2 N) depth, each node handles <= 2 children
            depth = max(1.0, math.log2(float(k_peers)))
            tree_bw = net.goodput_mbps * 0.94
            wire_ms = depth * (delta_gather_bytes + delta_bcast_bytes) * 8.0 / (max(1e-3, tree_bw) * 1e3)
            cpu_ms = depth * 2.0 * serde_per_peer_ms * (1.0 + bcast_encode_mult)
            rtt_ms_total = 2.0 * depth * (eff_rtt + eff_jit)
            sync_ms = wire_ms + cpu_ms + rtt_ms_total + 0.35 * fan_in_ctrl_ms
            return sync_ms, tree_bw / 2.0, 0.94, eff_rtt, eff_jit, "tree_allreduce_logN_depth"

        # Ring AllReduce: Bandwidth-optimal 2 * ((N - 1) / N) * delta_bytes / BW_port!
        ring_bw = net.goodput_mbps * 0.92
        ring_factor = 2.0 * float(workers) / float(k_peers)
        # Ring transmits compressed deltas in both reduce-scatter and all-gather!
        ring_bytes = delta_gather_bytes if bcast_codec == "int8_zstd" else 0.5 * (delta_gather_bytes + delta_bcast_bytes)
        wire_ms = ring_factor * ring_bytes * 8.0 / (max(1e-3, ring_bw) * 1e3)
        cpu_ms = 2.0 * serde_per_peer_ms
        # Ring latency grows linearly with 2*(N - 1) hops
        rtt_ms_total = 2.0 * float(workers) * (eff_rtt + eff_jit)
        sync_ms = wire_ms + cpu_ms + rtt_ms_total + 0.30 * fan_in_ctrl_ms
        driver = "ring_allreduce_hop_latency" if rtt_ms_total > wire_ms else "ring_allreduce_bw_optimal"
        return sync_ms, ring_bw, 0.92, eff_rtt, eff_jit, driver

    def _eval_weighted_diloco(
        self,
        *,
        n: int,
        net: NetworkProfile,
        mdl: ModelProfile,
        dev: GpuSpec,
        M: int,
        H: int,
        p_min: int,
        tps_1: float,
        ideal_tps: float,
        pooled_vram_gb: float,
        usable_vram_gb: float,
        exceeds_schema: bool,
        collective: CollectiveTopology,
        bcast_codec: BroadcastCodecMode,
        prev_tps: float | None,
        infeasible_fn: Any,
    ) -> ScalingPoint:
        mem1 = self.estimate_replica_memory_mb(mdl, dev, num_stages=1, grad_checkpointing=True)
        req_per_dev_mb = mem1["max_stage_required_mb"]
        req_total_gb = (n * req_per_dev_mb) / 1024.0
        if req_per_dev_mb > dev.usable_vram_mb:
            return infeasible_fn(
                (
                    f"Full replica requires {req_per_dev_mb / 1024.0:.1f} GB/device > "
                    f"{dev.usable_vram_mb / 1024.0:.1f} GB usable on {dev.name}; use pipeline_1f1b or hybrid_pp_plus_diloco."
                ),
                req_gb=req_total_gb,
                p_st=1,
                k_isl=n,
            )

        t_inner_step_ms = self.estimate_single_device_step_ms(
            mdl, dev, micro_batch_size=self.micro_batch_size, grad_checkpointing=True
        ) * float(self.diloco_local_batch_seqs)
        t_compute_round_ms = float(H) * t_inner_step_ms
        round_tokens_per_node = float(H * self.diloco_local_batch_seqs * self.micro_batch_size * self.seq_len)

        delta_gather_bytes = mdl.lora_delta_wire_bytes("int8_zstd")
        delta_bcast_bytes = mdl.lora_delta_wire_bytes(bcast_codec)

        sync_ms, bw_per_flow, csma_eff, eff_rtt, eff_jit, driver = self._compute_diloco_sync_ms(
            num_peers=n,
            net=net,
            delta_gather_bytes=delta_gather_bytes,
            delta_bcast_bytes=delta_bcast_bytes,
            lora_params=mdl.total_lora_params,
            collective=collective,
            bcast_codec=bcast_codec,
        )

        # Extreme-value straggler barrier delay across N synchronized workers arriving at H_sync
        straggler_mult = _straggler_barrier_multiplier(n, net.straggler_sigma)
        # Statistical staleness / outer-momentum efficiency discount for very large H_sync (> 20)
        staleness_eff = 1.0 if H <= 20 else 1.0 / (1.0 + 0.00025 * (H - 20))
        t_round_total_ms = t_compute_round_ms * straggler_mult + sync_ms

        cluster_round_tokens = float(n) * round_tokens_per_node * staleness_eff
        eff_tps = cluster_round_tokens / max(1e-6, t_round_total_ms / 1000.0)
        comm_pct = 100.0 * sync_ms / max(1e-6, t_round_total_ms)
        straggler_pct = 100.0 * (t_compute_round_ms * (straggler_mult - 1.0)) / max(1e-6, t_round_total_ms)
        scaling_eff = 100.0 * eff_tps / max(1e-6, ideal_tps)
        marg = None if prev_tps is None or prev_tps <= 0 else 100.0 * (eff_tps - prev_tps) / prev_tps

        if comm_pct < 15.0 and straggler_pct < 10.0:
            driver = "compute_bound"

        return ScalingPoint(
            n_devices=n,
            topology=net.key,
            model=mdl.key,
            strategy="weighted_diloco",
            gpu_profile=dev.key,
            feasible=True,
            infeasible_reason="",
            pooled_vram_gb=round(pooled_vram_gb, 2),
            usable_vram_gb=round(usable_vram_gb, 2),
            required_vram_gb=round(req_total_gb, 2),
            min_devices_to_fit=p_min,
            pipeline_stages=1,
            diloco_islands=n,
            num_microbatches=M,
            h_sync=H,
            bubble_pct=0.0,
            inter_stage_hop_ms=0.0,
            sync_time_ms=round(sync_ms, 2),
            compute_time_ms=round(t_compute_round_ms, 2),
            comm_overhead_pct=round(comm_pct, 2),
            straggler_overhead_pct=round(straggler_pct, 2),
            effective_bw_per_flow_mbps=round(bw_per_flow, 2),
            csma_efficiency=round(csma_eff, 4),
            effective_rtt_ms=round(eff_rtt, 3),
            effective_jitter_ms=round(eff_jit, 3),
            ideal_cluster_tps=round(ideal_tps, 2),
            effective_cluster_tps=round(eff_tps, 2),
            speedup_vs_1dev=round(eff_tps / max(1e-6, tps_1), 3),
            scaling_efficiency_pct=round(scaling_eff, 2),
            marginal_speedup_pct=None if marg is None else round(marg, 2),
            exceeds_current_schema_cap=exceeds_schema,
            bottleneck_driver=driver,
        )

    def _eval_hybrid_pp_plus_diloco(
        self,
        *,
        n: int,
        net: NetworkProfile,
        mdl: ModelProfile,
        dev: GpuSpec,
        M: int,
        H: int,
        p_min: int,
        tps_1: float,
        ideal_tps: float,
        pooled_vram_gb: float,
        usable_vram_gb: float,
        exceeds_schema: bool,
        collective: CollectiveTopology,
        bcast_codec: BroadcastCodecMode,
        island_size_override: int | None,
        prev_tps: float | None,
        infeasible_fn: Any,
    ) -> ScalingPoint:
        """2D Hybrid: `K = N // P_island` 1F1B islands synced across islands via stage-sharded DiLoCo."""
        p_island = max(p_min, int(island_size_override)) if island_size_override is not None else p_min
        if p_island > mdl.num_layers:
            return infeasible_fn(
                f"Minimum island size P_island={p_island} exceeds layers L={mdl.num_layers}.",
                req_gb=0.0,
                p_st=p_island,
                k_isl=0,
            )
        if n < p_island:
            mem = self.estimate_replica_memory_mb(mdl, dev, num_stages=p_island, grad_checkpointing=True)
            return infeasible_fn(
                f"Need at least P_island={p_island} devices to form 1 pipeline island (have N={n}).",
                req_gb=mem["total_cluster_required_mb"] / 1024.0,
                p_st=p_island,
                k_isl=0,
            )

        k_islands = n // p_island
        active_devices = k_islands * p_island
        idle_remainder = n - active_devices

        # Inside each island: wired 1F1B pods run over wired Ethernet on switched/direct/mixed topologies
        # (on mixed Ethernet+Wi-Fi, each 1F1B pod uses local wired 2.5GbE while inter-island DiLoCo syncs
        # over Wi-Fi 6; on pure Wi-Fi without Ethernet cables, intra-island hops must cross Wi-Fi).
        island_net = self.network_profiles["lan_2_5gbe"] if net.family == "mixed" else net
        m_island = max(4 * p_island, 8) if p_island > 1 else self.diloco_local_batch_seqs

        island_pt = self._eval_pipeline_1f1b(
            n=p_island,
            net=island_net,
            mdl=mdl,
            dev=dev,
            M=m_island if p_island > 1 else M,
            H=H,
            p_min=p_min,
            tps_1=tps_1,
            ideal_tps=p_island * tps_1,
            pooled_vram_gb=(p_island * dev.vram_mb) / 1024.0,
            usable_vram_gb=(p_island * dev.usable_vram_mb) / 1024.0,
            exceeds_schema=exceeds_schema,
            prev_tps=None,
            infeasible_fn=infeasible_fn,
        )
        if not island_pt.feasible:
            return infeasible_fn(
                f"Intra-island 1F1B (P={p_island}) infeasible: {island_pt.infeasible_reason}",
                req_gb=island_pt.required_vram_gb * k_islands,
                p_st=p_island,
                k_isl=k_islands,
            )

        # Hold tokens-per-GPU-per-DiLoCo-sync constant across P_island (H * B_local * seq_len per GPU),
        # so hybrid_pp_plus_diloco and weighted_diloco are strictly apples-to-apples on sync horizon!
        tokens_per_island_round = float(
            p_island * H * self.diloco_local_batch_seqs * self.micro_batch_size * self.seq_len
        )
        t_island_round_ms = (tokens_per_island_round / max(1e-6, island_pt.effective_cluster_tps)) * 1000.0

        # Stage-sharded DiLoCo across K islands:
        # Stage s in each island ONLY syncs its own (1 / P_island) shard of LoRA weights with stage s
        # of the other (K - 1) islands — dividing per-Coordinator-NIC traffic by P_island on switched LAN!
        if net.family == "wifi":
            # On shared Wi-Fi AP, all P_island stage-syncs still share the same radio medium!
            shard_gather_bytes = mdl.lora_delta_wire_bytes("int8_zstd")
            shard_bcast_bytes = mdl.lora_delta_wire_bytes(bcast_codec)
            shard_params = mdl.total_lora_params
        else:
            # On switched/mixed Ethernet, P_island stage coordinators sync their 1/P_island shards in parallel!
            shard_gather_bytes = mdl.lora_delta_wire_bytes("int8_zstd") / float(p_island)
            shard_bcast_bytes = mdl.lora_delta_wire_bytes(bcast_codec) / float(p_island)
            shard_params = max(1, mdl.total_lora_params // p_island)

        wired_islands = max(1, net.wired_backbone_nodes // p_island) if net.family == "mixed" else 0
        outer_sync_ms, bw_flow, csma_eff, eff_rtt, eff_jit, sync_driver = self._compute_diloco_sync_ms(
            num_peers=k_islands,
            net=net,
            delta_gather_bytes=shard_gather_bytes,
            delta_bcast_bytes=shard_bcast_bytes,
            lora_params=shard_params,
            collective=collective,
            bcast_codec=bcast_codec,
            wired_peers_count=wired_islands,
        )

        straggler_mult = _straggler_barrier_multiplier(k_islands, net.straggler_sigma)
        staleness_eff = 1.0 if H <= 20 else 1.0 / (1.0 + 0.00025 * (H - 20))
        t_round_total_ms = t_island_round_ms * straggler_mult + outer_sync_ms

        cluster_round_tokens = float(k_islands) * tokens_per_island_round * staleness_eff
        eff_tps = cluster_round_tokens / max(1e-6, t_round_total_ms / 1000.0)

        # Total communication fraction = intra-island 1F1B comm + inter-island DiLoCo sync
        intra_comm_ms = t_island_round_ms * (island_pt.comm_overhead_pct / 100.0)
        total_comm_pct = 100.0 * (intra_comm_ms * straggler_mult + outer_sync_ms) / max(1e-6, t_round_total_ms)
        straggler_pct = 100.0 * (t_island_round_ms * (straggler_mult - 1.0)) / max(1e-6, t_round_total_ms)
        scaling_eff = 100.0 * eff_tps / max(1e-6, ideal_tps)
        marg = None if prev_tps is None or prev_tps <= 0 else 100.0 * (eff_tps - prev_tps) / prev_tps

        if idle_remainder > 0 and scaling_eff < 70.0:
            driver = f"uneven_island_remainder_{idle_remainder}_idle"
        elif outer_sync_ms > intra_comm_ms and total_comm_pct >= 20.0:
            driver = f"inter_island_{sync_driver}"
        elif island_pt.comm_overhead_pct >= 20.0:
            driver = f"intra_island_{island_pt.bottleneck_driver}"
        elif island_pt.bubble_pct >= 15.0:
            driver = "intra_island_1f1b_bubble"
        else:
            driver = "compute_bound_hybrid_islands"

        return ScalingPoint(
            n_devices=n,
            topology=net.key,
            model=mdl.key,
            strategy="hybrid_pp_plus_diloco",
            gpu_profile=dev.key,
            feasible=True,
            infeasible_reason="",
            pooled_vram_gb=round(pooled_vram_gb, 2),
            usable_vram_gb=round(usable_vram_gb, 2),
            required_vram_gb=round(island_pt.required_vram_gb * k_islands, 2),
            min_devices_to_fit=p_min,
            pipeline_stages=p_island,
            diloco_islands=k_islands,
            num_microbatches=M,
            h_sync=H,
            bubble_pct=island_pt.bubble_pct,
            inter_stage_hop_ms=island_pt.inter_stage_hop_ms,
            sync_time_ms=round(outer_sync_ms, 2),
            compute_time_ms=round(t_island_round_ms, 2),
            comm_overhead_pct=round(total_comm_pct, 2),
            straggler_overhead_pct=round(straggler_pct, 2),
            effective_bw_per_flow_mbps=round(bw_flow if k_islands > 1 else island_pt.effective_bw_per_flow_mbps, 2),
            csma_efficiency=round(csma_eff if k_islands > 1 else island_pt.csma_efficiency, 4),
            effective_rtt_ms=round(eff_rtt if k_islands > 1 else island_pt.effective_rtt_ms, 3),
            effective_jitter_ms=round(eff_jit if k_islands > 1 else island_pt.effective_jitter_ms, 3),
            ideal_cluster_tps=round(ideal_tps, 2),
            effective_cluster_tps=round(eff_tps, 2),
            speedup_vs_1dev=round(eff_tps / max(1e-6, tps_1), 3),
            scaling_efficiency_pct=round(scaling_eff, 2),
            marginal_speedup_pct=None if marg is None else round(marg, 2),
            exceeds_current_schema_cap=exceeds_schema,
            bottleneck_driver=driver,
        )

    # ---- Sweeps & Exact N_max_efficient / N_max_ceiling Extraction ----

    def sweep_n_grid(
        self,
        *,
        topology: str | NetworkProfile,
        model: str | ModelProfile,
        strategy: ParallelismStrategy,
        gpu: str | GpuSpec = "rtx_5080_16gb",
        n_grid: Sequence[int] = DEFAULT_N_GRID,
        num_microbatches: int | None = None,
        h_sync: int | None = None,
        diloco_collective: CollectiveTopology = "star",
        diloco_bcast_codec: BroadcastCodecMode = "fp32_raw",
        island_size_override: int | None = None,
    ) -> list[ScalingPoint]:
        """Evaluate a full sorted N sequence with exact step-to-step marginal speedup."""
        points: list[ScalingPoint] = []
        prev_tps: float | None = None
        for n in n_grid:
            pt = self.evaluate_point(
                n_devices=n,
                topology=topology,
                model=model,
                strategy=strategy,
                gpu=gpu,
                num_microbatches=num_microbatches,
                h_sync=h_sync,
                diloco_collective=diloco_collective,
                diloco_bcast_codec=diloco_bcast_codec,
                island_size_override=island_size_override,
                prev_tps=prev_tps,
            )
            points.append(pt)
            if pt.feasible:
                prev_tps = pt.effective_cluster_tps
        return points

    def find_n_max(
        self,
        *,
        topology: str | NetworkProfile,
        model: str | ModelProfile,
        strategy: ParallelismStrategy,
        gpu: str | GpuSpec = "rtx_5080_16gb",
        max_n_scan: int = DEFAULT_SCAN_MAX_N,
        efficiency_floor_pct: float = 70.0,
        comm_ceiling_pct: float = 25.0,
        num_microbatches: int | None = None,
        h_sync: int | None = None,
        diloco_collective: CollectiveTopology = "star",
        diloco_bcast_codec: BroadcastCodecMode = "fp32_raw",
        island_size_override: int | None = None,
    ) -> ScalingCeilingSummary:
        """Scan every integer N in 1..max_n_scan to determine exact N_max_efficient and N_max_ceiling."""
        net = self.resolve_network(topology)
        mdl = self.resolve_model(model)
        dev = self.resolve_gpu(gpu)
        p_min = self.min_devices_to_fit(mdl, dev)

        # For hybrid_pp_plus_diloco, valid cluster increments are multiples of P_island (so uneven
        # idle remainders don't create false negative dips between K*P and (K+1)*P).
        p_island = (
            max(p_min, int(island_size_override))
            if (strategy == "hybrid_pp_plus_diloco" and island_size_override is not None)
            else (p_min if strategy == "hybrid_pp_plus_diloco" else 1)
        )
        scan_step = p_island if strategy == "hybrid_pp_plus_diloco" else 1
        scan_start = p_island if strategy == "hybrid_pp_plus_diloco" else 1
        candidate_ns = list(range(scan_start, max_n_scan + 1, max(1, scan_step)))

        best_eff_pt: ScalingPoint | None = None
        schema_eff_pt: ScalingPoint | None = None
        ceiling_pt: ScalingPoint | None = None
        schema_ceil_pt: ScalingPoint | None = None
        ceiling_reason = "no_feasible_configuration"

        prev_feasible: ScalingPoint | None = None
        for n in candidate_ns:
            pt = self.evaluate_point(
                n_devices=n,
                topology=net,
                model=mdl,
                strategy=strategy,
                gpu=dev,
                num_microbatches=num_microbatches,
                h_sync=h_sync,
                diloco_collective=diloco_collective,
                diloco_bcast_codec=diloco_bcast_codec,
                island_size_override=island_size_override,
                prev_tps=prev_feasible.effective_cluster_tps if prev_feasible is not None else None,
            )
            if not pt.feasible:
                if prev_feasible is not None and ceiling_pt is None:
                    ceiling_pt = prev_feasible
                    ceiling_reason = pt.infeasible_reason
                    break
                continue

            if (
                pt.scaling_efficiency_pct >= efficiency_floor_pct
                and pt.comm_overhead_pct < comm_ceiling_pct
            ):
                best_eff_pt = pt
                if n <= CURRENT_SCHEMA_EXPECTED_NODES_CAP:
                    schema_eff_pt = pt

            if n <= CURRENT_SCHEMA_EXPECTED_NODES_CAP:
                if schema_ceil_pt is None or pt.effective_cluster_tps > schema_ceil_pt.effective_cluster_tps:
                    schema_ceil_pt = pt

            if prev_feasible is not None:
                # Exact inflection point: adding more devices produces <= 0% net speedup or >= 85% comm saturation
                if pt.effective_cluster_tps <= prev_feasible.effective_cluster_tps:
                    ceiling_pt = prev_feasible
                    ceiling_reason = (
                        f"Net speedup inflection at N={prev_feasible.n_devices} -> {n} "
                        f"({prev_feasible.effective_cluster_tps:.1f} -> {pt.effective_cluster_tps:.1f} tok/s; "
                        f"driver={pt.bottleneck_driver})"
                    )
                    break
                if pt.comm_overhead_pct >= 85.0:
                    ceiling_pt = prev_feasible
                    ceiling_reason = (
                        f"Communication saturation ({pt.comm_overhead_pct:.1f}% >= 85%) at N={n} "
                        f"(driver={pt.bottleneck_driver})"
                    )
                    break

            prev_feasible = pt

        if ceiling_pt is None and prev_feasible is not None:
            ceiling_pt = prev_feasible
            if net.max_physical_nodes is not None and prev_feasible.n_devices >= net.max_physical_nodes:
                ceiling_reason = f"Physical topology limit (N={net.max_physical_nodes})"
            elif strategy == "pipeline_1f1b" and prev_feasible.n_devices >= mdl.num_layers:
                ceiling_reason = f"Transformer layer limit (P=L={mdl.num_layers})"
            else:
                ceiling_reason = f"Scales monotonically past scan limit N={max_n_scan} (driver={prev_feasible.bottleneck_driver})"

        return ScalingCeilingSummary(
            topology=net.key,
            model=mdl.key,
            strategy=strategy,
            gpu_profile=dev.key,
            min_devices_to_fit=p_min,
            n_max_efficient=best_eff_pt.n_devices if best_eff_pt is not None else 0,
            n_max_efficient_tps=best_eff_pt.effective_cluster_tps if best_eff_pt is not None else 0.0,
            n_max_efficient_scaling_pct=best_eff_pt.scaling_efficiency_pct if best_eff_pt is not None else 0.0,
            n_max_efficient_comm_pct=best_eff_pt.comm_overhead_pct if best_eff_pt is not None else 0.0,
            n_max_ceiling=ceiling_pt.n_devices if ceiling_pt is not None else 0,
            n_max_ceiling_tps=ceiling_pt.effective_cluster_tps if ceiling_pt is not None else 0.0,
            n_max_ceiling_scaling_pct=ceiling_pt.scaling_efficiency_pct if ceiling_pt is not None else 0.0,
            n_max_ceiling_comm_pct=ceiling_pt.comm_overhead_pct if ceiling_pt is not None else 0.0,
            ceiling_reason=ceiling_reason,
            schema_capped_n_max_efficient=schema_eff_pt.n_devices if schema_eff_pt is not None else 0,
            schema_capped_n_max_ceiling=schema_ceil_pt.n_devices if schema_ceil_pt is not None else 0,
        )

    # ---- Architectural Lever Quantification ----

    def evaluate_architectural_levers(
        self,
        *,
        gpu: str | GpuSpec = "rtx_5080_16gb",
        max_n_scan: int = 64,
    ) -> list[ArchitecturalLeverImpact]:
        """Quantify concrete architectural levers that raise N_max across topologies & models."""
        levers: list[ArchitecturalLeverImpact] = []

        def _compare(
            lever_id: str,
            lever_name: str,
            topology: str,
            model: str,
            base_strategy: ParallelismStrategy,
            lever_strategy: ParallelismStrategy,
            base_kwargs: dict[str, Any],
            lever_kwargs: dict[str, Any],
            mechanism: str,
        ) -> None:
            base = self.find_n_max(
                topology=topology,
                model=model,
                strategy=base_strategy,
                gpu=gpu,
                max_n_scan=max_n_scan,
                **base_kwargs,
            )
            imp = self.find_n_max(
                topology=topology,
                model=model,
                strategy=lever_strategy,
                gpu=gpu,
                max_n_scan=max_n_scan,
                **lever_kwargs,
            )
            gain_pct = (
                100.0 * (imp.n_max_ceiling_tps - base.n_max_ceiling_tps) / base.n_max_ceiling_tps
                if base.n_max_ceiling_tps > 0
                else 0.0
            )
            levers.append(
                ArchitecturalLeverImpact(
                    lever_id=lever_id,
                    lever_name=lever_name,
                    topology=topology,
                    model=model,
                    strategy=lever_strategy,
                    baseline_n_max_efficient=base.n_max_efficient,
                    lever_n_max_efficient=imp.n_max_efficient,
                    delta_n_max_efficient=imp.n_max_efficient - base.n_max_efficient,
                    baseline_n_max_ceiling=base.n_max_ceiling,
                    lever_n_max_ceiling=imp.n_max_ceiling,
                    delta_n_max_ceiling=imp.n_max_ceiling - base.n_max_ceiling,
                    baseline_peak_tps=round(base.n_max_ceiling_tps, 2),
                    lever_peak_tps=round(imp.n_max_ceiling_tps, 2),
                    peak_tps_gain_pct=round(gain_pct, 2),
                    mechanism=mechanism,
                )
            )

        # Lever 1: Compressed Outer Broadcast (int8_zstd delta broadcast instead of fp32_raw in diloco.py:305)
        for topo in ("lan_1gbe", "lan_2_5gbe", "wifi_6"):
            _compare(
                lever_id=f"compressed_bcast_{topo}",
                lever_name="Compressed Outer Delta Broadcast (int8_zstd vs fp32_raw)",
                topology=topo,
                model="7b_qlora",
                base_strategy="weighted_diloco",
                lever_strategy="weighted_diloco",
                base_kwargs={"diloco_collective": "star", "diloco_bcast_codec": "fp32_raw", "h_sync": 20},
                lever_kwargs={"diloco_collective": "star", "diloco_bcast_codec": "int8_zstd", "h_sync": 20},
                mechanism=(
                    "Replaces 4 B/param fp32_raw outer broadcast (engine/diloco.py:305) with 0.85 B/param "
                    "int8_zstd outer delta broadcast (4.7x less Coordinator TX egress per peer)."
                ),
            )

        # Lever 2: Ring / Tree AllReduce vs Coordinator Star Gather in DiLoCo
        for topo in ("lan_1gbe", "lan_2_5gbe", "lan_10gbe"):
            _compare(
                lever_id=f"ring_allreduce_{topo}",
                lever_name="Ring AllReduce vs Star Gather+Broadcast",
                topology=topo,
                model="7b_qlora",
                base_strategy="weighted_diloco",
                lever_strategy="weighted_diloco",
                base_kwargs={"diloco_collective": "star", "diloco_bcast_codec": "fp32_raw", "h_sync": 20},
                lever_kwargs={"diloco_collective": "ring", "diloco_bcast_codec": "int8_zstd", "h_sync": 20},
                mechanism=(
                    "Eliminates O(N-1) Coordinator NIC & Python serde bottleneck; bandwidth cost becomes "
                    "O(2*(N-1)/N) constant per port on switched Ethernet."
                ),
            )
            _compare(
                lever_id=f"tree_allreduce_{topo}",
                lever_name="Binary Tree Reduce+Broadcast vs Star",
                topology=topo,
                model="7b_qlora",
                base_strategy="weighted_diloco",
                lever_strategy="weighted_diloco",
                base_kwargs={"diloco_collective": "star", "diloco_bcast_codec": "fp32_raw", "h_sync": 20},
                lever_kwargs={"diloco_collective": "tree", "diloco_bcast_codec": "int8_zstd", "h_sync": 20},
                mechanism=(
                    "Reduces Coordinator fan-in from O(N) to O(log2 N) tree depth with max 2 children per node."
                ),
            )

        # Lever 3: Longer H_sync (50 and 100 vs 20) on Wi-Fi 5/6/7
        for topo in ("wifi_5", "wifi_6", "wifi_7"):
            _compare(
                lever_id=f"longer_hsync_100_{topo}",
                lever_name="Longer DiLoCo Sync Horizon (H_sync=100 + int8_zstd bcast vs H_sync=20)",
                topology=topo,
                model="7b_qlora",
                base_strategy="weighted_diloco",
                lever_strategy="weighted_diloco",
                base_kwargs={"diloco_collective": "star", "diloco_bcast_codec": "fp32_raw", "h_sync": 20},
                lever_kwargs={"diloco_collective": "star", "diloco_bcast_codec": "int8_zstd", "h_sync": 100},
                mechanism=(
                    "Amortizes shared half-duplex AP airtime contention over 5x more local compute steps "
                    "while slashing broadcast airtime 4.7x."
                ),
            )

        # Lever 4: Hybrid 1F1B Islands + DiLoCo vs Pure Pipeline 1F1B (for pooled-VRAM large models)
        for model_key, topo in (
            ("14b_bf16", "lan_2_5gbe"),
            ("32b_qlora", "lan_2_5gbe"),
            ("70b_qlora", "lan_2_5gbe"),
            ("32b_qlora", "mixed_eth_backbone_wifi_helpers"),
        ):
            _compare(
                lever_id=f"hybrid_islands_{model_key}_{topo}",
                lever_name="Hybrid 1F1B Islands + Stage-Sharded DiLoCo vs Pure 1F1B",
                topology=topo,
                model=model_key,
                base_strategy="pipeline_1f1b",
                lever_strategy="hybrid_pp_plus_diloco",
                base_kwargs={"num_microbatches": 32},
                lever_kwargs={
                    "num_microbatches": 32,
                    "h_sync": 50,
                    "diloco_collective": "ring" if topo != "mixed_eth_backbone_wifi_helpers" else "star",
                    "diloco_bcast_codec": "int8_zstd",
                },
                mechanism=(
                    "Pins pipeline bubble at P_island=(min VRAM fit) instead of growing with N, "
                    "shards DiLoCo sync across P_island parallel stage coordinators, and keeps Wi-Fi off activation hops."
                ),
            )

        # Lever 5: Larger Microbatch Depth (M=64 vs M=32) for Pipeline 1F1B
        _compare(
            lever_id="1f1b_microbatches_64_lan_10gbe",
            lever_name="Deeper 1F1B Microbatch Queue (M=64 vs M=32)",
            topology="lan_10gbe",
            model="70b_qlora",
            base_strategy="pipeline_1f1b",
            lever_strategy="pipeline_1f1b",
            base_kwargs={"num_microbatches": 32},
            lever_kwargs={"num_microbatches": 64},
            mechanism=(
                "Cuts pipeline bubble (P-1)/(M+P-1) nearly in half when global batch size allows M=64."
            ),
        )

        return levers

    # ---- Heterogeneous Consumer/Prosumer Fleet Evaluation ----

    def evaluate_heterogeneous_cluster(
        self,
        *,
        gpu_keys: Sequence[str],
        topology: str | NetworkProfile,
        model: str | ModelProfile,
        strategy: ParallelismStrategy,
        h_sync: int | None = None,
        num_microbatches: int | None = None,
    ) -> dict[str, Any]:
        """Evaluate an asymmetric real-world home fleet (e.g. RTX PRO 4000 24GB + RTX 5080 16GB + ...)."""
        net = self.resolve_network(topology)
        mdl = self.resolve_model(model)
        devs = [self.resolve_gpu(k) for k in gpu_keys]
        n = len(devs)
        M = self.default_num_microbatches if num_microbatches is None else int(num_microbatches)
        H = self.default_h_sync if h_sync is None else int(h_sync)

        pooled_vram_gb = sum(d.vram_mb for d in devs) / 1024.0
        usable_vram_gb = sum(d.usable_vram_mb for d in devs) / 1024.0
        indiv_tps = [self.ideal_single_device_tps(mdl, d) for d in devs]
        ideal_sum_tps = sum(indiv_tps)
        faster_solo_tps = max(indiv_tps) if indiv_tps else 0.0

        # Check VRAM feasibility per strategy
        if strategy == "weighted_diloco":
            infeasible_devs = [
                d.name
                for d in devs
                if self.estimate_replica_memory_mb(mdl, d, num_stages=1)["max_stage_required_mb"]
                > d.usable_vram_mb
            ]
            if infeasible_devs:
                return {
                    "devices": [d.name for d in devs],
                    "n_devices": n,
                    "topology": net.key,
                    "model": mdl.key,
                    "strategy": strategy,
                    "feasible": False,
                    "reason": f"Full replica does not fit on: {', '.join(infeasible_devs)}",
                    "pooled_vram_gb": round(pooled_vram_gb, 2),
                    "usable_vram_gb": round(usable_vram_gb, 2),
                    "ideal_cluster_tps": round(ideal_sum_tps, 2),
                    "effective_cluster_tps": 0.0,
                    "scaling_efficiency_pct": 0.0,
                    "speedup_vs_fastest_single": 0.0,
                }
            # Equal-H_sync Throughput-Weighted DiLoCo assigns batch proportional to tps_i, so all
            # nodes finish H_sync inner steps in approximately the same wall-clock round time!
            mean_tps = ideal_sum_tps / float(n)
            round_tokens_avg = float(H * self.diloco_local_batch_seqs * self.micro_batch_size * self.seq_len)
            t_compute_ms = (round_tokens_avg / max(1e-6, mean_tps)) * 1000.0
            sync_ms, bw_flow, csma_eff, eff_rtt, eff_jit, driver = self._compute_diloco_sync_ms(
                num_peers=n,
                net=net,
                delta_gather_bytes=mdl.lora_delta_wire_bytes("int8_zstd"),
                delta_bcast_bytes=mdl.lora_delta_wire_bytes("fp32_raw"),
                lora_params=mdl.total_lora_params,
                collective="star",
                bcast_codec="fp32_raw",
            )
            # Slight quantization rounding residual from integer B_i = m_i * ga_i across heterogeneous GPUs
            hetero_ratio = max(indiv_tps) / max(1e-6, min(indiv_tps))
            quant_skew = 1.0 + 0.025 * math.log2(max(1.0, hetero_ratio))
            straggler_mult = _straggler_barrier_multiplier(n, net.straggler_sigma) * quant_skew
            t_total_ms = t_compute_ms * straggler_mult + sync_ms
            eff_tps = (float(n) * round_tokens_avg) / max(1e-6, t_total_ms / 1000.0)
            comm_pct = 100.0 * sync_ms / max(1e-6, t_total_ms)
            return {
                "devices": [d.name for d in devs],
                "n_devices": n,
                "topology": net.key,
                "model": mdl.key,
                "strategy": strategy,
                "feasible": True,
                "pooled_vram_gb": round(pooled_vram_gb, 2),
                "usable_vram_gb": round(usable_vram_gb, 2),
                "ideal_cluster_tps": round(ideal_sum_tps, 2),
                "effective_cluster_tps": round(eff_tps, 2),
                "comm_overhead_pct": round(comm_pct, 2),
                "sync_time_ms": round(sync_ms, 2),
                "scaling_efficiency_pct": round(100.0 * eff_tps / max(1e-6, ideal_sum_tps), 2),
                "speedup_vs_fastest_single": round(eff_tps / max(1e-6, faster_solo_tps), 3),
                "shard_weights": [round(t / max(1e-6, ideal_sum_tps), 4) for t in indiv_tps],
                "bottleneck_driver": driver if comm_pct >= 15.0 else "compute_bound",
            }

        # Asymmetric 1F1B: calibrator 1D DP assigns layers proportional to both speed and VRAM!
        ref_dev = min(devs, key=lambda d: d.usable_vram_mb)
        mem_est = self.estimate_replica_memory_mb(mdl, ref_dev, num_stages=n, grad_checkpointing=True)
        req_gb = mem_est["total_cluster_required_mb"] / 1024.0
        if req_gb > usable_vram_gb or n > mdl.num_layers:
            return {
                "devices": [d.name for d in devs],
                "n_devices": n,
                "topology": net.key,
                "model": mdl.key,
                "strategy": strategy,
                "feasible": False,
                "reason": f"Requires {req_gb:.1f} GB pooled VRAM across {n} stages, have {usable_vram_gb:.1f} GB usable.",
                "pooled_vram_gb": round(pooled_vram_gb, 2),
                "usable_vram_gb": round(usable_vram_gb, 2),
                "ideal_cluster_tps": round(ideal_sum_tps, 2),
                "effective_cluster_tps": 0.0,
                "scaling_efficiency_pct": 0.0,
                "speedup_vs_fastest_single": 0.0,
            }

        # Optimal asymmetric DP balances stage compute time t_stage ~= 1 / sum(tps_i) (up to VRAM bounds)
        # Allocate layers proportionally to compute speed clipped by VRAM share
        speed_shares = [t / max(1e-6, ideal_sum_tps) for t in indiv_tps]
        vram_shares = [d.usable_vram_mb / max(1.0, sum(x.usable_vram_mb for x in devs)) for d in devs]
        # Blend speed share capped by VRAM headroom (within 1.35x of VRAM share when VRAM is tight)
        tightness = min(1.0, req_gb / max(0.1, usable_vram_gb))
        blended = [
            (1.0 - 0.5 * tightness) * sp + (0.5 * tightness) * vr
            for sp, vr in zip(speed_shares, vram_shares)
        ]
        b_sum = sum(blended)
        layer_alloc = [max(1, int(round(mdl.num_layers * (b / b_sum)))) for b in blended]
        # Fix exact layer sum
        diff_l = mdl.num_layers - sum(layer_alloc)
        if diff_l != 0:
            max_idx = max(range(n), key=lambda i: devs[i].usable_vram_mb)
            layer_alloc[max_idx] = max(1, layer_alloc[max_idx] + diff_l)

        # Bottleneck stage microbatch time
        stage_ms_list = [
            self.estimate_single_device_step_ms(mdl, d, grad_checkpointing=True)
            * (l_i / float(mdl.num_layers))
            for d, l_i in zip(devs, layer_alloc)
        ]
        bottleneck_stage_ms = max(stage_ms_list)
        bubble_frac = pipeline_bubble_fraction(n, M)
        is_wifi = net.family == "wifi" or (net.family == "mixed" and n > net.wired_backbone_nodes)
        bw_flow, _csma, eff_rtt, eff_jit = _effective_network_for_flows(
            net, active_tx_nodes=(2 * (n - 1) if is_wifi else 1), is_wifi_leg=is_wifi
        )
        elem_b, serde_ms_mb = _select_activation_codec_bytes(
            net, all_fp8=all(d.supports_fp8 for d in devs), is_wifi_hop=is_wifi
        )
        act_b = float(self.micro_batch_size * self.seq_len * mdl.hidden_size) * elem_b
        hop_ms = (
            2.0 * (act_b * 8.0) / (max(1e-3, bw_flow) * 1e3)
            + eff_rtt
            + 1.5 * eff_jit
            + 2.0 * (act_b / _MIB) * serde_ms_mb
        )
        overlap = 0.15 if is_wifi else 0.65
        exposed_comm_ms = max(hop_ms * (1.0 - overlap), hop_ms - bottleneck_stage_ms * overlap)
        t_step_ms = (
            float(M + n - 1) * (bottleneck_stage_ms + exposed_comm_ms)
            + 4.0 * (eff_rtt + eff_jit)
        )
        eff_tps = float(M * self.micro_batch_size * self.seq_len) / max(1e-6, t_step_ms / 1000.0)
        comm_pct = 100.0 * (float(M + n - 1) * exposed_comm_ms + 4.0 * (eff_rtt + eff_jit)) / max(1e-6, t_step_ms)
        return {
            "devices": [d.name for d in devs],
            "n_devices": n,
            "topology": net.key,
            "model": mdl.key,
            "strategy": strategy,
            "feasible": True,
            "pooled_vram_gb": round(pooled_vram_gb, 2),
            "usable_vram_gb": round(usable_vram_gb, 2),
            "required_vram_gb": round(req_gb, 2),
            "asymmetric_layer_split": layer_alloc,
            "bubble_pct": round(bubble_frac * 100.0, 2),
            "comm_overhead_pct": round(comm_pct, 2),
            "ideal_cluster_tps": round(ideal_sum_tps, 2),
            "effective_cluster_tps": round(eff_tps, 2),
            "scaling_efficiency_pct": round(100.0 * eff_tps / max(1e-6, ideal_sum_tps), 2),
            "speedup_vs_fastest_single": round(eff_tps / max(1e-6, faster_solo_tps), 3),
        }


# ---------------------------------------------------------------------------
# Full Quantitative Report Builder
# ---------------------------------------------------------------------------


def generate_full_scaling_report(
    *,
    live_proof_path: str | Path | None = None,
    reference_gpus: Sequence[str] = ("rtx_5080_16gb", "rtx_pro_4000_24gb"),
    n_grid: Sequence[int] = DEFAULT_N_GRID,
    stress_results: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate the complete empirical+theoretical scaling report dictionary."""
    calibration = load_live_calibration_file(live_proof_path)
    analyzer = ClusterScalingAnalyzer(calibration=calibration)

    # 1. Hardware baseline table across all 7 consumer/prosumer GPUs
    gpu_baseline_matrix: dict[str, dict[str, Any]] = {}
    for gkey, gspec in analyzer.gpu_specs.items():
        per_model: dict[str, Any] = {}
        for mkey, mprof in MODEL_PROFILES.items():
            mem1 = analyzer.estimate_replica_memory_mb(mprof, gspec, num_stages=1)
            per_model[mkey] = {
                "fits_single_gpu": mem1["max_stage_required_mb"] <= gspec.usable_vram_mb,
                "required_vram_gb": round(mem1["max_stage_required_mb"] / 1024.0, 2),
                "min_devices_to_fit": analyzer.min_devices_to_fit(mprof, gspec),
                "ideal_single_gpu_tps": round(analyzer.ideal_single_device_tps(mprof, gspec), 2),
            }
        gpu_baseline_matrix[gkey] = {
            "spec": gspec.to_dict(),
            "models": per_model,
        }

    # 2. Full N_max summary table & N=1..64 sweep curves across topologies x models x strategies
    topologies = list(analyzer.network_profiles.keys())
    models = list(MODEL_PROFILES.keys())
    strategies: tuple[ParallelismStrategy, ...] = (
        "pipeline_1f1b",
        "weighted_diloco",
        "hybrid_pp_plus_diloco",
    )

    n_max_summary: dict[str, list[dict[str, Any]]] = {}
    detailed_curves: dict[str, dict[str, Any]] = {}

    for gkey in reference_gpus:
        n_max_rows: list[dict[str, Any]] = []
        curves_for_gpu: dict[str, Any] = {}
        for topo in topologies:
            curves_for_gpu[topo] = {}
            for mkey in models:
                curves_for_gpu[topo][mkey] = {}
                for strat in strategies:
                    ceil_rec = analyzer.find_n_max(
                        topology=topo,
                        model=mkey,
                        strategy=strat,
                        gpu=gkey,
                        max_n_scan=DEFAULT_SCAN_MAX_N,
                    )
                    n_max_rows.append(ceil_rec.to_dict())
                    pts = analyzer.sweep_n_grid(
                        topology=topo,
                        model=mkey,
                        strategy=strat,
                        gpu=gkey,
                        n_grid=n_grid,
                    )
                    curves_for_gpu[topo][mkey][strat] = [p.to_dict() for p in pts]
        n_max_summary[gkey] = n_max_rows
        detailed_curves[gkey] = curves_for_gpu

    # 3. Architectural lever quantification
    levers = [
        lv.to_dict() for lv in analyzer.evaluate_architectural_levers(gpu=reference_gpus[0], max_n_scan=64)
    ]

    # 4. Real heterogeneous home/lab fleet scenarios (including the exact 2-PC physical rig!)
    heterogeneous_scenarios = [
        analyzer.evaluate_heterogeneous_cluster(
            gpu_keys=["rtx_pro_4000_24gb", "rtx_5080_16gb"],
            topology="direct_2_5gbe_p2p",
            model="14b_bf16",
            strategy="pipeline_1f1b",
        ),
        analyzer.evaluate_heterogeneous_cluster(
            gpu_keys=["rtx_pro_4000_24gb", "rtx_5080_16gb"],
            topology="direct_2_5gbe_p2p",
            model="7b_qlora",
            strategy="weighted_diloco",
        ),
        analyzer.evaluate_heterogeneous_cluster(
            gpu_keys=["rtx_pro_4000_24gb", "rtx_5080_16gb"],
            topology="wifi_6",
            model="7b_qlora",
            strategy="weighted_diloco",
        ),
        analyzer.evaluate_heterogeneous_cluster(
            gpu_keys=[
                "rtx_pro_4000_24gb",
                "rtx_5080_16gb",
                "rtx_4090_24gb",
                "rtx_3090_24gb",
            ],
            topology="lan_2_5gbe",
            model="70b_qlora",
            strategy="pipeline_1f1b",
        ),
        analyzer.evaluate_heterogeneous_cluster(
            gpu_keys=[
                "rtx_pro_4000_24gb",
                "rtx_5080_16gb",
                "rtx_4090_24gb",
                "rtx_3090_24gb",
                "rx_7900_xtx_24gb",
                "apple_m3_max_64gb",
            ],
            topology="mixed_eth_backbone_wifi_helpers",
            model="7b_qlora",
            strategy="weighted_diloco",
        ),
        analyzer.evaluate_heterogeneous_cluster(
            gpu_keys=[
                "rtx_pro_4000_24gb",
                "rtx_5080_16gb",
                "rtx_4090_24gb",
                "rtx_3090_24gb",
                "rx_7900_xtx_24gb",
                "apple_m3_max_64gb",
                "rtx_4060_laptop_8gb",
                "rtx_4060_laptop_8gb",
            ],
            topology="lan_1gbe",
            model="70b_qlora",
            strategy="pipeline_1f1b",
        ),
    ]

    # 5. Live 2-PC physical proof model-vs-measured validation (when live-2pc-proof.json is present)
    live_validation: dict[str, Any] | None = None
    if calibration.source == "live-2pc-proof.json":
        m_4b = ModelProfile(
            key="live_4_78b_bf16",
            name="Live 2-PC Proof Llama-4.78B BF16 (32L)",
            params_b=4.78,
            num_layers=32,
            hidden_size=3072,
            intermediate_size=8192,
            vocab_size=32000,
            num_kv_heads=8,
            head_dim=128,
            quantization="none",
            compute_dtype="bf16",
            lora_r=16,
        )
        m_12b = ModelProfile(
            key="live_11_65b_bf16",
            name="Live 2-PC Proof Llama-11.65B BF16 (40L)",
            params_b=11.65,
            num_layers=40,
            hidden_size=4096,
            intermediate_size=14336,
            vocab_size=32000,
            num_kv_heads=8,
            head_dim=128,
            quantization="none",
            compute_dtype="bf16",
            lora_r=16,
        )
        val_analyzer = ClusterScalingAnalyzer(
            calibration=calibration,
            seq_len=1024,
            micro_batch_size=4,
            default_num_microbatches=8,
            default_h_sync=8,
            diloco_local_batch_seqs=3,
        )
        pred_eth_diloco = val_analyzer.evaluate_heterogeneous_cluster(
            gpu_keys=["rtx_pro_4000_24gb", "rtx_5080_16gb"],
            topology="direct_2_5gbe_p2p",
            model=m_4b,
            strategy="weighted_diloco",
            h_sync=8,
        )
        pred_wifi_diloco = val_analyzer.evaluate_heterogeneous_cluster(
            gpu_keys=["rtx_pro_4000_24gb", "rtx_5080_16gb"],
            topology="wifi_6",
            model=m_4b,
            strategy="weighted_diloco",
            h_sync=6,
        )
        pred_eth_1f1b = val_analyzer.evaluate_heterogeneous_cluster(
            gpu_keys=["rtx_pro_4000_24gb", "rtx_5080_16gb"],
            topology="direct_2_5gbe_p2p",
            model=m_12b,
            strategy="pipeline_1f1b",
            num_microbatches=8,
        )
        pred_wifi_1f1b = val_analyzer.evaluate_heterogeneous_cluster(
            gpu_keys=["rtx_pro_4000_24gb", "rtx_5080_16gb"],
            topology="wifi_6",
            model=m_12b,
            strategy="pipeline_1f1b",
            num_microbatches=8,
        )
        live_validation = {
            "solo_rtx5080_4_78b_bf16": {
                "measured_tps": calibration.measured_solo_rtx5080_4b_tps,
                "predicted_tps": round(val_analyzer.ideal_single_device_tps(m_4b, val_analyzer.gpu_specs["rtx_5080_16gb"]), 2),
            },
            "solo_rtxpro4000_4_78b_bf16": {
                "measured_tps": calibration.measured_solo_rtxpro4000_4b_tps,
                "predicted_tps": round(val_analyzer.ideal_single_device_tps(m_4b, val_analyzer.gpu_specs["rtx_pro_4000_24gb"]), 2),
            },
            "run1_eth_11_65b_1f1b": {
                "measured_tps": calibration.measured_2pc_1f1b_tps,
                "predicted_tps": pred_eth_1f1b.get("effective_cluster_tps"),
                "predicted_layer_split": pred_eth_1f1b.get("asymmetric_layer_split"),
            },
            "run2c_eth_4_78b_diloco": {
                "measured_speedup_vs_5080": calibration.measured_2pc_diloco_speedup,
                "measured_parallel_efficiency_pct": calibration.measured_2pc_diloco_efficiency_pct,
                "predicted_tps": pred_eth_diloco.get("effective_cluster_tps"),
                "predicted_speedup_vs_5080": pred_eth_diloco.get("speedup_vs_fastest_single"),
                "predicted_efficiency_pct": pred_eth_diloco.get("scaling_efficiency_pct"),
            },
            "run3a_wifi_4_78b_diloco": {
                "measured_tps": calibration.measured_2pc_wifi_diloco_tps,
                "predicted_tps": pred_wifi_diloco.get("effective_cluster_tps"),
                "predicted_efficiency_pct": pred_wifi_diloco.get("scaling_efficiency_pct"),
            },
            "run3b_wifi_11_65b_1f1b": {
                "measured_tps": calibration.measured_2pc_wifi_1f1b_tps,
                "predicted_tps": pred_wifi_1f1b.get("effective_cluster_tps"),
            },
        }

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "calibration": calibration.to_dict(),
        "live_2pc_validation_comparison": live_validation,
        "protocol_constants": {
            "current_cluster_plan_expected_nodes_cap": CURRENT_SCHEMA_EXPECTED_NODES_CAP,
            "default_n_grid": list(n_grid),
            "default_seq_len": analyzer.seq_len,
            "default_num_microbatches": analyzer.default_num_microbatches,
            "default_h_sync": analyzer.default_h_sync,
            "baseline_diloco_gather_codec": "int8_zstd",
            "baseline_diloco_bcast_codec": "fp32_raw",
            "n_max_efficient_criteria": "scaling_efficiency_pct >= 70.0 AND comm_overhead_pct < 25.0",
            "n_max_ceiling_criteria": "highest N before marginal speedup <= 0% or comm >= 85% or hardware/layer limit",
        },
        "gpu_catalog": gpu_baseline_matrix,
        "model_catalog": {k: v.to_dict() for k, v in MODEL_PROFILES.items()},
        "network_catalog": {k: v.to_dict() for k, v in analyzer.network_profiles.items()},
        "n_max_summary": n_max_summary,
        "architectural_levers": levers,
        "heterogeneous_fleet_scenarios": heterogeneous_scenarios,
        "detailed_n_curves": detailed_curves,
    }
    if stress_results is not None:
        report["empirical_multi_node_stress_proof"] = stress_results
    return report


def _cli_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run oflo-train multi-node scaling & maximum-device-count roofline analyzer."
    )
    parser.add_argument("--live-proof", type=str, default=None, help="Optional path to live-2pc-proof.json")
    parser.add_argument("--output", type=str, required=True, help="Output JSON path for full scaling report")
    parser.add_argument(
        "--preserve-stress",
        action="store_true",
        help="Preserve existing empirical_multi_node_stress_proof section if output JSON already exists.",
    )
    args = parser.parse_args(argv)

    existing_stress: dict[str, Any] | None = None
    out_path = Path(args.output)
    if args.preserve_stress and out_path.is_file():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(prev, Mapping) and isinstance(prev.get("empirical_multi_node_stress_proof"), dict):
                existing_stress = prev["empirical_multi_node_stress_proof"]
        except Exception:
            pass

    report = generate_full_scaling_report(
        live_proof_path=args.live_proof,
        stress_results=existing_stress,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote scaling report ({len(report['n_max_summary']['rtx_5080_16gb'])} cells/GPU, "
        f"calibration={report['calibration']['source']}) -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
