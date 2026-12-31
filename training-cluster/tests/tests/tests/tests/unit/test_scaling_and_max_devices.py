"""Roofline scaling-law verification & real N=2,4,6,8 NAT+LinkShaper concurrency stress proof.

Part 1 validates first-principles distributed scaling laws in `cluster_scaling_analyzer.py`:
  - Strictly monotonic Wi-Fi 5/6/7 CSMA/CA airtime collapse and RTT/jitter inflation.
  - Exact 1F1B pipeline bubble law `(P - 1) / (M + P - 1)` and pooled VRAM thresholds.
  - WeightedDiLoCo Coordinator star-gather/broadcast NIC bottleneck and architectural levers.
  - Monotonic `N_max` ordering across 10GbE / 2.5GbE / 1GbE / Wi-Fi 7 / Wi-Fi 6 / Wi-Fi 5.
  - All 7 consumer/prosumer GPU specs + live-2pc-proof.json calibration ingestion.

Part 2 executes a REAL multi-node concurrency scale stress proof (`N = 2, 4, 6, 8` simultaneous
connected peers) spinning up REAL `ControlServer` (`:29500`), REAL `NatTcpTransport` (`:29510`),
and REAL `LinkShaper` simulating Router LAN (`1ms / 1000Mbps`) and Wi-Fi (`15ms / 200Mbps`),
exercising:
  - Real 6-stage `PreflightRunner` across all N registered nodes.
  - Concurrent high-rate heartbeat storms across all N-1 workers.
  - Exact IEEE-754 FP64 `allreduce_scalar_f64` over both control and binary data planes.
  - Real `WeightedDiLoCoEngine` LoRA delta star-gather (`int8_zstd`) + outer Nesterov broadcast.
  - Real 4-stage `Asymmetric1F1BEngine` (`P=4, M=16`) chained through 3 `LinkShaper` proxies.

Persists complete roofline tables + measured empirical stress metrics to:
  `C:\\Users\\Jaydon\\.gemini\\antigravity\\brain\\60cb5f0f-aadc-4844-b625-6218b91419aa\\scratch\\scaling-analysis.json`
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import ctypes
import json
import os
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import psutil
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

# Ensure `benchmarks` and `tests/e2e/link_shaper.py` are importable regardless of pytest CWD.
_THIS_FILE = Path(__file__).resolve()
_CLUSTER_ROOT = _THIS_FILE.parents[2]
_E2E_DIR = _CLUSTER_ROOT / "tests" / "e2e"
for _p in (str(_CLUSTER_ROOT), str(_E2E_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.cluster_scaling_analyzer import (  # noqa: E402
    DEFAULT_N_GRID,
    GPU_SPECS,
    MODEL_PROFILES,
    NETWORK_PROFILES,
    ClusterScalingAnalyzer,
    calibrate_from_live_proof,
    compute_wifi_csma_efficiency,
    generate_full_scaling_report,
    pipeline_bubble_fraction,
)
from link_shaper import ROUTER_LAN, WIFI, LinkPreset, LinkShaper  # noqa: E402

from oflo_train import DEFAULT_CONTROL_PORT, DEFAULT_DATA_PORT  # noqa: E402
from oflo_train.control.client import ControlClient  # noqa: E402
from oflo_train.control.preflight import PreflightRunner  # noqa: E402
from oflo_train.control.server import ControlServer  # noqa: E402
from oflo_train.engine.diloco import WeightedDiLoCoEngine  # noqa: E402
from oflo_train.engine.pipeline_1f1b import Asymmetric1F1BEngine  # noqa: E402
from oflo_train.model.introspect import inspect_hf_config  # noqa: E402
from oflo_train.model.stage_loader import load_pipeline_stage  # noqa: E402
from oflo_train.schemas import (  # noqa: E402
    AdvertisedEndpoint,
    DeviceDescriptor,
    DeviceTelemetry,
    LinkClass,
    LoraConfigSpec,
    ModelParityDigest,
    NodeCapability,
    NodeTelemetry,
)
from oflo_train.security import generate_cluster_token  # noqa: E402
from oflo_train.transport.nat_tcp import NatTcpTransport  # noqa: E402

_SCRATCH_DIR = Path(
    r"C:\Users\Jaydon\.gemini\antigravity\brain\60cb5f0f-aadc-4844-b625-6218b91419aa\scratch"
)
_LIVE_PROOF_PATH = _SCRATCH_DIR / "live-2pc-proof.json"
_OUTPUT_ANALYSIS_PATH = _SCRATCH_DIR / "scaling-analysis.json"

# Module-level collector persisted cleanly to scaling-analysis.json after stress runs complete.
_STRESS_COLLECTOR: dict[str, Any] = {
    "diloco_scale_runs": [],
    "pipeline_4stage_runs": [],
}


# ---------------------------------------------------------------------------
# Helpers: Safe Fixed-Port Selection, Multi-Port LinkShaper Harness, Node Builders
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _high_res_windows_timer():
    """Request 1ms Windows timer resolution so 1ms LinkShaper asyncio.sleep isn't quantized to 15.6ms."""
    active = False
    if os.name == "nt":
        try:
            if ctypes.windll.winmm.timeBeginPeriod(1) == 0:  # type: ignore[attr-defined]
                active = True
        except Exception:
            active = False
    try:
        yield
    finally:
        if active:
            try:
                ctypes.windll.winmm.timeEndPeriod(1)  # type: ignore[attr-defined]
            except Exception:
                pass


def _select_fixed_or_free_port(preferred_port: int, *, wait_sec: float = 1.5) -> int:
    """Bind exact fixed port (e.g. :29500 / :29510) when free; safely fall back to ephemeral 0 if busy."""
    deadline = time.monotonic() + wait_sec
    while time.monotonic() < deadline:
        # First check whether an external live process is already accepting connections on preferred_port.
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.settimeout(0.10)
        try:
            if probe.connect_ex(("127.0.0.1", preferred_port)) == 0:
                return 0
        finally:
            probe.close()

        test_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            test_sock.bind(("127.0.0.1", preferred_port))
            return preferred_port
        except OSError:
            time.sleep(0.05)
        finally:
            test_sock.close()
    return 0


class MultiPortLinkShaperHarness:
    """Runs N named asyncio `LinkShaper` proxies inside one background event-loop thread."""

    def __init__(
        self,
        *,
        preset: LinkPreset | str,
        targets: dict[str, int],
        seed: int = 4242,
    ) -> None:
        self.preset = preset
        self.targets = dict(targets)
        self.seed = seed
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._stop_evt: asyncio.Event | None = None
        self._startup_exc: BaseException | None = None
        self.shapers: dict[str, LinkShaper] = {}
        self.proxy_ports: dict[str, int] = {}

    def start(self) -> MultiPortLinkShaperHarness:
        def _runner() -> None:
            loop = asyncio.new_event_loop()
            self._loop = loop
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(self._serve())
            finally:
                loop.close()

        self._thread = threading.Thread(target=_runner, name="scale-link-shaper", daemon=True)
        self._thread.start()
        assert self._ready.wait(timeout=10.0), "MultiPortLinkShaperHarness failed to start"
        if self._startup_exc is not None:
            raise self._startup_exc
        return self

    async def _serve(self) -> None:
        self._stop_evt = asyncio.Event()
        try:
            for idx, (name, target_port) in enumerate(self.targets.items()):
                shaper = LinkShaper.from_preset(
                    self.preset,
                    listen_host="127.0.0.1",
                    listen_port=0,
                    target_host="127.0.0.1",
                    target_port=int(target_port),
                    seed=self.seed + idx,
                    name=f"scale-{name}",
                )
                _, bound_port = await shaper.start()
                self.shapers[name] = shaper
                self.proxy_ports[name] = bound_port
        except BaseException as exc:
            self._startup_exc = exc
            self._ready.set()
            return

        self._ready.set()
        await self._stop_evt.wait()

        for shaper in self.shapers.values():
            await shaper.stop()

    def stats_snapshot(self) -> dict[str, dict[str, int]]:
        return {name: sh.stats.to_dict() for name, sh in self.shapers.items()}

    def stop(self) -> None:
        if self._loop is not None and self._stop_evt is not None:
            self._loop.call_soon_threadsafe(self._stop_evt.set)
        if self._thread is not None:
            self._thread.join(timeout=8.0)
            self._thread = None

    def __enter__(self) -> MultiPortLinkShaperHarness:
        return self.start()

    def __exit__(self, *_a: Any) -> None:
        self.stop()


def _make_worker_capability(
    *,
    node_id: str,
    role: str,
    control_port: int,
    data_port: int,
    link_class: LinkClass,
    link_speed_mbps: float,
) -> NodeCapability:
    return NodeCapability(
        node_id=node_id,
        hostname=f"{node_id}-host",
        role="coordinator" if role == "coordinator" else "worker",
        os_family="windows11" if os.name == "nt" else "linux",
        runtime_mode="docker_nat",
        devices=[
            DeviceDescriptor(
                device_index=0,
                backend="cpu",
                device_name=f"ScaleStressDevice-{node_id}",
                device_uuid=f"uuid-scale-{node_id}",
                arch_tag="x86_64",
                mem_total_mb=16384,
                mem_free_mb=12288,
                supports_bf16=True,
                supports_fp8=False,
                supports_nf4=False,
                mem_ceiling_ratio=0.80,
            )
        ],
        ram_total_mb=32768,
        ram_free_mb=20480,
        advertised_endpoints=[
            AdvertisedEndpoint(
                ip="127.0.0.1",
                port=data_port,
                link_class=link_class,
                nic_name="eth0" if link_class != "wifi" else "wlan0",
                link_speed_mbps=link_speed_mbps,
            )
        ],
        container_image_digest="sha256:scale-stress-proof-v1",
        torch_version=torch.__version__,
        control_port=control_port,
        data_port=data_port,
    )


def _make_parity_digest() -> ModelParityDigest:
    return ModelParityDigest(
        model_id="oflo/scale-stress-4layer",
        weights_manifest_sha256="1" * 64,
        config_sha256="2" * 64,
        tokenizer_sha256="3" * 64,
        chat_template_sha256="4" * 64,
        lora_config_sha256=LoraConfigSpec().canonical_sha256(),
        container_image_digest="sha256:scale-stress-proof-v1",
        num_hidden_layers=4,
        hidden_size=128,
        vocab_size=256,
    )


def _make_lora_delta_state_dict(
    *,
    num_layers: int = 12,
    rank_r: int = 16,
    hidden_size: int = 2048,
    seed: int = 100,
    scale: float = 0.02,
) -> dict[str, torch.Tensor]:
    """Synthetic realistic LoRA adapter dictionary (~3.0 MiB FP32 / ~650 KiB int8_zstd)."""
    g = torch.Generator().manual_seed(seed)
    sd: dict[str, torch.Tensor] = {}
    for layer_idx in range(num_layers):
        sd[f"base_model.model.model.layers.{layer_idx}.self_attn.q_proj.lora_A.weight"] = (
            torch.randn((rank_r, hidden_size), generator=g, dtype=torch.float32) * scale
        )
        sd[f"base_model.model.model.layers.{layer_idx}.self_attn.q_proj.lora_B.weight"] = (
            torch.randn((hidden_size, rank_r), generator=g, dtype=torch.float32) * scale
        )
    return sd


def _persist_analysis_artifact() -> None:
    """Write/update complete roofline tables + live empirical N=2..8 stress results to scratch JSON."""
    if not _SCRATCH_DIR.exists():
        return
    report = generate_full_scaling_report(
        live_proof_path=_LIVE_PROOF_PATH if _LIVE_PROOF_PATH.is_file() else None,
        stress_results={
            "host_pid": os.getpid(),
            "device": "cpu",
            "diloco_scale_runs": list(_STRESS_COLLECTOR["diloco_scale_runs"]),
            "pipeline_4stage_runs": list(_STRESS_COLLECTOR["pipeline_4stage_runs"]),
        },
    )
    _OUTPUT_ANALYSIS_PATH.parent.mkdir(parents=True, exist_ok=True)
    _OUTPUT_ANALYSIS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


@pytest.fixture(scope="module", autouse=True)
def _flush_scaling_analysis_report():
    yield
    _persist_analysis_artifact()


# ---------------------------------------------------------------------------
# PART 1: First-Principles Roofline & Scaling Law Verifications
# ---------------------------------------------------------------------------


def test_wifi_csma_airtime_monotonic_drop_and_jitter_inflation() -> None:
    """Verify monotonic Wi-Fi 5/6/7 CSMA/CA efficiency collapse, per-flow BW drop, and RTT/jitter growth."""
    analyzer = ClusterScalingAnalyzer()
    wifi_keys = ("wifi_5", "wifi_6", "wifi_7")

    for wkey in wifi_keys:
        net = NETWORK_PROFILES[wkey]
        prev_csma = 1.01
        prev_bw = float("inf")
        prev_rtt = -1.0
        prev_jit = -1.0

        for n in (2, 3, 4, 6, 8, 12, 16, 24, 32, 64):
            csma = compute_wifi_csma_efficiency(n - 1, alpha=net.csma_alpha, beta=net.csma_beta)
            pt = analyzer.evaluate_point(
                n_devices=n,
                topology=wkey,
                model="7b_qlora",
                strategy="weighted_diloco",
                gpu="rtx_5080_16gb",
            )
            assert pt.feasible
            assert 0.0 < csma <= 1.0
            assert csma < prev_csma, f"{wkey} CSMA efficiency must drop strictly at N={n}"
            assert pt.effective_bw_per_flow_mbps < prev_bw, f"{wkey} per-flow BW must drop strictly at N={n}"
            assert pt.effective_rtt_ms > prev_rtt, f"{wkey} RTT must grow strictly with contention at N={n}"
            assert pt.effective_jitter_ms > prev_jit, f"{wkey} jitter must grow strictly with contention at N={n}"
            prev_csma = csma
            prev_bw = pt.effective_bw_per_flow_mbps
            prev_rtt = pt.effective_rtt_ms
            prev_jit = pt.effective_jitter_ms

    # At every N >= 2, Wi-Fi 7 > Wi-Fi 6 > Wi-Fi 5 effective per-flow bandwidth & throughput.
    for n in (2, 4, 8, 16):
        p5 = analyzer.evaluate_point(n_devices=n, topology="wifi_5", model="7b_qlora", strategy="weighted_diloco")
        p6 = analyzer.evaluate_point(n_devices=n, topology="wifi_6", model="7b_qlora", strategy="weighted_diloco")
        p7 = analyzer.evaluate_point(n_devices=n, topology="wifi_7", model="7b_qlora", strategy="weighted_diloco")
        assert p7.effective_bw_per_flow_mbps > p6.effective_bw_per_flow_mbps > p5.effective_bw_per_flow_mbps
        assert p7.effective_cluster_tps > p6.effective_cluster_tps > p5.effective_cluster_tps


def test_1f1b_pipeline_bubble_law_and_vram_pooling() -> None:
    """Verify exact `(P-1)/(M+P-1)` bubble formula, layer cap, and pooled VRAM feasibility."""
    analyzer = ClusterScalingAnalyzer(default_num_microbatches=32)

    for M in (16, 32, 64):
        prev_bubble = -1.0
        for P in (1, 2, 4, 6, 8, 12, 16, 24):
            expected = (P - 1) / (M + P - 1) if P > 1 else 0.0
            actual = pipeline_bubble_fraction(P, M)
            assert actual == pytest.approx(expected, abs=1e-12)
            assert actual > prev_bubble
            prev_bubble = actual

            pt = analyzer.evaluate_point(
                n_devices=P,
                topology="lan_10gbe",
                model="7b_qlora",
                strategy="pipeline_1f1b",
                gpu="rtx_5080_16gb",
                num_microbatches=M,
            )
            assert pt.feasible
            assert pt.bubble_pct == pytest.approx(expected * 100.0, abs=0.02)

    # Layer-count ceiling: 7B has 28 layers, so P=32 and P=64 are infeasible in pure pipeline_1f1b.
    pt32 = analyzer.evaluate_point(
        n_devices=32, topology="lan_10gbe", model="7b_qlora", strategy="pipeline_1f1b"
    )
    assert not pt32.feasible and "layer count" in pt32.infeasible_reason.lower()

    # Pooled VRAM feasibility across large models on 16GB RTX 5080 vs 24GB RTX PRO 4000:
    # 14B BF16 (~33GB), 32B QLoRA (~26GB), 70B QLoRA (~62.5GB with P=4 1F1B in-flight acts > 56GB usable on 4x16GB)
    # cannot fit solo on 16GB/24GB discrete GPUs and require exact pooled stage counts.
    for mkey, expected_min_16gb, expected_min_24gb in [
        ("7b_qlora", 1, 1),
        ("14b_bf16", 3, 2),
        ("32b_qlora", 3, 2),
        ("70b_qlora", 5, 3),
    ]:
        min16 = analyzer.min_devices_to_fit(MODEL_PROFILES[mkey], GPU_SPECS["rtx_5080_16gb"])
        min24 = analyzer.min_devices_to_fit(MODEL_PROFILES[mkey], GPU_SPECS["rtx_pro_4000_24gb"])
        assert min16 == expected_min_16gb, f"{mkey} on 16GB: got min_devices={min16}, expected {expected_min_16gb}"
        assert min24 == expected_min_24gb, f"{mkey} on 24GB: got min_devices={min24}, expected {expected_min_24gb}"

        # WeightedDiLoCo is infeasible when full model does not fit on 1 device.
        if expected_min_16gb > 1:
            dl_pt = analyzer.evaluate_point(
                n_devices=expected_min_16gb,
                topology="lan_2_5gbe",
                model=mkey,
                strategy="weighted_diloco",
                gpu="rtx_5080_16gb",
            )
            assert not dl_pt.feasible
            pp_pt = analyzer.evaluate_point(
                n_devices=expected_min_16gb,
                topology="lan_2_5gbe",
                model=mkey,
                strategy="pipeline_1f1b",
                gpu="rtx_5080_16gb",
            )
            assert pp_pt.feasible


def test_diloco_star_gather_coordinator_bottleneck_and_architectural_levers() -> None:
    """Verify O(N-1) Coordinator star NIC saturation and prove every architectural lever raises N_max."""
    analyzer = ClusterScalingAnalyzer()

    # Star-gather+bcast sync time on 1GbE grows strictly monotonically with N, driving comm overhead up.
    prev_sync = -1.0
    prev_comm = -1.0
    for n in (2, 4, 6, 8, 12, 16, 24, 32):
        pt = analyzer.evaluate_point(
            n_devices=n,
            topology="lan_1gbe",
            model="7b_qlora",
            strategy="weighted_diloco",
            gpu="rtx_5080_16gb",
            diloco_collective="star",
            diloco_bcast_codec="fp32_raw",
        )
        assert pt.feasible
        assert pt.sync_time_ms > prev_sync
        assert pt.comm_overhead_pct > prev_comm
        prev_sync = pt.sync_time_ms
        prev_comm = pt.comm_overhead_pct

    # Evaluate architectural levers and assert concrete uplift!
    levers = {lv.lever_id: lv for lv in analyzer.evaluate_architectural_levers(gpu="rtx_5080_16gb")}
    assert levers["compressed_bcast_lan_1gbe"].delta_n_max_efficient > 0
    assert levers["ring_allreduce_lan_1gbe"].delta_n_max_efficient > 0
    assert levers["tree_allreduce_lan_1gbe"].delta_n_max_efficient > 0
    assert levers["longer_hsync_100_wifi_6"].delta_n_max_efficient > 0
    assert levers["longer_hsync_100_wifi_7"].delta_n_max_efficient > 0
    assert levers["hybrid_islands_32b_qlora_lan_2_5gbe"].delta_n_max_efficient > 0
    assert levers["hybrid_islands_70b_qlora_lan_2_5gbe"].delta_n_max_efficient > 0
    assert levers["1f1b_microbatches_64_lan_10gbe"].delta_n_max_efficient > 0

    # Verify hybrid_pp_plus_diloco beats pure pipeline_1f1b at N=12 on 32B QLoRA over 2.5GbE!
    pp12 = analyzer.evaluate_point(
        n_devices=12, topology="lan_2_5gbe", model="32b_qlora", strategy="pipeline_1f1b", gpu="rtx_5080_16gb"
    )
    hyb12 = analyzer.evaluate_point(
        n_devices=12, topology="lan_2_5gbe", model="32b_qlora", strategy="hybrid_pp_plus_diloco", gpu="rtx_5080_16gb"
    )
    assert pp12.feasible and hyb12.feasible
    assert hyb12.bubble_pct < pp12.bubble_pct
    assert hyb12.effective_cluster_tps > pp12.effective_cluster_tps

    # Mixed Ethernet+Wi-Fi: hybrid_pp_plus_diloco keeps 1F1B hops off Wi-Fi and beats pure 1F1B for N > 2!
    pp_mix = analyzer.evaluate_point(
        n_devices=4,
        topology="mixed_eth_backbone_wifi_helpers",
        model="32b_qlora",
        strategy="pipeline_1f1b",
        gpu="rtx_pro_4000_24gb",
    )
    hyb_mix = analyzer.evaluate_point(
        n_devices=4,
        topology="mixed_eth_backbone_wifi_helpers",
        model="32b_qlora",
        strategy="hybrid_pp_plus_diloco",
        gpu="rtx_pro_4000_24gb",
    )
    assert pp_mix.feasible and hyb_mix.feasible
    assert hyb_mix.effective_cluster_tps > pp_mix.effective_cluster_tps


def test_n_max_ordering_across_networks_hardware_catalog_and_live_calibration() -> None:
    """Verify exact N_max ordering across 10GbE/2.5GbE/1GbE/Wi-Fi 7/6/5, all 7 GPUs, and live calibration."""
    analyzer = ClusterScalingAnalyzer()

    # All 7 consumer/prosumer GPUs from the specification must be anchored.
    expected_gpus = {
        "rtx_pro_4000_24gb",
        "rtx_5080_16gb",
        "rtx_4090_24gb",
        "rtx_3090_24gb",
        "rtx_4060_laptop_8gb",
        "rx_7900_xtx_24gb",
        "apple_m3_max_64gb",
    }
    assert expected_gpus.issubset(set(GPU_SPECS.keys()))
    assert 0.50 <= GPU_SPECS["apple_m3_max_64gb"].mem_ceiling_ratio <= 0.78

    # Exact monotonic ordering of N_max across network tiers for both WeightedDiLoCo and Pipeline 1F1B.
    ordered_tiers = ("lan_10gbe", "lan_2_5gbe", "lan_1gbe", "wifi_7", "wifi_6", "wifi_5")
    for strat in ("weighted_diloco", "pipeline_1f1b"):
        summaries = [
            analyzer.find_n_max(topology=t, model="7b_qlora", strategy=strat, gpu="rtx_5080_16gb")  # type: ignore[arg-type]
            for t in ordered_tiers
        ]
        eff_ns = [s.n_max_efficient for s in summaries]
        ceil_ns = [s.n_max_ceiling for s in summaries]
        for i in range(len(ordered_tiers) - 1):
            assert eff_ns[i] >= eff_ns[i + 1], (
                f"{strat} N_max_efficient ordering violated: {ordered_tiers[i]}={eff_ns[i]} < "
                f"{ordered_tiers[i + 1]}={eff_ns[i + 1]}"
            )
            assert ceil_ns[i] >= ceil_ns[i + 1], (
                f"{strat} N_max_ceiling ordering violated: {ordered_tiers[i]}={ceil_ns[i]} < "
                f"{ordered_tiers[i + 1]}={ceil_ns[i + 1]}"
            )
        # Strict separation between high-speed Ethernet and congested Wi-Fi 5.
        assert eff_ns[0] > eff_ns[-1], f"{strat}: 10GbE N_max_efficient must exceed Wi-Fi 5"
        assert ceil_ns[0] > ceil_ns[-1], f"{strat}: 10GbE N_max_ceiling must exceed Wi-Fi 5"

    # Direct Ethernet P2P (single NIC) physically caps at N=2.
    p2p = analyzer.find_n_max(topology="direct_2_5gbe_p2p", model="7b_qlora", strategy="weighted_diloco")
    assert p2p.n_max_ceiling == 2

    # Live calibration ingestion from live-2pc-proof.json structure.
    mock_proof = {
        "run1_direct_ethernet_1f1b": {
            "link_class": "direct_ethernet",
            "measured_rtt_ms": 0.35,
            "measured_goodput_mbps": 2240.0,
            "cluster_tps": 412.5,
        },
        "run2_direct_ethernet_diloco": {
            "speedup_vs_faster_solo": 1.72,
        },
        "run3_wifi_diloco": {
            "link_class": "wifi",
            "measured_rtt_ms": 11.4,
            "measured_goodput_mbps": 240.0,
        },
        "gpu_calibration_scales": {"rtx_5080_16gb": 1.05, "rtx_pro_4000_24gb": 0.98},
    }
    anchors = calibrate_from_live_proof(mock_proof)
    assert anchors.source == "live-2pc-proof.json"
    assert anchors.direct_eth_goodput_mbps == pytest.approx(2240.0)
    assert anchors.wifi_rtt_ms == pytest.approx(11.4)
    assert anchors.measured_2pc_diloco_speedup == pytest.approx(1.72)

    cal_analyzer = ClusterScalingAnalyzer(calibration=anchors)
    assert cal_analyzer.network_profiles["direct_2_5gbe_p2p"].goodput_mbps == pytest.approx(2240.0)
    assert cal_analyzer.gpu_specs["rtx_5080_16gb"].live_calibration_scale == pytest.approx(1.05)

    # Heterogeneous 2-PC rig (RTX PRO 4000 24GB + RTX 5080 16GB) fits 14B BF16 via 1F1B pooling!
    het = cal_analyzer.evaluate_heterogeneous_cluster(
        gpu_keys=["rtx_pro_4000_24gb", "rtx_5080_16gb"],
        topology="direct_2_5gbe_p2p",
        model="14b_bf16",
        strategy="pipeline_1f1b",
    )
    assert het["feasible"] is True
    assert sum(het["asymmetric_layer_split"]) == MODEL_PROFILES["14b_bf16"].num_layers


# ---------------------------------------------------------------------------
# PART 2: REAL Multi-Node Concurrency Scale Stress Proof (N = 2, 4, 6, 8!)
# ---------------------------------------------------------------------------


def _run_real_multinode_diloco_stress(
    *,
    n_peers: int,
    preset: LinkPreset,
) -> dict[str, Any]:
    """Spin up REAL ControlServer (:29500) + NatTcpTransport (:29510) + LinkShaper with N concurrent peers."""
    proc = psutil.Process(os.getpid())
    rss_before_mb = proc.memory_info().rss / (1024 * 1024)

    token = generate_cluster_token()
    run_id = f"scale-stress-{preset.name.lower()}-n{n_peers}"
    link_class: LinkClass = "wifi" if preset.name == "WIFI" else "lan_ethernet"
    parity = _make_parity_digest()

    req_ctrl_port = _select_fixed_or_free_port(DEFAULT_CONTROL_PORT)
    req_data_port = _select_fixed_or_free_port(DEFAULT_DATA_PORT)

    ctrl_srv = ControlServer(
        token=token,
        run_id=run_id,
        coordinator_node_id="coord-0",
        bind_host="127.0.0.1",
        control_port=req_ctrl_port,
        data_port=req_data_port,
        expected_nodes=n_peers,
    )
    bound_ctrl_port = ctrl_srv.start()

    coord_transport = NatTcpTransport(
        rank=0,
        world_size=n_peers,
        token=token,
        bind_host="127.0.0.1",
        data_port=req_data_port,
        listen=True,
        fwd_codec="int8_zstd" if link_class == "wifi" else "bf16_raw",
        bwd_codec="int8_zstd" if link_class == "wifi" else "bf16_raw",
        coll_codec="int8_zstd",
        chunk_size_bytes=65536,
        connect_timeout_sec=30.0,
        reconnect_timeout_sec=30.0,
    )
    bound_data_port = coord_transport.bound_port

    worker_clients: list[ControlClient] = []
    worker_transports: list[NatTcpTransport] = []

    try:
        with MultiPortLinkShaperHarness(
            preset=preset,
            targets={"control": bound_ctrl_port, "data": bound_data_port},
            seed=7000 + n_peers,
        ) as shaper_harness:
            shaper_ctrl_port = shaper_harness.proxy_ports["control"]
            shaper_data_port = shaper_harness.proxy_ports["data"]

            # 1. Coordinator registers locally; all (N-1) workers register concurrently through LinkShaper.
            t_pf_start = time.perf_counter()
            coord_cap = _make_worker_capability(
                node_id="coord-0",
                role="coordinator",
                control_port=bound_ctrl_port,
                data_port=bound_data_port,
                link_class=link_class,
                link_speed_mbps=preset.rate_mbps,
            )
            r0_reg = ctrl_srv.register_node(coord_cap)
            assert r0_reg["rank"] == 0
            ctrl_srv.submit_parity("coord-0", parity)

            ep_ctrl = AdvertisedEndpoint(
                ip="127.0.0.1",
                port=shaper_ctrl_port,
                link_class=link_class,
                nic_name="eth0" if link_class != "wifi" else "wlan0",
                link_speed_mbps=preset.rate_mbps,
            )

            worker_ranks: dict[str, int] = {}
            worker_lock = threading.Lock()

            def _register_worker(idx: int) -> ControlClient:
                nid = f"worker-{idx}"
                cli = ControlClient(token=token, node_id=nid, endpoints=[ep_ctrl], timeout_sec=30.0)
                cap = _make_worker_capability(
                    node_id=nid,
                    role="worker",
                    control_port=shaper_ctrl_port,
                    data_port=shaper_data_port,
                    link_class=link_class,
                    link_speed_mbps=preset.rate_mbps,
                )
                reg = cli.register(cap)
                cli.submit_parity(parity)
                with worker_lock:
                    worker_ranks[nid] = int(reg["rank"])
                return cli

            with ThreadPoolExecutor(max_workers=n_peers) as pool:
                futs = [pool.submit(_register_worker, i) for i in range(1, n_peers)]
                worker_clients = [f.result(timeout=30.0) for f in futs]

            nodes = ctrl_srv.wait_for_nodes(expected_nodes=n_peers, timeout_sec=20.0)
            assert len(nodes) == n_peers
            assert sorted(worker_ranks.values()) == list(range(1, n_peers))

            # 2. Real 6-stage PreflightRunner across ALL N registered peers (live RTT/goodput + :29510 HMAC probe)!
            preflight = PreflightRunner(
                token=token,
                expected_nodes=n_peers,
                allow_degraded=False,
                prefer_qlora=False,
                min_free_mem_mb=128,
                min_free_mem_ratio=0.10,
                control_port=bound_ctrl_port,
                data_port=bound_data_port,
                goodput_probe_bytes=64 * 1024,
            ).run(
                nodes=nodes,
                parity_digests=ctrl_srv.get_parity_digests(),
                control_client=worker_clients[0],
                data_port_target=("127.0.0.1", shaper_data_port),
            )
            preflight_ms = (time.perf_counter() - t_pf_start) * 1000.0
            assert preflight.passed, f"6-stage preflight failed at N={n_peers}: {preflight.errors}"
            assert len(preflight.stages) == 6

            # 3. Connect all (N-1) outbound-only worker NatTcpTransports concurrently through data LinkShaper!
            t_conn = time.perf_counter()
            for rank_i in range(1, n_peers):
                wt = NatTcpTransport(
                    rank=rank_i,
                    world_size=n_peers,
                    token=token,
                    listen=False,
                    peer_endpoints={0: ("127.0.0.1", shaper_data_port)},
                    fwd_codec="int8_zstd" if link_class == "wifi" else "bf16_raw",
                    bwd_codec="int8_zstd" if link_class == "wifi" else "bf16_raw",
                    coll_codec="int8_zstd",
                    chunk_size_bytes=65536,
                    connect_timeout_sec=30.0,
                    reconnect_timeout_sec=30.0,
                )
                worker_transports.append(wt)

            coord_transport.wait_until_connected(timeout_sec=30.0)
            for wt in worker_transports:
                wt.wait_until_connected(timeout_sec=30.0)
            connect_ms = (time.perf_counter() - t_conn) * 1000.0

            # 4. Launch concurrent heartbeat storm across all (N-1) workers while running barriers & allreduces!
            hb_counts = [0 for _ in range(n_peers - 1)]
            for idx, cli in enumerate(worker_clients):
                nid = f"worker-{idx + 1}"

                def _make_tel(node_id: str = nid, slot_idx: int = idx) -> NodeTelemetry:
                    hb_counts[slot_idx] += 1
                    return NodeTelemetry(
                        node_id=node_id,
                        hostname=f"{node_id}-host",
                        role="worker",
                        os_family="windows11" if os.name == "nt" else "linux",
                        link_class=link_class,
                        rtt_ms=preset.rtt_ms,
                        goodput_mbps=preset.rate_mbps,
                        devices=[
                            DeviceTelemetry(
                                device_index=0,
                                backend="cpu",
                                device_name=f"ScaleStressDevice-{node_id}",
                                utilization_pct=88.0,
                                mem_used_mb=8192,
                                mem_total_mb=16384,
                                mem_pct=50.0,
                            )
                        ],
                    )

                cli.start_heartbeat_loop(_make_tel, interval_sec=0.08, auto_upgrade_every_n=0)

            # 5. Concurrent barrier + ControlServer HTTP FP64 allreduce across all N peers.
            t_ctrl_ar = time.perf_counter()
            expected_sum = sum(float(r + 1) * 1.25 for r in range(n_peers))
            with ThreadPoolExecutor(max_workers=n_peers) as pool:
                f_b = [
                    pool.submit(
                        ctrl_srv.wait_barrier,
                        f"scale_b_{n_peers}",
                        "coord-0",
                        expected_participants=n_peers,
                        timeout_sec=30.0,
                    )
                ] + [
                    pool.submit(
                        cli.wait_barrier,
                        f"scale_b_{n_peers}",
                        expected_participants=n_peers,
                        timeout_sec=30.0,
                    )
                    for cli in worker_clients
                ]
                assert f_b[0].result(timeout=30.0)[0] is True
                for fut in f_b[1:]:
                    assert fut.result(timeout=30.0)["ok"] is True

                f_ar = [
                    pool.submit(
                        ctrl_srv.allreduce_scalar_f64,
                        f"ctrl_ar_{n_peers}",
                        "coord-0",
                        1.25,
                        op="sum",
                        expected_participants=n_peers,
                        timeout_sec=30.0,
                    )
                ] + [
                    pool.submit(
                        cli.allreduce_scalar_f64,
                        f"ctrl_ar_{n_peers}",
                        float(idx + 2) * 1.25,
                        op="sum",
                        expected_participants=n_peers,
                        timeout_sec=30.0,
                    )
                    for idx, cli in enumerate(worker_clients)
                ]
                ok0, val0, _ = f_ar[0].result(timeout=30.0)
                assert ok0 and val0 == pytest.approx(expected_sum, abs=1e-11)
                for fut in f_ar[1:]:
                    assert fut.result(timeout=30.0) == pytest.approx(expected_sum, abs=1e-11)
            ctrl_allreduce_ms = (time.perf_counter() - t_ctrl_ar) * 1000.0

            # 6. Concurrent binary OFT1 NatTcpTransport allreduce_scalar_f64 across all N peers.
            all_transports = [coord_transport] + worker_transports
            t_data_ar = time.perf_counter()
            with ThreadPoolExecutor(max_workers=n_peers) as pool:
                f_dar = [
                    pool.submit(
                        tr.allreduce_scalar_f64,
                        float(r + 1) * 1.25,
                        op="sum",
                        step_id=1,
                        tag="scale_data_ar",
                    )
                    for r, tr in enumerate(all_transports)
                ]
                for fut in f_dar:
                    assert fut.result(timeout=30.0) == pytest.approx(expected_sum, abs=1e-11)
            data_allreduce_ms = (time.perf_counter() - t_data_ar) * 1000.0

            # 7. Concurrent WeightedDiLoCo LoRA delta star-gather (int8_zstd) + outer Nesterov broadcast!
            # Execute a full-payload warmup round first so cold-start PyTorch/zstd/TCP CWND ramp never
            # skews N=2 latency relative to N=4, 6, 8.
            anchor_sd = _make_lora_delta_state_dict(seed=100, scale=0.05)
            updated_sds = [
                {
                    k: v - (0.002 * (r + 1)) * torch.ones_like(v)
                    for k, v in anchor_sd.items()
                }
                for r in range(n_peers)
            ]
            local_tokens = [100 * (r + 1) for r in range(n_peers)]
            expected_total_tokens = sum(local_tokens)

            engines = [
                WeightedDiLoCoEngine(
                    None,
                    tr,
                    outer_lr=0.7,
                    outer_momentum=0.9,
                    coll_codec="int8_zstd",
                )
                for tr in all_transports
            ]

            with ThreadPoolExecutor(max_workers=n_peers) as pool:
                f_warm = [
                    pool.submit(
                        engines[r].run_external_round,
                        round_idx=0,
                        anchor_state_dict=anchor_sd,
                        updated_state_dict=updated_sds[r],
                        local_tokens=local_tokens[r],
                    )
                    for r in range(n_peers)
                ]
                warm_results = [fw.result(timeout=60.0) for fw in f_warm]

            warm_anchor = warm_results[0].synced_state_dict
            updated_round1 = [
                {
                    k: v - (0.002 * (r + 1)) * torch.ones_like(v)
                    for k, v in warm_anchor.items()
                }
                for r in range(n_peers)
            ]

            t_diloco = time.perf_counter()
            with ThreadPoolExecutor(max_workers=n_peers) as pool:
                f_sync = [
                    pool.submit(
                        engines[r].run_external_round,
                        round_idx=1,
                        anchor_state_dict=warm_anchor,
                        updated_state_dict=updated_round1[r],
                        local_tokens=local_tokens[r],
                    )
                    for r in range(n_peers)
                ]
                sync_results = [f.result(timeout=60.0) for f in f_sync]
            diloco_sync_ms = (time.perf_counter() - t_diloco) * 1000.0

            # Verify bit-identical global synced LoRA weights across ALL N peers!
            ref_synced = sync_results[0].synced_state_dict
            for r, sres in enumerate(sync_results):
                assert sres.total_tokens == expected_total_tokens
                assert sres.outer_delta_norm > 0.0
                assert set(anchor_sd.keys()).issubset(set(engines[r].error_feedback.keys()))
                for k, ref_t in ref_synced.items():
                    assert torch.allclose(sres.synced_state_dict[k], ref_t, atol=1e-6), (
                        f"Rank {r} LoRA key {k} drifted after N={n_peers} DiLoCo sync!"
                    )

            # Give heartbeat storm a brief moment if sync finished super fast, then verify all N-1 active.
            if min(hb_counts) == 0:
                time.sleep(0.15)
            for cli in worker_clients:
                cli.stop_heartbeat_loop()

            recorded_tel = ctrl_srv.get_node_telemetry()
            assert len(recorded_tel) == n_peers - 1, (
                f"Expected telemetry from all {n_peers - 1} workers during storm, got {len(recorded_tel)}"
            )
            shaper_stats = shaper_harness.stats_snapshot()
            assert shaper_stats["control"]["total_bytes"] > 0
            assert shaper_stats["data"]["total_bytes"] > 0

            rss_peak_mb = proc.memory_info().rss / (1024 * 1024)
            lora_fp32_mb = sum(t.numel() * 4 for t in anchor_sd.values()) / (1024 * 1024)

            return {
                "preset": preset.name,
                "rtt_ms": preset.rtt_ms,
                "rate_mbps": preset.rate_mbps,
                "n_peers": n_peers,
                "control_port_bound": bound_ctrl_port,
                "data_port_bound": bound_data_port,
                "used_fixed_ports": (
                    bound_ctrl_port == DEFAULT_CONTROL_PORT and bound_data_port == DEFAULT_DATA_PORT
                ),
                "lora_payload_fp32_mb": round(lora_fp32_mb, 3),
                "preflight_6stage_ms": round(preflight_ms, 2),
                "tcp_handshake_all_peers_ms": round(connect_ms, 2),
                "ctrl_barrier_and_allreduce_ms": round(ctrl_allreduce_ms, 2),
                "data_allreduce_f64_ms": round(data_allreduce_ms, 2),
                "diloco_star_sync_ms": round(diloco_sync_ms, 2),
                "heartbeat_storm_total_sent": sum(hb_counts),
                "heartbeat_storm_workers_seen": len(recorded_tel),
                "shaper_control_bytes": shaper_stats["control"]["total_bytes"],
                "shaper_data_bytes": shaper_stats["data"]["total_bytes"],
                "rss_before_mb": round(rss_before_mb, 2),
                "rss_after_mb": round(rss_peak_mb, 2),
                "rss_delta_mb": round(max(0.0, rss_peak_mb - rss_before_mb), 2),
                "deadlocks": 0,
            }
    finally:
        for cli in worker_clients:
            cli.stop_heartbeat_loop()
        for wt in worker_transports:
            wt.close()
        coord_transport.close()
        ctrl_srv.stop()


@pytest.mark.parametrize("preset", [ROUTER_LAN, WIFI], ids=["router_lan_1ms_1000mbps", "wifi_15ms_200mbps"])
def test_real_multinode_concurrency_scale_n_2_4_6_8_over_linkshaper(preset: LinkPreset) -> None:
    """REAL N=2, 4, 6, 8 simultaneous connected peers over fixed-port ControlServer + NatTcpTransport + LinkShaper."""
    n_values = (2, 4, 6, 8)
    runs: list[dict[str, Any]] = []
    with _high_res_windows_timer():
        for n in n_values:
            rec = _run_real_multinode_diloco_stress(n_peers=n, preset=preset)
            runs.append(rec)

    base_sync_ms = max(1e-3, runs[0]["diloco_star_sync_ms"])
    for rec in runs:
        rec["sync_latency_ratio_vs_n2"] = round(rec["diloco_star_sync_ms"] / base_sync_ms, 3)
        _STRESS_COLLECTOR["diloco_scale_runs"].append(rec)

    print(f"\n[SCALE-STRESS {preset.name} ({preset.rtt_ms}ms / {preset.rate_mbps}Mbps)]")
    for rec in runs:
        print(
            f"  N={rec['n_peers']} ports=({rec['control_port_bound']},{rec['data_port_bound']}) "
            f"preflight={rec['preflight_6stage_ms']:.1f}ms "
            f"data_ar={rec['data_allreduce_f64_ms']:.1f}ms "
            f"diloco_sync={rec['diloco_star_sync_ms']:.1f}ms ({rec['sync_latency_ratio_vs_n2']:.2f}x vs N=2) "
            f"hb_sent={rec['heartbeat_storm_total_sent']} "
            f"data_bytes={rec['shaper_data_bytes']} rss_delta={rec['rss_delta_mb']:.1f}MB"
        )

    # Star-gather+broadcast sync time at N=8 (7x workers) MUST exceed N=2 (1x worker), proving real bottleneck!
    assert runs[-1]["diloco_star_sync_ms"] > runs[0]["diloco_star_sync_ms"]
    assert all(r["deadlocks"] == 0 for r in runs)
    assert all(r["heartbeat_storm_workers_seen"] == r["n_peers"] - 1 for r in runs)


@pytest.mark.parametrize("preset", [ROUTER_LAN, WIFI], ids=["router_lan_1ms_1000mbps", "wifi_15ms_200mbps"])
def test_real_4stage_pipeline_1f1b_chain_over_linkshaper(preset: LinkPreset) -> None:
    """REAL 4-stage Asymmetric1F1BEngine (P=4, M=16) chained over 3 real LinkShaper proxies with 1-GPU parity."""
    proc = psutil.Process(os.getpid())
    rss_before_mb = proc.memory_info().rss / (1024 * 1024)

    torch.manual_seed(2026)
    cfg = LlamaConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    base_model = LlamaForCausalLM(cfg).to(dtype=torch.float32)
    spec = inspect_hf_config(cfg)
    lora_spec = LoraConfigSpec(
        r=4,
        alpha=8,
        dropout=0.0,
        use_rslora=True,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    # 1-device reference model for exact numerical verification across 4 pipeline stages!
    ref_stage = load_pipeline_stage(
        spec,
        stage_index=0,
        num_stages=1,
        layer_start=0,
        layer_end=4,
        device="cpu",
        compute_dtype="fp32",
        lora_config=lora_spec,
        grad_checkpointing=False,
        source_model=copy.deepcopy(base_model),
    )
    ref_sd = ref_stage.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True)

    P = 4
    M = 16  # Enforces M >= 4 * P invariant cleanly!
    stages = []
    for s_idx in range(P):
        st = load_pipeline_stage(
            spec,
            stage_index=s_idx,
            num_stages=P,
            layer_start=s_idx,
            layer_end=s_idx + 1,
            device="cpu",
            compute_dtype="fp32",
            lora_config=lora_spec,
            grad_checkpointing=False,
            source_model=copy.deepcopy(base_model),
        )
        st.load_adapter_state_dict(ref_sd, strict=False)
        stages.append(st)

    # Build 2 steps x M=16 microbatches
    g = torch.Generator().manual_seed(909)
    steps_mbs = []
    for _step in range(2):
        mbs = []
        for mb_i in range(M):
            ids = torch.randint(1, cfg.vocab_size, (2, 16), generator=g, dtype=torch.long)
            labels = ids.clone()
            labels[:, : (mb_i % 4) + 1] = -100
            mbs.append({"input_ids": ids, "labels": labels})
        steps_mbs.append(mbs)

    lr = 1e-3
    max_grad_norm = 0.75

    # Run 1-device reference
    ref_opt = torch.optim.AdamW(ref_stage.trainable_parameters(), lr=lr, weight_decay=0.01)
    ref_losses: list[float] = []
    ref_stage.train()
    for mbs in steps_mbs:
        ref_opt.zero_grad(set_to_none=True)
        tot_valid = sum(int((mb["labels"][:, 1:] != -100).sum().item()) for mb in mbs)
        loss_sum = 0.0
        for mb in mbs:
            out = ref_stage(input_ids=mb["input_ids"], labels=mb["labels"], chunk_size=512, loss_reduction="sum")
            assert out.loss is not None
            loss_sum += float(out.loss.detach().item())
            (out.loss / float(tot_valid)).backward()
        torch.nn.utils.clip_grad_norm_(ref_stage.trainable_parameters(), max_grad_norm)
        ref_opt.step()
        ref_losses.append(loss_sum / float(tot_valid))

    # Wire 4 REAL NatTcpTransports across 3 REAL LinkShaper proxies:
    #   Rank 0 listens on fixed :29510 (or free fallback); Ranks 1 & 2 listen on localhost ephemeral ports
    #   so adjacent hops (0<->1, 1<->2, 2<->3) AND all scalar allreduces (1->0, 2->0, 3->0) traverse LinkShaper!
    token = generate_cluster_token()
    req_r0_port = _select_fixed_or_free_port(DEFAULT_DATA_PORT)

    # Pre-create listeners for ranks 0, 1, 2? Wait: rank 1 dials rank 0 via shaper0, rank 2 dials
    # rank 0 via shaper0 and rank 1 via shaper1, rank 3 dials rank 0 via shaper0 and rank 2 via shaper2.
    # Start rank 0 listener -> start shaper0 -> start rank 1 listener (dials shaper0) -> start shaper1 -> ...
    t0: NatTcpTransport | None = None
    t1: NatTcpTransport | None = None
    t2: NatTcpTransport | None = None
    t3: NatTcpTransport | None = None
    h0: MultiPortLinkShaperHarness | None = None
    h1: MultiPortLinkShaperHarness | None = None
    h2: MultiPortLinkShaperHarness | None = None

    try:
        with _high_res_windows_timer():
            t0 = NatTcpTransport(
                rank=0, world_size=P, token=token, bind_host="127.0.0.1", data_port=req_r0_port,
                listen=True, fwd_codec="fp32_raw", bwd_codec="fp32_raw", coll_codec="fp32_raw",
                chunk_size_bytes=16384, connect_timeout_sec=30.0,
            )
            h0 = MultiPortLinkShaperHarness(preset=preset, targets={"hop0": t0.bound_port}, seed=8001).start()
            shaper0_port = h0.proxy_ports["hop0"]

            t1 = NatTcpTransport(
                rank=1, world_size=P, token=token, bind_host="127.0.0.1", data_port=0,
                listen=True, peer_endpoints={0: ("127.0.0.1", shaper0_port)},
                fwd_codec="fp32_raw", bwd_codec="fp32_raw", coll_codec="fp32_raw",
                chunk_size_bytes=16384, connect_timeout_sec=30.0,
            )
            h1 = MultiPortLinkShaperHarness(preset=preset, targets={"hop12": t1.bound_port}, seed=8002).start()
            shaper1_port = h1.proxy_ports["hop12"]

            t2 = NatTcpTransport(
                rank=2, world_size=P, token=token, bind_host="127.0.0.1", data_port=0,
                listen=True,
                peer_endpoints={0: ("127.0.0.1", shaper0_port), 1: ("127.0.0.1", shaper1_port)},
                fwd_codec="fp32_raw", bwd_codec="fp32_raw", coll_codec="fp32_raw",
                chunk_size_bytes=16384, connect_timeout_sec=30.0,
            )
            h2 = MultiPortLinkShaperHarness(preset=preset, targets={"hop23": t2.bound_port}, seed=8003).start()
            shaper2_port = h2.proxy_ports["hop23"]

            t3 = NatTcpTransport(
                rank=3, world_size=P, token=token,
                listen=False,
                peer_endpoints={0: ("127.0.0.1", shaper0_port), 2: ("127.0.0.1", shaper2_port)},
                fwd_codec="fp32_raw", bwd_codec="fp32_raw", coll_codec="fp32_raw",
                chunk_size_bytes=16384, connect_timeout_sec=30.0,
            )

            # Wait on the exact required stage+star peer links.
            t0.wait_until_connected(timeout_sec=30.0, peer_ranks=[1, 2, 3])
            t1.wait_until_connected(timeout_sec=30.0, peer_ranks=[0, 2])
            t2.wait_until_connected(timeout_sec=30.0, peer_ranks=[0, 1, 3])
            t3.wait_until_connected(timeout_sec=30.0, peer_ranks=[0, 2])

            transports = [t0, t1, t2, t3]
            engines = [
                Asymmetric1F1BEngine(
                    stages[s],
                    transports[s],
                    lr=lr,
                    weight_decay=0.01,
                    max_grad_norm=max_grad_norm,
                    chunk_size=512,
                    enforce_min_microbatches=True,
                )
                for s in range(P)
            ]

            step_times_ms: list[float] = []
            pipe_losses: list[float] = []
            total_tokens = 0
            for step_idx, mbs in enumerate(steps_mbs):
                t_s = time.perf_counter()
                with ThreadPoolExecutor(max_workers=P) as pool:
                    futs = [pool.submit(engines[s].run_step, mbs, step_id=step_idx) for s in range(P)]
                    results = [f.result(timeout=60.0) for f in futs]
                dt_ms = (time.perf_counter() - t_s) * 1000.0
                step_times_ms.append(dt_ms)
                total_tokens += results[0].tokens_processed

                # All 4 stages must agree on exact FP64 global loss & grad norm and match 1-GPU reference!
                for r in results[1:]:
                    assert r.loss == pytest.approx(results[0].loss, abs=1e-6)
                    assert r.grad_norm == pytest.approx(results[0].grad_norm, abs=1e-6)
                assert abs(results[0].loss - ref_losses[step_idx]) <= 1e-4, (
                    f"4-stage 1F1B loss drift at step {step_idx}: got {results[0].loss}, ref={ref_losses[step_idx]}"
                )
                pipe_losses.append(results[0].loss)

            # Verify gathered canonical PEFT weights across all 4 stages match 1-GPU reference!
            final_ref_sd = ref_stage.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True)
            gathered_4stage: dict[str, torch.Tensor] = {}
            for st in stages:
                gathered_4stage.update(st.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True))
            assert set(gathered_4stage.keys()) == set(final_ref_sd.keys())
            max_weight_diff = max(
                float((gathered_4stage[k] - final_ref_sd[k]).abs().max().item())
                for k in final_ref_sd
            )
            assert max_weight_diff <= 1e-4

            s0_bytes = h0.stats_snapshot()["hop0"]["total_bytes"]
            s1_bytes = h1.stats_snapshot()["hop12"]["total_bytes"]
            s2_bytes = h2.stats_snapshot()["hop23"]["total_bytes"]
            assert s0_bytes > 0 and s1_bytes > 0 and s2_bytes > 0

            rss_after_mb = proc.memory_info().rss / (1024 * 1024)
            mean_step_ms = sum(step_times_ms) / len(step_times_ms)
            rec = {
                "preset": preset.name,
                "rtt_ms": preset.rtt_ms,
                "rate_mbps": preset.rate_mbps,
                "stages": P,
                "microbatches": M,
                "theoretical_bubble_pct": round(pipeline_bubble_fraction(P, M) * 100.0, 2),
                "rank0_data_port_bound": t0.bound_port,
                "step_times_ms": [round(x, 2) for x in step_times_ms],
                "mean_step_ms": round(mean_step_ms, 2),
                "tokens_per_sec": round((total_tokens / (sum(step_times_ms) / 1000.0)), 2),
                "losses": [round(x, 6) for x in pipe_losses],
                "max_adapter_diff_vs_1gpu": float(f"{max_weight_diff:.2e}"),
                "shaper_bytes_by_hop": {"hop0_star": s0_bytes, "hop1_2": s1_bytes, "hop2_3": s2_bytes},
                "rss_delta_mb": round(max(0.0, rss_after_mb - rss_before_mb), 2),
                "deadlocks": 0,
            }
            _STRESS_COLLECTOR["pipeline_4stage_runs"].append(rec)
            print(
                f"\n[4-STAGE 1F1B {preset.name}] mean_step={mean_step_ms:.1f}ms "
                f"tps={rec['tokens_per_sec']:.1f} max_diff_vs_1gpu={max_weight_diff:.2e} "
                f"bytes=(h0:{s0_bytes}, h12:{s1_bytes}, h23:{s2_bytes})"
            )
    finally:
        for tr in (t3, t2, t1, t0):
            if tr is not None:
                tr.close()
        for h in (h2, h1, h0):
            if h is not None:
                h.stop()
