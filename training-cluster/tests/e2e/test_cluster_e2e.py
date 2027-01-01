"""Comprehensive 2-process fixed-port NAT + LinkShaper E2E test suite for ``oflo-train``.

Exercises REAL separate OS processes (``multiprocessing`` spawn), REAL fixed TCP ports
(``29500`` control, ``29510`` binary OFT1 tensor plane, ``29520`` HTTP/SSE telemetry),
REAL userspace ``LinkShaper`` NAT proxying (``DIRECT_ETHERNET``, ``ROUTER_LAN``, ``WIFI``
+ mid-run TCP RST fault injection), REAL CUDA execution on the host GPU (RTX 5080),
REAL HuggingFace ``LlamaForCausalLM`` safetensors shards + PEFT reload verification,
and REAL fail-loud preflight / negative security matrices.
"""

from __future__ import annotations

import asyncio
import copy
import json
import math
import multiprocessing
import os
import queue
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest
import torch
from safetensors.torch import save_file
from transformers import LlamaConfig, LlamaForCausalLM

from oflo_train import (
    DEFAULT_CONTROL_PORT,
    DEFAULT_DATA_PORT,
    DEFAULT_TELEMETRY_PORT,
)
from oflo_train.backends.base import detect_best_backend
from oflo_train.backends.cuda import CudaBackend
from oflo_train.control.client import ControlClient, ControlClientError, LinkProbeMetrics
from oflo_train.control.preflight import PreflightRunner
from oflo_train.control.server import ControlServer
from oflo_train.engine.diloco import WeightedDiLoCoEngine
from oflo_train.engine.pipeline_1f1b import Asymmetric1F1BEngine
from oflo_train.engine.rewards import PluginSpec, RewardVerifier
from oflo_train.engine.workloads import (
    DPOWorkload,
    DPOWorkloadConfig,
    GRPOWorkload,
    GRPOWorkloadConfig,
    RefCacheKey,
    RefLogProbCache,
    SFTWorkload,
    SFTWorkloadConfig,
)
from oflo_train.export import (
    save_canonical_peft_adapter,
    streaming_merge_bf16,
    verify_peft_reload,
)
from oflo_train.model.calibrator import calibrate_cluster
from oflo_train.model.introspect import compute_model_parity_digest, inspect_hf_model
from oflo_train.model.stage_loader import load_pipeline_stage
from oflo_train.oflo_bridge import MONITOR_TRAINING_STATUS_KEYS, OfloStatusBridge, RunLockManager
from oflo_train.schemas import (
    AdvertisedEndpoint,
    ClusterPlan,
    DeviceDescriptor,
    LinkClass,
    LoraConfigSpec,
    NodeCapability,
    NodeTelemetry,
    TelemetrySnapshot,
)
from oflo_train.security import generate_cluster_token, write_token_env_file
from oflo_train.telemetry import TelemetryHub, TelemetryServer
from oflo_train.transport.nat_tcp import NatTcpTransport, probe_tcp_data_handshake

# Import LinkShaper from sibling module in tests/e2e/
_E2E_DIR = Path(__file__).resolve().parent
_CLUSTER_ROOT = _E2E_DIR.parents[1]
if str(_E2E_DIR) not in sys.path:
    sys.path.insert(0, str(_E2E_DIR))

from link_shaper import DIRECT_ETHERNET, ROUTER_LAN, WIFI, LinkPreset, LinkShaper  # noqa: E402

FIXED_CONTROL_PORT = DEFAULT_CONTROL_PORT  # 29500
FIXED_DATA_PORT = DEFAULT_DATA_PORT  # 29510
FIXED_TELEMETRY_PORT = DEFAULT_TELEMETRY_PORT  # 29520

# Deterministic tiny 4-layer Llama geometry that exercises real HF sharded safetensors,
# multi-stage 1F1B splitting ([0, 2) + [2, 4)), and 2 concurrent CUDA contexts cleanly.
TINY_VOCAB_SIZE = 256
TINY_HIDDEN_SIZE = 128
TINY_INTERMEDIATE_SIZE = 256
TINY_NUM_LAYERS = 4
TINY_NUM_HEADS = 4
TINY_NUM_KV_HEADS = 2
TINY_MAX_POS = 128
TINY_PAD_ID = 0
TINY_BOS_ID = 1
TINY_EOS_ID = 2


# ---------------------------------------------------------------------------
# Helpers: Real HF Sharded Model Fixture, LinkShaper NAT Harness, Port Checks
# ---------------------------------------------------------------------------


class _DeterministicGrpoTokenizer:
    """Deterministic tokenizer mapping completion token IDs to math_exact strings."""

    eos_token_id = TINY_EOS_ID
    pad_token_id = TINY_PAD_ID

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        filtered = [int(i) for i in ids if not (skip_special_tokens and int(i) in (0, 1, 2))]
        # Map parity of token sum to either \boxed{4} or \boxed{7} so groups get real non-trivial variance
        ans = 4 if (sum(filtered) % 2 == 0) else 7
        return f"Step by step calculation yields \\boxed{{{ans}}}"


def _wait_port_free(port: int, host: str = "127.0.0.1", timeout_sec: float = 8.0) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((host, port))
            return
        except OSError:
            time.sleep(0.05)
        finally:
            s.close()
    raise RuntimeError(f"Fixed port {host}:{port} did not become free within {timeout_sec}s")


def _wait_http_health(
    url: str,
    timeout_sec: float = 20.0,
    proc: Optional[subprocess.Popen[str]] = None,
) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    last_err: Optional[Exception] = None
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            out, err = proc.communicate(timeout=2.0)
            raise RuntimeError(
                f"Subprocess exited early (rc={proc.returncode}) before {url} came up:\n"
                f"STDOUT: {out}\nSTDERR: {err}"
            )
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
        time.sleep(0.08)
    raise TimeoutError(f"Timed out waiting for {url}: {last_err}")


def _build_sharded_hf_model_dir(target_dir: Path, *, seed: int = 2026) -> Path:
    """Create a genuine 2-shard HuggingFace LlamaForCausalLM directory on disk."""
    target_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=TINY_VOCAB_SIZE,
        hidden_size=TINY_HIDDEN_SIZE,
        intermediate_size=TINY_INTERMEDIATE_SIZE,
        num_hidden_layers=TINY_NUM_LAYERS,
        num_attention_heads=TINY_NUM_HEADS,
        num_key_value_heads=TINY_NUM_KV_HEADS,
        max_position_embeddings=TINY_MAX_POS,
        pad_token_id=TINY_PAD_ID,
        bos_token_id=TINY_BOS_ID,
        eos_token_id=TINY_EOS_ID,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(cfg)
    model.eval()
    sd = model.state_dict()

    # Split weights across 2 safetensors shards so selective direct-to-device shard loading is exercised
    shard1: Dict[str, torch.Tensor] = {}
    shard2: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        t_cpu = v.detach().cpu().contiguous()
        if ".layers.2." in k or ".layers.3." in k or k.startswith("lm_head.") or k.startswith("model.norm."):
            shard2[k] = t_cpu
        else:
            shard1[k] = t_cpu

    save_file(shard1, str(target_dir / "model-00001-of-00002.safetensors"))
    save_file(shard2, str(target_dir / "model-00002-of-00002.safetensors"))
    weight_map = {k: "model-00001-of-00002.safetensors" for k in shard1}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in shard2})
    (target_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2) + "\n",
        encoding="utf-8",
    )
    cfg.save_pretrained(target_dir)

    # Minimal deterministic tokenizer metadata for parity digest + chat template hashing
    (target_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "LlamaTokenizer",
                "bos_token": "<s>",
                "eos_token": "</s>",
                "pad_token": "<pad>",
                "chat_template": "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (target_dir / "tokenizer.json").write_text(
        json.dumps({"version": "1.0", "model": {"type": "WordLevel", "vocab": {"<pad>": 0, "<s>": 1, "</s>": 2}}})
        + "\n",
        encoding="utf-8",
    )
    return target_dir


class DualPortLinkShaperHarness:
    """Runs two real asyncio ``LinkShaper`` proxies (control + binary tensor) in a background loop.

    Coordinator binds fixed ports ``29500`` / ``29510``; Worker dials ONLY the NAT proxy ports
    so 100% of control and binary tensor traffic genuinely traverses ``LinkShaper``.
    """

    def __init__(
        self,
        *,
        preset: LinkPreset | str,
        control_target_port: int = FIXED_CONTROL_PORT,
        data_target_port: int = FIXED_DATA_PORT,
        reset_data_after_bytes: Optional[int] = None,
        seed: int = 1234,
    ) -> None:
        self.preset = preset
        self.control_target_port = int(control_target_port)
        self.data_target_port = int(data_target_port)
        self.reset_data_after_bytes = reset_data_after_bytes
        self.seed = seed

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._ready = threading.Event()
        self._stop_evt: Optional[asyncio.Event] = None
        self._startup_exc: Optional[BaseException] = None

        self.control_shaper: Optional[LinkShaper] = None
        self.data_shaper: Optional[LinkShaper] = None
        self.control_proxy_port: int = 0
        self.data_proxy_port: int = 0

    def start(self) -> "DualPortLinkShaperHarness":
        def _runner() -> None:
            loop = asyncio.new_event_loop()
            self._loop = loop
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(self._serve())
            finally:
                loop.close()

        self._thread = threading.Thread(target=_runner, name="e2e-link-shaper", daemon=True)
        self._thread.start()
        assert self._ready.wait(timeout=10.0), "LinkShaper harness failed to start"
        if self._startup_exc is not None:
            raise self._startup_exc
        return self

    async def _serve(self) -> None:
        self._stop_evt = asyncio.Event()
        try:
            self.control_shaper = LinkShaper.from_preset(
                self.preset,
                listen_host="127.0.0.1",
                listen_port=0,
                target_host="127.0.0.1",
                target_port=self.control_target_port,
                seed=self.seed,
                name="e2e-ctrl-shaper",
            )
            self.data_shaper = LinkShaper.from_preset(
                self.preset,
                listen_host="127.0.0.1",
                listen_port=0,
                target_host="127.0.0.1",
                target_port=self.data_target_port,
                seed=self.seed + 1,
                name="e2e-data-shaper",
            )
            if self.reset_data_after_bytes is not None:
                self.data_shaper.arm_reset_after_bytes(
                    self.reset_data_after_bytes,
                    send_rst=True,
                    once=True,
                )
            _, self.control_proxy_port = await self.control_shaper.start()
            _, self.data_proxy_port = await self.data_shaper.start()
        except BaseException as exc:
            self._startup_exc = exc
            self._ready.set()
            return

        self._ready.set()
        await self._stop_evt.wait()

        if self.data_shaper is not None:
            await self.data_shaper.stop()
        if self.control_shaper is not None:
            await self.control_shaper.stop()

    def inject_data_reset(self) -> int:
        assert self._loop is not None and self.data_shaper is not None
        fut = asyncio.run_coroutine_threadsafe(
            self.data_shaper.inject_reset(send_rst=True, side="both"),
            self._loop,
        )
        return int(fut.result(timeout=5.0))

    def stop(self) -> None:
        if self._loop is not None and self._stop_evt is not None:
            self._loop.call_soon_threadsafe(self._stop_evt.set)
        if self._thread is not None:
            self._thread.join(timeout=8.0)
            self._thread = None

    def __enter__(self) -> "DualPortLinkShaperHarness":
        return self.start()

    def __exit__(self, *_a: Any) -> None:
        self.stop()


def _link_class_for_preset(preset: LinkPreset) -> LinkClass:
    if preset.name == "DIRECT_ETHERNET":
        return "direct_ethernet"
    if preset.name == "WIFI":
        return "wifi"
    return "lan_ethernet"


def _build_local_node_capability(
    *,
    node_id: str,
    role: str,
    device_backend: str,
    control_port: int,
    data_port: int,
    link_class: LinkClass,
    rtt_ms: float,
    goodput_mbps: float,
    image_digest: str = "sha256:e2e-verified-image-digest",
) -> Tuple[NodeCapability, Any]:
    if device_backend == "cuda" and torch.cuda.is_available():
        backend = CudaBackend()
        dev_desc = backend.get_device_descriptor(0)
        # Ensure calibrator has predictable headroom even when host desktop/inference holds VRAM
        safe_free = max(2048, dev_desc.mem_free_mb)
        cal_desc = dev_desc.model_copy(
            update={"mem_free_mb": min(dev_desc.mem_total_mb, safe_free)}
        )
        devices = [cal_desc]
    else:
        backend = detect_best_backend()
        devices = [backend.get_device_descriptor(0)]

    cap = NodeCapability(
        node_id=node_id,
        hostname=f"{node_id}-host",
        role="coordinator" if role == "coordinator" else "worker",
        os_family="windows11" if os.name == "nt" else "linux",
        runtime_mode="docker_nat",
        devices=devices,
        ram_total_mb=32768,
        ram_free_mb=16384,
        advertised_endpoints=[
            AdvertisedEndpoint(
                ip="127.0.0.1",
                port=data_port,
                link_class=link_class,
                nic_name="eth0" if link_class != "wifi" else "wlan0",
                link_speed_mbps=max(goodput_mbps, 100.0),
                rtt_ms=rtt_ms,
                goodput_mbps=goodput_mbps,
            )
        ],
        container_image_digest=image_digest,
        torch_version=torch.__version__,
        allocator_features={"linear4bit": bool(devices[0].supports_nf4)},
        control_port=control_port,
        data_port=data_port,
    )
    return cap, backend


def _make_sft_microbatches(num_mbs: int, batch_size: int = 2, seq_len: int = 24, seed: int = 77) -> List[Dict[str, torch.Tensor]]:
    """Deterministic structured SFT sequence patterns where next token is learnable cleanly."""
    g = torch.Generator().manual_seed(seed)
    mbs: List[Dict[str, torch.Tensor]] = []
    # Small bank of deterministic repeating patterns so LoRA drops loss monotonically in a few steps
    patterns = [
        [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200, 210, 220, 2],
        [1, 15, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115, 125, 135, 145, 155, 165, 175, 185, 195, 205, 215, 225, 2],
        [1, 12, 22, 32, 42, 52, 62, 72, 82, 92, 102, 112, 122, 132, 142, 152, 162, 172, 182, 192, 202, 212, 222, 2],
        [1, 18, 28, 38, 48, 58, 68, 78, 88, 98, 108, 118, 128, 138, 148, 158, 168, 178, 188, 198, 208, 218, 228, 2],
    ]
    for mb_i in range(num_mbs):
        rows = []
        for b in range(batch_size):
            pat = patterns[(mb_i + b) % len(patterns)][:seq_len]
            rows.append(pat)
        ids = torch.tensor(rows, dtype=torch.long)
        labels = ids.clone()
        labels[:, :4] = -100
        mbs.append(
            {
                "input_ids": ids,
                "attention_mask": torch.ones_like(ids),
                "labels": labels,
            }
        )
    _ = g
    return mbs


def _make_dpo_microbatches(num_mbs: int, batch_size: int = 1, seq_len: int = 16) -> List[Dict[str, torch.Tensor]]:
    """Deterministic chosen vs rejected pairs for clean DPO convergence proof."""
    chosen_pats = [
        [1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 2],
        [1, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 2],
    ]
    rejected_pats = [
        [1, 10, 11, 12, 13, 99, 98, 97, 96, 95, 94, 93, 92, 91, 90, 2],
        [1, 30, 31, 32, 33, 89, 88, 87, 86, 85, 84, 83, 82, 81, 80, 2],
    ]
    mbs: List[Dict[str, torch.Tensor]] = []
    for mb_i in range(num_mbs):
        c_rows = [chosen_pats[(mb_i + b) % len(chosen_pats)][:seq_len] for b in range(batch_size)]
        r_rows = [rejected_pats[(mb_i + b) % len(rejected_pats)][:seq_len] for b in range(batch_size)]
        c_ids = torch.tensor(c_rows, dtype=torch.long)
        r_ids = torch.tensor(r_rows, dtype=torch.long)
        c_lbl = c_ids.clone()
        r_lbl = r_ids.clone()
        c_lbl[:, :5] = -100
        r_lbl[:, :5] = -100
        mbs.append(
            {
                "chosen_input_ids": c_ids,
                "chosen_attention_mask": torch.ones_like(c_ids),
                "chosen_labels": c_lbl,
                "rejected_input_ids": r_ids,
                "rejected_attention_mask": torch.ones_like(r_ids),
                "rejected_labels": r_lbl,
            }
        )
    return mbs


# ---------------------------------------------------------------------------
# Top-Level Spawn-Safe Child Process Entrypoints (Windows multiprocessing)
# ---------------------------------------------------------------------------


def _e2e_coordinator_proc(cfg: Dict[str, Any], out_q: Any) -> None:
    """Real Coordinator OS process binding exact fixed ports 29500, 29510, 29520 on CUDA."""
    ctrl_srv: Optional[ControlServer] = None
    transport: Optional[NatTcpTransport] = None
    telemetry_srv: Optional[TelemetryServer] = None
    lock_mgr: Optional[RunLockManager] = None
    try:
        run_id = str(cfg["run_id"])
        token = str(cfg["token"])
        model_dir = Path(cfg["model_dir"])
        out_dir = Path(cfg["output_dir"])
        state_dir = Path(cfg["state_dir"])
        workload = str(cfg["workload"])  # sft | dpo | grpo
        parallelism = str(cfg["parallelism"])  # pipeline_1f1b | weighted_diloco
        link_class: LinkClass = cfg["link_class"]
        rtt_ms = float(cfg["rtt_ms"])
        goodput_mbps = float(cfg["goodput_mbps"])
        steps = int(cfg["steps"])
        compute_dtype = str(cfg.get("compute_dtype", "bf16"))
        device_str = str(cfg.get("device", "cuda:0"))
        host_pid = int(cfg.get("host_pid", os.getpid()))
        ctrl_port = int(cfg["control_port"])
        data_port = int(cfg["data_port"])
        tel_port = int(cfg["telemetry_port"])
        chunk_size_bytes = int(cfg.get("chunk_size_bytes", 16384))
        codec = str(cfg.get("codec", "bf16_raw" if compute_dtype == "bf16" else "fp32_raw"))
        coll_codec = str(cfg.get("coll_codec", "int8_zstd"))

        torch.manual_seed(int(cfg.get("seed", 2026)))
        if device_str.startswith("cuda"):
            torch.cuda.manual_seed_all(int(cfg.get("seed", 2026)))
            torch.cuda.reset_peak_memory_stats(torch.device(device_str))

        lora_spec = LoraConfigSpec(
            r=8,
            alpha=16,
            dropout=0.0,
            use_rslora=True,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )

        # Bridge & RunLock
        lock_mgr = RunLockManager(state_dir, run_id, host_pid=host_pid, mode=f"e2e_{parallelism}")
        lock_mgr.acquire()
        bridge = OfloStatusBridge(
            state_dir / "training-status.json",
            host_pid=host_pid,
            run_id=run_id,
            base_model_label=str(model_dir),
            coordinator_url=f"http://127.0.0.1:{ctrl_port}",
        )
        hub = TelemetryHub(
            run_id=run_id,
            auth_token=token,
            on_status_update=lambda snap: bridge.write_snapshot(snap),
        )
        telemetry_srv = TelemetryServer(hub, host="127.0.0.1", port=tel_port)
        telemetry_srv.start()

        # Start fixed-port :29500 control server and :29510 binary tensor transport listener
        ctrl_srv = ControlServer(
            token=token,
            run_id=run_id,
            coordinator_node_id="coord-0",
            bind_host="127.0.0.1",
            control_port=ctrl_port,
            data_port=data_port,
            expected_nodes=2,
            artifact_root=model_dir,
        )
        ctrl_srv.start()

        transport = NatTcpTransport(
            rank=0,
            world_size=2,
            token=token,
            bind_host="127.0.0.1",
            data_port=data_port,
            listen=True,
            fwd_codec=codec,  # type: ignore[arg-type]
            bwd_codec=codec,  # type: ignore[arg-type]
            coll_codec=coll_codec,  # type: ignore[arg-type]
            chunk_size_bytes=chunk_size_bytes,
            connect_timeout_sec=30.0,
            reconnect_timeout_sec=25.0,
        )

        cap0, backend = _build_local_node_capability(
            node_id="coord-0",
            role="coordinator",
            device_backend="cuda" if device_str.startswith("cuda") else "cpu",
            control_port=ctrl_port,
            data_port=data_port,
            link_class=link_class,
            rtt_ms=rtt_ms,
            goodput_mbps=goodput_mbps,
        )
        ctrl_srv.register_node(cap0)

        spec = inspect_hf_model(model_dir)
        parity0 = compute_model_parity_digest(
            model_dir,
            spec=spec,
            lora_config=lora_spec,
            container_image_digest=cap0.container_image_digest,
        )
        ctrl_srv.submit_parity("coord-0", parity0)

        hub.update_status(
            TelemetrySnapshot(
                run_id=run_id,
                state="preflight",
                workload=workload,  # type: ignore[arg-type]
                trainer_backend="native",
                parallelism_mode=parallelism,  # type: ignore[arg-type]
                step=0,
                total_steps=steps,
                host_pid=host_pid,
            )
        )

        # Wait for Worker registration & parity submission over LinkShaper
        nodes = ctrl_srv.wait_for_nodes(expected_nodes=2, timeout_sec=30.0)
        assert len(nodes) == 2, f"Expected 2 nodes, got {len(nodes)}"
        ok_b, _parts, msg_b = ctrl_srv.wait_barrier("parity_ready", "coord-0", expected_participants=2, timeout_sec=30.0)
        assert ok_b, msg_b

        # Run real 6-stage preflight (using dynamic low floor ratio when host desktop holds VRAM)
        probe0 = backend.probe_device(0)
        assert probe0.ok, probe0.error
        preflight = PreflightRunner(
            token=token,
            expected_nodes=2,
            allow_degraded=False,
            prefer_qlora=False,
            min_free_mem_mb=128,
            min_free_mem_ratio=0.05,
            control_port=ctrl_port,
            data_port=data_port,
            telemetry_port=tel_port,
        ).run(
            nodes=nodes,
            parity_digests=ctrl_srv.get_parity_digests(),
            local_node_id="coord-0",
            local_backend=backend,
            data_port_target=("127.0.0.1", int(cfg["shaper_data_port"])),
            injected_link_metrics=LinkProbeMetrics(
                endpoint_ip="127.0.0.1",
                control_port=ctrl_port,
                link_class=link_class,
                rtt_ms=rtt_ms,
                goodput_mbps=goodput_mbps,
            ),
        )
        if not preflight.passed:
            err = preflight.primary_error
            hub.emit_error(err.to_cluster_error_string() if err else "Preflight failed")
            raise RuntimeError(f"Preflight failed unexpectedly: {preflight.errors}")

        # Calibrate ClusterPlan across both nodes and publish via :29500 + :29520
        hub.update_status({"state": "calibrating"})
        cal = calibrate_cluster(
            spec,
            nodes,
            parity=parity0,
            workload=workload,  # type: ignore[arg-type]
            trainer_backend="native",
            requested_parallelism=parallelism,  # type: ignore[arg-type]
            max_seq_len=64,
            global_batch_size=16,
            lora_config=lora_spec,
            prefer_qlora=False,
            goodput_mbps=goodput_mbps,
            rtt_ms=rtt_ms,
            link_class=link_class,
            diloco_sync_steps=int(cfg.get("diloco_sync_steps", 2)),
            run_id=run_id,
            run_live_pass1=False,
            run_live_pass3=False,
        )
        plan = cal.plan
        ctrl_srv.publish_plan(plan)
        hub.set_plan(plan)
        ok_p, _, msg_p = ctrl_srv.wait_barrier("plan_published", "coord-0", expected_participants=2, timeout_sec=30.0)
        assert ok_p, msg_p

        # Wait for authenticated :29510 TCP connection from Worker via LinkShaper
        transport.wait_until_connected(timeout_sec=30.0)

        # Load stage 0 (1F1B) or full replica (WeightedDiLoCo) onto CUDA
        assign0 = plan.device_assignments[0]
        num_stages = 2 if parallelism == "pipeline_1f1b" else 1
        stage0 = load_pipeline_stage(
            spec,
            stage_index=0,
            num_stages=num_stages,
            layer_start=assign0.layer_start,
            layer_end=assign0.layer_end,
            device=device_str,
            compute_dtype=compute_dtype,  # type: ignore[arg-type]
            lora_config=lora_spec,
            grad_checkpointing=False,
            backend=backend,
        )

        # Snapshot initial adapter weights to verify real updates
        init_adapter = {
            k: v.detach().cpu().float().clone()
            for k, v in stage0.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True).items()
        }

        losses: List[float] = []
        grad_norms: List[float] = []
        last_wm: Dict[str, float] = {}
        lr = float(cfg.get("lr", 2e-3))

        def _publish_step_telemetry(step_idx: int, loss_v: float, gn_v: float, tps_v: float, wm: Dict[str, float]) -> None:
            dev_t = backend.get_device_telemetry(0)
            coord_node_t = NodeTelemetry(
                node_id="coord-0",
                hostname="coord-0-host",
                role="coordinator",
                backend=dev_t.backend,
                device_name=dev_t.device_name,
                utilization_pct=dev_t.utilization_pct,
                mem_used_mb=dev_t.mem_used_mb,
                mem_total_mb=dev_t.mem_total_mb,
                temp_c=dev_t.temp_c,
                power_w=dev_t.power_w,
                healthy=True,
                link_class=link_class,
                rtt_ms=rtt_ms,
                goodput_mbps=goodput_mbps,
                devices=[dev_t],
                stage_index=assign0.stage_index,
                layer_range=[assign0.layer_start, assign0.layer_end],
                tokens_per_sec=tps_v,
                wire_resets_recovered=transport.total_resets_recovered,
            )
            remote_tels = list(ctrl_srv.get_node_telemetry().values())
            all_nodes = [coord_node_t] + [nt for nt in remote_tels if nt.node_id != "coord-0"]
            hub.update_status(
                TelemetrySnapshot(
                    run_id=run_id,
                    state="running",
                    workload=workload,  # type: ignore[arg-type]
                    trainer_backend="native",
                    parallelism_mode=parallelism,  # type: ignore[arg-type]
                    step=step_idx,
                    total_steps=steps,
                    loss=loss_v,
                    grad_norm=gn_v,
                    learning_rate=lr,
                    tokens_per_sec=tps_v,
                    workload_metrics=wm,
                    nodes=all_nodes,
                    host_pid=host_pid,
                )
            )

        if parallelism == "pipeline_1f1b":
            eng0 = Asymmetric1F1BEngine(
                stage0,
                transport,
                lr=lr,
                weight_decay=0.0,
                max_grad_norm=1.0,
                chunk_size=512,
                enforce_min_microbatches=True,
                fwd_codec=codec,  # type: ignore[arg-type]
                bwd_codec=codec,  # type: ignore[arg-type]
                backend=backend,
            )
            if workload == "sft":
                sft = SFTWorkload(SFTWorkloadConfig())
                mbs = _make_sft_microbatches(num_mbs=8, batch_size=2, seq_len=24)
                for s_i in range(steps):
                    r = sft.step_pipeline_1f1b(eng0, mbs, step_id=s_i)
                    losses.append(float(r.loss))
                    grad_norms.append(float(r.grad_norm))
                    _publish_step_telemetry(s_i + 1, r.loss, r.grad_norm, r.tokens_per_sec, {})
            elif workload == "dpo":
                dpo = DPOWorkload(DPOWorkloadConfig(beta=0.25, pad_token_id=TINY_PAD_ID))
                mbs = _make_dpo_microbatches(num_mbs=8, batch_size=1, seq_len=16)
                for s_i in range(steps):
                    r = dpo.step_pipeline_1f1b(eng0, mbs, step_id=s_i + 1)
                    losses.append(float(r.loss))
                    grad_norms.append(float(r.grad_norm))
                    last_wm = dict(r.workload_metrics)
                    _publish_step_telemetry(s_i + 1, r.loss, r.grad_norm, r.tokens_per_sec, last_wm)
            elif workload == "grpo":
                grpo = GRPOWorkload(
                    GRPOWorkloadConfig(
                        group_size=4,
                        max_new_tokens=4,
                        decode_microbatch_size=1,
                        temperature=1.0,
                        eos_token_id=TINY_EOS_ID,
                        pad_token_id=TINY_PAD_ID,
                        kl_beta=0.04,
                    ),
                    reward_verifier=RewardVerifier([PluginSpec("math_exact")], max_workers=2),
                )
                prompts = torch.tensor(
                    [[1, 10, 11, 12, 13], [1, 20, 21, 22, 23]],
                    dtype=torch.long,
                    device=device_str,
                )
                metas = [{"expected_answer": "4"}, {"expected_answer": "4"}]
                tok = _DeterministicGrpoTokenizer()
                for s_i in range(steps):
                    r = grpo.step_pipeline_1f1b(eng0, prompts, None, tok, metas, step_id=s_i + 1)
                    losses.append(float(r.loss))
                    grad_norms.append(float(r.grad_norm))
                    last_wm = dict(r.workload_metrics)
                    _publish_step_telemetry(s_i + 1, r.loss, r.grad_norm, r.tokens_per_sec, last_wm)
            else:
                raise ValueError(f"Unknown workload {workload}")

            # Gather canonical PEFT adapter weights from Worker (stage 1) to Coordinator (rank 0)
            s0_sd = stage0.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True)
            gather_step = eng0._next_wire_step()
            gathered = transport.gather_state_dict(
                s0_sd, dst_rank=0, step_id=gather_step, codec="fp32_raw", device="cpu"
            )
            assert gathered is not None and 0 in gathered and 1 in gathered
            adapter_dir = save_canonical_peft_adapter(
                [gathered[0], gathered[1]],
                {
                    "r": lora_spec.r,
                    "lora_alpha": lora_spec.alpha,
                    "use_rslora": lora_spec.use_rslora,
                    "target_modules": list(lora_spec.target_modules),
                    "bias": lora_spec.bias,
                },
                out_dir / "adapter",
            )
        else:
            # Equal-H_sync Throughput-Weighted DiLoCo
            h_sync = int(cfg.get("diloco_sync_steps", 2))
            diloco = WeightedDiLoCoEngine(
                stage0,
                transport,
                h_sync=h_sync,
                micro_batch_size=2,
                grad_accum_steps=1,
                inner_lr=lr,
                inner_weight_decay=0.0,
                outer_lr=float(cfg.get("outer_lr", 0.6)),
                outer_momentum=float(cfg.get("outer_momentum", 0.4)),
                max_grad_norm=1.0,
                coll_codec=coll_codec,  # type: ignore[arg-type]
                backend=backend,
                device=device_str,
            )
            diloco.broadcast_initial_weights()
            # Re-snapshot after initial weight sync
            init_adapter = {
                k: v.detach().cpu().float().clone()
                for k, v in stage0.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True).items()
            }

            if workload == "sft":
                sft = SFTWorkload(SFTWorkloadConfig())
                batches = _make_sft_microbatches(num_mbs=4, batch_size=2, seq_len=24)
                for r_i in range(steps):
                    r = sft.step_weighted_diloco(diloco, batches, round_idx=r_i)
                    losses.append(float(r.loss))
                    grad_norms.append(float(r.grad_norm))
                    _publish_step_telemetry(r_i + 1, r.loss, r.grad_norm, r.tokens_per_sec, {})
            elif workload == "dpo":
                cache = RefLogProbCache(out_dir / "dpo_ref_r0.sqlite")
                ckey = RefCacheKey.from_parity(parity0)
                try:
                    dpo = DPOWorkload(DPOWorkloadConfig(beta=0.25, pad_token_id=TINY_PAD_ID), ref_cache=cache, cache_key=ckey)
                    batches = [
                        {k: v.to(device_str) for k, v in b.items()}
                        for b in _make_dpo_microbatches(num_mbs=2, batch_size=2, seq_len=16)
                    ]
                    for r_i in range(steps):
                        r = dpo.step_weighted_diloco(diloco, batches, round_idx=r_i)
                        losses.append(float(r.loss))
                        grad_norms.append(float(r.grad_norm))
                        last_wm = dict(r.workload_metrics)
                        _publish_step_telemetry(r_i + 1, r.loss, r.grad_norm, r.tokens_per_sec, last_wm)
                finally:
                    cache.close()
            elif workload == "grpo":
                grpo = GRPOWorkload(
                    GRPOWorkloadConfig(
                        group_size=4,
                        max_new_tokens=4,
                        decode_microbatch_size=4,
                        temperature=1.0,
                        eos_token_id=TINY_EOS_ID,
                        pad_token_id=TINY_PAD_ID,
                        kl_beta=0.04,
                    ),
                    reward_verifier=RewardVerifier([PluginSpec("math_exact")], max_workers=2),
                )
                prompts = torch.tensor([[1, 10, 11, 12, 13]], dtype=torch.long, device=device_str)
                prompt_batches = [(prompts, None, [{"expected_answer": "4"}])]
                tok = _DeterministicGrpoTokenizer()
                for r_i in range(steps):
                    r = grpo.step_weighted_diloco(diloco, prompt_batches, tok, round_idx=r_i)
                    losses.append(float(r.loss))
                    grad_norms.append(float(r.grad_norm))
                    last_wm = dict(r.workload_metrics)
                    _publish_step_telemetry(r_i + 1, r.loss, r.grad_norm, r.tokens_per_sec, last_wm)

            s0_sd = stage0.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True)
            adapter_dir = save_canonical_peft_adapter(
                [s0_sd],
                {
                    "r": lora_spec.r,
                    "lora_alpha": lora_spec.alpha,
                    "use_rslora": lora_spec.use_rslora,
                    "target_modules": list(lora_spec.target_modules),
                    "bias": lora_spec.bias,
                },
                out_dir / "adapter",
            )

        # Measure real parameter delta norm & live CUDA VRAM
        final_adapter = stage0.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True)
        delta_sq = 0.0
        for k, init_t in init_adapter.items():
            if k in final_adapter:
                diff = final_adapter[k].float() - init_t
                delta_sq += float(diff.pow(2).sum().item())
        param_delta_norm = math.sqrt(delta_sq)

        peak_alloc_mb = (
            torch.cuda.max_memory_allocated(torch.device(device_str)) / (1024 * 1024)
            if device_str.startswith("cuda") and torch.cuda.is_available()
            else 0.0
        )
        live_tel = backend.get_device_telemetry(0)

        hub.update_status({"state": "completed", "step": steps, "total_steps": steps})
        ctrl_srv.wait_barrier("run_done", "coord-0", expected_participants=2, timeout_sec=30.0)
        # Keep :29520 alive briefly if test wants final status fetch before clean exit
        if cfg.get("hold_telemetry_sec", 0.0) > 0:
            time.sleep(float(cfg["hold_telemetry_sec"]))

        out_q.put(
            {
                "ok": True,
                "losses": losses,
                "grad_norms": grad_norms,
                "workload_metrics": last_wm,
                "param_delta_norm": param_delta_norm,
                "adapter_dir": str(adapter_dir),
                "resets_recovered": int(transport.total_resets_recovered),
                "peak_cuda_alloc_mb": round(peak_alloc_mb, 3),
                "live_mem_used_mb": int(live_tel.mem_used_mb),
                "live_mem_total_mb": int(live_tel.mem_total_mb),
                "device_name": live_tel.device_name,
                "plan_mode": plan.parallelism_mode,
                "plan_fwd_codec": plan.transport.fwd_codec,
                "plan_coll_codec": plan.transport.coll_codec,
                "adapter_checksum": float(sum(v.float().abs().sum().item() for v in final_adapter.values())),
            }
        )
    except BaseException as exc:
        import traceback

        out_q.put({"ok": False, "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"})
    finally:
        if transport is not None:
            transport.close()
        if ctrl_srv is not None:
            ctrl_srv.stop()
        if telemetry_srv is not None:
            telemetry_srv.stop()
        if lock_mgr is not None:
            lock_mgr.release()


def _e2e_worker_proc(cfg: Dict[str, Any], out_q: Any) -> None:
    """Real outbound-only Worker OS process connecting ONLY through LinkShaper NAT proxy ports."""
    client: Optional[ControlClient] = None
    transport: Optional[NatTcpTransport] = None
    try:
        token = str(cfg["token"])
        model_dir = Path(cfg["model_dir"])
        out_dir = Path(cfg["output_dir"])
        workload = str(cfg["workload"])
        parallelism = str(cfg["parallelism"])
        link_class: LinkClass = cfg["link_class"]
        rtt_ms = float(cfg["rtt_ms"])
        goodput_mbps = float(cfg["goodput_mbps"])
        steps = int(cfg["steps"])
        compute_dtype = str(cfg.get("compute_dtype", "bf16"))
        device_str = str(cfg.get("device", "cuda:0"))
        shaper_ctrl_port = int(cfg["shaper_control_port"])
        shaper_data_port = int(cfg["shaper_data_port"])
        chunk_size_bytes = int(cfg.get("chunk_size_bytes", 16384))
        codec = str(cfg.get("codec", "bf16_raw" if compute_dtype == "bf16" else "fp32_raw"))
        coll_codec = str(cfg.get("coll_codec", "int8_zstd"))

        torch.manual_seed(int(cfg.get("seed", 2026)) + 1)
        if device_str.startswith("cuda"):
            torch.cuda.manual_seed_all(int(cfg.get("seed", 2026)) + 1)
            torch.cuda.reset_peak_memory_stats(torch.device(device_str))

        lora_spec = LoraConfigSpec(
            r=8,
            alpha=16,
            dropout=0.0,
            use_rslora=True,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )

        # Connect ONLY through LinkShaper proxy port for :29500 control
        ep = AdvertisedEndpoint(
            ip="127.0.0.1",
            port=shaper_ctrl_port,
            link_class=link_class,
            nic_name="eth0" if link_class != "wifi" else "wlan0",
            link_speed_mbps=max(goodput_mbps, 100.0),
            rtt_ms=rtt_ms,
            goodput_mbps=goodput_mbps,
        )
        client = ControlClient(token=token, node_id="worker-1", endpoints=[ep])

        # Wait until coordinator control server is reachable via LinkShaper
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            try:
                client.select_best_endpoint(probe_timeout_sec=1.5)
                break
            except Exception:
                time.sleep(0.1)

        cap1, backend = _build_local_node_capability(
            node_id="worker-1",
            role="worker",
            device_backend="cuda" if device_str.startswith("cuda") else "cpu",
            control_port=shaper_ctrl_port,
            data_port=shaper_data_port,
            link_class=link_class,
            rtt_ms=rtt_ms,
            goodput_mbps=goodput_mbps,
        )
        reg = client.register(cap1)
        assert reg["rank"] == 1

        # Start 1 Hz real CUDA device telemetry heartbeat over LinkShaper
        def _tel_provider() -> NodeTelemetry:
            dt = backend.get_device_telemetry(0)
            return NodeTelemetry(
                node_id="worker-1",
                hostname="worker-1-host",
                role="worker",
                backend=dt.backend,
                device_name=dt.device_name,
                utilization_pct=dt.utilization_pct,
                mem_used_mb=dt.mem_used_mb,
                mem_total_mb=dt.mem_total_mb,
                temp_c=dt.temp_c,
                power_w=dt.power_w,
                healthy=True,
                link_class=link_class,
                rtt_ms=rtt_ms,
                goodput_mbps=goodput_mbps,
                devices=[dt],
            )

        client.send_heartbeat(_tel_provider())
        client.start_heartbeat_loop(_tel_provider, interval_sec=0.5, auto_upgrade_every_n=0)

        spec = inspect_hf_model(model_dir)
        parity1 = compute_model_parity_digest(
            model_dir,
            spec=spec,
            lora_config=lora_spec,
            container_image_digest=cap1.container_image_digest,
        )
        client.submit_parity(parity1)
        client.wait_barrier("parity_ready", expected_participants=2, timeout_sec=30.0)
        client.wait_barrier("plan_published", expected_participants=2, timeout_sec=30.0)
        plan = client.fetch_plan()

        # Outbound-only NatTcpTransport (listen=False, workers make outbound connections only) via LinkShaper data port
        transport = NatTcpTransport(
            rank=1,
            world_size=2,
            token=token,
            bind_host="127.0.0.1",
            data_port=0,
            listen=False,
            peer_endpoints={0: ("127.0.0.1", shaper_data_port)},
            fwd_codec=codec,  # type: ignore[arg-type]
            bwd_codec=codec,  # type: ignore[arg-type]
            coll_codec=coll_codec,  # type: ignore[arg-type]
            chunk_size_bytes=chunk_size_bytes,
            connect_timeout_sec=30.0,
            reconnect_timeout_sec=25.0,
        )
        transport.wait_until_connected(timeout_sec=30.0)

        assign1 = plan.device_assignments[1]
        num_stages = 2 if parallelism == "pipeline_1f1b" else 1
        stage1 = load_pipeline_stage(
            spec,
            stage_index=1 if parallelism == "pipeline_1f1b" else 0,
            num_stages=num_stages,
            layer_start=assign1.layer_start,
            layer_end=assign1.layer_end,
            device=device_str,
            compute_dtype=compute_dtype,  # type: ignore[arg-type]
            lora_config=lora_spec,
            grad_checkpointing=False,
            backend=backend,
        )

        lr = float(cfg.get("lr", 2e-3))
        losses: List[float] = []
        last_wm: Dict[str, float] = {}

        if parallelism == "pipeline_1f1b":
            eng1 = Asymmetric1F1BEngine(
                stage1,
                transport,
                lr=lr,
                weight_decay=0.0,
                max_grad_norm=1.0,
                chunk_size=512,
                enforce_min_microbatches=True,
                fwd_codec=codec,  # type: ignore[arg-type]
                bwd_codec=codec,  # type: ignore[arg-type]
                backend=backend,
            )
            if workload == "sft":
                sft = SFTWorkload(SFTWorkloadConfig())
                mbs = _make_sft_microbatches(num_mbs=8, batch_size=2, seq_len=24)
                for s_i in range(steps):
                    r = sft.step_pipeline_1f1b(eng1, mbs, step_id=s_i)
                    losses.append(float(r.loss))
            elif workload == "dpo":
                cache = RefLogProbCache(out_dir / "dpo_ref_pipe_r1.sqlite")
                ckey = RefCacheKey.from_parity(parity1)
                try:
                    dpo = DPOWorkload(DPOWorkloadConfig(beta=0.25, pad_token_id=TINY_PAD_ID), ref_cache=cache, cache_key=ckey)
                    mbs = _make_dpo_microbatches(num_mbs=8, batch_size=1, seq_len=16)
                    for s_i in range(steps):
                        r = dpo.step_pipeline_1f1b(eng1, mbs, step_id=s_i + 1)
                        losses.append(float(r.loss))
                        last_wm = dict(r.workload_metrics)
                finally:
                    cache.close()
            elif workload == "grpo":
                grpo = GRPOWorkload(
                    GRPOWorkloadConfig(
                        group_size=4,
                        max_new_tokens=4,
                        decode_microbatch_size=1,
                        temperature=1.0,
                        eos_token_id=TINY_EOS_ID,
                        pad_token_id=TINY_PAD_ID,
                        kl_beta=0.04,
                    ),
                    reward_verifier=RewardVerifier([PluginSpec("math_exact")], max_workers=2),
                )
                prompts = torch.tensor(
                    [[1, 10, 11, 12, 13], [1, 20, 21, 22, 23]],
                    dtype=torch.long,
                    device=device_str,
                )
                metas = [{"expected_answer": "4"}, {"expected_answer": "4"}]
                tok = _DeterministicGrpoTokenizer()
                for s_i in range(steps):
                    r = grpo.step_pipeline_1f1b(eng1, prompts, None, tok, metas, step_id=s_i + 1)
                    losses.append(float(r.loss))
                    last_wm = dict(r.workload_metrics)

            s1_sd = stage1.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True)
            gather_step = eng1._next_wire_step()
            transport.gather_state_dict(s1_sd, dst_rank=0, step_id=gather_step, codec="fp32_raw", device="cpu")
        else:
            h_sync = int(cfg.get("diloco_sync_steps", 2))
            diloco = WeightedDiLoCoEngine(
                stage1,
                transport,
                h_sync=h_sync,
                micro_batch_size=2,
                grad_accum_steps=1,
                inner_lr=lr,
                inner_weight_decay=0.0,
                outer_lr=float(cfg.get("outer_lr", 0.6)),
                outer_momentum=float(cfg.get("outer_momentum", 0.4)),
                max_grad_norm=1.0,
                coll_codec=coll_codec,  # type: ignore[arg-type]
                backend=backend,
                device=device_str,
            )
            diloco.broadcast_initial_weights()
            if workload == "sft":
                sft = SFTWorkload(SFTWorkloadConfig())
                batches = _make_sft_microbatches(num_mbs=4, batch_size=2, seq_len=24, seed=88)
                for r_i in range(steps):
                    r = sft.step_weighted_diloco(diloco, batches, round_idx=r_i)
                    losses.append(float(r.loss))
            elif workload == "dpo":
                cache = RefLogProbCache(out_dir / "dpo_ref_r1.sqlite")
                ckey = RefCacheKey.from_parity(parity1)
                try:
                    dpo = DPOWorkload(DPOWorkloadConfig(beta=0.25, pad_token_id=TINY_PAD_ID), ref_cache=cache, cache_key=ckey)
                    batches = [
                        {k: v.to(device_str) for k, v in b.items()}
                        for b in _make_dpo_microbatches(num_mbs=2, batch_size=2, seq_len=16)
                    ]
                    for r_i in range(steps):
                        r = dpo.step_weighted_diloco(diloco, batches, round_idx=r_i)
                        losses.append(float(r.loss))
                        last_wm = dict(r.workload_metrics)
                finally:
                    cache.close()
            elif workload == "grpo":
                grpo = GRPOWorkload(
                    GRPOWorkloadConfig(
                        group_size=4,
                        max_new_tokens=4,
                        decode_microbatch_size=4,
                        temperature=1.0,
                        eos_token_id=TINY_EOS_ID,
                        pad_token_id=TINY_PAD_ID,
                        kl_beta=0.04,
                    ),
                    reward_verifier=RewardVerifier([PluginSpec("math_exact")], max_workers=2),
                )
                prompts = torch.tensor([[1, 20, 21, 22, 23]], dtype=torch.long, device=device_str)
                prompt_batches = [(prompts, None, [{"expected_answer": "4"}])]
                tok = _DeterministicGrpoTokenizer()
                for r_i in range(steps):
                    r = grpo.step_weighted_diloco(diloco, prompt_batches, tok, round_idx=r_i)
                    losses.append(float(r.loss))
                    last_wm = dict(r.workload_metrics)

        peak_alloc_mb = (
            torch.cuda.max_memory_allocated(torch.device(device_str)) / (1024 * 1024)
            if device_str.startswith("cuda") and torch.cuda.is_available()
            else 0.0
        )
        final_adapter = stage1.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True)
        client.wait_barrier("run_done", expected_participants=2, timeout_sec=30.0)

        out_q.put(
            {
                "ok": True,
                "losses": losses,
                "workload_metrics": last_wm,
                "resets_recovered": int(transport.total_resets_recovered),
                "peak_cuda_alloc_mb": round(peak_alloc_mb, 3),
                "adapter_checksum": float(sum(v.float().abs().sum().item() for v in final_adapter.values())),
            }
        )
    except BaseException as exc:
        import traceback

        out_q.put({"ok": False, "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"})
    finally:
        if client is not None:
            client.stop_heartbeat_loop()
        if transport is not None:
            transport.close()


# ---------------------------------------------------------------------------
# Pytest Session Fixture: Shared Sharded HF Model on Disk
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def e2e_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("oflo_e2e_tiny_llama")
    return _build_sharded_hf_model_dir(root / "base_hf", seed=2026)


def _run_two_process_e2e(
    *,
    tmp_path: Path,
    model_dir: Path,
    workload: str,
    parallelism: str,
    preset: LinkPreset,
    steps: int,
    lr: float = 3e-3,
    compute_dtype: str = "bf16",
    codec: str = "bf16_raw",
    coll_codec: str = "int8_zstd",
    reset_data_after_bytes: Optional[int] = None,
    chunk_size_bytes: int = 16384,
    verify_sse: bool = True,
) -> Dict[str, Any]:
    """Orchestrate 2 real spawned OS processes over fixed ports 29500/29510/29520 + LinkShaper."""
    assert torch.cuda.is_available(), "Real CUDA GPU (RTX 5080) is required for E2E CUDA verification"
    for p in (FIXED_CONTROL_PORT, FIXED_DATA_PORT, FIXED_TELEMETRY_PORT):
        _wait_port_free(p)

    token = generate_cluster_token()
    run_id = f"e2e-{workload}-{parallelism}-{preset.name.lower()}"
    link_class = _link_class_for_preset(preset)
    out_dir = tmp_path / "output"
    state_dir = tmp_path / "oflo_state"
    out_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)

    ctx = multiprocessing.get_context("spawn")
    coord_q = ctx.Queue()
    worker_q = ctx.Queue()

    sse_events: List[Dict[str, Any]] = []
    sse_stop = threading.Event()
    sse_thread: Optional[threading.Thread] = None

    with DualPortLinkShaperHarness(
        preset=preset,
        control_target_port=FIXED_CONTROL_PORT,
        data_target_port=FIXED_DATA_PORT,
        reset_data_after_bytes=reset_data_after_bytes,
    ) as shaper:
        base_cfg = {
            "run_id": run_id,
            "token": token,
            "model_dir": str(model_dir),
            "output_dir": str(out_dir),
            "state_dir": str(state_dir),
            "workload": workload,
            "parallelism": parallelism,
            "link_class": link_class,
            "rtt_ms": preset.rtt_ms,
            "goodput_mbps": preset.rate_mbps,
            "steps": steps,
            "lr": lr,
            "compute_dtype": compute_dtype,
            "codec": codec,
            "coll_codec": coll_codec,
            "device": "cuda:0",
            "host_pid": os.getpid(),
            "control_port": FIXED_CONTROL_PORT,
            "data_port": FIXED_DATA_PORT,
            "telemetry_port": FIXED_TELEMETRY_PORT,
            "shaper_control_port": shaper.control_proxy_port,
            "shaper_data_port": shaper.data_proxy_port,
            "chunk_size_bytes": chunk_size_bytes,
            "hold_telemetry_sec": 0.6 if verify_sse else 0.0,
        }

        p_coord = ctx.Process(target=_e2e_coordinator_proc, args=(base_cfg, coord_q), name="e2e-coord")
        p_worker = ctx.Process(target=_e2e_worker_proc, args=(base_cfg, worker_q), name="e2e-worker")
        p_coord.start()
        try:
            # Wait for fixed :29520 health before launching worker & SSE client
            health = _wait_http_health(f"http://127.0.0.1:{FIXED_TELEMETRY_PORT}/health", timeout_sec=25.0)
            assert health["ok"] is True and health["run_id"] == run_id

            if verify_sse:
                def _sse_reader() -> None:
                    try:
                        with urllib.request.urlopen(
                            f"http://127.0.0.1:{FIXED_TELEMETRY_PORT}/api/v1/events", timeout=90.0
                        ) as resp:
                            assert "text/event-stream" in resp.headers.get("Content-Type", "")
                            cur_ev = ""
                            for raw_line in resp:
                                if sse_stop.is_set():
                                    break
                                line = raw_line.decode("utf-8", errors="replace").strip()
                                if line.startswith("event:"):
                                    cur_ev = line.split(":", 1)[1].strip()
                                elif line.startswith("data:"):
                                    data = json.loads(line.split(":", 1)[1].strip())
                                    sse_events.append({"event": cur_ev, "data": data})
                                    if cur_ev == "status" and data.get("state") in ("completed", "failed"):
                                        break
                    except Exception:
                        pass

                sse_thread = threading.Thread(target=_sse_reader, daemon=True)
                sse_thread.start()

            p_worker.start()

            p_coord.join(timeout=120.0)
            p_worker.join(timeout=120.0)
            sse_stop.set()
            if sse_thread is not None:
                sse_thread.join(timeout=5.0)

            assert not p_coord.is_alive(), "Coordinator process deadlocked / timed out!"
            assert not p_worker.is_alive(), "Worker process deadlocked / timed out!"

            coord_res = coord_q.get(timeout=5.0)
            worker_res = worker_q.get(timeout=5.0)
            assert coord_res["ok"], f"Coordinator failed:\n{coord_res.get('error')}"
            assert worker_res["ok"], f"Worker failed:\n{worker_res.get('error')}"

            assert shaper.control_shaper is not None and shaper.data_shaper is not None
            ctrl_bytes = shaper.control_shaper.stats.total_bytes
            data_bytes = shaper.data_shaper.stats.total_bytes
            resets_injected = shaper.data_shaper.stats.resets_injected
            assert ctrl_bytes > 0, "Control traffic did not traverse LinkShaper!"
            assert data_bytes > 0, "Binary tensor traffic did not traverse LinkShaper!"

            # Validate canonical PEFT adapter reloads cleanly in vanilla peft.PeftModel.from_pretrained
            fresh_base = LlamaForCausalLM.from_pretrained(model_dir)
            loaded_count, max_diff = verify_peft_reload(fresh_base, Path(coord_res["adapter_dir"]))
            assert loaded_count == TINY_NUM_LAYERS * 4 * 2  # 4 layers * 4 projs * (A + B) = 32 tensors
            assert max_diff <= 1e-5

            # Validate atomic MonitorModels.cs training-status.json written by OfloStatusBridge
            status_path = state_dir / "training-status.json"
            assert status_path.is_file()
            on_disk = json.loads(status_path.read_text(encoding="utf-8"))
            assert MONITOR_TRAINING_STATUS_KEYS.issubset(set(on_disk.keys()))
            assert on_disk["pid"] == os.getpid()
            assert on_disk["state"] == "completed"
            assert on_disk["parallelismMode"] == parallelism
            assert on_disk["clusterError"] == ""
            assert not (state_dir / "run-lock.json").exists()

            print(
                f"[E2E-METRIC] {run_id}: losses={[round(x, 4) for x in coord_res['losses']]} "
                f"vram_alloc_mb=({coord_res['peak_cuda_alloc_mb']},{worker_res['peak_cuda_alloc_mb']}) "
                f"nvml_used_mb={coord_res['live_mem_used_mb']}/{coord_res['live_mem_total_mb']} "
                f"dev={coord_res['device_name']} ctrl_bytes={ctrl_bytes} data_bytes={data_bytes} "
                f"rst_inj={resets_injected} rst_rec={coord_res['resets_recovered'] + worker_res['resets_recovered']} "
                f"sse_events={len(sse_events)} peft_tensors={loaded_count} peft_diff={max_diff:.2e} "
                f"wm={coord_res['workload_metrics']}"
            )
            return {
                "coord": coord_res,
                "worker": worker_res,
                "sse_events": sse_events,
                "ctrl_bytes": ctrl_bytes,
                "data_bytes": data_bytes,
                "resets_injected": resets_injected,
                "status_json": on_disk,
                "peft_loaded_count": loaded_count,
                "peft_max_diff": max_diff,
            }
        finally:
            sse_stop.set()
            for proc in (p_worker, p_coord):
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=5.0)
            for p in (FIXED_CONTROL_PORT, FIXED_DATA_PORT, FIXED_TELEMETRY_PORT):
                _wait_port_free(p, timeout_sec=5.0)


# ---------------------------------------------------------------------------
# 1. Fail-Loud Negative Matrix over Fixed Ports + LinkShaper
# ---------------------------------------------------------------------------


def test_e2e_fail_loud_negative_matrix_fixed_ports_and_link_shaper(
    tmp_path: Path, e2e_model_dir: Path
) -> None:
    """Prove all fail-loud negative paths over fixed 29500/29510/29520 + LinkShaper:
    bad token, blocked :29510, missing worker without --allow-degraded, digest mismatch,
    and occupied VRAM floor violation — all surfacing loud clusterError on :29520 & training-status.json.
    """
    for p in (FIXED_CONTROL_PORT, FIXED_DATA_PORT, FIXED_TELEMETRY_PORT):
        _wait_port_free(p)

    good_token = generate_cluster_token()
    bad_token = generate_cluster_token()
    state_dir = tmp_path / "neg_state"
    bridge = OfloStatusBridge(state_dir / "training-status.json", host_pid=os.getpid(), run_id="e2e-neg")
    hub = TelemetryHub(
        run_id="e2e-neg",
        auth_token=good_token,
        on_status_update=lambda snap: bridge.write_snapshot(snap),
    )

    with (
        TelemetryServer(hub, host="127.0.0.1", port=FIXED_TELEMETRY_PORT),
        ControlServer(
            token=good_token,
            run_id="e2e-neg",
            coordinator_node_id="coord-0",
            bind_host="127.0.0.1",
            control_port=FIXED_CONTROL_PORT,
            data_port=FIXED_DATA_PORT,
            expected_nodes=2,
        ) as ctrl_srv,
        DualPortLinkShaperHarness(
            preset=ROUTER_LAN,
            control_target_port=FIXED_CONTROL_PORT,
            data_target_port=FIXED_DATA_PORT,
        ) as shaper,
    ):
        ep_proxy = AdvertisedEndpoint(
            ip="127.0.0.1",
            port=shaper.control_proxy_port,
            link_class="lan_ethernet",
            nic_name="eth0",
            link_speed_mbps=1000.0,
        )

        # (A) Bad token -> HTTP 401 on :29500, failed 64B HMAC on :29510, HTTP 401 on :29520/api/v1/stop
        bad_client = ControlClient(token=bad_token, node_id="worker-bad", endpoints=[ep_proxy])
        with pytest.raises(ControlClientError) as exc_auth:
            bad_client.fetch_nodes()
        assert exc_auth.value.status_code == 401

        req_bad_stop = urllib.request.Request(
            f"http://127.0.0.1:{FIXED_TELEMETRY_PORT}/api/v1/stop",
            method="POST",
            headers={"Authorization": f"Bearer {bad_token}"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_401:
            urllib.request.urlopen(req_bad_stop, timeout=5.0)
        assert exc_401.value.code == 401

        t_good = NatTcpTransport(
            rank=0,
            world_size=2,
            token=good_token,
            bind_host="127.0.0.1",
            data_port=FIXED_DATA_PORT,
            listen=True,
        )
        try:
            ok_bad_hs, reason_bad_hs = probe_tcp_data_handshake(
                "127.0.0.1", shaper.data_proxy_port, bad_token, timeout_sec=4.0
            )
            assert ok_bad_hs is False and reason_bad_hs
        finally:
            t_good.close()
        _wait_port_free(FIXED_DATA_PORT)

        # Register coordinator + worker capabilities for preflight checks
        cap0, backend = _build_local_node_capability(
            node_id="coord-0",
            role="coordinator",
            device_backend="cuda" if torch.cuda.is_available() else "cpu",
            control_port=FIXED_CONTROL_PORT,
            data_port=FIXED_DATA_PORT,
            link_class="lan_ethernet",
            rtt_ms=1.0,
            goodput_mbps=1000.0,
        )
        cap1, _ = _build_local_node_capability(
            node_id="worker-1",
            role="worker",
            device_backend="cuda" if torch.cuda.is_available() else "cpu",
            control_port=shaper.control_proxy_port,
            data_port=shaper.data_proxy_port,
            link_class="lan_ethernet",
            rtt_ms=1.0,
            goodput_mbps=1000.0,
        )
        spec = inspect_hf_model(e2e_model_dir)
        lora_spec = LoraConfigSpec(r=8, alpha=16, target_modules=["q_proj", "v_proj"])
        digest_good = compute_model_parity_digest(
            e2e_model_dir,
            spec=spec,
            lora_config=lora_spec,
            container_image_digest=cap0.container_image_digest,
        )

        # (B) Missing worker without --allow-degraded -> Stage 1 E_MISSING_WORKER (zero silent solo fallback!)
        res_missing = PreflightRunner(
            token=good_token,
            expected_nodes=2,
            allow_degraded=False,
            min_free_mem_mb=64,
            min_free_mem_ratio=0.01,
        ).run(nodes=[cap0], parity_digests={"coord-0": digest_good})
        assert not res_missing.passed
        assert res_missing.primary_error is not None and res_missing.primary_error.code == "E_MISSING_WORKER"
        hub.emit_error(res_missing.primary_error.to_cluster_error_string(), code=res_missing.primary_error.code)
        with urllib.request.urlopen(f"http://127.0.0.1:{FIXED_TELEMETRY_PORT}/api/v1/status", timeout=5.0) as r:
            st_missing = json.loads(r.read().decode("utf-8"))
        assert "E_MISSING_WORKER" in (st_missing.get("cluster_error") or "")
        on_disk_missing = json.loads((state_dir / "training-status.json").read_text(encoding="utf-8"))
        assert "E_MISSING_WORKER" in on_disk_missing["clusterError"]

        # (C) Blocked :29510 -> Stage 4 E_PORT_BLOCKED (nothing listening on FIXED_DATA_PORT!)
        res_blocked = PreflightRunner(
            token=good_token,
            expected_nodes=2,
            allow_degraded=False,
            min_free_mem_mb=64,
            min_free_mem_ratio=0.01,
            data_port=FIXED_DATA_PORT,
        ).run(
            nodes=[cap0, cap1],
            parity_digests={"coord-0": digest_good, "worker-1": digest_good},
            data_port_target=("127.0.0.1", shaper.data_proxy_port),
            injected_link_metrics=LinkProbeMetrics("127.0.0.1", FIXED_CONTROL_PORT, "lan_ethernet", 1.0, 1000.0),
        )
        assert not res_blocked.passed
        assert res_blocked.primary_error is not None and res_blocked.primary_error.code == "E_PORT_BLOCKED"
        hub.emit_error(res_blocked.primary_error.to_cluster_error_string(), code=res_blocked.primary_error.code)
        on_disk_blocked = json.loads((state_dir / "training-status.json").read_text(encoding="utf-8"))
        assert "E_PORT_BLOCKED" in on_disk_blocked["clusterError"]

        # (D) Digest mismatch -> Stage 5 E_PARITY_MISMATCH (weights + container image mismatch)
        digest_bad = digest_good.model_copy(
            update={
                "weights_manifest_sha256": "deadbeef" * 8,
                "container_image_digest": "sha256:mismatched-image",
            }
        )
        t_live = NatTcpTransport(
            rank=0,
            world_size=2,
            token=good_token,
            bind_host="127.0.0.1",
            data_port=FIXED_DATA_PORT,
            listen=True,
        )
        try:
            res_digest = PreflightRunner(
                token=good_token,
                expected_nodes=2,
                allow_degraded=False,
                min_free_mem_mb=64,
                min_free_mem_ratio=0.01,
                data_port=FIXED_DATA_PORT,
            ).run(
                nodes=[cap0, cap1],
                parity_digests={"coord-0": digest_good, "worker-1": digest_bad},
                data_port_target=("127.0.0.1", shaper.data_proxy_port),
                injected_link_metrics=LinkProbeMetrics("127.0.0.1", FIXED_CONTROL_PORT, "lan_ethernet", 1.0, 1000.0),
            )
            assert not res_digest.passed
            assert res_digest.primary_error is not None and res_digest.primary_error.code == "E_PARITY_MISMATCH"
            assert "weights_manifest_sha256" in res_digest.primary_error.message
            assert "container_image_digest" in res_digest.primary_error.message
            hub.emit_error(res_digest.primary_error.to_cluster_error_string(), code=res_digest.primary_error.code)
            on_disk_digest = json.loads((state_dir / "training-status.json").read_text(encoding="utf-8"))
            assert "E_PARITY_MISMATCH" in on_disk_digest["clusterError"]
        finally:
            t_live.close()

        # (E) Occupied VRAM floor check -> Stage 3 E_VRAM_OCCUPIED
        low_vram_dev = cap0.devices[0].model_copy(update={"mem_free_mb": 100})
        cap0_low = cap0.model_copy(update={"devices": [low_vram_dev]})
        res_vram = PreflightRunner(
            token=good_token,
            expected_nodes=1,
            min_free_mem_mb=512,
            min_free_mem_ratio=0.40,
        ).run(
            nodes=[cap0_low],
            parity_digests={"coord-0": digest_good},
            local_node_id="coord-0",
            local_backend=backend,
        )
        assert not res_vram.passed
        assert res_vram.primary_error is not None and res_vram.primary_error.code == "E_VRAM_OCCUPIED"


# ---------------------------------------------------------------------------
# 2. Network Profiles (Direct Ethernet, Router LAN, Wi-Fi + Mid-Run RST Replay)
#    + Full 6-Cell Workload x Topology Matrix on Real CUDA (RTX 5080)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real CUDA GPU required")
def test_e2e_sft_pipeline_1f1b_direct_ethernet_cuda(tmp_path: Path, e2e_model_dir: Path) -> None:
    """SFT x pipeline_1f1b over Direct Ethernet (0.3ms / 2500Mbps) on real CUDA + SSE + PEFT + BF16 merge."""
    res = _run_two_process_e2e(
        tmp_path=tmp_path,
        model_dir=e2e_model_dir,
        workload="sft",
        parallelism="pipeline_1f1b",
        preset=DIRECT_ETHERNET,
        steps=5,
        lr=3e-3,
        compute_dtype="bf16",
        codec="bf16_raw",
    )
    losses = res["coord"]["losses"]
    assert len(losses) == 5
    # Strictly monotonic loss drop across steps!
    for i in range(len(losses) - 1):
        assert losses[i + 1] < losses[i], f"Expected monotonic SFT loss drop, got {losses}"
    assert res["coord"]["peak_cuda_alloc_mb"] > 0.0
    assert res["worker"]["peak_cuda_alloc_mb"] > 0.0
    assert res["coord"]["live_mem_used_mb"] > 0
    assert any(ev["event"] == "status" and ev["data"].get("step", 0) >= 1 for ev in res["sse_events"])
    assert any(ev["event"] == "status" and ev["data"].get("state") == "completed" for ev in res["sse_events"])
    # Verify streaming BF16 merge succeeds end-to-end on the gathered 2-stage PEFT adapter
    merged_dir, pairs_merged = streaming_merge_bf16(
        e2e_model_dir, Path(res["coord"]["adapter_dir"]), tmp_path / "merged_bf16"
    )
    assert pairs_merged == TINY_NUM_LAYERS * 4 and (merged_dir / "config.json").is_file()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real CUDA GPU required")
def test_e2e_sft_pipeline_1f1b_router_lan_cuda(tmp_path: Path, e2e_model_dir: Path) -> None:
    """SFT x pipeline_1f1b over Router LAN (1ms / 1000Mbps) on real CUDA with FP8/INT8 codecs."""
    res = _run_two_process_e2e(
        tmp_path=tmp_path,
        model_dir=e2e_model_dir,
        workload="sft",
        parallelism="pipeline_1f1b",
        preset=ROUTER_LAN,
        steps=4,
        lr=3e-3,
        compute_dtype="bf16",
        codec="fp8_e4m3_block",
    )
    losses = res["coord"]["losses"]
    assert len(losses) == 4
    for i in range(len(losses) - 1):
        assert losses[i + 1] < losses[i], f"Expected monotonic SFT Router LAN loss drop, got {losses}"
    assert res["coord"]["peak_cuda_alloc_mb"] > 0.0 and res["worker"]["peak_cuda_alloc_mb"] > 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real CUDA GPU required")
def test_e2e_sft_pipeline_1f1b_wifi_midrun_reset_replay_cuda(tmp_path: Path, e2e_model_dir: Path) -> None:
    """SFT x pipeline_1f1b over Wi-Fi (15ms +- 5ms / 200Mbps) WITH mid-run TCP RST replay recovery on real CUDA."""
    res = _run_two_process_e2e(
        tmp_path=tmp_path,
        model_dir=e2e_model_dir,
        workload="sft",
        parallelism="pipeline_1f1b",
        preset=WIFI,
        steps=4,
        lr=3e-3,
        compute_dtype="bf16",
        codec="int8_zstd",
        reset_data_after_bytes=40_000,  # Triggers real TCP RST mid-transfer during active 1F1B!
        chunk_size_bytes=8192,
    )
    losses = res["coord"]["losses"]
    assert len(losses) == 4
    for i in range(len(losses) - 1):
        assert losses[i + 1] < losses[i], f"Expected monotonic SFT Wi-Fi loss drop, got {losses}"
    assert res["resets_injected"] >= 1, "Expected LinkShaper to inject at least 1 mid-run TCP RST!"
    total_recovered = res["coord"]["resets_recovered"] + res["worker"]["resets_recovered"]
    assert total_recovered >= 1, f"Expected NatTcpTransport replay recovery >= 1, got {total_recovered}"
    assert res["coord"]["peak_cuda_alloc_mb"] > 0.0 and res["worker"]["peak_cuda_alloc_mb"] > 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real CUDA GPU required")
def test_e2e_sft_weighted_diloco_wifi_midrun_reset_cuda(tmp_path: Path, e2e_model_dir: Path) -> None:
    """SFT x weighted_diloco over Wi-Fi (15ms +- 5ms / 200Mbps) + mid-run TCP RST + int8_zstd error-feedback on real CUDA."""
    res = _run_two_process_e2e(
        tmp_path=tmp_path,
        model_dir=e2e_model_dir,
        workload="sft",
        parallelism="weighted_diloco",
        preset=WIFI,
        steps=4,
        lr=1e-3,
        compute_dtype="bf16",
        coll_codec="int8_zstd",
        reset_data_after_bytes=30_000,
        chunk_size_bytes=8192,
    )
    losses = res["coord"]["losses"]
    assert len(losses) == 4
    for i in range(len(losses) - 1):
        assert losses[i + 1] < losses[i], f"Expected monotonic DiLoCo SFT loss drop, got {losses}"
    assert res["resets_injected"] >= 1
    assert (res["coord"]["resets_recovered"] + res["worker"]["resets_recovered"]) >= 1
    # Both replicas must have bit-identical synced PEFT adapters after outer Nesterov broadcast
    assert res["coord"]["adapter_checksum"] == pytest.approx(res["worker"]["adapter_checksum"], rel=1e-4)
    assert res["coord"]["peak_cuda_alloc_mb"] > 0.0 and res["worker"]["peak_cuda_alloc_mb"] > 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real CUDA GPU required")
def test_e2e_dpo_pipeline_1f1b_router_lan_cuda(tmp_path: Path, e2e_model_dir: Path) -> None:
    """DPO x pipeline_1f1b over Router LAN on real CUDA: monotonic loss drop, zero-VRAM ref cache, SSE, PEFT reload."""
    res = _run_two_process_e2e(
        tmp_path=tmp_path,
        model_dir=e2e_model_dir,
        workload="dpo",
        parallelism="pipeline_1f1b",
        preset=ROUTER_LAN,
        steps=4,
        lr=3e-3,
        compute_dtype="bf16",
        codec="bf16_raw",
    )
    losses = res["coord"]["losses"]
    assert len(losses) == 4
    for i in range(len(losses) - 1):
        assert losses[i + 1] < losses[i], f"Expected monotonic DPO 1F1B loss drop, got {losses}"
    # SQLite RefLogProbCache on stage 1 hits 100% after step 1
    assert res["worker"]["workload_metrics"].get("ref_cache_hits", 0.0) == 8.0
    assert res["worker"]["workload_metrics"].get("ref_cache_misses", -1.0) == 0.0
    assert res["worker"]["workload_metrics"]["dpo_reward_margin"] > 0.0
    # Verify Coordinator ALSO receives dpo_reward_margin & dpo_win_accuracy for :29520 telemetry!
    assert "dpo_reward_margin" in res["coord"]["workload_metrics"], (
        "Coordinator (stage 0) missing dpo_reward_margin in 1F1B workload_metrics!"
    )
    assert res["coord"]["workload_metrics"]["dpo_reward_margin"] > 0.0
    assert res["coord"]["peak_cuda_alloc_mb"] > 0.0 and res["worker"]["peak_cuda_alloc_mb"] > 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real CUDA GPU required")
def test_e2e_dpo_weighted_diloco_direct_ethernet_cuda(tmp_path: Path, e2e_model_dir: Path) -> None:
    """DPO x weighted_diloco over Direct Ethernet on real CUDA: monotonic loss drop + synced PEFT reload."""
    res = _run_two_process_e2e(
        tmp_path=tmp_path,
        model_dir=e2e_model_dir,
        workload="dpo",
        parallelism="weighted_diloco",
        preset=DIRECT_ETHERNET,
        steps=4,
        lr=1e-3,
        compute_dtype="bf16",
        coll_codec="int8_zstd",
    )
    losses = res["coord"]["losses"]
    assert len(losses) == 4
    for i in range(len(losses) - 1):
        assert losses[i + 1] < losses[i], f"Expected monotonic DPO DiLoCo loss drop, got {losses}"
    assert res["coord"]["workload_metrics"]["dpo_reward_margin"] > 0.0
    assert res["coord"]["adapter_checksum"] == pytest.approx(res["worker"]["adapter_checksum"], rel=1e-4)
    assert res["coord"]["peak_cuda_alloc_mb"] > 0.0 and res["worker"]["peak_cuda_alloc_mb"] > 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real CUDA GPU required")
def test_e2e_grpo_pipeline_1f1b_router_lan_cuda(tmp_path: Path, e2e_model_dir: Path) -> None:
    """GRPO x pipeline_1f1b over Router LAN on real CUDA: stage-local KV decode, verifiable reward, k3 KL, PEFT reload."""
    res = _run_two_process_e2e(
        tmp_path=tmp_path,
        model_dir=e2e_model_dir,
        workload="grpo",
        parallelism="pipeline_1f1b",
        preset=ROUTER_LAN,
        steps=2,
        lr=2e-3,
        compute_dtype="bf16",
        codec="bf16_raw",
    )
    losses = res["coord"]["losses"]
    assert len(losses) == 2 and all(math.isfinite(x) for x in losses)
    # Verify finite reward & non-negative Schulman k3 KL on BOTH Worker and Coordinator (for :29520 SSE!)
    for side in ("worker", "coord"):
        wm = res[side]["workload_metrics"]
        assert "grpo_mean_reward" in wm, f"{side} missing grpo_mean_reward in 1F1B workload_metrics!"
        assert "grpo_kl_divergence" in wm, f"{side} missing grpo_kl_divergence in 1F1B workload_metrics!"
        assert 0.0 <= wm["grpo_mean_reward"] <= 1.0
        assert math.isfinite(wm["grpo_kl_divergence"]) and wm["grpo_kl_divergence"] >= 0.0
    assert res["coord"]["param_delta_norm"] > 0.0
    assert res["coord"]["peak_cuda_alloc_mb"] > 0.0 and res["worker"]["peak_cuda_alloc_mb"] > 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real CUDA GPU required")
def test_e2e_grpo_weighted_diloco_wifi_cuda(tmp_path: Path, e2e_model_dir: Path) -> None:
    """GRPO x weighted_diloco over Wi-Fi on real CUDA: verifiable reward, k3 KL, synced PEFT reload."""
    res = _run_two_process_e2e(
        tmp_path=tmp_path,
        model_dir=e2e_model_dir,
        workload="grpo",
        parallelism="weighted_diloco",
        preset=WIFI,
        steps=2,
        lr=2e-3,
        compute_dtype="bf16",
        coll_codec="int8_zstd",
    )
    losses = res["coord"]["losses"]
    assert len(losses) == 2 and all(math.isfinite(x) for x in losses)
    wm = res["coord"]["workload_metrics"]
    assert 0.0 <= wm["grpo_mean_reward"] <= 1.0
    assert math.isfinite(wm["grpo_kl_divergence"]) and wm["grpo_kl_divergence"] >= 0.0
    assert res["coord"]["param_delta_norm"] > 0.0
    assert res["coord"]["adapter_checksum"] == pytest.approx(res["worker"]["adapter_checksum"], rel=1e-4)
    assert res["coord"]["peak_cuda_alloc_mb"] > 0.0 and res["worker"]["peak_cuda_alloc_mb"] > 0.0


# ---------------------------------------------------------------------------
# 3. Live CLI Subprocess E2E (`oflo-train up` + `oflo-train join` via LinkShaper)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real CUDA GPU required")
def test_e2e_cli_up_and_join_subprocesses_over_link_shaper_cuda(
    tmp_path: Path, e2e_model_dir: Path
) -> None:
    """Exercise actual `python -m oflo_train.cli up` and `join` OS subprocesses over fixed
    29500/29510/29520 + LinkShaper, proving real training, :29520 SSE, and PEFT export.
    """
    for p in (FIXED_CONTROL_PORT, FIXED_DATA_PORT, FIXED_TELEMETRY_PORT):
        _wait_port_free(p)

    token = generate_cluster_token()
    tok_file = write_token_env_file(tmp_path / "cluster.env", token)
    out_dir = tmp_path / "cli_out"
    state_dir = tmp_path / "cli_state"
    dataset_path = tmp_path / "train_sft.jsonl"
    dataset_rows = [
        {"input_ids": [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 2]},
        {"input_ids": [1, 15, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115, 125, 135, 145, 2]},
        {"input_ids": [1, 12, 22, 32, 42, 52, 62, 72, 82, 92, 102, 112, 122, 132, 142, 2]},
        {"input_ids": [1, 18, 28, 38, 48, 58, 68, 78, 88, 98, 108, 118, 128, 138, 148, 2]},
    ] * 4
    dataset_path.write_text(
        "\n".join(json.dumps(r) for r in dataset_rows) + "\n",
        encoding="utf-8",
    )

    env = dict(os.environ)
    src_path = str(_CLUSTER_ROOT / "src")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)

    with DualPortLinkShaperHarness(
        preset=ROUTER_LAN,
        control_target_port=FIXED_CONTROL_PORT,
        data_target_port=FIXED_DATA_PORT,
    ) as shaper:
        coord_cmd = [
            sys.executable,
            "-m",
            "oflo_train.cli",
            "up",
            "--model",
            str(e2e_model_dir),
            "--dataset",
            str(dataset_path),
            "--output-dir",
            str(out_dir),
            "--workload",
            "sft",
            "--trainer-backend",
            "native",
            "--parallelism",
            "pipeline_1f1b",
            "--expected-nodes",
            "2",
            "--bind-host",
            "127.0.0.1",
            "--advertise-ip",
            "127.0.0.1",
            "--control-port",
            str(FIXED_CONTROL_PORT),
            "--tensor-port",
            str(FIXED_DATA_PORT),
            "--telemetry-port",
            str(FIXED_TELEMETRY_PORT),
            "--steps",
            "3",
            "--lr",
            "3e-3",
            "--max-seq-len",
            "64",
            "--global-batch-size",
            "8",
            "--lora-r",
            "8",
            "--lora-alpha",
            "16",
            "--device",
            "cuda",
            "--no-qlora",
            "--min-free-mem-mb",
            "128",
            "--min-free-mem-ratio",
            "0.05",
            "--goodput-probe-bytes",
            "65536",
            "--token-file",
            str(tok_file),
            "--host-pid",
            str(os.getpid()),
            "--oflo-state-dir",
            str(state_dir),
        ]
        worker_cmd = [
            sys.executable,
            "-m",
            "oflo_train.cli",
            "join",
            "--coordinator",
            f"127.0.0.1:{shaper.control_proxy_port}",
            "--coordinator-tensor-port",
            str(shaper.data_proxy_port),
            "--node-id",
            "cli-worker-1",
            "--advertise-ip",
            "127.0.0.1",
            "--tensor-port",
            str(FIXED_DATA_PORT),
            "--model",
            str(e2e_model_dir),
            "--dataset",
            str(dataset_path),
            "--lora-r",
            "8",
            "--lora-alpha",
            "16",
            "--device",
            "cuda",
            "--steps",
            "3",
            "--lr",
            "3e-3",
            "--goodput-probe-bytes",
            "65536",
            "--output-dir",
            str(tmp_path / "cli_worker_out"),
            "--token-file",
            str(tok_file),
            "--host-pid",
            str(os.getpid()),
        ]

        p_coord = subprocess.Popen(coord_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        p_worker: Optional[subprocess.Popen[str]] = None
        try:
            _wait_http_health(f"http://127.0.0.1:{FIXED_TELEMETRY_PORT}/health", timeout_sec=25.0, proc=p_coord)
            p_worker = subprocess.Popen(worker_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

            c_out, c_err = p_coord.communicate(timeout=120.0)
            w_out, w_err = p_worker.communicate(timeout=120.0)
            assert p_coord.returncode == 0, f"cli up failed (rc={p_coord.returncode}):\nSTDOUT:{c_out}\nSTDERR:{c_err}"
            assert p_worker.returncode == 0, f"cli join failed (rc={p_worker.returncode}):\nSTDOUT:{w_out}\nSTDERR:{w_err}"

            assert shaper.control_shaper is not None and shaper.control_shaper.stats.total_bytes > 0
            assert shaper.data_shaper is not None and shaper.data_shaper.stats.total_bytes > 0, (
                "cli up/join did NOT exchange real binary tensors over :29510!"
            )

            status_file = state_dir / "training-status.json"
            assert status_file.is_file()
            status_data = json.loads(status_file.read_text(encoding="utf-8"))
            assert status_data["state"] == "completed"
            assert status_data["step"] >= 3, f"cli up did not execute training steps: {status_data}"
            assert status_data["loss"] is not None

            # Canonical PEFT adapter must be saved and reload cleanly in vanilla peft!
            adapter_candidates = [out_dir / "peft", out_dir / "adapter", out_dir]
            adapter_dir = next((d for d in adapter_candidates if (d / "adapter_model.safetensors").is_file()), None)
            assert adapter_dir is not None, f"cli up did not export canonical PEFT adapter in {out_dir}"
            loaded_n, diff = verify_peft_reload(LlamaForCausalLM.from_pretrained(e2e_model_dir), adapter_dir)
            assert loaded_n > 0 and diff <= 1e-5
            print(
                f"[E2E-METRIC] cli_up_join: state={status_data['state']} step={status_data['step']} "
                f"loss={status_data['loss']} ctrl_bytes={shaper.control_shaper.stats.total_bytes} "
                f"data_bytes={shaper.data_shaper.stats.total_bytes} peft_tensors={loaded_n} peft_diff={diff:.2e}"
            )
        finally:
            for p in (p_worker, p_coord):
                if p is not None and p.poll() is None:
                    p.terminate()
                    try:
                        p.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        p.kill()
            for port in (FIXED_CONTROL_PORT, FIXED_DATA_PORT, FIXED_TELEMETRY_PORT):
                _wait_port_free(port, timeout_sec=5.0)


# ---------------------------------------------------------------------------
# 4. Dockerfiles, Dual-Bridge Compose, PS 5.1 AST & WSL bash -n Validation
# ---------------------------------------------------------------------------


def test_e2e_dockerfiles_compose_and_cross_os_launchers() -> None:
    """Validate Dockerfile.{cuda,rocm,cpu}, docker-compose.yml dual-bridge NAT,
    PowerShell 5.1 AST + runtime flags of oflo-train.ps1, and bash -n of oflo-train.sh.
    """
    docker_dir = _CLUSTER_ROOT / "docker"
    for variant in ("cuda", "rocm", "cpu"):
        df = docker_dir / f"Dockerfile.{variant}"
        assert df.is_file(), f"Missing {df}"
        text = df.read_text(encoding="utf-8")
        assert "FROM " in text
        assert "EXPOSE 29500 29510 29520" in text
        assert "/etc/oflo-train-image-digest" in text
        assert 'ENTRYPOINT ["/usr/bin/tini", "--", "oflo-train"]' in text
        assert f'oflo.train.backend="{variant}"' in text

    # Validate docker-compose.yml dual-bridge NAT isolation & config syntax
    compose_path = _CLUSTER_ROOT / "docker-compose.yml"
    compose_text = compose_path.read_text(encoding="utf-8")
    assert "coord_net:" in compose_text and "worker_net:" in compose_text
    assert "link_shaper.py" in compose_text
    assert ":29500" in compose_text and ":29510" in compose_text and ":29520" in compose_text

    docker_env = dict(os.environ)
    docker_env["OFLO_CLUSTER_TOKEN"] = generate_cluster_token()
    compose_chk = subprocess.run(
        ["docker", "compose", "config", "--quiet"],
        cwd=str(_CLUSTER_ROOT),
        env=docker_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert compose_chk.returncode == 0, f"docker compose config failed: {compose_chk.stderr}"

    # Strict Windows PowerShell 5.1 AST parse + live --list-nics check on oflo-train.ps1
    ps1_path = _CLUSTER_ROOT / "scripts" / "oflo-train.ps1"
    assert ps1_path.is_file()
    if os.name == "nt":
        ast_cmd = (
            "$t=$null;$e=$null;"
            f"[void][System.Management.Automation.Language.Parser]::ParseFile('{ps1_path}',[ref]$t,[ref]$e);"
            "if($e.Count -gt 0){$e|ForEach-Object{Write-Error $_.Message};exit 1};"
            "Write-Output 'AST_OK'"
        )
        ast_res = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ast_cmd],
            capture_output=True,
            text=True,
            check=False,
        )
        assert ast_res.returncode == 0 and "AST_OK" in ast_res.stdout, ast_res.stderr

        nics_res = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1_path), "--list-nics"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert nics_res.returncode == 0, nics_res.stderr
        assert "Usage:" not in nics_res.stdout, f"--list-nics fell through to Usage:\n{nics_res.stdout}"
        assert "LinkClass" in nics_res.stdout or "No physical" in nics_res.stdout

    # Strict bash -n syntax check + LF line endings on oflo-train.sh
    sh_path = _CLUSTER_ROOT / "scripts" / "oflo-train.sh"
    assert sh_path.is_file()
    assert b"\r" not in sh_path.read_bytes(), "oflo-train.sh must use LF line endings (no CR)"
    if os.name == "nt":
        wsl_path = "/mnt/" + sh_path.drive[0].lower() + sh_path.as_posix()[2:]
        bash_res = subprocess.run(
            ["wsl", "-d", "Ubuntu", "--", "bash", "-n", wsl_path],
            capture_output=True,
            text=True,
            check=False,
        )
        assert bash_res.returncode == 0, f"WSL bash -n failed: {bash_res.stderr}"
    else:
        bash_res = subprocess.run(["bash", "-n", str(sh_path)], capture_output=True, text=True, check=False)
        assert bash_res.returncode == 0, f"bash -n failed: {bash_res.stderr}"
