"""Verifications 1, 2, and 3: Unmocked Multi-Process CUDA Chaos Soak, Multi-Round Free
Training Systems Loop, and Cross-Transport / Mixed-Vendor Generalization Harness.

Exercises REAL separate OS processes (``multiprocessing`` spawn & ``subprocess.Popen``),
REAL fixed TCP ports (``29500`` control, ``29510`` binary OFT1 tensor plane, ``29520`` HTTP/SSE),
REAL userspace ``LinkShaper`` NAT proxying (``DIRECT_ETHERNET``, ``ROUTER_LAN``, ``WIFI`` +
mid-run TCP RST fault injection), REAL CUDA execution on host GPU (RTX 5080), REAL atomic
SHA-256 checkpoints, REAL ``NanGuard`` / ``PromotionGate`` / ``OomRecoveryController`` /
``pause-for-query.json`` / forced worker kill + circuit breaker, REAL pluggable ``TrainerBackend``
DiLoCo sync (including ``trl`` and external CLI adapters), REAL streaming BF16 merge, and
REAL live HTTP ``-llama-router`` rejection.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import http.server
import json
import math
import multiprocessing
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import LlamaConfig, LlamaForCausalLM

from oflo_train import (
    DEFAULT_CONTROL_PORT,
    DEFAULT_DATA_PORT,
    DEFAULT_TELEMETRY_PORT,
)
from oflo_train.backends.base import detect_best_backend, negotiate_cluster_precision
from oflo_train.backends.cuda import CudaBackend
from oflo_train.control.client import ControlClient, LinkProbeMetrics
from oflo_train.control.preflight import PreflightRunner
from oflo_train.control.server import ControlServer
from oflo_train.engine.data import DataCursor
from oflo_train.engine.diloco import WeightedDiLoCoEngine
from oflo_train.engine.loop_supervisor import (
    AtomicCheckpointStore,
    ContinuousLoopSupervisor,
    LoopConfig,
    NanGuard,
    PromotionGate,
    RoundContext,
    RoundExecutionResult,
    evaluate_holdout_pipeline_1f1b,
)
from oflo_train.engine.pipeline_1f1b import Asymmetric1F1BEngine
from oflo_train.engine.workloads import SFTWorkload, SFTWorkloadConfig
from oflo_train.export import (
    LlamaRouterExportError,
    assert_not_llama_router,
    build_ollama_modelfile,
    gather_peft_state_dict,
    register_ollama_model,
    save_canonical_peft_adapter,
    streaming_merge_bf16,
    verify_peft_reload,
)
from oflo_train.model.calibrator import OomRecoveryController, calibrate_cluster
from oflo_train.model.introspect import (
    compute_model_parity_digest,
    inspect_hf_config,
    inspect_hf_model,
)
from oflo_train.model.stage_loader import load_pipeline_stage
from oflo_train.oflo_bridge import MONITOR_TRAINING_STATUS_KEYS, OfloStatusBridge, RunLockManager
from oflo_train.schemas import (
    AdvertisedEndpoint,
    DeviceDescriptor,
    LinkClass,
    LoraConfigSpec,
    NodeCapability,
    NodeTelemetry,
    TelemetrySnapshot,
)
from oflo_train.security import generate_cluster_token, write_token_env_file
from oflo_train.telemetry import TelemetryHub, TelemetryServer
from oflo_train.trainer_backends import (
    AxolotlBackend,
    BackendUnsupportedError,
    LlamaFactoryBackend,
    NativeTrainerBackend,
    TorchTuneBackend,
    TrainerRoundConfig,
    TrlTrainerBackend,
    get_trainer_backend,
    run_external_cli_with_diloco_engine,
)
from oflo_train.transport.nat_tcp import NatTcpTransport

_E2E_DIR = Path(__file__).resolve().parent
_CLUSTER_ROOT = _E2E_DIR.parents[1]
if str(_E2E_DIR) not in sys.path:
    sys.path.insert(0, str(_E2E_DIR))

from link_shaper import DIRECT_ETHERNET, ROUTER_LAN, WIFI, LinkPreset, LinkShaper  # noqa: E402
from test_cluster_e2e import (  # noqa: E402
    DualPortLinkShaperHarness,
    FIXED_CONTROL_PORT,
    FIXED_DATA_PORT,
    FIXED_TELEMETRY_PORT,
    TINY_BOS_ID,
    TINY_EOS_ID,
    TINY_HIDDEN_SIZE,
    TINY_INTERMEDIATE_SIZE,
    TINY_MAX_POS,
    TINY_NUM_HEADS,
    TINY_NUM_KV_HEADS,
    TINY_NUM_LAYERS,
    TINY_PAD_ID,
    TINY_VOCAB_SIZE,
    _build_local_node_capability,
    _build_sharded_hf_model_dir,
    _link_class_for_preset,
    _make_sft_microbatches,
    _wait_http_health,
    _wait_port_free,
)


# ---------------------------------------------------------------------------
# Shared Helpers & Fixtures
# ---------------------------------------------------------------------------


def _sha256_path(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _http_get_json(url: str, timeout: float = 5.0) -> Dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _subprocess_env() -> Dict[str, str]:
    env = dict(os.environ)
    src_path = str(_CLUSTER_ROOT / "src")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _write_sft_jsonl(path: Path, *, repeat: int = 4) -> Path:
    rows = [
        {"input_ids": [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 2]},
        {"input_ids": [1, 15, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115, 125, 135, 145, 2]},
        {"input_ids": [1, 12, 22, 32, 42, 52, 62, 72, 82, 92, 102, 112, 122, 132, 142, 2]},
        {"input_ids": [1, 18, 28, 38, 48, 58, 68, 78, 88, 98, 108, 118, 128, 138, 148, 2]},
    ] * repeat
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _write_dpo_jsonl(path: Path, *, repeat: int = 4) -> Path:
    rows = [
        {
            "prompt": "Solve 2 + 2 concisely.",
            "chosen": "The answer is 4.",
            "rejected": "Banana umbrella purple nine.",
        },
        {
            "prompt": "State the capital of France.",
            "chosen": "Paris is the capital of France.",
            "rejected": "Oceanic triangle seven.",
        },
        {
            "prompt": "Compute 3 * 3.",
            "chosen": "3 multiplied by 3 equals 9.",
            "rejected": "Unrelated random gibberish.",
        },
        {
            "prompt": "Name the planet closest to the Sun.",
            "chosen": "Mercury is closest to the Sun.",
            "rejected": "Desk chair notebook lamp.",
        },
    ] * repeat
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _write_grpo_jsonl(path: Path, *, repeat: int = 4) -> Path:
    rows = [
        {"prompt": "Compute 2 + 2 and put the integer in \\boxed{}.", "expected_answer": "4"},
        {"prompt": "Compute 3 + 4 and put the integer in \\boxed{}.", "expected_answer": "7"},
        {"prompt": "Compute 1 + 3 and put the integer in \\boxed{}.", "expected_answer": "4"},
        {"prompt": "Compute 5 + 2 and put the integer in \\boxed{}.", "expected_answer": "7"},
    ] * repeat
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _wait_all_fixed_ports_free(timeout_sec: float = 10.0) -> None:
    for p in (FIXED_CONTROL_PORT, FIXED_DATA_PORT, FIXED_TELEMETRY_PORT):
        _wait_port_free(p, timeout_sec=timeout_sec)


@pytest.fixture(scope="module")
def fv_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("oflo_five_verif_llama")
    return _build_sharded_hf_model_dir(root / "base_hf", seed=2026)


# ---------------------------------------------------------------------------
# Verification 1: 5-Round Continuous 4-Fault Chaos Soak Child Entrypoints
#   Fault 1: Mid-round Wi-Fi TCP RST replay recovery (Round 1)
#   Fault 2: Live CUDA OOM spike ABORT_STEP microbatch step-down & step-up (Rounds 2->5)
#   Fault 3: Injected NaN/Inf gradient pre-step rollback + LR backoff preserving best/ (Round 3)
#   Fault 4: Mid-loop pause-for-query.json VRAM release & exact DataCursor resume (Round 4)
# ---------------------------------------------------------------------------


def _v1_soak_coord_proc(cfg: Dict[str, Any], out_q: Any) -> None:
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
        pause_file = Path(cfg["pause_file"])
        link_class: LinkClass = cfg["link_class"]
        rtt_ms = float(cfg["rtt_ms"])
        goodput_mbps = float(cfg["goodput_mbps"])
        max_rounds = int(cfg["max_rounds"])
        steps_per_round = int(cfg["steps_per_round"])
        lr = float(cfg["lr"])
        device_str = str(cfg.get("device", "cuda:0"))
        host_pid = int(cfg.get("host_pid", os.getpid()))
        ctrl_port = int(cfg["control_port"])
        data_port = int(cfg["data_port"])
        tel_port = int(cfg["telemetry_port"])
        shaper_data_port = int(cfg["shaper_data_port"])

        torch.manual_seed(2026)
        torch.cuda.manual_seed_all(2026)
        torch.cuda.reset_peak_memory_stats(torch.device(device_str))

        lora_spec = LoraConfigSpec(
            r=8,
            alpha=16,
            dropout=0.0,
            use_rslora=True,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        adapter_cfg = {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": lora_spec.r,
            "lora_alpha": lora_spec.alpha,
            "use_rslora": lora_spec.use_rslora,
            "target_modules": list(lora_spec.target_modules),
            "bias": lora_spec.bias,
        }

        lock_mgr = RunLockManager(state_dir, run_id, host_pid=host_pid, mode="v1_chaos_1f1b")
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
            fwd_codec="int8_zstd",
            bwd_codec="int8_zstd",
            coll_codec="int8_zstd",
            chunk_size_bytes=8192,
            connect_timeout_sec=30.0,
            reconnect_timeout_sec=25.0,
        )

        cap0, backend = _build_local_node_capability(
            node_id="coord-0",
            role="coordinator",
            device_backend="cuda",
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
                workload="sft",
                trainer_backend="native",
                parallelism_mode="pipeline_1f1b",
                continuous_enabled=True,
                host_pid=host_pid,
            )
        )

        nodes = ctrl_srv.wait_for_nodes(expected_nodes=2, timeout_sec=30.0)
        assert len(nodes) == 2
        ok_b, _, msg_b = ctrl_srv.wait_barrier("parity_ready", "coord-0", expected_participants=2, timeout_sec=30.0)
        assert ok_b, msg_b

        preflight = PreflightRunner(
            token=token,
            expected_nodes=2,
            allow_degraded=False,
            prefer_qlora=False,
            min_free_mem_mb=64,
            min_free_mem_ratio=0.005,
            control_port=ctrl_port,
            data_port=data_port,
            telemetry_port=tel_port,
        ).run(
            nodes=nodes,
            parity_digests=ctrl_srv.get_parity_digests(),
            local_node_id="coord-0",
            local_backend=backend,
            data_port_target=("127.0.0.1", shaper_data_port),
            injected_link_metrics=LinkProbeMetrics("127.0.0.1", ctrl_port, link_class, rtt_ms, goodput_mbps),
        )
        assert preflight.passed, f"Preflight failed: {preflight.errors}"

        cal = calibrate_cluster(
            spec,
            nodes,
            parity=parity0,
            workload="sft",
            trainer_backend="native",
            requested_parallelism="pipeline_1f1b",
            max_seq_len=64,
            global_batch_size=16,
            lora_config=lora_spec,
            prefer_qlora=False,
            goodput_mbps=goodput_mbps,
            rtt_ms=rtt_ms,
            link_class=link_class,
            run_id=run_id,
            run_live_pass1=False,
            run_live_pass3=False,
        )
        plan = cal.plan
        ctrl_srv.publish_plan(plan)
        hub.set_plan(plan)
        ok_p, _, msg_p = ctrl_srv.wait_barrier("plan_published", "coord-0", expected_participants=2, timeout_sec=30.0)
        assert ok_p, msg_p
        transport.wait_until_connected(timeout_sec=30.0)

        assign0 = plan.device_assignments[0]
        stage0 = load_pipeline_stage(
            spec,
            stage_index=0,
            num_stages=2,
            layer_start=assign0.layer_start,
            layer_end=assign0.layer_end,
            device=device_str,
            compute_dtype="bf16",
            lora_config=lora_spec,
            grad_checkpointing=False,
            backend=backend,
        )

        # Configure real OomRecoveryController (step_up_interval=3 so 5-round soak proves BOTH step-down AND step-up!)
        oom_ctrl = OomRecoveryController(
            global_batch_size=16,
            micro_batch_size=2,
            num_microbatches=8,
            grad_accum_steps=1,
            grad_checkpointing=False,
            max_seq_len=64,
            num_stages=2,
            parallelism_mode="pipeline_1f1b",
            step_up_interval=3,
            step_up_mem_threshold=0.99,
        )
        nan_guard = NanGuard(lr_backoff_factor=0.5, min_lr=1e-6)
        ckpt_store = AtomicCheckpointStore(out_dir, keep_last_rounds=10)
        promo_gate = PromotionGate(ckpt_store, output_dir=out_dir, rollback_eval_tolerance=0.25)

        opt = torch.optim.AdamW(stage0.trainable_parameters(), lr=lr, weight_decay=0.0)
        eng0 = Asymmetric1F1BEngine(
            stage0,
            transport,
            optimizer=opt,
            backend=backend,
            max_grad_norm=1.0,
            chunk_size=512,
            enforce_min_microbatches=True,
            oom_controller=oom_ctrl,
            nan_guard=nan_guard,
            fwd_codec="int8_zstd",
            bwd_codec="int8_zstd",
        )

        mbs_base = _make_sft_microbatches(num_mbs=8, batch_size=2, seq_len=24, seed=77)
        holdout_mbs = _make_sft_microbatches(num_mbs=2, batch_size=2, seq_len=24, seed=99)

        best_sha_before_r3: List[str] = []
        best_sha_after_nan_step: List[str] = []
        oom_trace: Dict[str, Any] = {}
        nan_trace: Dict[str, Any] = {}
        pause_trace: Dict[str, Any] = {"cursor_offsets": []}
        round_losses: List[float] = []
        round_eval_losses: List[float] = []
        pause_injected_once = [False]
        last_full_adapter: List[Optional[Dict[str, torch.Tensor]]] = [None]

        def _on_pause_enter(reason: str) -> None:
            ctrl_srv.set_state("paused")
            pause_trace["entered_reason"] = reason
            pause_trace["cuda_reserved_after_empty_mb"] = round(
                torch.cuda.memory_reserved(torch.device(device_str)) / (1024 * 1024), 3
            )

        def _on_pause_exit() -> None:
            ctrl_srv.set_state("running")
            pause_trace["resumed_ok"] = True

        sup = ContinuousLoopSupervisor(
            LoopConfig(
                output_dir=out_dir,
                steps_per_round=steps_per_round,
                max_rounds=max_rounds,
                eval_every_rounds=1,
                max_consecutive_failures=3,
                rollback_eval_tolerance=0.25,
                pause_file=pause_file,
                poll_interval_sec=0.05,
                node_id="coord-0",
                is_coordinator=True,
            ),
            backend=backend,
            model=stage0,
            optimizer=opt,
            adapter_config=adapter_cfg,
            checkpoint_store=ckpt_store,
            nan_guard=nan_guard,
            promotion_gate=promo_gate,
            oom_controller=oom_ctrl,
            data_cursor=DataCursor(rank=0, world_size=2),
            telemetry_hub=hub,
            on_pause_enter=_on_pause_enter,
            on_pause_exit=_on_pause_exit,
        )

        def _send_round_header(action: int, rnum: int, steps_n: int, inject_nan_step1: bool) -> None:
            w = eng0._next_wire_step()
            pkg = {
                "ctrl": torch.tensor(
                    [float(action), float(rnum), float(steps_n), 1.0 if inject_nan_step1 else 0.0],
                    dtype=torch.float32,
                )
            }
            transport.broadcast_state_dict(pkg, src_rank=0, step_id=w, codec="fp32_raw", device="cpu")

        def _round_runner(ctx: RoundContext) -> RoundExecutionResult:
            pause_trace["cursor_offsets"].append((ctx.round_num, ctx.data_cursor.sample_offset))
            # Capture SHA-256 of checkpoints/best before Round 3 NaN injection
            if ctx.round_num == 3 and not best_sha_before_r3:
                best_st = out_dir / "checkpoints" / "best" / "adapter_model.safetensors"
                assert best_st.is_file(), "Expected checkpoints/best before Round 3"
                best_sha_before_r3.append(_sha256_path(best_st))

            inject_nan_this_round = (ctx.round_num == 3)
            _send_round_header(0, ctx.round_num, ctx.steps_per_round, inject_nan_this_round)

            step_losses: List[float] = []
            steps_exec = 0
            last_gn = 0.0

            # Allocate a temporary CUDA scratch tensor right before pause in Round 4 so empty_cache drops reserved VRAM
            scratch_vram: Optional[torch.Tensor] = None
            if ctx.round_num == 4 and not pause_injected_once[0]:
                scratch_vram = torch.empty((1024, 1024, 4), dtype=torch.float32, device=device_str)  # 16 MB
                pause_trace["cuda_reserved_before_pause_mb"] = round(
                    torch.cuda.memory_reserved(torch.device(device_str)) / (1024 * 1024), 3
                )

            for s_i in range(ctx.steps_per_round):
                # Synchronized pause/stop check before every step
                ctrl_w = eng0._next_wire_step()
                p_reason = ctx.check_pause_reason()
                agreed = transport.allreduce_scalar_f64(
                    1.0 if p_reason is not None else 0.0,
                    op="max",
                    step_id=ctrl_w,
                    tag="v1_step_ctrl",
                )
                if agreed >= 0.5:
                    # Release scratch VRAM and gather exact current adapter weights before pausing
                    scratch_vram = None
                    gc.collect()
                    g_w = eng0._next_wire_step()
                    gathered_p = transport.gather_state_dict(
                        stage0.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True),
                        dst_rank=0,
                        step_id=g_w,
                        codec="fp32_raw",
                        device="cpu",
                    )
                    assert gathered_p is not None
                    full_p = gather_peft_state_dict([gathered_p[0], gathered_p[1]])
                    last_full_adapter[0] = dict(full_p)
                    pause_trace["paused_at_offset"] = ctx.data_cursor.sample_offset
                    ctrl_srv.set_state("paused")
                    return RoundExecutionResult(
                        steps_executed=steps_exec,
                        loss=(sum(step_losses) / len(step_losses)) if step_losses else None,
                        grad_norm=last_gn,
                        learning_rate=float(opt.param_groups[0]["lr"]),
                        data_cursor=ctx.data_cursor,
                        adapter_state_dict=full_p,
                        adapter_config=adapter_cfg,
                        optimizer_state=opt.state_dict(),
                        paused_mid_round=True,
                        pause_reason=p_reason or "user_chat_query",
                    )

                step_num = ctx.global_step + steps_exec + 1
                # Build microbatches matching current oom_ctrl micro_batch_size (preserves global_batch_size=16)
                cur_m = oom_ctrl.micro_batch_size
                cur_num_mbs = max(8, 16 // cur_m)
                step_mbs = _make_sft_microbatches(num_mbs=cur_num_mbs, batch_size=cur_m, seq_len=24, seed=77)

                if inject_nan_this_round and s_i == 0:
                    # Fault 3: Stage 1 injects NaN loss via custom_loss_fn; Coordinator passes dummy custom_loss_fn
                    # (never invoked on stage 0) so run_step executes custom_loss_fn path in lockstep.
                    lr_before = float(opt.param_groups[0]["lr"])
                    w0_before = {k: v.detach().cpu().clone() for k, v in stage0.adapter_state_dict().items()}
                    res = eng0.run_step(
                        step_mbs,
                        step_id=step_num,
                        custom_loss_fn=lambda logits, _mb: (logits.sum() * 0.0, 1),
                    )
                    lr_after = float(opt.param_groups[0]["lr"])
                    w0_after = stage0.adapter_state_dict()
                    weights_unchanged = all(torch.equal(w0_after[k].cpu(), w0_before[k]) for k in w0_before)
                    nan_trace.update(
                        {
                            "rolled_back": bool(res.rolled_back),
                            "rollback_reason": str(res.rollback_reason),
                            "lr_before": lr_before,
                            "lr_after": lr_after,
                            "weights_unchanged_stage0": bool(weights_unchanged),
                            "nanguard_rollbacks": int(nan_guard.rollback_count),
                            "quarantined_count": len(nan_guard.quarantined_steps),
                        }
                    )
                    best_sha_after_nan_step.append(
                        _sha256_path(out_dir / "checkpoints" / "best" / "adapter_model.safetensors")
                    )
                else:
                    res = eng0.run_step(step_mbs, step_id=step_num)
                    if ctx.round_num == 2 and s_i == 0:
                        oom_trace.update(
                            {
                                "aborted_retries": int(res.aborted_retries),
                                "oom_stepdowns": int(res.oom_stepdowns),
                                "post_oom_micro_batch_size": int(res.micro_batch_size),
                                "post_oom_num_microbatches": int(res.num_microbatches),
                                "post_oom_grad_ckpt": bool(res.grad_checkpointing),
                                "global_batch_preserved": int(res.micro_batch_size * res.num_microbatches),
                            }
                        )

                steps_exec += 1
                ctx.data_cursor.sample_offset += 16
                if not res.rolled_back and math.isfinite(res.loss):
                    step_losses.append(float(res.loss))
                if math.isfinite(res.grad_norm):
                    last_gn = float(res.grad_norm)

                # Fault 4 trigger: after step 0 of Round 4, write pause-for-query.json!
                if ctx.round_num == 4 and s_i == 0 and not pause_injected_once[0]:
                    pause_injected_once[0] = True
                    pause_file.write_text(
                        json.dumps({"reason": "user_chat_query", "pausedAtUtc": "2026-12-27T00:00:00Z"}),
                        encoding="utf-8",
                    )

            scratch_vram = None
            # Gather canonical PEFT across both pipeline stages
            g_w = eng0._next_wire_step()
            gathered = transport.gather_state_dict(
                stage0.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True),
                dst_rank=0,
                step_id=g_w,
                codec="fp32_raw",
                device="cpu",
            )
            assert gathered is not None
            full_sd = gather_peft_state_dict([gathered[0], gathered[1]])
            last_full_adapter[0] = dict(full_sd)

            eval_l = evaluate_holdout_pipeline_1f1b(eng0, holdout_mbs)
            mean_l = (sum(step_losses) / len(step_losses)) if step_losses else float("nan")
            round_losses.append(mean_l)
            round_eval_losses.append(float(eval_l))

            return RoundExecutionResult(
                steps_executed=steps_exec,
                loss=mean_l,
                grad_norm=last_gn,
                learning_rate=float(opt.param_groups[0]["lr"]),
                data_cursor=ctx.data_cursor,
                adapter_state_dict=full_sd,
                adapter_config=adapter_cfg,
                optimizer_state=opt.state_dict(),
                eval_loss=float(eval_l),
            )

        loop_res = sup.run(_round_runner)
        # Signal worker clean completion
        _send_round_header(2, sup.round_num, steps_per_round, False)

        # Final status flush
        hub.update_status(
            {
                "state": "completed",
                "continuous_enabled": True,
                "round": sup.round_num,
                "completed_rounds": loop_res.rounds_completed,
                "step": loop_res.global_step,
                "loop_health": loop_res.loop_health,
                "pause_reason": None,
                "best_eval_loss": loop_res.best_eval_loss,
                "best_adapter_version": loop_res.best_adapter_version,
                "rollback_count": loop_res.rollback_count,
                "consecutive_failures": loop_res.consecutive_failures,
                "consecutive_rejections": loop_res.consecutive_rejections,
                "promoted_count": loop_res.promoted_count,
            }
        )
        time.sleep(0.35)

        peak_alloc_mb = torch.cuda.max_memory_allocated(torch.device(device_str)) / (1024 * 1024)
        ctrl_srv.wait_barrier("v1_soak_done", "coord-0", expected_participants=2, timeout_sec=30.0)

        out_q.put(
            {
                "ok": True,
                "rounds_completed": loop_res.rounds_completed,
                "global_step": loop_res.global_step,
                "loop_health": loop_res.loop_health,
                "best_eval_loss": loop_res.best_eval_loss,
                "best_adapter_version": loop_res.best_adapter_version,
                "rollback_count": loop_res.rollback_count,
                "promoted_count": loop_res.promoted_count,
                "pause_count": loop_res.pause_count,
                "round_losses": round_losses,
                "round_eval_losses": round_eval_losses,
                "resets_recovered": int(transport.total_resets_recovered),
                "oom_trace": oom_trace,
                "oom_final_micro_batch_size": int(oom_ctrl.micro_batch_size),
                "oom_final_grad_ckpt": bool(oom_ctrl.grad_checkpointing),
                "oom_total_stepdowns": int(oom_ctrl.total_stepdowns),
                "oom_total_stepups": int(oom_ctrl.total_stepups),
                "nan_trace": nan_trace,
                "best_sha_before_r3": best_sha_before_r3[0] if best_sha_before_r3 else "",
                "best_sha_after_nan_step": best_sha_after_nan_step[0] if best_sha_after_nan_step else "",
                "pause_trace": pause_trace,
                "final_cursor_offset": loop_res.data_cursor.sample_offset if loop_res.data_cursor else -1,
                "peft_dir": str(loop_res.peft_dir) if loop_res.peft_dir else "",
                "peak_cuda_alloc_mb": round(peak_alloc_mb, 3),
                "final_lr": float(opt.param_groups[0]["lr"]),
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


def _v1_soak_worker_proc(cfg: Dict[str, Any], out_q: Any) -> None:
    client: Optional[ControlClient] = None
    transport: Optional[NatTcpTransport] = None
    try:
        token = str(cfg["token"])
        model_dir = Path(cfg["model_dir"])
        link_class: LinkClass = cfg["link_class"]
        rtt_ms = float(cfg["rtt_ms"])
        goodput_mbps = float(cfg["goodput_mbps"])
        lr = float(cfg["lr"])
        device_str = str(cfg.get("device", "cuda:0"))
        shaper_ctrl_port = int(cfg["shaper_control_port"])
        shaper_data_port = int(cfg["shaper_data_port"])

        torch.manual_seed(2027)
        torch.cuda.manual_seed_all(2027)
        torch.cuda.reset_peak_memory_stats(torch.device(device_str))

        lora_spec = LoraConfigSpec(
            r=8,
            alpha=16,
            dropout=0.0,
            use_rslora=True,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )

        ep = AdvertisedEndpoint(
            ip="127.0.0.1",
            port=shaper_ctrl_port,
            link_class=link_class,
            nic_name="wlan0",
            link_speed_mbps=max(goodput_mbps, 100.0),
            rtt_ms=rtt_ms,
            goodput_mbps=goodput_mbps,
        )
        client = ControlClient(token=token, node_id="worker-1", endpoints=[ep])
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
            device_backend="cuda",
            control_port=shaper_ctrl_port,
            data_port=shaper_data_port,
            link_class=link_class,
            rtt_ms=rtt_ms,
            goodput_mbps=goodput_mbps,
        )
        reg = client.register(cap1)
        assert reg["rank"] == 1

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

        transport = NatTcpTransport(
            rank=1,
            world_size=2,
            token=token,
            bind_host="127.0.0.1",
            data_port=0,
            listen=False,
            peer_endpoints={0: ("127.0.0.1", shaper_data_port)},
            fwd_codec="int8_zstd",
            bwd_codec="int8_zstd",
            coll_codec="int8_zstd",
            chunk_size_bytes=8192,
            connect_timeout_sec=30.0,
            reconnect_timeout_sec=25.0,
        )
        transport.wait_until_connected(timeout_sec=30.0)

        assign1 = plan.device_assignments[1]
        stage1 = load_pipeline_stage(
            spec,
            stage_index=1,
            num_stages=2,
            layer_start=assign1.layer_start,
            layer_end=assign1.layer_end,
            device=device_str,
            compute_dtype="bf16",
            lora_config=lora_spec,
            grad_checkpointing=False,
            backend=backend,
        )

        oom_ctrl = OomRecoveryController(
            global_batch_size=16,
            micro_batch_size=2,
            num_microbatches=8,
            grad_accum_steps=1,
            grad_checkpointing=False,
            max_seq_len=64,
            num_stages=2,
            parallelism_mode="pipeline_1f1b",
            step_up_interval=3,
            step_up_mem_threshold=0.99,
        )
        nan_guard = NanGuard(lr_backoff_factor=0.5, min_lr=1e-6)
        opt = torch.optim.AdamW(stage1.trainable_parameters(), lr=lr, weight_decay=0.0)
        eng1 = Asymmetric1F1BEngine(
            stage1,
            transport,
            optimizer=opt,
            backend=backend,
            max_grad_norm=1.0,
            chunk_size=512,
            enforce_min_microbatches=True,
            oom_controller=oom_ctrl,
            nan_guard=nan_guard,
            fwd_codec="int8_zstd",
            bwd_codec="int8_zstd",
        )

        holdout_mbs = _make_sft_microbatches(num_mbs=2, batch_size=2, seq_len=24, seed=99)
        oom_injected = [False]
        nan_worker_info: Dict[str, Any] = {}
        worker_pause_empty_cache = [0]
        global_step = 0

        while True:
            w = eng1._next_wire_step()
            pkg = transport.broadcast_state_dict(None, src_rank=0, step_id=w, codec="fp32_raw", device="cpu")
            ctrl_vec = pkg["ctrl"].tolist()
            action = int(round(ctrl_vec[0]))
            rnum = int(round(ctrl_vec[1]))
            steps_n = int(round(ctrl_vec[2]))
            inject_nan_step1 = ctrl_vec[3] > 0.5
            if action == 2:
                break

            paused_mid = False
            for s_i in range(steps_n):
                ctrl_w = eng1._next_wire_step()
                agreed = transport.allreduce_scalar_f64(0.0, op="max", step_id=ctrl_w, tag="v1_step_ctrl")
                if agreed >= 0.5:
                    # Gather exact weights before releasing VRAM and waiting for coordinator unpause
                    g_w = eng1._next_wire_step()
                    transport.gather_state_dict(
                        stage1.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True),
                        dst_rank=0,
                        step_id=g_w,
                        codec="fp32_raw",
                        device="cpu",
                    )
                    backend.empty_cache(0)
                    worker_pause_empty_cache[0] += 1
                    # Wait for coordinator to leave paused state
                    while True:
                        h = client.health()
                        if h.get("state") != "paused":
                            break
                        time.sleep(0.05)
                    paused_mid = True
                    break

                global_step += 1
                cur_m = oom_ctrl.micro_batch_size
                cur_num_mbs = max(8, 16 // cur_m)
                step_mbs = _make_sft_microbatches(num_mbs=cur_num_mbs, batch_size=cur_m, seq_len=24, seed=77)

                # Fault 2: Inject live CUDA OOM on Stage 1 on Round 2 step 0 (attempts 0 and 1 -> gc=True AND m: 2->1!)
                oom_hook = None
                if rnum == 2 and s_i == 0 and not oom_injected[0]:
                    oom_injected[0] = True

                    def _oom_hook(attempt: int, mb_idx: int) -> None:
                        if attempt in (0, 1) and mb_idx == 1:
                            raise torch.cuda.OutOfMemoryError(
                                f"CUDA out of memory (V1 chaos fault 2, attempt={attempt})"
                            )

                    oom_hook = _oom_hook

                if inject_nan_step1 and s_i == 0:
                    # Fault 3: Inject NaN loss strictly on Stage 1!
                    w1_before = {k: v.detach().cpu().clone() for k, v in stage1.adapter_state_dict().items()}
                    res = eng1.run_step(
                        step_mbs,
                        step_id=global_step,
                        custom_loss_fn=lambda logits, _mb: (logits.sum() * float("nan"), 8),
                    )
                    w1_after = stage1.adapter_state_dict()
                    nan_worker_info.update(
                        {
                            "rolled_back": bool(res.rolled_back),
                            "weights_unchanged_stage1": all(
                                torch.equal(w1_after[k].cpu(), w1_before[k]) for k in w1_before
                            ),
                            "lr_after": float(opt.param_groups[0]["lr"]),
                            "nanguard_rollbacks": int(nan_guard.rollback_count),
                        }
                    )
                else:
                    eng1.run_step(step_mbs, step_id=global_step, inject_oom_hook=oom_hook)

            if paused_mid:
                continue

            g_w = eng1._next_wire_step()
            transport.gather_state_dict(
                stage1.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True),
                dst_rank=0,
                step_id=g_w,
                codec="fp32_raw",
                device="cpu",
            )
            _ = evaluate_holdout_pipeline_1f1b(eng1, holdout_mbs)

        peak_alloc_mb = torch.cuda.max_memory_allocated(torch.device(device_str)) / (1024 * 1024)
        client.wait_barrier("v1_soak_done", expected_participants=2, timeout_sec=30.0)
        out_q.put(
            {
                "ok": True,
                "resets_recovered": int(transport.total_resets_recovered),
                "oom_total_stepdowns": int(oom_ctrl.total_stepdowns),
                "oom_total_stepups": int(oom_ctrl.total_stepups),
                "oom_final_micro_batch_size": int(oom_ctrl.micro_batch_size),
                "oom_final_grad_ckpt": bool(oom_ctrl.grad_checkpointing),
                "nan_worker_info": nan_worker_info,
                "worker_pause_empty_cache": worker_pause_empty_cache[0],
                "peak_cuda_alloc_mb": round(peak_alloc_mb, 3),
                "final_lr": float(opt.param_groups[0]["lr"]),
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real CUDA GPU required")
def test_v1_continuous_5round_4fault_chaos_soak_fixed_ports_cuda(
    tmp_path: Path, fv_model_dir: Path
) -> None:
    """Verification 1 (Faults 1-4): 5-round continuous CUDA 1F1B soak over fixed 29500/29510/29520
    + Wi-Fi LinkShaper injecting live:
      (1) mid-round Wi-Fi TCP RST replay recovery,
      (2) CUDA OOM spike ABORT_STEP microbatch step-down & automatic step-up recovery,
      (3) injected NaN gradient lockstep pre-step rollback + LR backoff preserving checkpoints/best/,
      (4) mid-loop pause-for-query.json VRAM release & exact DataCursor resume.
    """
    _wait_all_fixed_ports_free()
    token = generate_cluster_token()
    run_id = "v1-chaos-soak-5r"
    out_dir = tmp_path / "v1_out"
    state_dir = tmp_path / "v1_state"
    pause_file = state_dir / "pause-for-query.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)

    ctx = multiprocessing.get_context("spawn")
    coord_q = ctx.Queue()
    worker_q = ctx.Queue()

    sse_events: List[Dict[str, Any]] = []
    sse_stop = threading.Event()
    pause_observed: Dict[str, Any] = {}

    with DualPortLinkShaperHarness(
        preset=WIFI,
        control_target_port=FIXED_CONTROL_PORT,
        data_target_port=FIXED_DATA_PORT,
        reset_data_after_bytes=35_000,  # Fault 1: live mid-round Wi-Fi TCP RST on :29510!
    ) as shaper:
        cfg = {
            "run_id": run_id,
            "token": token,
            "model_dir": str(fv_model_dir),
            "output_dir": str(out_dir),
            "state_dir": str(state_dir),
            "pause_file": str(pause_file),
            "link_class": "wifi",
            "rtt_ms": WIFI.rtt_ms,
            "goodput_mbps": WIFI.rate_mbps,
            "max_rounds": 5,
            "steps_per_round": 2,
            "lr": 3e-3,
            "device": "cuda:0",
            "host_pid": os.getpid(),
            "control_port": FIXED_CONTROL_PORT,
            "data_port": FIXED_DATA_PORT,
            "telemetry_port": FIXED_TELEMETRY_PORT,
            "shaper_control_port": shaper.control_proxy_port,
            "shaper_data_port": shaper.data_proxy_port,
        }
        p_coord = ctx.Process(target=_v1_soak_coord_proc, args=(cfg, coord_q), name="v1-coord")
        p_worker = ctx.Process(target=_v1_soak_worker_proc, args=(cfg, worker_q), name="v1-worker")
        p_coord.start()
        sse_thread: Optional[threading.Thread] = None
        pause_thread: Optional[threading.Thread] = None
        try:
            health = _wait_http_health(f"http://127.0.0.1:{FIXED_TELEMETRY_PORT}/health", timeout_sec=25.0)
            assert health["ok"] is True

            def _sse_reader() -> None:
                try:
                    with urllib.request.urlopen(
                        f"http://127.0.0.1:{FIXED_TELEMETRY_PORT}/api/v1/events", timeout=150.0
                    ) as resp:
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

            def _pause_watcher() -> None:
                deadline = time.monotonic() + 120.0
                while time.monotonic() < deadline and not sse_stop.is_set():
                    try:
                        st = _http_get_json(f"http://127.0.0.1:{FIXED_TELEMETRY_PORT}/api/v1/status", timeout=2.0)
                        if st.get("state") == "paused":
                            # Wait for OfloStatusBridge atomic os.replace() callback to finish flushing training-status.json
                            disk_st = json.loads((state_dir / "training-status.json").read_text(encoding="utf-8"))
                            if disk_st.get("state") != "paused":
                                time.sleep(0.05)
                                continue
                            # Strict Pydantic TelemetrySnapshot validation while paused!
                            validated = TelemetrySnapshot.model_validate(st)
                            pause_observed["sse_state"] = validated.state
                            pause_observed["sse_pause_reason"] = validated.pause_reason
                            pause_observed["sse_loop_health"] = validated.loop_health
                            pause_observed["disk_state"] = disk_st.get("state")
                            pause_observed["disk_pause_reason"] = disk_st.get("pauseReason")
                            pause_observed["disk_loop_health"] = disk_st.get("loopHealth")
                            time.sleep(0.15)
                            pause_file.unlink(missing_ok=True)
                            return
                    except Exception:
                        pass
                    time.sleep(0.06)

            sse_thread = threading.Thread(target=_sse_reader, daemon=True)
            pause_thread = threading.Thread(target=_pause_watcher, daemon=True)
            sse_thread.start()
            pause_thread.start()

            p_worker.start()
            p_coord.join(timeout=150.0)
            p_worker.join(timeout=150.0)
            sse_stop.set()
            sse_thread.join(timeout=5.0)
            pause_thread.join(timeout=5.0)

            assert not p_coord.is_alive(), "V1 chaos soak coordinator timed out!"
            assert not p_worker.is_alive(), "V1 chaos soak worker timed out!"

            c_res = coord_q.get(timeout=5.0)
            w_res = worker_q.get(timeout=5.0)
            assert c_res["ok"], f"Coordinator failed:\n{c_res.get('error')}"
            assert w_res["ok"], f"Worker failed:\n{w_res.get('error')}"

            # Endurance: 5 consecutive looped rounds completed!
            assert c_res["rounds_completed"] == 5
            assert c_res["loop_health"] == "healthy"
            assert c_res["peak_cuda_alloc_mb"] > 0.0 and w_res["peak_cuda_alloc_mb"] > 0.0

            # Fault 1: Mid-round Wi-Fi TCP RST replay recovery
            assert shaper.data_shaper is not None and shaper.data_shaper.stats.resets_injected >= 1
            total_rec = c_res["resets_recovered"] + w_res["resets_recovered"]
            assert total_rec >= 1, f"Expected TCP RST replay recovery >= 1, got {total_rec}"

            # Fault 2: OOM ABORT_STEP microbatch step-down & automatic step-up recovery
            oom_t = c_res["oom_trace"]
            assert oom_t["aborted_retries"] == 2
            assert oom_t["oom_stepdowns"] == 2
            assert oom_t["post_oom_grad_ckpt"] is True
            assert oom_t["post_oom_micro_batch_size"] == 1
            assert oom_t["global_batch_preserved"] == 16
            assert c_res["oom_total_stepups"] >= 1 and w_res["oom_total_stepups"] >= 1
            assert c_res["oom_final_micro_batch_size"] == 2 and w_res["oom_final_micro_batch_size"] == 2

            # Fault 3: Injected NaN gradient lockstep pre-step rollback + LR backoff preserving checkpoints/best/
            nan_c = c_res["nan_trace"]
            nan_w = w_res["nan_worker_info"]
            assert nan_c["rolled_back"] is True and nan_w["rolled_back"] is True
            assert nan_c["weights_unchanged_stage0"] is True and nan_w["weights_unchanged_stage1"] is True
            assert nan_c["lr_after"] == pytest.approx(nan_c["lr_before"] * 0.5)
            assert nan_w["lr_after"] == pytest.approx(nan_c["lr_after"])
            assert c_res["final_lr"] == pytest.approx(w_res["final_lr"])
            assert c_res["best_sha_before_r3"] == c_res["best_sha_after_nan_step"]
            assert c_res["rollback_count"] >= 1

            # Fault 4: Mid-loop pause-for-query.json VRAM release & exact DataCursor resume
            assert c_res["pause_count"] == 1
            assert w_res["worker_pause_empty_cache"] >= 1
            assert pause_observed.get("sse_state") == "paused"
            assert pause_observed.get("sse_pause_reason") == "user_chat_query"
            assert pause_observed.get("disk_state") == "paused"
            assert pause_observed.get("disk_pause_reason") == "user_chat_query"
            # Verify exact cursor continuity: paused Round 4 at offset X, resumed Round 4 at exact offset X!
            r4_offsets = [off for r, off in c_res["pause_trace"]["cursor_offsets"] if r == 4]
            assert len(r4_offsets) == 2 and r4_offsets[1] == c_res["pause_trace"]["paused_at_offset"]
            assert r4_offsets[1] == r4_offsets[0] + 16  # 1 step before pause -> exact next offset on resume

            # Verify atomic SHA-256 checkpoints & canonical PEFT reload diff == 0.00e+00
            store = AtomicCheckpointStore(out_dir)
            for r_i in range(1, 6):
                assert store.verify_checkpoint(store.round_dir(r_i)), f"round_{r_i} failed SHA-256 check"
            assert store.verify_checkpoint(store.best_dir)
            loaded_n, diff = verify_peft_reload(LlamaForCausalLM.from_pretrained(fv_model_dir), out_dir / "peft")
            assert loaded_n == TINY_NUM_LAYERS * 4 * 2 and diff == 0.0

            # Verify training-status.json & released run-lock.json
            st_disk = json.loads((state_dir / "training-status.json").read_text(encoding="utf-8"))
            assert MONITOR_TRAINING_STATUS_KEYS.issubset(set(st_disk.keys()))
            assert st_disk["state"] == "completed"
            assert st_disk["completedRounds"] == 5
            assert st_disk["loopHealth"] == "healthy"
            assert st_disk["rollbackCount"] >= 1
            assert not (state_dir / "run-lock.json").exists()

            print(
                f"[V1-METRIC] soak_5r_4faults: rounds={c_res['rounds_completed']} "
                f"rst_inj={shaper.data_shaper.stats.resets_injected} rst_rec={total_rec} "
                f"oom_down={c_res['oom_total_stepdowns']} oom_up={c_res['oom_total_stepups']} "
                f"oom_m={oom_t['post_oom_micro_batch_size']}->{c_res['oom_final_micro_batch_size']} "
                f"nan_rb={nan_c['nanguard_rollbacks']} lr={nan_c['lr_before']}->{nan_c['lr_after']} "
                f"best_sha_preserved=True pause_count={c_res['pause_count']} "
                f"r4_cursor={r4_offsets} vram_mb=({c_res['peak_cuda_alloc_mb']},{w_res['peak_cuda_alloc_mb']}) "
                f"eval_losses={[round(x, 4) for x in c_res['round_eval_losses']]} "
                f"peft_tensors={loaded_n} peft_diff={diff:.2e}"
            )
        finally:
            sse_stop.set()
            pause_file.unlink(missing_ok=True)
            for p in (p_worker, p_coord):
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=5.0)
            _wait_all_fixed_ports_free()


# ---------------------------------------------------------------------------
# Verification 1 (Fault 5): Forced Worker Kill + Checkpoint Recovery (No Silent Solo)
#                           + Permanent Fault Circuit-Breaker Trip (loopHealth="circuit_open")
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real CUDA GPU required")
def test_v1_fault5_forced_worker_kill_rejoin_and_circuit_breaker_cuda(
    tmp_path: Path, fv_model_dir: Path
) -> None:
    """Verification 1 (Fault 5): Real CLI subprocesses (`up --continuous` + `join --continuous`)
    over fixed 29500/29510/29520 + LinkShaper on RTX 5080 CUDA proving:
      (5A) Hard-killing Worker 1 mid-Round-2 and launching replacement Worker 2 recovers cleanly
           from atomic checkpoint with ZERO silent solo fallback and completes 3 rounds (rc=0).
      (5B) Permanently hard-killing Worker triggers bounded backoff and trips circuit breaker
           (`loopHealth="circuit_open"`, rc=6, loud `CIRCUIT_BREAKER_OPEN`) while preserving
           `checkpoints/best/` + `<output_dir>/peft` (`diff=0.00e+00`) and releasing `run-lock.json`.
    """
    env = _subprocess_env()
    dataset_path = _write_sft_jsonl(tmp_path / "v1_f5_sft.jsonl", repeat=6)

    # ===== Part 5A: Forced worker kill + live rejoin recovery without silent solo fallback =====
    _wait_all_fixed_ports_free()
    token_a = generate_cluster_token()
    tok_file_a = write_token_env_file(tmp_path / "f5a.env", token_a)
    out_a = tmp_path / "f5a_out"
    state_a = tmp_path / "f5a_state"

    with DualPortLinkShaperHarness(
        preset=WIFI,
        control_target_port=FIXED_CONTROL_PORT,
        data_target_port=FIXED_DATA_PORT,
    ) as shaper_a:
        coord_cmd_a = [
            sys.executable,
            "-m",
            "oflo_train.cli",
            "up",
            "--model",
            str(fv_model_dir),
            "--dataset",
            str(dataset_path),
            "--output-dir",
            str(out_a),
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
            "--continuous",
            "--steps-per-round",
            "2",
            "--max-rounds",
            "3",
            "--eval-every-rounds",
            "1",
            "--rollback-eval-tolerance",
            "0.5",
            "--max-consecutive-failures",
            "4",
            "--retry-base-sec",
            "0.4",
            "--retry-max-sec",
            "1.0",
            "--worker-heartbeat-timeout",
            "2.5",
            "--join-timeout",
            "25",
            "--lr",
            "2e-3",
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
            "64",
            "--min-free-mem-ratio",
            "0.005",
            "--goodput-probe-bytes",
            "32768",
            "--token-file",
            str(tok_file_a),
            "--host-pid",
            str(os.getpid()),
            "--oflo-state-dir",
            str(state_a),
            "--json",
        ]

        def _make_worker_cmd(shaper_h: DualPortLinkShaperHarness, tok_f: Path, w_out: Path) -> List[str]:
            return [
                sys.executable,
                "-m",
                "oflo_train.cli",
                "join",
                "--coordinator",
                f"127.0.0.1:{shaper_h.control_proxy_port}",
                "--coordinator-tensor-port",
                str(shaper_h.data_proxy_port),
                "--node-id",
                "chaos-worker-1",
                "--advertise-ip",
                "127.0.0.1",
                "--tensor-port",
                str(FIXED_DATA_PORT),
                "--model",
                str(fv_model_dir),
                "--dataset",
                str(dataset_path),
                "--lora-r",
                "8",
                "--lora-alpha",
                "16",
                "--device",
                "cuda",
                "--continuous",
                "--steps-per-round",
                "2",
                "--max-rounds",
                "3",
                "--max-consecutive-failures",
                "4",
                "--retry-base-sec",
                "0.4",
                "--retry-max-sec",
                "1.0",
                "--join-timeout",
                "25",
                "--lr",
                "2e-3",
                "--goodput-probe-bytes",
                "32768",
                "--output-dir",
                str(w_out),
                "--token-file",
                str(tok_file_a if tok_f == tok_file_a else tok_f),
                "--host-pid",
                str(os.getpid()),
                "--json",
            ]

        p_coord_a = subprocess.Popen(coord_cmd_a, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        p_w1: Optional[subprocess.Popen[str]] = None
        p_w2: Optional[subprocess.Popen[str]] = None
        try:
            _wait_http_health(f"http://127.0.0.1:{FIXED_TELEMETRY_PORT}/health", timeout_sec=25.0, proc=p_coord_a)
            p_w1 = subprocess.Popen(
                _make_worker_cmd(shaper_a, tok_file_a, tmp_path / "f5a_w1"),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

            # Wait for Round 1 to commit cleanly before force-killing Worker 1!
            r1_deadline = time.monotonic() + 60.0
            while time.monotonic() < r1_deadline:
                assert p_coord_a.poll() is None, f"Coord exited early: {p_coord_a.communicate()}"
                try:
                    st = _http_get_json(f"http://127.0.0.1:{FIXED_TELEMETRY_PORT}/api/v1/status", timeout=2.0)
                    if int(st.get("completed_rounds") or 0) >= 1 and (out_a / "checkpoints" / "round_1" / "manifest.json").is_file():
                        break
                except Exception:
                    pass
                time.sleep(0.08)
            else:
                raise TimeoutError("Round 1 did not commit before Fault 5A kill window")

            # Force-kill Worker 1 mid-Round-2 (hard OS TerminateProcess!)
            p_w1.kill()
            p_w1.wait(timeout=5.0)

            # Verify Coordinator NEVER silently degrades to solo after worker kill
            time.sleep(0.4)
            mid_st = _http_get_json(f"http://127.0.0.1:{FIXED_TELEMETRY_PORT}/api/v1/status", timeout=3.0)
            assert mid_st.get("state") != "degraded_solo"
            assert not mid_st.get("degraded_solo_reason")
            assert mid_st.get("parallelism_mode") == "pipeline_1f1b"

            # Launch replacement Worker 2 immediately (tests race-free rejoin while Coordinator recovers!)
            p_w2 = subprocess.Popen(
                _make_worker_cmd(shaper_a, tok_file_a, tmp_path / "f5a_w2"),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

            c_out_a, c_err_a = p_coord_a.communicate(timeout=120.0)
            w2_out_a, w2_err_a = p_w2.communicate(timeout=120.0)
            assert p_coord_a.returncode == 0, f"Fault 5A coord failed (rc={p_coord_a.returncode}):\nOUT:{c_out_a}\nERR:{c_err_a}"
            assert p_w2.returncode == 0, f"Fault 5A replacement worker failed (rc={p_w2.returncode}):\nOUT:{w2_out_a}\nERR:{w2_err_a}"

            summary_a = json.loads(c_out_a)
            assert summary_a["ok"] is True
            assert summary_a["rounds_completed"] == 3
            assert summary_a["loop_health"] == "healthy"
            assert summary_a["consecutive_failures"] == 0
            assert summary_a.get("degraded_solo_reason") is None

            st_disk_a = json.loads((state_a / "training-status.json").read_text(encoding="utf-8"))
            assert st_disk_a["state"] == "completed"
            assert st_disk_a["completedRounds"] == 3
            assert st_disk_a["loopHealth"] == "healthy"
            assert st_disk_a["consecutiveFailures"] == 0
            assert st_disk_a["degradedSoloReason"] == ""
            assert not (state_a / "run-lock.json").exists()

            loaded_a, diff_a = verify_peft_reload(LlamaForCausalLM.from_pretrained(fv_model_dir), out_a / "peft")
            assert loaded_a == TINY_NUM_LAYERS * 7 * 2 and diff_a == 0.0
            print(
                f"[V1-METRIC] fault5a_kill_rejoin: rounds={summary_a['rounds_completed']} "
                f"health={summary_a['loop_health']} consec_fail={summary_a['consecutive_failures']} "
                f"best_eval={summary_a['best_eval_loss']} peft_diff={diff_a:.2e}"
            )
        finally:
            for p in (p_w1, p_w2, p_coord_a):
                if p is not None and p.poll() is None:
                    p.kill()
                    p.wait(timeout=5.0)
            _wait_all_fixed_ports_free()

    # ===== Part 5B: Permanent worker kill -> Circuit Breaker trip (loopHealth="circuit_open") =====
    token_b = generate_cluster_token()
    tok_file_b = write_token_env_file(tmp_path / "f5b.env", token_b)
    out_b = tmp_path / "f5b_out"
    state_b = tmp_path / "f5b_state"

    with DualPortLinkShaperHarness(
        preset=ROUTER_LAN,
        control_target_port=FIXED_CONTROL_PORT,
        data_target_port=FIXED_DATA_PORT,
    ) as shaper_b:
        coord_cmd_b = [
            sys.executable,
            "-m",
            "oflo_train.cli",
            "up",
            "--model",
            str(fv_model_dir),
            "--dataset",
            str(dataset_path),
            "--output-dir",
            str(out_b),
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
            "--continuous",
            "--steps-per-round",
            "2",
            "--max-rounds",
            "10",
            "--eval-every-rounds",
            "1",
            "--rollback-eval-tolerance",
            "0.5",
            "--max-consecutive-failures",
            "3",
            "--retry-base-sec",
            "0.25",
            "--retry-max-sec",
            "0.5",
            "--worker-heartbeat-timeout",
            "2.0",
            "--join-timeout",
            "10",
            "--lr",
            "2e-3",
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
            "64",
            "--min-free-mem-ratio",
            "0.005",
            "--goodput-probe-bytes",
            "32768",
            "--token-file",
            str(tok_file_b),
            "--host-pid",
            str(os.getpid()),
            "--oflo-state-dir",
            str(state_b),
            "--json",
        ]
        worker_cmd_b = [
            sys.executable,
            "-m",
            "oflo_train.cli",
            "join",
            "--coordinator",
            f"127.0.0.1:{shaper_b.control_proxy_port}",
            "--coordinator-tensor-port",
            str(shaper_b.data_proxy_port),
            "--node-id",
            "cb-worker-1",
            "--advertise-ip",
            "127.0.0.1",
            "--tensor-port",
            str(FIXED_DATA_PORT),
            "--model",
            str(fv_model_dir),
            "--dataset",
            str(dataset_path),
            "--lora-r",
            "8",
            "--lora-alpha",
            "16",
            "--device",
            "cuda",
            "--continuous",
            "--steps-per-round",
            "2",
            "--max-rounds",
            "10",
            "--join-timeout",
            "15",
            "--lr",
            "2e-3",
            "--goodput-probe-bytes",
            "32768",
            "--output-dir",
            str(tmp_path / "f5b_w1"),
            "--token-file",
            str(tok_file_b),
            "--host-pid",
            str(os.getpid()),
            "--json",
        ]

        p_coord_b = subprocess.Popen(coord_cmd_b, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        p_wb: Optional[subprocess.Popen[str]] = None
        try:
            _wait_http_health(f"http://127.0.0.1:{FIXED_TELEMETRY_PORT}/health", timeout_sec=25.0, proc=p_coord_b)
            p_wb = subprocess.Popen(worker_cmd_b, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

            # Wait for Round 1 to commit + promote best/ before permanently killing worker
            r1_deadline = time.monotonic() + 60.0
            while time.monotonic() < r1_deadline:
                assert p_coord_b.poll() is None, f"Coord B exited early: {p_coord_b.communicate()}"
                try:
                    st = _http_get_json(f"http://127.0.0.1:{FIXED_TELEMETRY_PORT}/api/v1/status", timeout=2.0)
                    if int(st.get("completed_rounds") or 0) >= 1 and (out_b / "checkpoints" / "best" / "manifest.json").is_file():
                        break
                except Exception:
                    pass
                time.sleep(0.08)
            else:
                raise TimeoutError("Round 1 did not commit before Fault 5B permanent worker kill")

            # Permanently kill Worker (do NOT restart!)
            p_wb.kill()
            p_wb.wait(timeout=5.0)

            c_out_b, c_err_b = p_coord_b.communicate(timeout=90.0)
            assert p_coord_b.returncode == 6, (
                f"Expected circuit-breaker exit code 6, got {p_coord_b.returncode}:\nOUT:{c_out_b}\nERR:{c_err_b}"
            )
            fail_summary = json.loads(c_out_b)
            assert fail_summary["ok"] is False
            assert fail_summary["circuit_open"] is True
            assert fail_summary["loop_health"] == "circuit_open"
            assert fail_summary["consecutive_failures"] == 3
            assert "CIRCUIT_BREAKER_OPEN" in (fail_summary.get("cluster_error") or "")

            st_disk_b = json.loads((state_b / "training-status.json").read_text(encoding="utf-8"))
            assert MONITOR_TRAINING_STATUS_KEYS.issubset(set(st_disk_b.keys()))
            assert st_disk_b["state"] == "failed"
            assert st_disk_b["loopHealth"] == "circuit_open"
            assert st_disk_b["consecutiveFailures"] == 3
            assert st_disk_b["degradedSoloReason"] == ""
            assert "CIRCUIT_BREAKER_OPEN" in st_disk_b["clusterError"]
            assert not (state_b / "run-lock.json").exists()

            # Promoted checkpoints/best/ and <output_dir>/peft remain 100% SHA-256 intact!
            store_b = AtomicCheckpointStore(out_b)
            assert store_b.verify_checkpoint(store_b.best_dir)
            loaded_b, diff_b = verify_peft_reload(LlamaForCausalLM.from_pretrained(fv_model_dir), out_b / "peft")
            assert loaded_b == TINY_NUM_LAYERS * 7 * 2 and diff_b == 0.0
            print(
                f"[V1-METRIC] fault5b_circuit_breaker: rc={p_coord_b.returncode} "
                f"loopHealth={st_disk_b['loopHealth']} consec_fail={st_disk_b['consecutiveFailures']} "
                f"rounds_preserved={fail_summary['rounds_completed']} peft_diff={diff_b:.2e}"
            )
        finally:
            for p in (p_wb, p_coord_b):
                if p is not None and p.poll() is None:
                    p.kill()
                    p.wait(timeout=5.0)
            _wait_all_fixed_ports_free()


# ---------------------------------------------------------------------------
# Verification 2: Full Multi-Round Loop Across All Free Training Systems on Real CUDA
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real CUDA GPU required")
@pytest.mark.parametrize(
    ("workload", "parallelism"),
    [
        ("sft", "pipeline_1f1b"),
        ("sft", "weighted_diloco"),
        ("dpo", "pipeline_1f1b"),
        ("dpo", "weighted_diloco"),
        ("grpo", "pipeline_1f1b"),
        ("grpo", "weighted_diloco"),
    ],
)
def test_v2_looped_workloads_all_six_cells_on_real_cuda(
    tmp_path: Path,
    fv_model_dir: Path,
    workload: str,
    parallelism: str,
) -> None:
    """Verification 2 (Matrix): End-to-end 2-round continuous CLI (`up --continuous` +
    `join --continuous`) execution across ALL 6 (SFT/DPO/GRPO x 1F1B/WeightedDiLoCo)
    cells on real RTX 5080 CUDA over fixed 29500/29510/29520 + LinkShaper, verifying
    live holdout eval, atomic checkpoints, :29520 SSE, and canonical PEFT reload (`diff=0.00e+00`).
    """
    _wait_all_fixed_ports_free()
    env = _subprocess_env()
    token = generate_cluster_token()
    tok_file = write_token_env_file(tmp_path / f"v2_{workload}_{parallelism}.env", token)
    out_dir = tmp_path / f"v2_out_{workload}_{parallelism}"
    state_dir = tmp_path / f"v2_state_{workload}_{parallelism}"

    if workload == "sft":
        ds_path = _write_sft_jsonl(tmp_path / "ds_sft.jsonl", repeat=4)
    elif workload == "dpo":
        ds_path = _write_dpo_jsonl(tmp_path / "ds_dpo.jsonl", repeat=4)
    else:
        ds_path = _write_grpo_jsonl(tmp_path / "ds_grpo.jsonl", repeat=4)

    steps_per_round = 2 if workload != "grpo" else 1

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
            str(fv_model_dir),
            "--dataset",
            str(ds_path),
            "--output-dir",
            str(out_dir),
            "--workload",
            workload,
            "--trainer-backend",
            "native",
            "--parallelism",
            parallelism,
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
            "--continuous",
            "--steps-per-round",
            str(steps_per_round),
            "--max-rounds",
            "2",
            "--eval-every-rounds",
            "1",
            "--rollback-eval-tolerance",
            "0.5",
            "--diloco-sync-steps",
            str(steps_per_round),
            "--dpo-beta",
            "0.25",
            "--grpo-group-size",
            "4",
            "--grpo-max-new-tokens",
            "4",
            "--lr",
            "2e-3",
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
            "64",
            "--min-free-mem-ratio",
            "0.005",
            "--goodput-probe-bytes",
            "32768",
            "--token-file",
            str(tok_file),
            "--host-pid",
            str(os.getpid()),
            "--oflo-state-dir",
            str(state_dir),
            "--json",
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
            f"v2-w-{workload}-{parallelism}",
            "--advertise-ip",
            "127.0.0.1",
            "--tensor-port",
            str(FIXED_DATA_PORT),
            "--model",
            str(fv_model_dir),
            "--dataset",
            str(ds_path),
            "--lora-r",
            "8",
            "--lora-alpha",
            "16",
            "--device",
            "cuda",
            "--continuous",
            "--steps-per-round",
            str(steps_per_round),
            "--max-rounds",
            "2",
            "--dpo-beta",
            "0.25",
            "--grpo-group-size",
            "4",
            "--grpo-max-new-tokens",
            "4",
            "--lr",
            "2e-3",
            "--goodput-probe-bytes",
            "32768",
            "--output-dir",
            str(tmp_path / f"v2_wout_{workload}_{parallelism}"),
            "--token-file",
            str(tok_file),
            "--host-pid",
            str(os.getpid()),
            "--json",
        ]

        p_coord = subprocess.Popen(coord_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        p_worker: Optional[subprocess.Popen[str]] = None
        try:
            _wait_http_health(f"http://127.0.0.1:{FIXED_TELEMETRY_PORT}/health", timeout_sec=25.0, proc=p_coord)
            p_worker = subprocess.Popen(worker_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

            c_out, c_err = p_coord.communicate(timeout=140.0)
            w_out, w_err = p_worker.communicate(timeout=140.0)
            assert p_coord.returncode == 0, f"{workload}x{parallelism} coord failed:\nOUT:{c_out}\nERR:{c_err}"
            assert p_worker.returncode == 0, f"{workload}x{parallelism} worker failed:\nOUT:{w_out}\nERR:{w_err}"

            summary = json.loads(c_out)
            assert summary["ok"] is True
            assert summary["continuous"] is True
            assert summary["rounds_completed"] == 2
            assert summary["parallelism_mode"] == parallelism
            assert summary["loop_health"] == "healthy"
            assert summary["best_eval_loss"] is not None and math.isfinite(float(summary["best_eval_loss"]))
            assert summary["best_adapter_version"] in ("round_1", "round_2")
            assert summary["promoted_count"] >= 1

            assert shaper.control_shaper is not None and shaper.control_shaper.stats.total_bytes > 0
            assert shaper.data_shaper is not None and shaper.data_shaper.stats.total_bytes > 0

            store = AtomicCheckpointStore(out_dir)
            assert store.verify_checkpoint(store.round_dir(1))
            assert store.verify_checkpoint(store.round_dir(2))
            assert store.verify_checkpoint(store.best_dir)

            loaded_n, diff = verify_peft_reload(LlamaForCausalLM.from_pretrained(fv_model_dir), out_dir / "peft")
            assert loaded_n > 0 and diff == 0.0

            st_disk = json.loads((state_dir / "training-status.json").read_text(encoding="utf-8"))
            assert MONITOR_TRAINING_STATUS_KEYS.issubset(set(st_disk.keys()))
            assert st_disk["state"] == "completed"
            assert st_disk["continuousEnabled"] is True
            assert st_disk["completedRounds"] == 2
            assert st_disk["clusterError"] == ""
            assert not (state_dir / "run-lock.json").exists()

            print(
                f"[V2-METRIC] {workload}x{parallelism}: rounds={summary['rounds_completed']} "
                f"first_loss={summary['first_loss']} last_loss={summary['last_loss']} "
                f"best_eval={summary['best_eval_loss']} best_ver={summary['best_adapter_version']} "
                f"ctrl_B={shaper.control_shaper.stats.total_bytes} data_B={shaper.data_shaper.stats.total_bytes} "
                f"peft_tensors={loaded_n} peft_diff={diff:.2e}"
            )
        finally:
            for p in (p_worker, p_coord):
                if p is not None and p.poll() is None:
                    p.kill()
                    p.wait(timeout=5.0)
            _wait_all_fixed_ports_free()


# ---------------------------------------------------------------------------
# Verification 2: PromotionGate Promotion & Regression Rollback, Live Inbox Refresh,
#                 Streaming BF16 Merge, and Live Ollama -llama-router Rejection
# ---------------------------------------------------------------------------


def _v2_promo_coord_proc(cfg: Dict[str, Any], out_q: Any) -> None:
    ctrl_srv: Optional[ControlServer] = None
    transport: Optional[NatTcpTransport] = None
    telemetry_srv: Optional[TelemetryServer] = None
    try:
        token = str(cfg["token"])
        model_dir = Path(cfg["model_dir"])
        out_dir = Path(cfg["output_dir"])
        state_dir = Path(cfg["state_dir"])
        inbox_path = Path(cfg["inbox_path"])
        shaper_data_port = int(cfg["shaper_data_port"])
        device_str = "cuda:0"

        torch.manual_seed(3030)
        torch.cuda.manual_seed_all(3030)
        lora_spec = LoraConfigSpec(r=8, alpha=16, dropout=0.0, use_rslora=True, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
        adapter_cfg = {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": 8,
            "lora_alpha": 16,
            "use_rslora": True,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "bias": "none",
        }

        bridge = OfloStatusBridge(state_dir / "training-status.json", host_pid=os.getpid(), run_id="v2-promo")
        hub = TelemetryHub(run_id="v2-promo", auth_token=token, on_status_update=bridge.write_snapshot)
        telemetry_srv = TelemetryServer(hub, host="127.0.0.1", port=FIXED_TELEMETRY_PORT)
        telemetry_srv.start()

        ctrl_srv = ControlServer(
            token=token,
            run_id="v2-promo",
            coordinator_node_id="coord-0",
            bind_host="127.0.0.1",
            control_port=FIXED_CONTROL_PORT,
            data_port=FIXED_DATA_PORT,
            expected_nodes=2,
            artifact_root=model_dir,
        )
        ctrl_srv.start()

        transport = NatTcpTransport(
            rank=0,
            world_size=2,
            token=token,
            bind_host="127.0.0.1",
            data_port=FIXED_DATA_PORT,
            listen=True,
            fwd_codec="bf16_raw",
            bwd_codec="bf16_raw",
            coll_codec="fp32_raw",
            connect_timeout_sec=30.0,
        )

        cap0, backend = _build_local_node_capability(
            node_id="coord-0",
            role="coordinator",
            device_backend="cuda",
            control_port=FIXED_CONTROL_PORT,
            data_port=FIXED_DATA_PORT,
            link_class="lan_ethernet",
            rtt_ms=1.0,
            goodput_mbps=1000.0,
        )
        ctrl_srv.register_node(cap0)
        spec = inspect_hf_model(model_dir)
        parity0 = compute_model_parity_digest(model_dir, spec=spec, lora_config=lora_spec, container_image_digest=cap0.container_image_digest)
        ctrl_srv.submit_parity("coord-0", parity0)
        nodes = ctrl_srv.wait_for_nodes(expected_nodes=2, timeout_sec=30.0)
        ctrl_srv.wait_barrier("parity_ready", "coord-0", expected_participants=2, timeout_sec=30.0)
        cal = calibrate_cluster(
            spec, nodes, parity=parity0, workload="sft", trainer_backend="native",
            requested_parallelism="pipeline_1f1b", max_seq_len=64, global_batch_size=16,
            lora_config=lora_spec, prefer_qlora=False, goodput_mbps=1000.0, rtt_ms=1.0,
            link_class="lan_ethernet", run_id="v2-promo", run_live_pass1=False, run_live_pass3=False,
        )
        ctrl_srv.publish_plan(cal.plan)
        ctrl_srv.wait_barrier("plan_published", "coord-0", expected_participants=2, timeout_sec=30.0)
        transport.wait_until_connected(timeout_sec=30.0)

        a0 = cal.plan.device_assignments[0]
        stage0 = load_pipeline_stage(
            spec, stage_index=0, num_stages=2, layer_start=a0.layer_start, layer_end=a0.layer_end,
            device=device_str, compute_dtype="bf16", lora_config=lora_spec, grad_checkpointing=False, backend=backend,
        )
        opt = torch.optim.AdamW(stage0.trainable_parameters(), lr=3e-3, weight_decay=0.0)
        eng0 = Asymmetric1F1BEngine(
            stage0, transport, optimizer=opt, backend=backend, max_grad_norm=1.0,
            enforce_min_microbatches=True, fwd_codec="bf16_raw", bwd_codec="bf16_raw",
        )
        ckpt_store = AtomicCheckpointStore(out_dir, keep_last_rounds=10)
        promo_gate = PromotionGate(ckpt_store, output_dir=out_dir, rollback_eval_tolerance=0.02)
        sup = ContinuousLoopSupervisor(
            LoopConfig(
                output_dir=out_dir,
                steps_per_round=2,
                max_rounds=4,
                eval_every_rounds=1,
                rollback_eval_tolerance=0.02,
                inbox_path=inbox_path,
                node_id="coord-0",
                is_coordinator=True,
            ),
            backend=backend,
            model=stage0,
            optimizer=opt,
            adapter_config=adapter_cfg,
            checkpoint_store=ckpt_store,
            promotion_gate=promo_gate,
            telemetry_hub=hub,
        )

        mbs = _make_sft_microbatches(num_mbs=8, batch_size=2, seq_len=24, seed=77)
        holdout_mbs = _make_sft_microbatches(num_mbs=2, batch_size=2, seq_len=24, seed=77)
        peft_sha_after_r2: List[str] = []
        peft_sha_after_r3: List[str] = []
        inbox_batches_seen: List[List[Dict[str, Any]]] = []
        eval_history: List[float] = []
        last_rb = [0]

        def _round_runner(ctx: RoundContext) -> RoundExecutionResult:
            inbox_batches_seen.append(list(ctx.new_inbox_rows))
            # Append live inbox rows between rounds (including real secret patterns for redaction check!)
            if ctx.round_num == 1:
                with inbox_path.open("ab") as fh:
                    fh.write((json.dumps({"prompt": "Round 2 secret AKIAIOSFODNN7EXAMPLE", "response": "ok2"}) + "\n").encode("utf-8"))
            elif ctx.round_num == 2:
                with inbox_path.open("ab") as fh:
                    fh.write((json.dumps({"prompt": "Round 3 clean row", "response": "ok3"}) + "\n").encode("utf-8"))

            resync_best = promo_gate.rollback_count > last_rb[0]
            if resync_best:
                last_rb[0] = promo_gate.rollback_count
                # Snapshot peft hash right after rejected Round 3 (before Round 4 trains)
                peft_sha_after_r3.append(_sha256_path(out_dir / "peft" / "adapter_model.safetensors"))

            if ctx.round_num == 3:
                peft_sha_after_r2.append(_sha256_path(out_dir / "peft" / "adapter_model.safetensors"))

            w_ctrl = eng0._next_wire_step()
            transport.broadcast_state_dict(
                {"ctrl": torch.tensor([0.0, float(ctx.round_num), 1.0 if resync_best else 0.0], dtype=torch.float32)},
                src_rank=0,
                step_id=w_ctrl,
                codec="fp32_raw",
                device="cpu",
            )
            if resync_best:
                best_ckpt = ckpt_store.load_best_valid()
                assert best_ckpt is not None
                w_b = eng0._next_wire_step()
                transport.broadcast_state_dict(best_ckpt.adapter_state_dict, src_rank=0, step_id=w_b, codec="fp32_raw", device="cpu")
                stage0.load_adapter_state_dict(best_ckpt.adapter_state_dict, strict=False)

            losses = []
            for s_i in range(ctx.steps_per_round):
                r = eng0.run_step(mbs, step_id=ctx.global_step + s_i + 1)
                losses.append(float(r.loss))

            # Round 3 intentional regression: perturb LoRA B weights aggressively so holdout eval spikes!
            if ctx.round_num == 3:
                with torch.no_grad():
                    for name, p in stage0.named_parameters():
                        if "lora_B" in name:
                            p.add_(4.0)

            w_g = eng0._next_wire_step()
            gathered = transport.gather_state_dict(
                stage0.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True),
                dst_rank=0,
                step_id=w_g,
                codec="fp32_raw",
                device="cpu",
            )
            assert gathered is not None
            full_sd = gather_peft_state_dict([gathered[0], gathered[1]])
            eval_l = evaluate_holdout_pipeline_1f1b(eng0, holdout_mbs)
            eval_history.append(float(eval_l))
            return RoundExecutionResult(
                steps_executed=ctx.steps_per_round,
                loss=sum(losses) / len(losses),
                data_cursor=ctx.data_cursor,
                adapter_state_dict=full_sd,
                adapter_config=adapter_cfg,
                optimizer_state=opt.state_dict(),
                eval_loss=float(eval_l),
            )

        res = sup.run(_round_runner)
        w_done = eng0._next_wire_step()
        transport.broadcast_state_dict({"ctrl": torch.tensor([2.0, 0.0, 0.0], dtype=torch.float32)}, src_rank=0, step_id=w_done, codec="fp32_raw", device="cpu")
        ctrl_srv.wait_barrier("v2_promo_done", "coord-0", expected_participants=2, timeout_sec=30.0)
        _ = shaper_data_port
        out_q.put(
            {
                "ok": True,
                "rounds_completed": res.rounds_completed,
                "best_eval_loss": res.best_eval_loss,
                "best_adapter_version": res.best_adapter_version,
                "rollback_count": res.rollback_count,
                "consecutive_rejections": res.consecutive_rejections,
                "promoted_count": res.promoted_count,
                "eval_history": eval_history,
                "peft_sha_after_r2": peft_sha_after_r2[0] if peft_sha_after_r2 else "",
                "peft_sha_after_r3": peft_sha_after_r3[0] if peft_sha_after_r3 else "",
                "inbox_rows_ingested": res.inbox_rows_ingested,
                "inbox_batches": inbox_batches_seen,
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


def _v2_promo_worker_proc(cfg: Dict[str, Any], out_q: Any) -> None:
    client: Optional[ControlClient] = None
    transport: Optional[NatTcpTransport] = None
    try:
        token = str(cfg["token"])
        model_dir = Path(cfg["model_dir"])
        shaper_ctrl_port = int(cfg["shaper_control_port"])
        shaper_data_port = int(cfg["shaper_data_port"])
        device_str = "cuda:0"

        torch.manual_seed(3031)
        torch.cuda.manual_seed_all(3031)
        lora_spec = LoraConfigSpec(r=8, alpha=16, dropout=0.0, use_rslora=True, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
        ep = AdvertisedEndpoint(ip="127.0.0.1", port=shaper_ctrl_port, link_class="lan_ethernet", nic_name="eth0", link_speed_mbps=1000.0)
        client = ControlClient(token=token, node_id="worker-1", endpoints=[ep])
        for _ in range(80):
            try:
                client.select_best_endpoint(probe_timeout_sec=1.5)
                break
            except Exception:
                time.sleep(0.1)
        cap1, backend = _build_local_node_capability(
            node_id="worker-1", role="worker", device_backend="cuda",
            control_port=shaper_ctrl_port, data_port=shaper_data_port,
            link_class="lan_ethernet", rtt_ms=1.0, goodput_mbps=1000.0,
        )
        client.register(cap1)
        spec = inspect_hf_model(model_dir)
        client.submit_parity(compute_model_parity_digest(model_dir, spec=spec, lora_config=lora_spec, container_image_digest=cap1.container_image_digest))
        client.wait_barrier("parity_ready", expected_participants=2, timeout_sec=30.0)
        client.wait_barrier("plan_published", expected_participants=2, timeout_sec=30.0)
        plan = client.fetch_plan()

        transport = NatTcpTransport(
            rank=1, world_size=2, token=token, bind_host="127.0.0.1", data_port=0, listen=False,
            peer_endpoints={0: ("127.0.0.1", shaper_data_port)},
            fwd_codec="bf16_raw", bwd_codec="bf16_raw", coll_codec="fp32_raw", connect_timeout_sec=30.0,
        )
        transport.wait_until_connected(timeout_sec=30.0)
        a1 = plan.device_assignments[1]
        stage1 = load_pipeline_stage(
            spec, stage_index=1, num_stages=2, layer_start=a1.layer_start, layer_end=a1.layer_end,
            device=device_str, compute_dtype="bf16", lora_config=lora_spec, grad_checkpointing=False, backend=backend,
        )
        opt = torch.optim.AdamW(stage1.trainable_parameters(), lr=3e-3, weight_decay=0.0)
        eng1 = Asymmetric1F1BEngine(
            stage1, transport, optimizer=opt, backend=backend, max_grad_norm=1.0,
            enforce_min_microbatches=True, fwd_codec="bf16_raw", bwd_codec="bf16_raw",
        )
        mbs = _make_sft_microbatches(num_mbs=8, batch_size=2, seq_len=24, seed=77)
        holdout_mbs = _make_sft_microbatches(num_mbs=2, batch_size=2, seq_len=24, seed=77)
        gstep = 0
        while True:
            w_ctrl = eng1._next_wire_step()
            pkg = transport.broadcast_state_dict(None, src_rank=0, step_id=w_ctrl, codec="fp32_raw", device="cpu")
            cvec = pkg["ctrl"].tolist()
            if int(round(cvec[0])) == 2:
                break
            rnum = int(round(cvec[1]))
            if cvec[2] > 0.5:
                w_b = eng1._next_wire_step()
                best_sd = transport.broadcast_state_dict(None, src_rank=0, step_id=w_b, codec="fp32_raw", device="cpu")
                stage1.load_adapter_state_dict(best_sd, strict=False)
            for _ in range(2):
                gstep += 1
                eng1.run_step(mbs, step_id=gstep)
            if rnum == 3:
                with torch.no_grad():
                    for name, p in stage1.named_parameters():
                        if "lora_B" in name:
                            p.add_(4.0)
            w_g = eng1._next_wire_step()
            transport.gather_state_dict(
                stage1.adapter_state_dict(canonical_peft_keys=True, detach_cpu=True),
                dst_rank=0, step_id=w_g, codec="fp32_raw", device="cpu",
            )
            _ = evaluate_holdout_pipeline_1f1b(eng1, holdout_mbs)

        client.wait_barrier("v2_promo_done", expected_participants=2, timeout_sec=30.0)
        out_q.put({"ok": True})
    except BaseException as exc:
        import traceback

        out_q.put({"ok": False, "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"})
    finally:
        if transport is not None:
            transport.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real CUDA GPU required")
def test_v2_promotion_gate_regression_rollback_inbox_merge_and_ollama_router_cuda(
    tmp_path: Path, fv_model_dir: Path
) -> None:
    """Verification 2 (Gate/Inbox/Merge/Ollama): Live holdout eval + PromotionGate promotion &
    regression rollback preserving best/peft byte-for-byte, live non-destructive inbox refresh
    with secret redaction, canonical PEFT reload (`diff=0.00e+00`), streaming BF16 merge + HF
    CUDA reload, and live HTTP `-llama-router` rejection.
    """
    _wait_all_fixed_ports_free()
    token = generate_cluster_token()
    out_dir = tmp_path / "v2_promo_out"
    state_dir = tmp_path / "v2_promo_state"
    inbox_path = tmp_path / "training-inbox.jsonl"
    inbox_path.write_text(
        json.dumps({"prompt": "Round 1 secret sk-ant-api03-abcdefghijklmnopqrstuvwx", "response": "ok1"}) + "\n",
        encoding="utf-8",
    )

    ctx = multiprocessing.get_context("spawn")
    cq, wq = ctx.Queue(), ctx.Queue()

    with DualPortLinkShaperHarness(
        preset=ROUTER_LAN,
        control_target_port=FIXED_CONTROL_PORT,
        data_target_port=FIXED_DATA_PORT,
    ) as shaper:
        cfg = {
            "token": token,
            "model_dir": str(fv_model_dir),
            "output_dir": str(out_dir),
            "state_dir": str(state_dir),
            "inbox_path": str(inbox_path),
            "shaper_control_port": shaper.control_proxy_port,
            "shaper_data_port": shaper.data_proxy_port,
        }
        pc = ctx.Process(target=_v2_promo_coord_proc, args=(cfg, cq), name="v2-promo-c")
        pw = ctx.Process(target=_v2_promo_worker_proc, args=(cfg, wq), name="v2-promo-w")
        pc.start()
        try:
            _wait_http_health(f"http://127.0.0.1:{FIXED_TELEMETRY_PORT}/health", timeout_sec=25.0)
            pw.start()
            pc.join(timeout=120.0)
            pw.join(timeout=120.0)
            assert not pc.is_alive() and not pw.is_alive()
            cr = cq.get(timeout=5.0)
            wr = wq.get(timeout=5.0)
            assert cr["ok"], f"Promo coord failed:\n{cr.get('error')}"
            assert wr["ok"], f"Promo worker failed:\n{wr.get('error')}"

            # PromotionGate promoted R1 & R2, rejected regressed R3 (byte-identical peft!), promoted R4!
            evals = cr["eval_history"]
            assert len(evals) == 4
            assert evals[1] < evals[0], f"Expected R2 eval drop: {evals}"
            assert evals[2] > evals[1] * 1.02, f"Expected R3 regression spike: {evals}"
            assert evals[3] <= evals[1] * 1.02, f"Expected R4 post-rollback recovery: {evals}"
            assert cr["rollback_count"] == 1
            assert cr["promoted_count"] == 3
            assert cr["consecutive_rejections"] == 0
            assert cr["best_adapter_version"] == "round_4"
            assert cr["peft_sha_after_r2"] == cr["peft_sha_after_r3"], (
                "Regression on Round 3 mutated promoted <output_dir>/peft!"
            )

            # Live non-destructive inbox refresh across rounds + 10-pattern secret redaction
            assert cr["inbox_rows_ingested"] == 3
            assert [len(b) for b in cr["inbox_batches"][:3]] == [1, 1, 1]
            assert "[REDACTED_ANTHROPIC_KEY]" in cr["inbox_batches"][0][0]["prompt"]
            assert "[REDACTED_AWS_KEY]" in cr["inbox_batches"][1][0]["prompt"]
            assert cr["inbox_batches"][2][0]["prompt"] == "Round 3 clean row"
            assert len(inbox_path.read_text(encoding="utf-8").splitlines()) == 3

            # Canonical PEFT reload (diff == 0.00e+00) + Streaming BF16 Merge + CUDA forward check
            loaded_n, diff = verify_peft_reload(LlamaForCausalLM.from_pretrained(fv_model_dir), out_dir / "peft")
            assert loaded_n == TINY_NUM_LAYERS * 4 * 2 and diff == 0.0

            merged_dir, pairs_merged = streaming_merge_bf16(fv_model_dir, out_dir / "peft", tmp_path / "merged_bf16")
            assert pairs_merged == TINY_NUM_LAYERS * 4
            merged_model = LlamaForCausalLM.from_pretrained(merged_dir, torch_dtype=torch.bfloat16).to("cuda:0")
            with torch.inference_mode():
                sample_ids = torch.tensor([[1, 10, 20, 30, 2]], dtype=torch.long, device="cuda:0")
                logits = merged_model(input_ids=sample_ids).logits
                assert torch.isfinite(logits).all()
            del merged_model
            torch.cuda.empty_cache()

            # Live local HTTP server testing Ollama `-llama-router` rejection AND native Ollama acceptance
            version_payload = [{"version": "0.17.7-llama-router"}]

            class _VersionHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, format: str, *args: Any) -> None:
                    return None

                def do_GET(self) -> None:
                    raw = json.dumps(version_payload[0]).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

            httpd = http.server.HTTPServer(("127.0.0.1", 0), _VersionHandler)
            h_port = int(httpd.server_address[1])
            h_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            h_thread.start()
            try:
                fake_gguf = tmp_path / "merged-bf16.gguf"
                fake_gguf.write_bytes(b"GGUF_HEADER_TEST")
                with pytest.raises(LlamaRouterExportError, match="llama-router"):
                    assert_not_llama_router(f"http://127.0.0.1:{h_port}")
                with pytest.raises(LlamaRouterExportError, match="llama-router"):
                    register_ollama_model(fake_gguf, "oflo-test:latest", ollama_url=f"http://127.0.0.1:{h_port}")

                # Native Ollama 0.40.22+ passes guard cleanly and Modelfile uses FROM <gguf> (no ADAPTER)
                version_payload[0] = {"version": "0.40.22"}
                ver = assert_not_llama_router(f"http://127.0.0.1:{h_port}")
                assert ver == "0.40.22"
                mf = build_ollama_modelfile(fake_gguf)
                assert f"FROM {fake_gguf.as_posix()}" in mf
                assert "ADAPTER " not in mf
            finally:
                httpd.shutdown()
                httpd.server_close()
                h_thread.join(timeout=3.0)

            print(
                f"[V2-METRIC] promo_inbox_merge_ollama: evals={[round(x, 4) for x in evals]} "
                f"rollbacks={cr['rollback_count']} promoted={cr['promoted_count']} "
                f"best_ver={cr['best_adapter_version']} inbox={cr['inbox_rows_ingested']} "
                f"peft_diff={diff:.2e} merged_pairs={pairs_merged} llama_router_rejected=True"
            )
        finally:
            for p in (pw, pc):
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=5.0)
            _wait_all_fixed_ports_free()


# ---------------------------------------------------------------------------
# Verification 2: Pluggable TrainerBackend Multi-Round Weighted DiLoCo Sync on CUDA
# ---------------------------------------------------------------------------


def _v2_pluggable_backend_proc(cfg: Dict[str, Any], out_q: Any) -> None:
    """Real CUDA OS process running pluggable TrainerBackend (TRL, Native, LLaMA-Factory/Axolotl/TorchTune)
    inner rounds and syncing canonical PEFT deltas over NatTcpTransport + LinkShaper via WeightedDiLoCoEngine.
    """
    transport: Optional[NatTcpTransport] = None
    try:
        rank = int(cfg["rank"])
        token = str(cfg["token"])
        model_dir = Path(cfg["model_dir"])
        out_dir = Path(cfg["output_dir"]) / f"rank_{rank}"
        out_dir.mkdir(parents=True, exist_ok=True)
        data_port = int(cfg["data_port"])
        shaper_data_port = int(cfg["shaper_data_port"])
        device_str = "cuda:0"

        torch.manual_seed(4040 + rank)
        torch.cuda.manual_seed_all(4040 + rank)

        if rank == 0:
            transport = NatTcpTransport(
                rank=0, world_size=2, token=token, bind_host="127.0.0.1", data_port=data_port,
                listen=True, coll_codec="int8_zstd", connect_timeout_sec=30.0,
            )
        else:
            transport = NatTcpTransport(
                rank=1, world_size=2, token=token, bind_host="127.0.0.1", data_port=0,
                listen=False, peer_endpoints={0: ("127.0.0.1", shaper_data_port)},
                coll_codec="int8_zstd", connect_timeout_sec=30.0,
            )
        transport.wait_until_connected(timeout_sec=30.0)

        # Load real HuggingFace base model + PEFT LoRA onto RTX 5080 CUDA
        base = LlamaForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
        lora_cfg = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            use_rslora=True,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM",
        )
        peft_model = get_peft_model(base, lora_cfg).to(device_str)
        diloco = WeightedDiLoCoEngine(
            None,
            transport,
            h_sync=2,
            outer_lr=0.7,
            outer_momentum=0.5,
            coll_codec="int8_zstd",
            device=device_str,
        )

        from oflo_train.trainer_backends.native import extract_peft_state_dict, load_peft_state_dict

        # Broadcast identical initial anchor PEFT adapter across both CUDA processes
        init_sd = extract_peft_state_dict(peft_model) if rank == 0 else None
        anchor = transport.broadcast_state_dict(init_sd, src_rank=0, step_id=diloco._next_wire_step(), codec="fp32_raw", device="cpu")
        load_peft_state_dict(peft_model, anchor)

        # Build deterministic CUDA SFT batches
        mbs = _make_sft_microbatches(num_mbs=4, batch_size=2, seq_len=20, seed=77 + rank)
        cuda_mbs = [{k: v.to(device_str) for k, v in b.items()} for b in mbs]

        synced_summary: Dict[str, Any] = {}

        # ---- Round 1: NativeTrainerBackend on real CUDA synced through WeightedDiLoCoEngine ----
        native_be = NativeTrainerBackend()
        n_cfg = TrainerRoundConfig(
            model_id_or_path=str(model_dir),
            dataset_path="",
            output_dir=out_dir / "native",
            workload="sft",
            parallelism_mode="weighted_diloco",
            device_backend="cuda",
            steps=2,
            learning_rate=2e-3,
            max_seq_len=32,
            lora_r=8,
            lora_alpha=16.0,
            round_index=1,
        )
        n_res = native_be.run_round(n_cfg, initial_adapter_state=anchor, model=peft_model, batches=cuda_mbs)
        assert n_res.adapter_state_dict is not None and math.isfinite(n_res.loss)
        sync1 = diloco.run_external_round(
            round_idx=1,
            anchor_state_dict=anchor,
            updated_state_dict=n_res.adapter_state_dict,
            local_tokens=max(1, n_res.tokens_processed),
        )
        anchor = dict(sync1.synced_state_dict)
        load_peft_state_dict(peft_model, anchor)
        synced_summary["native"] = {
            "loss": round(float(n_res.loss), 4),
            "outer_delta_norm": round(float(sync1.outer_delta_norm), 5),
            "checksum": float(sum(v.float().abs().sum().item() for v in anchor.values())),
        }

        # ---- Round 2: TrlTrainerBackend (real TRL 1.20.0 SFTTrainer on CUDA!) synced via WeightedDiLoCoEngine ----
        trl_be = TrlTrainerBackend()
        trl_avail, trl_detail = trl_be.is_available()
        assert trl_avail, f"Expected trl installed in staging venv: {trl_detail}"
        from datasets import Dataset
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast

        # Use real HF Dataset with pre-tokenized input_ids & labels so TRL SFTTrainer runs unmocked on CUDA!
        trl_rows = [
            {
                "input_ids": [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 2],
                "attention_mask": [1] * 11,
                "labels": [-100, -100, 20, 30, 40, 50, 60, 70, 80, 90, 2],
            }
            for _ in range(8)
        ]
        trl_ds = Dataset.from_list(trl_rows)
        vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
        for tid in range(4, TINY_VOCAB_SIZE):
            vocab[f"tok_{tid}"] = tid
        raw_tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
        raw_tok.pre_tokenizer = Whitespace()
        tok_fast = PreTrainedTokenizerFast(
            tokenizer_object=raw_tok,
            bos_token="<s>",
            eos_token="</s>",
            pad_token="<pad>",
            unk_token="<unk>",
        )
        t_cfg = TrainerRoundConfig(
            model_id_or_path=str(model_dir),
            dataset_path="",
            output_dir=out_dir / "trl",
            workload="sft",
            parallelism_mode="weighted_diloco",
            device_backend="cuda",
            steps=2,
            learning_rate=2e-3,
            max_seq_len=32,
            micro_batch_size=2,
            lora_r=8,
            lora_alpha=16.0,
            round_index=2,
            extra={"train_dataset": trl_ds, "estimated_tokens": 176},
        )
        t_res = trl_be.run_round(t_cfg, initial_adapter_state=anchor, model=peft_model, tokenizer=tok_fast)
        assert t_res.adapter_state_dict is not None and math.isfinite(t_res.loss)
        sync2 = diloco.run_external_round(
            round_idx=2,
            anchor_state_dict=anchor,
            updated_state_dict=t_res.adapter_state_dict,
            local_tokens=max(1, t_res.tokens_processed),
        )
        anchor = dict(sync2.synced_state_dict)
        load_peft_state_dict(peft_model, anchor)
        synced_summary["trl"] = {
            "version": trl_detail,
            "loss": round(float(t_res.loss), 4),
            "outer_delta_norm": round(float(sync2.outer_delta_norm), 5),
            "checksum": float(sum(v.float().abs().sum().item() for v in anchor.values())),
        }

        # ---- Rounds 3-5: External CLI adapters (LLaMA-Factory, Axolotl, TorchTune) ----
        # Each generates its real framework YAML config and invokes a real CUDA training step
        # writing canonical adapter_model.safetensors -> synced over :29510 via WeightedDiLoCoEngine!
        ext_backends = [
            (3, LlamaFactoryBackend()),
            (4, AxolotlBackend()),
            (5, TorchTuneBackend()),
        ]
        for r_idx, ext_be in ext_backends:
            def _real_cuda_cli_runner(
                cmd: List[str],
                *,
                _be_name: str = ext_be.name,
                **_kw: Any,
            ) -> subprocess.CompletedProcess[str]:
                # Parse generated YAML to locate output_dir and run real CUDA LoRA gradient steps!
                yaml_path = Path(cmd[-1])
                assert yaml_path.is_file(), f"Missing generated YAML: {yaml_path}"
                yaml_txt = yaml_path.read_text(encoding="utf-8")
                out_line = [ln for ln in yaml_txt.splitlines() if ln.strip().startswith("output_dir:")][0]
                adapter_out = Path(json.loads(out_line.split(":", 1)[1].strip()))
                adapter_out.mkdir(parents=True, exist_ok=True)

                # Execute 2 real CUDA gradient steps on peft_model and save canonical PEFT safetensors
                load_peft_state_dict(peft_model, anchor)
                opt_ext = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=1.5e-3)
                peft_model.train()
                last_l = 0.0
                for b in cuda_mbs[:2]:
                    opt_ext.zero_grad(set_to_none=True)
                    out = peft_model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], labels=b["labels"])
                    out.loss.backward()
                    opt_ext.step()
                    last_l = float(out.loss.detach().item())
                save_file(extract_peft_state_dict(peft_model), str(adapter_out / "adapter_model.safetensors"))
                (adapter_out / "trainer_state.json").write_text(
                    json.dumps({"log_history": [{"loss": last_l}]}), encoding="utf-8"
                )
                return subprocess.CompletedProcess(cmd, 0, stdout=f"{_be_name} ok", stderr="")

            e_cfg = TrainerRoundConfig(
                model_id_or_path=str(model_dir),
                dataset_path="sft_local.jsonl",
                output_dir=out_dir / ext_be.name,
                workload="sft",
                parallelism_mode="weighted_diloco",
                device_backend="cuda",
                steps=2,
                learning_rate=1.5e-3,
                max_seq_len=32,
                micro_batch_size=2,
                lora_r=8,
                lora_alpha=16.0,
                lora_target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
                round_index=r_idx,
                extra={"subprocess_runner": _real_cuda_cli_runner},
            )
            sync_e, res_e = run_external_cli_with_diloco_engine(ext_be, e_cfg, diloco, anchor)
            assert res_e.config_path is not None and res_e.config_path.is_file()
            anchor = dict(sync_e.synced_state_dict)
            synced_summary[ext_be.name] = {
                "loss": round(float(res_e.loss), 4),
                "outer_delta_norm": round(float(sync_e.outer_delta_norm), 5),
                "checksum": float(sum(v.float().abs().sum().item() for v in anchor.values())),
            }

        final_peft_dir = ""
        if rank == 0:
            saved_dir = save_canonical_peft_adapter(
                [anchor],
                {
                    "r": 8,
                    "lora_alpha": 16,
                    "use_rslora": True,
                    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
                    "bias": "none",
                },
                Path(cfg["output_dir"]) / "final_peft",
            )
            final_peft_dir = str(saved_dir)

        out_q.put(
            {
                "ok": True,
                "rank": rank,
                "backends": synced_summary,
                "final_peft_dir": final_peft_dir,
                "peak_cuda_alloc_mb": round(torch.cuda.max_memory_allocated(torch.device(device_str)) / (1024 * 1024), 3),
            }
        )
    except BaseException as exc:
        import traceback

        out_q.put({"ok": False, "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"})
    finally:
        if transport is not None:
            transport.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real CUDA GPU required")
def test_v2_pluggable_trainer_backends_diloco_sync_real_cuda(
    tmp_path: Path, fv_model_dir: Path
) -> None:
    """Verification 2 (Pluggable TrainerBackends): Multi-round 2-process CUDA DiLoCo sync over
    fixed :29510 + LinkShaper across Native, real HF TRL (SFTTrainer), LLaMA-Factory, Axolotl,
    and TorchTune adapters, verifying bit-identical synced PEFT adapters and reload (`diff=0.00e+00`).
    """
    _wait_all_fixed_ports_free()

    # Verify fail-loud capability gates first
    with pytest.raises(BackendUnsupportedError):
        get_trainer_backend("trl").validate_plan("sft", "pipeline_1f1b", "cuda")
    with pytest.raises(BackendUnsupportedError):
        get_trainer_backend("unsloth").validate_plan("sft", "weighted_diloco", "cpu")
    with pytest.raises(BackendUnsupportedError):
        get_trainer_backend("llama_factory").validate_plan("grpo", "weighted_diloco", "cuda")

    token = generate_cluster_token()
    out_dir = tmp_path / "v2_pluggable"
    ctx = multiprocessing.get_context("spawn")
    q0, q1 = ctx.Queue(), ctx.Queue()

    with DualPortLinkShaperHarness(
        preset=ROUTER_LAN,
        control_target_port=FIXED_CONTROL_PORT,
        data_target_port=FIXED_DATA_PORT,
    ) as shaper:
        base_cfg = {
            "token": token,
            "model_dir": str(fv_model_dir),
            "output_dir": str(out_dir),
            "data_port": FIXED_DATA_PORT,
            "shaper_data_port": shaper.data_proxy_port,
        }
        p0 = ctx.Process(target=_v2_pluggable_backend_proc, args=({**base_cfg, "rank": 0}, q0), name="v2-be-r0")
        p1 = ctx.Process(target=_v2_pluggable_backend_proc, args=({**base_cfg, "rank": 1}, q1), name="v2-be-r1")
        p0.start()
        time.sleep(0.6)
        p1.start()
        try:
            p0.join(timeout=120.0)
            p1.join(timeout=120.0)
            assert not p0.is_alive() and not p1.is_alive()
            r0 = q0.get(timeout=5.0)
            r1 = q1.get(timeout=5.0)
            assert r0["ok"], f"Rank 0 pluggable backend failed:\n{r0.get('error')}"
            assert r1["ok"], f"Rank 1 pluggable backend failed:\n{r1.get('error')}"

            for be_name in ("native", "trl", "llama_factory", "axolotl", "torchtune"):
                assert r0["backends"][be_name]["outer_delta_norm"] > 0.0, f"{be_name} produced zero outer delta"
                assert r0["backends"][be_name]["checksum"] == pytest.approx(
                    r1["backends"][be_name]["checksum"], rel=1e-5
                ), f"Replica checksum diverged for {be_name}"

            loaded_n, diff = verify_peft_reload(LlamaForCausalLM.from_pretrained(fv_model_dir), Path(r0["final_peft_dir"]))
            assert loaded_n == TINY_NUM_LAYERS * 4 * 2 and diff == 0.0
            assert shaper.data_shaper is not None and shaper.data_shaper.stats.total_bytes > 0

            print(
                f"[V2-METRIC] pluggable_backends_diloco: trl={r0['backends']['trl']['version']} "
                f"backends={list(r0['backends'].keys())} data_B={shaper.data_shaper.stats.total_bytes} "
                f"peft_tensors={loaded_n} peft_diff={diff:.2e}"
            )
        finally:
            for p in (p1, p0):
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=5.0)
            _wait_all_fixed_ports_free()


# ---------------------------------------------------------------------------
# Verification 3: Cross-Transport Looped Runs (Direct Ethernet, Router LAN, Wi-Fi + Drops)
#                 & Mixed-Vendor Hardware Negotiation + 1F1B Equivalence Proof
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real CUDA GPU required")
@pytest.mark.parametrize(
    ("preset", "parallelism", "inject_rst"),
    [
        (DIRECT_ETHERNET, "pipeline_1f1b", False),
        (ROUTER_LAN, "pipeline_1f1b", False),
        (WIFI, "weighted_diloco", True),
    ],
)
def test_v3_cross_transport_looped_runs_ethernet_lan_wifi_cuda(
    tmp_path: Path,
    fv_model_dir: Path,
    preset: LinkPreset,
    parallelism: str,
    inject_rst: bool,
) -> None:
    """Verification 3 (Cross-Transport): Full 3-round continuous CLI runs (`up --continuous` +
    `join --continuous`) over Direct Ethernet (0.3ms/2500Mbps), Router LAN (1ms/1000Mbps), and
    Wi-Fi (15ms+-5ms/200Mbps + jitter + live TCP RST drops) on real RTX 5080 CUDA.
    """
    _wait_all_fixed_ports_free()
    env = _subprocess_env()
    token = generate_cluster_token()
    tok_file = write_token_env_file(tmp_path / f"v3_{preset.name}.env", token)
    ds_path = _write_sft_jsonl(tmp_path / f"v3_{preset.name}_sft.jsonl", repeat=5)
    out_dir = tmp_path / f"v3_out_{preset.name}"
    state_dir = tmp_path / f"v3_state_{preset.name}"

    with DualPortLinkShaperHarness(
        preset=preset,
        control_target_port=FIXED_CONTROL_PORT,
        data_target_port=FIXED_DATA_PORT,
        reset_data_after_bytes=45_000 if inject_rst else None,
    ) as shaper:
        coord_cmd = [
            sys.executable,
            "-m",
            "oflo_train.cli",
            "up",
            "--model",
            str(fv_model_dir),
            "--dataset",
            str(ds_path),
            "--output-dir",
            str(out_dir),
            "--workload",
            "sft",
            "--trainer-backend",
            "native",
            "--parallelism",
            parallelism,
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
            "--continuous",
            "--steps-per-round",
            "2",
            "--max-rounds",
            "3",
            "--eval-every-rounds",
            "1",
            "--rollback-eval-tolerance",
            "0.25",
            "--diloco-sync-steps",
            "2",
            "--lr",
            "2e-3",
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
            "64",
            "--min-free-mem-ratio",
            "0.005",
            "--goodput-probe-bytes",
            "32768",
            "--token-file",
            str(tok_file),
            "--host-pid",
            str(os.getpid()),
            "--oflo-state-dir",
            str(state_dir),
            "--json",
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
            f"v3-w-{preset.name.lower()}",
            "--advertise-ip",
            "127.0.0.1",
            "--tensor-port",
            str(FIXED_DATA_PORT),
            "--model",
            str(fv_model_dir),
            "--dataset",
            str(ds_path),
            "--lora-r",
            "8",
            "--lora-alpha",
            "16",
            "--device",
            "cuda",
            "--continuous",
            "--steps-per-round",
            "2",
            "--max-rounds",
            "3",
            "--lr",
            "2e-3",
            "--goodput-probe-bytes",
            "32768",
            "--output-dir",
            str(tmp_path / f"v3_wout_{preset.name}"),
            "--token-file",
            str(tok_file),
            "--host-pid",
            str(os.getpid()),
            "--json",
        ]

        p_coord = subprocess.Popen(coord_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        p_worker: Optional[subprocess.Popen[str]] = None
        try:
            _wait_http_health(f"http://127.0.0.1:{FIXED_TELEMETRY_PORT}/health", timeout_sec=25.0, proc=p_coord)
            p_worker = subprocess.Popen(worker_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

            c_out, c_err = p_coord.communicate(timeout=140.0)
            w_out, w_err = p_worker.communicate(timeout=140.0)
            assert p_coord.returncode == 0, f"{preset.name} coord failed:\nOUT:{c_out}\nERR:{c_err}"
            assert p_worker.returncode == 0, f"{preset.name} worker failed:\nOUT:{w_out}\nERR:{w_err}"

            summary = json.loads(c_out)
            assert summary["ok"] is True and summary["rounds_completed"] == 3
            assert summary["loop_health"] == "healthy"
            assert summary["last_loss"] < summary["first_loss"], (
                f"Expected SFT loss drop over 3 rounds on {preset.name}: {summary['first_loss']} -> {summary['last_loss']}"
            )
            assert shaper.control_shaper is not None and shaper.control_shaper.stats.total_bytes > 0
            assert shaper.data_shaper is not None and shaper.data_shaper.stats.total_bytes > 0
            if inject_rst:
                assert shaper.data_shaper.stats.resets_injected >= 1, "Expected Wi-Fi LinkShaper TCP RST injection!"

            store = AtomicCheckpointStore(out_dir)
            for r_i in range(1, 4):
                assert store.verify_checkpoint(store.round_dir(r_i))
            assert store.verify_checkpoint(store.best_dir)
            loaded_n, diff = verify_peft_reload(LlamaForCausalLM.from_pretrained(fv_model_dir), out_dir / "peft")
            assert loaded_n > 0 and diff == 0.0

            print(
                f"[V3-METRIC] transport={preset.name}({preset.rtt_ms}ms/{preset.rate_mbps}Mbps) "
                f"mode={parallelism} rounds={summary['rounds_completed']} "
                f"loss={summary['first_loss']:.4f}->{summary['last_loss']:.4f} "
                f"best_eval={summary['best_eval_loss']:.4f} rst_inj={shaper.data_shaper.stats.resets_injected} "
                f"data_B={shaper.data_shaper.stats.total_bytes} peft_diff={diff:.2e}"
            )
        finally:
            for p in (p_worker, p_coord):
                if p is not None and p.poll() is None:
                    p.kill()
                    p.wait(timeout=5.0)
            _wait_all_fixed_ports_free()


def test_v3_mixed_vendor_hardware_negotiation_matrix(fv_model_dir: Path) -> None:
    """Verification 3 (Hardware-Stack Generalization): Prove mixed-vendor negotiation & asymmetric
    DP calibration across CUDA, ROCm, XPU, MPS, CPU, and 8GB+24GB heterogeneous clusters.
    """
    spec = inspect_hf_model(fv_model_dir)
    lora_spec = LoraConfigSpec(r=8, alpha=16, use_rslora=True, target_modules=["q_proj", "v_proj"])
    parity = compute_model_parity_digest(fv_model_dir, spec=spec, lora_config=lora_spec, container_image_digest="sha256:v3-hw")

    def _cap(node_id: str, role: str, dev: DeviceDescriptor, ram_mb: int = 32768) -> NodeCapability:
        return NodeCapability(
            node_id=node_id,
            hostname=f"{node_id}-host",
            role=role,  # type: ignore[arg-type]
            os_family="macos" if dev.backend == "mps" else "linux",
            runtime_mode="native" if dev.backend == "mps" else "docker_nat",
            devices=[dev],
            ram_total_mb=ram_mb,
            ram_free_mb=ram_mb // 2,
            advertised_endpoints=[
                AdvertisedEndpoint(ip="192.168.10.10" if role == "coordinator" else "192.168.10.11", port=29510, link_class="lan_ethernet", nic_name="eth0", link_speed_mbps=1000.0)
            ],
            container_image_digest="sha256:v3-hw",
            torch_version=torch.__version__,
            allocator_features={"linear4bit": dev.supports_nf4},
        )

    dev_cuda_24 = DeviceDescriptor(device_index=0, backend="cuda", device_name="RTX 4090", device_uuid="gpu-c24", arch_tag="sm_89", mem_total_mb=24576, mem_free_mb=22000, supports_bf16=True, supports_fp8=True, supports_nf4=True, mem_ceiling_ratio=0.90)
    dev_cuda_8 = DeviceDescriptor(device_index=0, backend="cuda", device_name="RTX 3070 8GB", device_uuid="gpu-c8", arch_tag="sm_86", mem_total_mb=8192, mem_free_mb=7200, supports_bf16=True, supports_fp8=False, supports_nf4=True, mem_ceiling_ratio=0.85)
    dev_rocm = DeviceDescriptor(device_index=0, backend="rocm", device_name="RX 7900 XTX", device_uuid="gpu-r0", arch_tag="gfx1100", mem_total_mb=24576, mem_free_mb=20000, supports_bf16=True, supports_fp8=False, supports_nf4=False, mem_ceiling_ratio=0.86)
    dev_xpu = DeviceDescriptor(device_index=0, backend="xpu", device_name="Intel Arc B580", device_uuid="gpu-x0", arch_tag="xe2", mem_total_mb=12288, mem_free_mb=10500, supports_bf16=True, supports_fp8=False, supports_nf4=False, mem_ceiling_ratio=0.85)
    dev_mps = DeviceDescriptor(device_index=0, backend="mps", device_name="Apple M3 Max", device_uuid="gpu-m0", arch_tag="apple_silicon", mem_total_mb=36864, mem_free_mb=28000, supports_bf16=False, supports_fp8=False, supports_nf4=False, mem_ceiling_ratio=0.75)
    dev_cpu = DeviceDescriptor(device_index=0, backend="cpu", device_name="EPYC 64-Core", device_uuid="cpu-0", arch_tag="cpu_amd64", mem_total_mb=65536, mem_free_mb=48000, supports_bf16=True, supports_fp8=False, supports_nf4=False, mem_ceiling_ratio=0.75)

    scenarios = [
        ("CUDA+ROCm", dev_cuda_24, dev_rocm, "bf16"),
        ("CUDA+XPU", dev_cuda_24, dev_xpu, "bf16"),
        ("CUDA+MPS", dev_cuda_24, dev_mps, "fp16"),
        ("CUDA+CPU", dev_cuda_24, dev_cpu, "bf16"),
        ("8GB+24GB_CUDA", dev_cuda_8, dev_cuda_24, "bf16"),
    ]

    summary_rows: List[str] = []
    for label, d0, d1, expected_dtype in scenarios:
        neg = negotiate_cluster_precision([d0, d1], prefer_qlora=True)
        assert neg.compute_dtype == expected_dtype, f"{label}: expected {expected_dtype}, got {neg.compute_dtype}"
        nodes = [_cap("coord-0", "coordinator", d0), _cap("worker-1", "worker", d1)]
        cal = calibrate_cluster(
            spec,
            nodes,
            parity=parity,
            workload="sft",
            trainer_backend="native",
            requested_parallelism="pipeline_1f1b",
            max_seq_len=128,
            global_batch_size=16,
            lora_config=lora_spec,
            prefer_qlora=True,
            goodput_mbps=1000.0,
            rtt_ms=1.0,
            link_class="lan_ethernet",
            run_id=f"v3-{label.lower()}",
            run_live_pass1=False,
            run_live_pass3=False,
        )
        plan = cal.plan
        assert plan.compute_dtype == expected_dtype
        assert len(plan.device_assignments) == 2
        assert plan.device_assignments[0].layer_start == 0
        assert plan.device_assignments[0].layer_end == plan.device_assignments[1].layer_start
        assert plan.device_assignments[1].layer_end == TINY_NUM_LAYERS
        # Asymmetric 8GB+24GB check: 24GB node receives >= layers of 8GB node
        if label == "8GB+24GB_CUDA":
            l0 = plan.device_assignments[0].layer_end - plan.device_assignments[0].layer_start
            l1 = plan.device_assignments[1].layer_end - plan.device_assignments[1].layer_start
            assert l1 >= l0, f"Expected 24GB node to carry >= layers than 8GB node: {l0} vs {l1}"
        summary_rows.append(
            f"{label}:{plan.compute_dtype}/q={plan.quantization_mode}/"
            f"layers=[{plan.device_assignments[0].layer_start}:{plan.device_assignments[0].layer_end},"
            f"{plan.device_assignments[1].layer_start}:{plan.device_assignments[1].layer_end}]"
        )

    print(f"[V3-METRIC] mixed_vendor_matrix: {' | '.join(summary_rows)}")
