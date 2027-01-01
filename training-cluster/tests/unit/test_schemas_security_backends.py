"""Unit tests for schemas, security primitives, DeviceBackends, and cross-vendor precision negotiation."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from pydantic import ValidationError

from oflo_train.backends import (
    APPLE_MPS_DEFAULT_CEILING,
    BlockingProcess,
    CpuBackend,
    CudaBackend,
    MpsBackend,
    compute_cuda_arch_flags,
    detect_all_local_devices,
    detect_best_backend,
    negotiate_cluster_precision,
    negotiate_pair_codecs,
)
from oflo_train.schemas import (
    AdvertisedEndpoint,
    ClusterPlan,
    DeviceDescriptor,
    DeviceTelemetry,
    DiagnosticError,
    InvalidStateTransitionError,
    LoraConfigSpec,
    ModelParityDigest,
    NodeAssignment,
    NodeCapability,
    NodeTelemetry,
    RunStateMachine,
    TelemetrySnapshot,
    TransportConfig,
)
from oflo_train.security import (
    HANDSHAKE_SIZE,
    ROLE_CLIENT,
    ROLE_SERVER,
    HandshakeAuthError,
    InvalidEndpointError,
    SecurityError,
    build_tcp_handshake,
    classify_link_class,
    generate_cluster_token,
    is_container_bridge_ip,
    is_private_lan_ip,
    load_cluster_token,
    sign_http_request,
    validate_private_lan_ip,
    verify_bearer_token,
    verify_http_request,
    verify_tcp_handshake,
    write_token_env_file,
)


def _sample_parity(layers: int = 8) -> ModelParityDigest:
    return ModelParityDigest(
        model_id="Qwen/Qwen2.5-7B-Instruct",
        weights_manifest_sha256="a" * 64,
        config_sha256="b" * 64,
        tokenizer_sha256="c" * 64,
        chat_template_sha256="d" * 64,
        lora_config_sha256=LoraConfigSpec().canonical_sha256(),
        container_image_digest="sha256:1234567890abcdef",
        num_hidden_layers=layers,
        hidden_size=4096,
        vocab_size=151936,
        tie_word_embeddings=False,
    )


def _sample_device(
    *,
    backend: str = "cuda",
    device_index: int = 0,
    arch_tag: str = "sm_120",
    mem_total_mb: int = 16303,
    mem_free_mb: int = 14000,
    supports_bf16: bool = True,
    supports_fp8: bool = True,
    supports_nf4: bool = True,
    mem_ceiling_ratio: float = 0.88,
) -> DeviceDescriptor:
    return DeviceDescriptor(
        device_index=device_index,
        backend=backend,  # type: ignore[arg-type]
        device_name=f"Test-{backend}-{arch_tag}",
        device_uuid=f"{backend}-uuid-{device_index}",
        arch_tag=arch_tag,
        mem_total_mb=mem_total_mb,
        mem_free_mb=mem_free_mb,
        supports_bf16=supports_bf16,
        supports_fp8=supports_fp8,
        supports_nf4=supports_nf4,
        mem_ceiling_ratio=mem_ceiling_ratio,
    )


def _sample_assignment(
    *,
    node_id: str,
    stage_index: int,
    layer_start: int,
    layer_end: int,
    has_embedding: bool,
    has_lm_head: bool,
    backend: str = "cuda",
    shard_weight: float = 1.0,
    kv_cache_budget_mb: int = 0,
) -> NodeAssignment:
    return NodeAssignment(
        node_id=node_id,
        device_index=0,
        backend=backend,  # type: ignore[arg-type]
        stage_index=stage_index,
        layer_start=layer_start,
        layer_end=layer_end,
        has_embedding=has_embedding,
        has_lm_head=has_lm_head,
        vram_budget_mb=12000,
        shard_weight=shard_weight,
        kv_cache_budget_mb=kv_cache_budget_mb,
    )


# ---------------------------------------------------------------------------
# Schemas & Hard Invariants
# ---------------------------------------------------------------------------


def test_schemas_forbid_extra_and_freeze_plans() -> None:
    with pytest.raises(ValidationError):
        DeviceDescriptor(
            device_index=0,
            backend="cuda",
            device_name="RTX 5080",
            device_uuid="gpu-0",
            arch_tag="sm_120",
            mem_total_mb=16000,
            mem_free_mb=14000,
            supports_bf16=True,
            mem_ceiling_ratio=0.88,
            unexpected_extra="boom",  # type: ignore[call-arg]
        )

    plan = ClusterPlan(
        plan_id="plan-1",
        run_id="run-1",
        workload="sft",
        parallelism_mode="solo",
        transport=TransportConfig(),
        parity=_sample_parity(4),
        device_assignments=[
            _sample_assignment(
                node_id="coord",
                stage_index=0,
                layer_start=0,
                layer_end=4,
                has_embedding=True,
                has_lm_head=True,
            )
        ],
        expected_nodes=1,
        global_batch_size=8,
        num_microbatches=4,
        max_seq_len=1024,
    )
    with pytest.raises(ValidationError):
        plan.global_batch_size = 16  # type: ignore[misc]


def test_device_descriptor_memory_ceiling_invariants() -> None:
    # Apple MPS unified memory ceiling strictly constrained to [0.50, 0.78].
    mps_ok = _sample_device(
        backend="mps",
        arch_tag="mps_arm64",
        supports_bf16=False,
        supports_fp8=False,
        supports_nf4=False,
        mem_ceiling_ratio=0.75,
    )
    assert mps_ok.mem_ceiling_ratio == 0.75

    with pytest.raises(ValidationError):
        _sample_device(
            backend="mps",
            arch_tag="mps_arm64",
            supports_bf16=False,
            supports_fp8=False,
            supports_nf4=False,
            mem_ceiling_ratio=0.85,
        )

    with pytest.raises(ValidationError):
        _sample_device(backend="cuda", mem_ceiling_ratio=0.94)

    with pytest.raises(ValidationError):
        _sample_device(mem_total_mb=8000, mem_free_mb=9000)


def test_cluster_plan_pipeline_1f1b_hard_invariants() -> None:
    parity = _sample_parity(8)
    s0 = _sample_assignment(
        node_id="coord", stage_index=0, layer_start=0, layer_end=4, has_embedding=True, has_lm_head=False
    )
    s1 = _sample_assignment(
        node_id="worker1", stage_index=1, layer_start=4, layer_end=8, has_embedding=False, has_lm_head=True
    )

    # Valid 2-stage 1F1B with M = 8 >= 4 * 2 and replay_ring_min_frames = 4 >= 2 * 2.
    valid = ClusterPlan(
        plan_id="p-ok",
        run_id="r-1",
        workload="sft",
        parallelism_mode="pipeline_1f1b",
        transport=TransportConfig(replay_ring_min_frames=4),
        parity=parity,
        device_assignments=[s0, s1],
        expected_nodes=2,
        global_batch_size=8,
        num_microbatches=8,
        max_seq_len=2048,
    )
    assert valid.num_microbatches == 8

    # Microbatch floor M >= 4 * P violation (M = 7 < 8).
    with pytest.raises(ValidationError, match="num_microbatches >= 4"):
        ClusterPlan(
            plan_id="p-bad-m",
            run_id="r-1",
            workload="sft",
            parallelism_mode="pipeline_1f1b",
            transport=TransportConfig(replay_ring_min_frames=4),
            parity=parity,
            device_assignments=[s0, s1],
            expected_nodes=2,
            global_batch_size=8,
            num_microbatches=7,
            max_seq_len=2048,
        )

    # Silent degradation forbidden when expected_nodes=2 but only 1 node present.
    with pytest.raises(ValidationError, match="Silent degradation blocked"):
        ClusterPlan(
            plan_id="p-silent",
            run_id="r-1",
            workload="sft",
            parallelism_mode="solo",
            transport=TransportConfig(),
            parity=parity,
            device_assignments=[
                _sample_assignment(
                    node_id="coord",
                    stage_index=0,
                    layer_start=0,
                    layer_end=8,
                    has_embedding=True,
                    has_lm_head=True,
                )
            ],
            expected_nodes=2,
            allow_degraded=False,
            global_batch_size=8,
            num_microbatches=4,
            max_seq_len=1024,
        )

    # Non-native trainer backend rejected on pipeline_1f1b.
    with pytest.raises(ValidationError, match="trainer_backend='native'"):
        ClusterPlan(
            plan_id="p-trl",
            run_id="r-1",
            workload="sft",
            trainer_backend="trl",
            parallelism_mode="pipeline_1f1b",
            transport=TransportConfig(replay_ring_min_frames=4),
            parity=parity,
            device_assignments=[s0, s1],
            expected_nodes=2,
            global_batch_size=8,
            num_microbatches=8,
            max_seq_len=2048,
        )

    # GRPO requires explicit kv_cache_budget_mb > 0 on every stage.
    with pytest.raises(ValidationError, match="kv_cache_budget_mb > 0"):
        ClusterPlan(
            plan_id="p-grpo-nokv",
            run_id="r-1",
            workload="grpo",
            parallelism_mode="pipeline_1f1b",
            transport=TransportConfig(replay_ring_min_frames=4),
            parity=parity,
            device_assignments=[s0, s1],
            expected_nodes=2,
            global_batch_size=8,
            num_microbatches=8,
            max_seq_len=2048,
        )


def test_cluster_plan_weighted_diloco_and_telemetry_sync() -> None:
    parity = _sample_parity(6)
    r0 = _sample_assignment(
        node_id="coord",
        stage_index=0,
        layer_start=0,
        layer_end=6,
        has_embedding=True,
        has_lm_head=True,
        backend="cuda",
        shard_weight=0.65,
        kv_cache_budget_mb=1024,
    )
    r1 = _sample_assignment(
        node_id="worker-amd",
        stage_index=1,
        layer_start=0,
        layer_end=6,
        has_embedding=True,
        has_lm_head=True,
        backend="rocm",
        shard_weight=0.35,
        kv_cache_budget_mb=1024,
    )
    plan = ClusterPlan(
        plan_id="p-diloco",
        run_id="r-2",
        workload="grpo",
        trainer_backend="trl",
        parallelism_mode="weighted_diloco",
        transport=TransportConfig(),
        parity=parity,
        device_assignments=[r0, r1],
        expected_nodes=2,
        global_batch_size=16,
        num_microbatches=4,
        max_seq_len=1024,
    )
    assert plan.parallelism_mode == "weighted_diloco"

    # Mixed-vendor cluster cannot use collective_fast.
    with pytest.raises(ValidationError, match="homogeneous cuda or rocm"):
        ClusterPlan(
            plan_id="p-bad-coll",
            run_id="r-2",
            workload="grpo",
            parallelism_mode="weighted_diloco",
            transport=TransportConfig(mode="collective_fast", collective_backend="nccl"),
            parity=parity,
            device_assignments=[r0, r1],
            expected_nodes=2,
            global_batch_size=16,
            num_microbatches=4,
            max_seq_len=1024,
        )

    # TelemetrySnapshot auto-populates cluster_error string from DiagnosticError.
    err = DiagnosticError(
        code="E_VRAM_OCCUPIED",
        stage="stage3_memory_floor",
        node_id="worker1",
        message="VRAM busy",
        remediation="Stop rpc-server",
        blocking_pids=[{"pid": 36808, "name": "rpc-server.exe", "mem_mb": 4200}],
    )
    nt = NodeTelemetry(
        node_id="coord",
        hostname="ServerPC",
        role="coordinator",
        os_family="windows11",
        devices=[
            DeviceTelemetry(
                device_index=0,
                backend="cuda",
                device_name="RTX 5080",
                utilization_pct=92.0,
                mem_used_mb=14100,
                mem_total_mb=16303,
                mem_pct=86.5,
                temp_c=61.5,
                power_w=280.0,
            )
        ],
    )
    assert nt.device_name == "RTX 5080"
    assert nt.mem_used_mb == 14100
    snap = TelemetrySnapshot(run_id="r-2", state="failed", nodes=[nt], cluster_error_detail=err)
    assert snap.cluster_error is not None
    assert "rpc-server.exe" in snap.cluster_error


def test_run_state_machine_transitions() -> None:
    sm = RunStateMachine()
    assert sm.state == "idle"
    sm.transition("starting", reason="cli up")
    sm.transition("preflight", reason="stage1")
    sm.transition("calibrating", reason="pass1")
    sm.transition("ready", reason="plan locked")
    sm.transition("running", reason="step 1")
    sm.transition("syncing", reason="diloco round 1")
    sm.transition("running", reason="step 21")
    sm.transition("exporting", reason="peft export")
    sm.transition("completed", reason="done")
    assert sm.is_terminal

    with pytest.raises(InvalidStateTransitionError):
        sm.transition("running")

    sm_fail = RunStateMachine()
    err = DiagnosticError(code="E_AUTH", stage="stage1_auth_lan", node_id="coord", message="bad token")
    sm_fail.transition("failed", error=err)
    assert sm_fail.error == err


# ---------------------------------------------------------------------------
# Security: 256-bit Tokens, Constant-Time HMAC, Private-LAN & Bridge Filtering
# ---------------------------------------------------------------------------


def test_token_generation_and_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tok1 = generate_cluster_token()
    tok2 = generate_cluster_token()
    assert len(tok1) == 64
    assert tok1 != tok2

    # Env-file load (OFLO_CLUSTER_TOKEN and OFLO_TRAIN_TOKEN both accepted).
    env_file = write_token_env_file(tmp_path / "cluster.env", tok1)
    assert load_cluster_token(token_file=env_file) == tok1

    legacy_file = tmp_path / "legacy.env"
    legacy_file.write_text(f"OFLO_TRAIN_TOKEN={tok2}\n", encoding="utf-8")
    assert load_cluster_token(token_file=legacy_file) == tok2

    # Stdin load.
    monkeypatch.delenv("OFLO_CLUSTER_TOKEN", raising=False)
    monkeypatch.delenv("OFLO_TRAIN_TOKEN", raising=False)
    monkeypatch.delenv("OFLO_CLUSTER_TOKEN_FILE", raising=False)
    monkeypatch.delenv("OFLO_TRAIN_TOKEN_FILE", raising=False)
    monkeypatch.setattr("sys.stdin", io.StringIO(tok1 + "\n"))
    assert load_cluster_token(read_stdin=True) == tok1

    with pytest.raises(SecurityError):
        write_token_env_file(tmp_path / "short.env", "too-short")


def test_http_and_tcp_hmac_authentication() -> None:
    tok = generate_cluster_token()
    wrong_tok = generate_cluster_token()
    body = b'{"hello":"world"}'
    hdrs = sign_http_request(tok, "POST", "/v1/register", body, timestamp=1_700_000_000)
    ok, reason = verify_http_request(tok, "POST", "/v1/register", body, hdrs, now=1_700_000_010)
    assert ok, reason

    # Tampered body, wrong token, and expired timestamp all rejected.
    assert not verify_http_request(tok, "POST", "/v1/register", body + b"!", hdrs, now=1_700_000_010)[0]
    assert not verify_http_request(wrong_tok, "POST", "/v1/register", body, hdrs, now=1_700_000_010)[0]
    assert not verify_http_request(tok, "POST", "/v1/register", body, hdrs, now=1_700_000_500)[0]

    assert verify_bearer_token(tok, f"Bearer {tok}")
    assert not verify_bearer_token(tok, f"Bearer {wrong_tok}")
    assert not verify_bearer_token(tok, "Basic abc")

    # 64-byte mutual TCP handshake.
    c_pkt = build_tcp_handshake(tok, role=ROLE_CLIENT, peer_rank=1, timestamp=1_700_000_000)
    assert len(c_pkt) == HANDSHAKE_SIZE
    c_parsed = verify_tcp_handshake(tok, c_pkt, expected_role=ROLE_CLIENT, now=1_700_000_005)
    assert c_parsed.peer_rank == 1

    s_pkt = build_tcp_handshake(
        tok, role=ROLE_SERVER, peer_rank=0, challenge_nonce=c_parsed.nonce, timestamp=1_700_000_005
    )
    assert len(s_pkt) == HANDSHAKE_SIZE
    s_parsed = verify_tcp_handshake(
        tok, s_pkt, expected_role=ROLE_SERVER, challenge_nonce=c_parsed.nonce, now=1_700_000_006
    )
    assert s_parsed.peer_rank == 0

    with pytest.raises(HandshakeAuthError):
        verify_tcp_handshake(wrong_tok, c_pkt, expected_role=ROLE_CLIENT, now=1_700_000_005)
    with pytest.raises(HandshakeAuthError):
        bad_bytes = bytearray(s_pkt)
        bad_bytes[-1] ^= 0x01
        verify_tcp_handshake(
            tok, bytes(bad_bytes), expected_role=ROLE_SERVER, challenge_nonce=c_parsed.nonce, now=1_700_000_006
        )


def test_control_server_rejects_replayed_nonce_and_public_peers() -> None:
    import urllib.error
    import urllib.request

    from oflo_train.control.server import ControlServer

    tok = generate_cluster_token()
    srv = ControlServer(token=tok, run_id="sec-run", bind_host="127.0.0.1", control_port=0)
    port = srv.start()
    try:
        hdrs = sign_http_request(tok, "GET", "/v1/plan", b"")
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/plan", method="GET")
        for key, value in hdrs.items():
            req.add_header(key, value)
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status in (200, 404)
        try:
            urllib.request.urlopen(req, timeout=5)
            raise AssertionError("replayed nonce must be rejected")
        except urllib.error.HTTPError as exc:
            assert exc.code == 401
    finally:
        srv.stop()


def test_private_lan_allowlist_and_bridge_rejection() -> None:
    for ip in ("10.0.0.5", "172.16.1.10", "172.31.254.2", "192.168.1.42", "127.0.0.1", "169.254.12.34"):
        assert is_private_lan_ip(ip)
        assert validate_private_lan_ip(ip, "eth0") == ip

    # Public IPs and CGNAT rejected.
    for bad_ip in ("8.8.8.8", "1.1.1.1", "203.0.113.5", "100.64.0.1", "0.0.0.0", "224.0.0.1", "2001:db8::1"):
        with pytest.raises(InvalidEndpointError):
            validate_private_lan_ip(bad_ip, "eth0")

    # Container / hypervisor bridge IPs & NIC names rejected.
    assert is_container_bridge_ip("172.17.0.1")
    assert is_container_bridge_ip("192.168.122.1")
    assert is_container_bridge_ip("192.168.1.10", "docker0")
    assert is_container_bridge_ip("172.24.0.1", "vEthernet (WSL)")
    assert is_container_bridge_ip("10.1.0.2", "br-a1b2c3d4")
    assert is_container_bridge_ip("10.0.0.2", "tailscale0")

    for ip, nic in [
        ("172.17.0.1", "eth0"),
        ("192.168.122.10", "eth0"),
        ("192.168.1.10", "docker0"),
        ("172.24.16.1", "vEthernet (WSL)"),
    ]:
        with pytest.raises(ValidationError):
            AdvertisedEndpoint(ip=ip, link_class="lan_ethernet", nic_name=nic, link_speed_mbps=1000.0)

    assert classify_link_class("169.254.10.2", "Ethernet 2") == "direct_ethernet"
    assert classify_link_class("192.168.1.5", "Wi-Fi") == "wifi"
    assert classify_link_class("192.168.1.5", "Ethernet", link_speed_mbps=2500.0) == "direct_ethernet"
    assert classify_link_class("192.168.1.5", "Ethernet", link_speed_mbps=1000.0) == "lan_ethernet"


# ---------------------------------------------------------------------------
# DeviceBackends & Cross-Vendor Precision Negotiation Matrix
# ---------------------------------------------------------------------------


def test_cuda_arch_flags_and_mps_ceiling() -> None:
    assert compute_cuda_arch_flags(7, 5) == ("sm_75", False, False, True)
    assert compute_cuda_arch_flags(8, 0) == ("sm_80", True, False, True)
    assert compute_cuda_arch_flags(8, 9) == ("sm_89", True, True, True)
    assert compute_cuda_arch_flags(12, 0) == ("sm_120", True, True, True)

    mps = MpsBackend()
    assert 0.70 <= mps.mem_ceiling_ratio(0) <= 0.78
    assert mps.mem_ceiling_ratio(0) == APPLE_MPS_DEFAULT_CEILING
    with pytest.raises(ValueError):
        MpsBackend(mem_ceiling=0.85)


def test_mixed_vendor_precision_negotiation_matrix() -> None:
    blackwell = _sample_device(backend="cuda", arch_tag="sm_120", supports_bf16=True, supports_fp8=True, supports_nf4=True)
    ada = _sample_device(backend="cuda", arch_tag="sm_89", supports_bf16=True, supports_fp8=True, supports_nf4=True)
    ampere = _sample_device(backend="cuda", arch_tag="sm_80", supports_bf16=True, supports_fp8=False, supports_nf4=True)
    turing = _sample_device(backend="cuda", arch_tag="sm_75", supports_bf16=False, supports_fp8=False, supports_nf4=True)
    rocm = _sample_device(backend="rocm", arch_tag="gfx1100", supports_bf16=True, supports_fp8=False, supports_nf4=False)
    mps = _sample_device(
        backend="mps", arch_tag="mps_arm64", supports_bf16=False, supports_fp8=False, supports_nf4=False, mem_ceiling_ratio=0.75
    )

    # 1. Blackwell + Ada on 1 Gbps Router LAN -> native BF16 + NF4 + split FP8 E4M3/E5M2 codecs.
    n1 = negotiate_cluster_precision([blackwell, ada], prefer_qlora=True, goodput_mbps=940.0, link_class="lan_ethernet")
    assert not n1.mixed_vendor
    assert n1.compute_dtype == "bf16"
    assert n1.quantization_mode == "nf4"
    assert n1.fwd_codec == "fp8_e4m3_block"
    assert n1.bwd_codec == "fp8_e5m2_block"
    assert n1.coll_codec == "fp8_zstd"

    # 2. Blackwell + Ada on 2.5 Gbps Direct Ethernet -> bf16_raw zero-quantization wire transfer.
    n2 = negotiate_cluster_precision([blackwell, ada], prefer_qlora=True, goodput_mbps=2300.0, link_class="direct_ethernet")
    assert n2.fwd_codec == "bf16_raw"
    assert n2.bwd_codec == "bf16_raw"

    # 3. NVIDIA Blackwell + AMD ROCm mixed vendor -> portable int8_block / bf16, NF4 safely disabled.
    n3 = negotiate_cluster_precision([blackwell, rocm], prefer_qlora=True, goodput_mbps=900.0, link_class="lan_ethernet")
    assert n3.mixed_vendor
    assert n3.compute_dtype == "bf16"
    assert n3.quantization_mode == "none"
    assert n3.fwd_codec == "int8_block"
    assert n3.bwd_codec == "int8_block"
    assert n3.coll_codec == "int8_zstd"

    # 4. NVIDIA Turing (FP16) + NVIDIA Ampere (BF16) -> auto-downgrades to fp16 + nf4 + int8_block.
    n4 = negotiate_cluster_precision([turing, ampere], prefer_qlora=True, goodput_mbps=950.0, link_class="lan_ethernet")
    assert n4.compute_dtype == "fp16"
    assert n4.quantization_mode == "nf4"
    assert n4.fwd_codec == "int8_block"

    # 5. Apple Silicon MPS + Linux CUDA over Wi-Fi -> mixed_vendor, fp16, int8_zstd, no NF4.
    n5 = negotiate_cluster_precision([mps, blackwell], prefer_qlora=True, goodput_mbps=180.0, link_class="wifi")
    assert n5.mixed_vendor
    assert n5.compute_dtype == "fp16"
    assert n5.quantization_mode == "none"
    assert n5.fwd_codec == "int8_zstd"
    assert n5.bwd_codec == "int8_zstd"

    # Pairwise codec helper agrees.
    assert negotiate_pair_codecs(blackwell, ada, goodput_mbps=900.0, link_class="lan_ethernet") == (
        "fp8_e4m3_block",
        "fp8_e5m2_block",
        "fp8_zstd",
    )


def test_live_local_backends_and_cuda_blocking_pid_parser() -> None:
    cpu = CpuBackend()
    assert cpu.is_available()
    cpu_desc = cpu.get_device_descriptor(0)
    assert cpu_desc.backend == "cpu"
    assert cpu.probe_device(0).ok
    assert cpu.get_device_telemetry(0).mem_total_mb > 0

    best = detect_best_backend()
    devices = detect_all_local_devices()
    assert len(devices) >= 1
    assert best.probe_device(0).ok

    if torch.cuda.is_available():
        cuda = CudaBackend()
        desc = cuda.get_device_descriptor(0)
        tel = cuda.get_device_telemetry(0)
        probe = cuda.probe_device(0)
        assert desc.backend == "cuda"
        assert desc.arch_tag.startswith("sm_")
        assert tel.mem_total_mb > 0
        assert probe.ok

    # Test nvidia-smi blocking-PID parsing including Windows WDDM [N/A] memory output.
    fake_stdout = "36808, C:\\OfloClusterWorker\\engine\\rpc-server.exe, [N/A]\n99999, ollama.exe, 4096\n"
    cuda_mock = CudaBackend()
    with (
        patch.object(cuda_mock, "_ensure_nvml", return_value=None),
        patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout=fake_stdout)),
    ):
        procs = cuda_mock.get_blocking_processes(0)
        assert procs == [
            BlockingProcess(pid=36808, name="C:\\OfloClusterWorker\\engine\\rpc-server.exe", mem_mb=None),
            BlockingProcess(pid=99999, name="ollama.exe", mem_mb=4096),
        ]
