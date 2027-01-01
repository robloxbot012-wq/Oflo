"""Unit tests for binary TCP transport (OFT1), adaptive codecs, control plane, and 6-stage preflight."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch

from oflo_train.backends import BackendProbeResult, BlockingProcess
from oflo_train.control import (
    ControlClient,
    ControlClientError,
    ControlServer,
    LinkProbeMetrics,
    PreflightRunner,
    run_cluster_preflight,
)
from oflo_train.schemas import (
    AdvertisedEndpoint,
    DeviceDescriptor,
    DeviceTelemetry,
    LoraConfigSpec,
    ModelParityDigest,
    NodeCapability,
    NodeTelemetry,
)
from oflo_train.security import generate_cluster_token
from oflo_train.transport import (
    FRAME_HEADER_SIZE,
    FrameCorruptionError,
    NatTcpTransport,
    PinnedBufferPool,
    ReplayRingBuffer,
    StaleStepError,
    StepAbortedError,
    check_collective_fastpath_eligibility,
    compute_crc32c,
    decode_tensor,
    encode_tensor,
    pack_frame_header,
    probe_tcp_data_handshake,
    unpack_frame_header,
)


def _make_node(
    *,
    node_id: str,
    role: str = "worker",
    os_family: str = "linux",
    runtime_mode: str = "docker_nat",
    backend: str = "cuda",
    arch_tag: str = "sm_120",
    mem_total_mb: int = 16303,
    mem_free_mb: int = 14000,
    supports_bf16: bool = True,
    supports_fp8: bool = True,
    supports_nf4: bool = True,
    ip: str = "127.0.0.1",
    port: int = 29510,
    link_class: str = "lan_ethernet",
) -> NodeCapability:
    return NodeCapability(
        node_id=node_id,
        hostname=f"{node_id}-host",
        role=role,  # type: ignore[arg-type]
        os_family=os_family,  # type: ignore[arg-type]
        runtime_mode=runtime_mode,  # type: ignore[arg-type]
        devices=[
            DeviceDescriptor(
                device_index=0,
                backend=backend,  # type: ignore[arg-type]
                device_name=f"GPU-{backend}",
                device_uuid=f"uuid-{node_id}",
                arch_tag=arch_tag,
                mem_total_mb=mem_total_mb,
                mem_free_mb=mem_free_mb,
                supports_bf16=supports_bf16,
                supports_fp8=supports_fp8,
                supports_nf4=supports_nf4,
                mem_ceiling_ratio=0.75 if backend == "mps" else 0.88,
            )
        ],
        ram_total_mb=32768,
        ram_free_mb=24000,
        advertised_endpoints=[
            AdvertisedEndpoint(
                ip=ip,
                port=port,
                link_class=link_class,  # type: ignore[arg-type]
                nic_name="eth0",
                link_speed_mbps=2500.0 if link_class == "direct_ethernet" else 1000.0,
            )
        ],
        container_image_digest="sha256:abcdef0123456789",
        torch_version=torch.__version__,
    )


def _make_parity(*, tokenizer_sha: str = "c" * 64, image_digest: str = "sha256:abcdef0123456789") -> ModelParityDigest:
    return ModelParityDigest(
        model_id="Qwen/Qwen2.5-3B",
        weights_manifest_sha256="a" * 64,
        config_sha256="b" * 64,
        tokenizer_sha256=tokenizer_sha,
        chat_template_sha256="d" * 64,
        lora_config_sha256=LoraConfigSpec().canonical_sha256(),
        container_image_digest=image_digest,
        num_hidden_layers=12,
        hidden_size=2048,
        vocab_size=151936,
    )


# ---------------------------------------------------------------------------
# OFT1 Wire Framing, Castagnoli CRC32C, Codecs & PinnedBufferPool
# ---------------------------------------------------------------------------


def test_oft1_header_crc32c_and_corruption_detection() -> None:
    # RFC 3720 Castagnoli CRC32C standard test vector.
    assert compute_crc32c(b"123456789") == 0xE3069283

    hdr_bytes = pack_frame_header(
        msg_type=1,
        channel=0,
        flags=0x0013,
        seq_id=42,
        step_id=7,
        microbatch_id=3,
        chunk_index=2,
        total_chunks=5,
        payload_len=8192,
    )
    assert len(hdr_bytes) == FRAME_HEADER_SIZE == 40
    parsed = unpack_frame_header(hdr_bytes)
    assert parsed.seq_id == 42
    assert parsed.step_id == 7
    assert parsed.microbatch_id == 3
    assert parsed.chunk_index == 2
    assert parsed.total_chunks == 5
    assert parsed.payload_len == 8192

    # Flip one bit -> CRC32C fails loudly.
    corrupted = bytearray(hdr_bytes)
    corrupted[12] ^= 0x04
    with pytest.raises(FrameCorruptionError):
        unpack_frame_header(bytes(corrupted))


def test_adaptive_codecs_accuracy_and_fallbacks() -> None:
    torch.manual_seed(1234)
    x = torch.randn(3, 173, dtype=torch.float32)

    for codec, max_rel_err in [
        ("fp32_raw", 1e-6),
        ("bf16_raw", 2e-2),
        ("fp16_raw", 5e-3),
        ("fp8_e4m3_block", 0.15),
        ("fp8_e5m2_block", 0.30),
        ("int8_block", 0.05),
        ("int8_zstd", 0.05),
        ("fp8_zstd", 0.15),
    ]:
        enc = encode_tensor(x, codec)  # type: ignore[arg-type]
        dec = decode_tensor(enc.meta, enc.payload, device="cpu", target_dtype=torch.float32)
        assert dec.shape == x.shape
        assert torch.isfinite(dec).all()
        rel = (dec - x).norm() / x.norm()
        assert rel.item() < max_rel_err, f"codec={codec} rel_err={rel.item()}"

    # Forced fallback when FP8 is unavailable drops cleanly to int8_block / int8_zstd.
    enc_fb = encode_tensor(x, "fp8_e4m3_block", force_no_fp8=True)
    assert enc_fb.effective_codec == "int8_block"
    dec_fb = decode_tensor(enc_fb.meta, enc_fb.payload)
    assert dec_fb.shape == x.shape

    enc_zfb = encode_tensor(x, "fp8_zstd", force_no_fp8=True)
    assert enc_zfb.effective_codec == "int8_zstd"
    assert decode_tensor(enc_zfb.meta, enc_zfb.payload).shape == x.shape

    # Edge cases: zero tensor, empty tensor, integer token IDs.
    zeros = torch.zeros(2, 64, dtype=torch.bfloat16)
    enc_z = encode_tensor(zeros, "int8_block")
    dec_z = decode_tensor(enc_z.meta, enc_z.payload)
    assert torch.equal(dec_z, zeros)

    empty = torch.empty((0, 16), dtype=torch.float32)
    enc_e = encode_tensor(empty, "int8_zstd")
    assert decode_tensor(enc_e.meta, enc_e.payload).shape == (0, 16)

    ids = torch.tensor([[101, 202, 303, 404]], dtype=torch.int64)
    enc_i = encode_tensor(ids, "int8_zstd")
    dec_i = decode_tensor(enc_i.meta, enc_i.payload)
    assert torch.equal(dec_i, ids)

    # PinnedBufferPool reuse & ceiling.
    pool = PinnedBufferPool(max_bytes=2 * 1024 * 1024, pin_memory=False)
    b1 = pool.acquire(10000)
    pool.release(b1)
    b2 = pool.acquire(10000)
    assert b2.numel() == b1.numel()
    assert pool.stats["reuses"] == 1


def test_replay_ring_buffer_bounds() -> None:
    ring = ReplayRingBuffer(max_bytes=100_000, min_frames=4)
    for seq in range(1, 10):
        ring.append(seq, b"x" * 20_000)
    # Bounded by max_bytes while keeping at least min_frames.
    assert len(ring) >= 4
    assert ring.total_bytes <= 100_000
    assert ring.ack_up_to(8) >= 1
    assert [s for s, _ in ring.frames_after(8)] == [9]


# ---------------------------------------------------------------------------
# NatTcpTransport: Chunking, CUDA Stream, Step Fencing, Wi-Fi ECONNRESET Replay
# ---------------------------------------------------------------------------


def test_nat_tcp_chunked_transfer_cuda_fencing_and_collectives() -> None:
    tok = generate_cluster_token()
    rank0 = NatTcpTransport(
        rank=0,
        world_size=2,
        token=tok,
        bind_host="127.0.0.1",
        data_port=0,
        listen=True,
        fwd_codec="fp32_raw",
        bwd_codec="fp32_raw",
        coll_codec="fp32_raw",
        chunk_size_bytes=4096,  # Force 25+ chunks per tensor.
    )
    rank1 = NatTcpTransport(
        rank=1,
        world_size=2,
        token=tok,
        listen=False,
        peer_endpoints={0: ("127.0.0.1", rank0.bound_port)},
        fwd_codec="fp32_raw",
        bwd_codec="fp32_raw",
        coll_codec="fp32_raw",
        chunk_size_bytes=4096,
    )
    try:
        rank0.wait_until_connected(timeout_sec=10.0)
        rank1.wait_until_connected(timeout_sec=10.0)

        # Wrong token handshake probe rejected loudly.
        ok_good, _ = probe_tcp_data_handshake("127.0.0.1", rank0.bound_port, tok)
        ok_bad, _ = probe_tcp_data_handshake("127.0.0.1", rank0.bound_port, generate_cluster_token())
        assert ok_good
        assert not ok_bad

        # Bidirectional chunked tensor transfer (uses CUDA comm_stream when CUDA available!).
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        fwd_t = torch.randn(32, 768, device=dev, dtype=torch.float32)  # ~96 KiB -> 24+ chunks
        rank0.send_tensor(1, fwd_t, tag="act", step_id=1, microbatch_id=0, channel="FWD")
        recv_fwd = rank1.recv_tensor(0, tag="act", step_id=1, microbatch_id=0, channel="FWD", device=dev)
        assert torch.allclose(recv_fwd, fwd_t, atol=1e-6)

        bwd_t = torch.randn(32, 768, device=dev, dtype=torch.float32)
        rank1.send_tensor(0, bwd_t, tag="grad", step_id=1, microbatch_id=0, channel="BWD")
        recv_bwd = rank0.recv_tensor(1, tag="grad", step_id=1, microbatch_id=0, channel="BWD", device=dev)
        assert torch.allclose(recv_bwd, bwd_t, atol=1e-6)

        # Step fencing: advance fence to step 5 -> stale step 2 frame is dropped!
        rank1.advance_step(5)
        rank0.send_tensor(1, torch.ones(4), tag="stale", step_id=2, channel="FWD")
        rank0.send_tensor(1, torch.full((4,), 9.0), tag="fresh", step_id=5, channel="FWD")
        fresh = rank1.recv_tensor(0, tag="fresh", step_id=5, channel="FWD")
        assert torch.allclose(fresh, torch.full((4,), 9.0))
        assert rank1.stale_frames_dropped >= 1
        with pytest.raises(StaleStepError):
            rank1.recv_tensor(0, tag="stale", step_id=2, channel="FWD")

        # Coordinated ABORT_STEP wakes blocked receiver immediately.
        recv_exc: list[BaseException] = []

        def _wait_aborted() -> None:
            try:
                rank1.recv_tensor(0, tag="oom-step", step_id=6, channel="FWD", timeout_sec=10.0)
            except BaseException as exc:
                recv_exc.append(exc)

        th = threading.Thread(target=_wait_aborted)
        th.start()
        time.sleep(0.05)
        rank0.abort_step(6, reason="OOM on stage 0")
        th.join(timeout=5.0)
        assert len(recv_exc) == 1 and isinstance(recv_exc[0], StepAbortedError)
        assert rank1.is_step_aborted(6)

        # Exact FP64 scalar allreduce across ranks.
        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(rank0.allreduce_scalar_f64, 1.25, op="sum", step_id=7, tag="gnorm")
            f1 = pool.submit(rank1.allreduce_scalar_f64, 2.75, op="sum", step_id=7, tag="gnorm")
            assert f0.result(timeout=10.0) == pytest.approx(4.0, abs=1e-12)
            assert f1.result(timeout=10.0) == pytest.approx(4.0, abs=1e-12)

        # Broadcast & gather state_dict (zero pickle).
        sd0 = {"lora_A": torch.randn(4, 16), "lora_B": torch.randn(16, 4)}
        sd1_local = {"lora_A": torch.full((4, 16), 2.0), "lora_B": torch.full((16, 4), -1.0)}
        with ThreadPoolExecutor(max_workers=2) as pool:
            b0 = pool.submit(rank0.broadcast_state_dict, sd0, src_rank=0, step_id=8)
            b1 = pool.submit(rank1.broadcast_state_dict, None, src_rank=0, step_id=8)
            res0 = b0.result(timeout=10.0)
            res1 = b1.result(timeout=10.0)
            assert torch.allclose(res0["lora_A"], res1["lora_A"], atol=1e-6)
            assert torch.allclose(res0["lora_B"], res1["lora_B"], atol=1e-6)

        with ThreadPoolExecutor(max_workers=2) as pool:
            g0 = pool.submit(rank0.gather_state_dict, sd0, dst_rank=0, step_id=9)
            g1 = pool.submit(rank1.gather_state_dict, sd1_local, dst_rank=0, step_id=9)
            gathered = g0.result(timeout=10.0)
            assert g1.result(timeout=10.0) is None
            assert gathered is not None
            assert torch.allclose(gathered[1]["lora_A"], sd1_local["lora_A"], atol=1e-6)
    finally:
        rank1.close()
        rank0.close()


def test_nat_tcp_forced_wifi_econnreset_replay_recovery() -> None:
    tok = generate_cluster_token()
    rank0 = NatTcpTransport(
        rank=0,
        world_size=2,
        token=tok,
        bind_host="127.0.0.1",
        data_port=0,
        listen=True,
        fwd_codec="fp32_raw",
        chunk_size_bytes=4096,
        reconnect_timeout_sec=15.0,
    )
    rank1 = NatTcpTransport(
        rank=1,
        world_size=2,
        token=tok,
        listen=False,
        peer_endpoints={0: ("127.0.0.1", rank0.bound_port)},
        fwd_codec="fp32_raw",
        chunk_size_bytes=4096,
        reconnect_timeout_sec=15.0,
    )
    try:
        rank0.wait_until_connected(timeout_sec=10.0)
        rank1.wait_until_connected(timeout_sec=10.0)

        tensors = [torch.full((16, 256), float(i + 1), dtype=torch.float32) for i in range(6)]
        received: list[torch.Tensor] = []

        def _receiver() -> None:
            for idx in range(len(tensors)):
                t = rank0.recv_tensor(1, tag=f"mb-{idx}", step_id=1, microbatch_id=idx, timeout_sec=15.0)
                received.append(t)

        rthread = threading.Thread(target=_receiver)
        rthread.start()

        for idx, t in enumerate(tensors):
            if idx == 2:
                # Force an abrupt mid-run TCP socket reset (simulating Wi-Fi ECONNRESET)!
                rank1.force_drop_peer_socket(0)
            rank1.send_tensor(0, t, tag=f"mb-{idx}", step_id=1, microbatch_id=idx)

        rthread.join(timeout=15.0)
        assert len(received) == len(tensors)
        for expected, got in zip(tensors, received):
            assert torch.allclose(expected, got, atol=1e-6)
        assert rank0.total_resets_recovered >= 1 or rank1.total_resets_recovered >= 1

        # Also verify reverse direction (coordinator -> worker) recovery during a large chunked tensor!
        big = torch.randn(64, 512, dtype=torch.float32)  # 128 KiB -> 32 chunks at 4 KiB
        got_big: list[torch.Tensor] = []

        def _recv_big() -> None:
            got_big.append(rank1.recv_tensor(0, tag="big-rev", step_id=2, microbatch_id=0, timeout_sec=15.0))

        t_rev = threading.Thread(target=_recv_big)
        t_rev.start()
        rank0.force_drop_peer_socket(1)
        rank0.send_tensor(1, big, tag="big-rev", step_id=2, microbatch_id=0)
        t_rev.join(timeout=15.0)
        assert len(got_big) == 1 and torch.allclose(got_big[0], big, atol=1e-6)
    finally:
        rank1.close()
        rank0.close()


def test_nat_tcp_3_node_outbound_only_diloco_star_topology() -> None:
    """Verify N=3 outbound-only workers connect only to rank 0 and complete collectives cleanly."""
    tok = generate_cluster_token()
    r0 = NatTcpTransport(
        rank=0, world_size=3, token=tok, bind_host="127.0.0.1", data_port=0, listen=True, coll_codec="fp32_raw"
    )
    r1 = NatTcpTransport(
        rank=1,
        world_size=3,
        token=tok,
        listen=False,
        peer_endpoints={0: ("127.0.0.1", r0.bound_port)},
        coll_codec="fp32_raw",
    )
    r2 = NatTcpTransport(
        rank=2,
        world_size=3,
        token=tok,
        listen=False,
        peer_endpoints={0: ("127.0.0.1", r0.bound_port)},
        coll_codec="fp32_raw",
    )
    try:
        r0.wait_until_connected(timeout_sec=10.0)
        r1.wait_until_connected(timeout_sec=10.0)
        r2.wait_until_connected(timeout_sec=10.0)

        with ThreadPoolExecutor(max_workers=3) as pool:
            f0 = pool.submit(r0.allreduce_scalar_f64, 1.0, op="mean", step_id=1, tag="loss")
            f1 = pool.submit(r1.allreduce_scalar_f64, 2.0, op="mean", step_id=1, tag="loss")
            f2 = pool.submit(r2.allreduce_scalar_f64, 6.0, op="mean", step_id=1, tag="loss")
            assert f0.result(timeout=10.0) == pytest.approx(3.0, abs=1e-12)
            assert f1.result(timeout=10.0) == pytest.approx(3.0, abs=1e-12)
            assert f2.result(timeout=10.0) == pytest.approx(3.0, abs=1e-12)

        sd0 = {"w": torch.tensor([1.0, 2.0, 3.0])}
        sd1 = {"w": torch.tensor([4.0, 5.0, 6.0])}
        sd2 = {"w": torch.tensor([7.0, 8.0, 9.0])}
        with ThreadPoolExecutor(max_workers=3) as pool:
            g0 = pool.submit(r0.gather_state_dict, sd0, dst_rank=0, step_id=2)
            g1 = pool.submit(r1.gather_state_dict, sd1, dst_rank=0, step_id=2)
            g2 = pool.submit(r2.gather_state_dict, sd2, dst_rank=0, step_id=2)
            gathered = g0.result(timeout=10.0)
            assert g1.result(timeout=10.0) is None
            assert g2.result(timeout=10.0) is None
            assert gathered is not None
            assert torch.allclose(gathered[0]["w"], sd0["w"])
            assert torch.allclose(gathered[1]["w"], sd1["w"])
            assert torch.allclose(gathered[2]["w"], sd2["w"])
    finally:
        r2.close()
        r1.close()
        r0.close()


# ---------------------------------------------------------------------------
# 4-Point Gated Collective Fast-Path Eligibility
# ---------------------------------------------------------------------------


def test_collective_fastpath_4_point_gate() -> None:
    linux_c0 = _make_node(node_id="n0", os_family="linux", runtime_mode="docker_host", backend="cuda")
    linux_c1 = _make_node(node_id="n1", os_family="linux", runtime_mode="docker_host", backend="cuda")
    ok_cuda = check_collective_fastpath_eligibility(
        [linux_c0, linux_c1], link_class="direct_ethernet", rtt_ms=0.3, torch_dist_nccl_available=True
    )
    assert ok_cuda.eligible and ok_cuda.backend == "nccl"

    linux_r0 = _make_node(node_id="r0", os_family="linux", runtime_mode="docker_host", backend="rocm", arch_tag="gfx1100")
    linux_r1 = _make_node(node_id="r1", os_family="linux", runtime_mode="docker_host", backend="rocm", arch_tag="gfx1100")
    ok_rocm = check_collective_fastpath_eligibility(
        [linux_r0, linux_r1], link_class="lan_ethernet", rtt_ms=1.1, torch_dist_nccl_available=True
    )
    assert ok_rocm.eligible and ok_rocm.backend == "rccl"

    # Gate 1: Windows rejected.
    win_c = _make_node(node_id="w0", os_family="windows11", runtime_mode="docker_host", backend="cuda")
    g1 = check_collective_fastpath_eligibility(
        [linux_c0, win_c], link_class="direct_ethernet", rtt_ms=0.3, torch_dist_nccl_available=True
    )
    assert not g1.eligible and any("Gate 1" in r for r in g1.reasons)

    # Gate 2: docker_nat rejected.
    nat_c = _make_node(node_id="n2", os_family="linux", runtime_mode="docker_nat", backend="cuda")
    g2 = check_collective_fastpath_eligibility(
        [linux_c0, nat_c], link_class="direct_ethernet", rtt_ms=0.3, torch_dist_nccl_available=True
    )
    assert not g2.eligible and any("Gate 2" in r for r in g2.reasons)

    # Gate 3: Mixed CUDA + ROCm rejected.
    g3 = check_collective_fastpath_eligibility(
        [linux_c0, linux_r0], link_class="direct_ethernet", rtt_ms=0.3, torch_dist_nccl_available=True
    )
    assert not g3.eligible and any("Gate 3" in r for r in g3.reasons)

    # Gate 4: Wi-Fi and high RTT rejected.
    g4 = check_collective_fastpath_eligibility(
        [linux_c0, linux_c1], link_class="wifi", rtt_ms=15.0, torch_dist_nccl_available=True
    )
    assert not g4.eligible and any("Gate 4" in r for r in g4.reasons)


# ---------------------------------------------------------------------------
# ControlServer, ControlClient (Multi-Homed Auto-Upgrade, Artifacts, Barriers)
# ---------------------------------------------------------------------------


def test_control_server_barriers_fp64_allreduce_artifacts_and_autoupgrade(tmp_path: Path) -> None:
    tok = generate_cluster_token()
    artifact_dir = tmp_path / "hf_mirror"
    (artifact_dir / "sub").mkdir(parents=True)
    sample_file = artifact_dir / "sub" / "tokenizer.json"
    sample_file.write_text('{"version":"1.0","vocab":{"hello":1}}', encoding="utf-8")

    # Start a "wifi" server first; keep a separate "direct_ethernet" server down until upgrade test.
    wifi_srv = ControlServer(
        token=tok,
        run_id="run-ctrl",
        bind_host="127.0.0.1",
        control_port=0,
        expected_nodes=2,
        artifact_root=artifact_dir,
    )
    wifi_port = wifi_srv.start()
    direct_srv = ControlServer(
        token=tok,
        run_id="run-ctrl",
        bind_host="127.0.0.1",
        control_port=0,
        expected_nodes=2,
        artifact_root=artifact_dir,
    )
    # Grab an ephemeral port then stop it temporarily, or just use a fresh server after probing wifi!
    direct_port = direct_srv.start()
    direct_srv.stop()

    try:
        ep_direct = AdvertisedEndpoint(
            ip="127.0.0.1", port=direct_port, link_class="direct_ethernet", nic_name="eth0", link_speed_mbps=2500.0
        )
        ep_wifi = AdvertisedEndpoint(
            ip="127.0.0.1", port=wifi_port, link_class="wifi", nic_name="wlan0", link_speed_mbps=300.0
        )

        client1 = ControlClient(token=tok, node_id="worker1", endpoints=[ep_wifi, ep_direct])
        chosen = client1.select_best_endpoint()
        assert chosen == ep_wifi

        # Wrong token rejected with HTTP 401.
        bad_client = ControlClient(token=generate_cluster_token(), node_id="intruder", endpoints=[ep_wifi])
        with pytest.raises(ControlClientError) as exc_info:
            bad_client.register(_make_node(node_id="intruder", port=wifi_port))
        assert exc_info.value.status_code == 401

        # Registration, barrier, and exact FP64 scalar allreduce across coordinator + worker.
        coord_cap = _make_node(node_id="coordinator", role="coordinator", port=wifi_port)
        worker_cap = _make_node(node_id="worker1", role="worker", port=wifi_port)
        r0 = wifi_srv.register_node(coord_cap)
        r1 = client1.register(worker_cap)
        assert r0["rank"] == 0 and r1["rank"] == 1

        with ThreadPoolExecutor(max_workers=2) as pool:
            b0 = pool.submit(wifi_srv.wait_barrier, "b1", "coordinator", expected_participants=2, timeout_sec=5.0)
            b1 = pool.submit(client1.wait_barrier, "b1", expected_participants=2, timeout_sec=5.0)
            assert b0.result(timeout=5.0)[0]
            assert b1.result(timeout=5.0)["ok"]

            ar0 = pool.submit(wifi_srv.allreduce_scalar_f64, "g1", "coordinator", 3.5, op="sum", expected_participants=2)
            ar1 = pool.submit(client1.allreduce_scalar_f64, "g1", 4.5, op="sum", expected_participants=2)
            assert ar0.result(timeout=5.0)[1] == pytest.approx(8.0, abs=1e-12)
            assert ar1.result(timeout=5.0) == pytest.approx(8.0, abs=1e-12)

        # Read-only HF artifact mirror + traversal protection + write rejection.
        downloaded, sha = client1.download_artifact("sub/tokenizer.json", tmp_path / "dl.json")
        assert downloaded.read_text(encoding="utf-8") == sample_file.read_text(encoding="utf-8")
        assert len(sha) == 64

        with pytest.raises(ControlClientError) as trav:
            client1.download_artifact("../secret.txt", tmp_path / "escape.txt")
        assert trav.value.status_code == 403

        status_post, _, _ = client1._raw_request(ep_wifi, "POST", "/v1/artifacts/sub/tokenizer.json", b"hack")
        assert status_post == 405

        # Heartbeat loop piggybacks NodeTelemetry cleanly.
        client1.start_heartbeat_loop(
            lambda: NodeTelemetry(
                node_id="worker1",
                hostname="worker1-host",
                role="worker",
                os_family="linux",
                devices=[
                    DeviceTelemetry(
                        device_index=0,
                        backend="cuda",
                        device_name="RTX 5080",
                        utilization_pct=75.0,
                        mem_used_mb=8000,
                        mem_total_mb=16303,
                        mem_pct=49.1,
                    )
                ],
            ),
            interval_sec=0.05,
        )
        time.sleep(0.18)
        client1.stop_heartbeat_loop()
        assert "worker1" in wifi_srv.get_node_telemetry()
        assert wifi_srv.get_node_telemetry()["worker1"].mem_used_mb == 8000

        # Multi-homed auto-upgrade: bring up direct_ethernet server on direct_port.
        upgraded_srv = ControlServer(token=tok, run_id="run-ctrl", bind_host="127.0.0.1", control_port=direct_port)
        upgraded_srv.start()
        try:
            assert client1.try_upgrade_endpoint() is True
            assert client1.active_endpoint == ep_direct
            assert client1.upgrade_count >= 1
        finally:
            upgraded_srv.stop()
    finally:
        wifi_srv.stop()


# ---------------------------------------------------------------------------
# 6-Stage Fail-Loud Preflight (Live Pass + Full Negative Fail-Loud Matrix)
# ---------------------------------------------------------------------------


def test_preflight_6_stages_pass_and_fail_loud_matrix() -> None:
    tok = generate_cluster_token()
    ctrl_srv = ControlServer(token=tok, run_id="pf-run", bind_host="127.0.0.1", control_port=0, expected_nodes=2)
    ctrl_port = ctrl_srv.start()
    data_srv = NatTcpTransport(rank=0, world_size=2, token=tok, bind_host="127.0.0.1", data_port=0, listen=True)
    try:
        n0 = _make_node(node_id="coord", role="coordinator", port=data_srv.bound_port, link_class="direct_ethernet")
        n1 = _make_node(node_id="worker1", role="worker", port=data_srv.bound_port, link_class="direct_ethernet")
        parity = _make_parity()
        ep = AdvertisedEndpoint(
            ip="127.0.0.1", port=ctrl_port, link_class="direct_ethernet", nic_name="eth0", link_speed_mbps=2500.0
        )
        client = ControlClient(token=tok, node_id="worker1", endpoints=[ep])

        runner = PreflightRunner(
            token=tok,
            expected_nodes=2,
            prefer_qlora=True,
            control_port=ctrl_port,
            data_port=data_srv.bound_port,
            goodput_probe_bytes=256 * 1024,  # Fast loopback probe in unit test.
        )
        res = runner.run(
            nodes=[n0, n1],
            parity_digests={"coord": parity, "worker1": parity},
            control_client=client,
            data_port_target=("127.0.0.1", data_srv.bound_port),
        )
        assert res.passed, res.errors
        assert len(res.stages) == 6
        assert res.transport_config is not None
        assert res.negotiated_precision is not None
        assert res.measured_goodput_mbps > 0.0

        # Stage 1 fail-loud: missing worker without allow_degraded.
        r_missing = run_cluster_preflight(
            token=tok,
            nodes=[n0],
            parity_digests={"coord": parity},
            expected_nodes=2,
            allow_degraded=False,
        )
        assert not r_missing.passed
        assert r_missing.primary_error is not None
        assert r_missing.primary_error.code == "E_MISSING_WORKER"

        # Stage 2 fail-loud: failing backend compute probe.
        r_probe = run_cluster_preflight(
            token=tok,
            nodes=[n0, n1],
            parity_digests={"coord": parity, "worker1": parity},
            remote_probe_results={
                "coord": [BackendProbeResult(True, "cuda", 0, True, True, True)],
                "worker1": [BackendProbeResult(False, "cuda", 0, False, False, False, error="CUDA driver mismatch")],
            },
        )
        assert not r_probe.passed
        assert r_probe.primary_error is not None and r_probe.primary_error.code == "E_BACKEND_PROBE_FAILED"

        # Stage 3 fail-loud: occupied VRAM names exact blocking PIDs.
        busy_worker = _make_node(node_id="worker1", mem_total_mb=16303, mem_free_mb=1200)
        r_vram = run_cluster_preflight(
            token=tok,
            nodes=[n0, busy_worker],
            parity_digests={"coord": parity, "worker1": parity},
            blocking_pids_by_node={
                "worker1": [BlockingProcess(pid=36808, name="rpc-server.exe", mem_mb=12500)]
            },
        )
        assert not r_vram.passed
        assert r_vram.primary_error is not None
        assert r_vram.primary_error.code == "E_VRAM_OCCUPIED"
        assert r_vram.primary_error.blocking_pids[0]["name"] == "rpc-server.exe"
        assert "36808" in r_vram.primary_error.to_cluster_error_string()

        # Stage 4 fail-loud: blocked :29510 data port surfaces LAN bind/allowlist remediation.
        r_port = run_cluster_preflight(
            token=tok,
            nodes=[n0, n1],
            parity_digests={"coord": parity, "worker1": parity},
            injected_link_metrics=LinkProbeMetrics("127.0.0.1", ctrl_port, "lan_ethernet", 1.2, 940.0),
            data_port_target=("127.0.0.1", data_srv.bound_port),
            data_port_probe_fn=lambda ip, port, token: (False, "Connection refused"),
        )
        assert not r_port.passed
        assert r_port.primary_error is not None
        assert r_port.primary_error.code == "E_PORT_BLOCKED"
        assert "allowlisted LAN address" in r_port.primary_error.remediation

        # Stage 5 fail-loud: tokenizer / image parity mismatch names exact differing fields.
        bad_parity = _make_parity(tokenizer_sha="f" * 64, image_digest="sha256:different")
        r_parity = run_cluster_preflight(
            token=tok,
            nodes=[n0, n1],
            parity_digests={"coord": parity, "worker1": bad_parity},
            injected_link_metrics=LinkProbeMetrics("127.0.0.1", ctrl_port, "lan_ethernet", 1.0, 950.0),
        )
        assert not r_parity.passed
        assert r_parity.primary_error is not None
        assert r_parity.primary_error.code == "E_PARITY_MISMATCH"
        assert "tokenizer_sha256" in r_parity.primary_error.message
        assert "container_image_digest" in r_parity.primary_error.message

        # Stage 6 negotiation: Linux docker_host homogeneous CUDA over Ethernet enables collective_fast.
        lh0 = _make_node(node_id="c0", role="coordinator", os_family="linux", runtime_mode="docker_host", backend="cuda")
        lh1 = _make_node(node_id="c1", role="worker", os_family="linux", runtime_mode="docker_host", backend="cuda")
        r_coll = run_cluster_preflight(
            token=tok,
            nodes=[lh0, lh1],
            parity_digests={"c0": parity, "c1": parity},
            injected_link_metrics=LinkProbeMetrics("127.0.0.1", ctrl_port, "direct_ethernet", 0.3, 2400.0),
            torch_dist_nccl_available=True,
        )
        assert r_coll.passed
        assert r_coll.collective_eligible and r_coll.collective_backend == "nccl"
        assert r_coll.transport_config is not None and r_coll.transport_config.mode == "collective_fast"
    finally:
        data_srv.close()
        ctrl_srv.stop()
