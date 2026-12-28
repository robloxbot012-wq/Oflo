"""S5 Fault-Injection & Resilience Unit Tests for ``oflo_train`` (`training-cluster`).

Covers:
1. OFT1 frame CRC32C corruption -> immediate `FrameCorruptionError` (fail-fast) plus
   RFC 3720 parity check (`b"123456789"` -> `0xE3069283`) across both slicing-by-8
   (`<512B`) and NumPy (`>=512B`) implementations.
2. `ControlServer` dead-worker eviction -> `wait_barrier` and `allreduce_scalar_f64`
   wake waiting peers cleanly instead of hanging when a heartbeating worker dies.
3. `ControlClient` circuit breaker & jittered retry on HTTP 503 vs strict fail-fast
   (0 retries, `on_abort` triggered) on HTTP 401/403 and `SecurityError`.
4. `AtomicCheckpointStore`: `_fsync_file` fatal `OSError` re-raises (never silently
   swallowed), and corrupt/stale `latest.json` manifest hash falls back cleanly to
   valid `best/` or `round_N/`.
5. `PrefetchAsyncDataLoader.close()` terminates producer thread cleanly without zombie
   leak; `compute_group_advantages` sanitizes NaN/Inf rewards cleanly.
6. `cli._select_fastest_advertise_ip` respects explicit loopback `--bind-host 127.0.0.1`
   without breaking non-loopback cluster auto-discovery.
"""

from __future__ import annotations

import errno
import json
import os
import threading
import time
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import torch

from oflo_train.cli import _select_fastest_advertise_ip
from oflo_train.control.client import ControlClient, ControlClientError
from oflo_train.control.server import ControlServer
from oflo_train.engine.data import PrefetchAsyncDataLoader
from oflo_train.engine.loop_supervisor import AtomicCheckpointStore, _fsync_file
from oflo_train.engine.workloads import compute_group_advantages
from oflo_train.schemas import (
    AdvertisedEndpoint,
    DeviceDescriptor,
    NodeCapability,
    NodeTelemetry,
)
from oflo_train.security import SecurityError, generate_cluster_token
from oflo_train.transport import nat_tcp
from oflo_train.transport.nat_tcp import (
    FRAME_HEADER_SIZE,
    FrameCorruptionError,
    compute_crc32c,
    pack_frame_header,
    unpack_frame_header,
)


def _make_endpoint(port: int = 29500) -> AdvertisedEndpoint:
    return AdvertisedEndpoint(
        ip="127.0.0.1",
        port=port,
        link_class="lan_ethernet",
        nic_name="primary",
        link_speed_mbps=1000.0,
    )


def _make_node_cap(node_id: str, role: str, port: int = 29500) -> NodeCapability:
    dev = DeviceDescriptor(
        device_index=0,
        backend="cpu",
        device_name="CPU",
        device_uuid=f"{node_id}-cpu-0",
        arch_tag="cpu",
        mem_total_mb=4096,
        mem_free_mb=3072,
        supports_bf16=False,
        mem_ceiling_ratio=0.80,
    )
    return NodeCapability(
        node_id=node_id,
        hostname=node_id,
        role=role,  # type: ignore[arg-type]
        os_family="linux",
        runtime_mode="native",
        devices=[dev],
        ram_total_mb=4096,
        ram_free_mb=3072,
        advertised_endpoints=[_make_endpoint(port=port)],
        container_image_digest="dev",
        torch_version=torch.__version__,
    )


def _make_telemetry(node_id: str, role: str = "worker") -> NodeTelemetry:
    return NodeTelemetry(
        node_id=node_id,
        hostname=node_id,
        role=role,  # type: ignore[arg-type]
        backend="cpu",
        device_name="CPU",
        link_class="lan_ethernet",
    )


# ---------------------------------------------------------------------------
# 1. OFT1 Frame CRC32C Corruption & RFC 3720 Parity (slice-8 vs NumPy)
# ---------------------------------------------------------------------------


def test_oft1_crc32c_rfc3720_parity_and_frame_corruption_fail_fast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # RFC 3720 Section B.4 canonical check value for ASCII "123456789"
    check_bytes = b"123456789"
    expected_rfc3720 = 0xE3069283

    # Verify public entrypoint (may use C extension, NumPy, or slice-8)
    assert compute_crc32c(check_bytes) == expected_rfc3720

    # Force pure-Python/NumPy fallback paths by disabling optional C extension
    monkeypatch.setattr(nat_tcp, "_crc32c_fn", None)

    # Slicing-by-8 (< 512B) exact RFC 3720 check
    slice8_rfc = (nat_tcp._crc32c_slice8_raw(memoryview(check_bytes), 0xFFFFFFFF) ^ 0xFFFFFFFF) & 0xFFFFFFFF
    assert slice8_rfc == expected_rfc3720
    assert compute_crc32c(check_bytes) == expected_rfc3720

    # Cross-check slicing-by-8 (<512B) vs NumPy (>=512B) across multiple sizes
    # including unaligned tails, multi-tile sizes, and boundary sizes
    assert nat_tcp._NP_CRC32C_STATE is not None, "NumPy CRC32C tables should be available in test venv"
    for size in (512, 513, 1024, 4097, 65537):
        buf = bytes((i * 131 + 17) & 0xFF for i in range(size))
        mv = memoryview(buf)
        via_slice8 = (nat_tcp._crc32c_slice8_raw(mv, 0xFFFFFFFF) ^ 0xFFFFFFFF) & 0xFFFFFFFF
        via_numpy = nat_tcp._crc32c_numpy(mv)
        via_dispatch = compute_crc32c(buf)
        assert via_numpy == via_slice8, f"CRC32C mismatch at size={size}: numpy={via_numpy:#x} vs slice8={via_slice8:#x}"
        assert via_dispatch == via_slice8

    # Also verify NumPy path matches RFC 3720 when padded with leading/trailing known data
    # and verify OFT1 header pack/unpack fail-fast on bit flips & bad magic/length
    hdr = pack_frame_header(
        msg_type=1,
        channel=0,
        flags=0,
        seq_id=42,
        step_id=7,
        microbatch_id=3,
        chunk_index=0,
        total_chunks=1,
        payload_len=128,
    )
    assert len(hdr) == FRAME_HEADER_SIZE
    decoded = unpack_frame_header(hdr)
    assert decoded.seq_id == 42
    assert decoded.step_id == 7
    assert decoded.payload_len == 128

    # Flip a single bit in the header body -> immediate FrameCorruptionError
    corrupted_body = bytearray(hdr)
    corrupted_body[12] ^= 0x01
    with pytest.raises(FrameCorruptionError, match="CRC32C mismatch"):
        unpack_frame_header(corrupted_body)

    # Flip a single bit in the CRC32C trailer itself -> immediate FrameCorruptionError
    corrupted_crc = bytearray(hdr)
    corrupted_crc[-1] ^= 0x80
    with pytest.raises(FrameCorruptionError, match="CRC32C mismatch"):
        unpack_frame_header(corrupted_crc)

    # Corrupt magic bytes -> immediate FrameCorruptionError
    corrupted_magic = bytearray(hdr)
    corrupted_magic[0:4] = b"BAD!"
    with pytest.raises(FrameCorruptionError, match="Invalid OFT1 magic"):
        unpack_frame_header(corrupted_magic)

    # Truncated header -> immediate FrameCorruptionError
    with pytest.raises(FrameCorruptionError, match="Expected 40-byte"):
        unpack_frame_header(hdr[:-1])


# ---------------------------------------------------------------------------
# 2. ControlServer Dead-Worker Eviction Wakes Barrier & Allreduce Waiters
# ---------------------------------------------------------------------------


def test_control_server_dead_worker_eviction_wakes_barrier_and_allreduce() -> None:
    token = generate_cluster_token()
    srv = ControlServer(
        token=token,
        run_id="run-dead-worker-evict",
        coordinator_node_id="coord-0",
        expected_nodes=2,
        worker_heartbeat_timeout_sec=0.15,
    )
    srv.register_node(_make_node_cap("coord-0", "coordinator"))
    srv.register_node(_make_node_cap("worker-1", "worker"))
    # Establish worker-1 as an actively heartbeating worker so eviction tracks it
    srv.update_heartbeat(_make_telemetry("worker-1", "worker"))

    barrier_out: dict[str, Any] = {}
    reduce_out: dict[str, Any] = {}

    def _run_barrier() -> None:
        t0 = time.monotonic()
        ok, participants, reason = srv.wait_barrier(
            "barrier-round-1",
            "coord-0",
            expected_participants=2,
            timeout_sec=10.0,
        )
        barrier_out["ok"] = ok
        barrier_out["participants"] = participants
        barrier_out["reason"] = reason
        barrier_out["elapsed"] = time.monotonic() - t0

    def _run_allreduce() -> None:
        t0 = time.monotonic()
        ok, val, reason = srv.allreduce_scalar_f64(
            "reduce-round-1",
            "coord-0",
            2.5,
            op="sum",
            expected_participants=2,
            timeout_sec=10.0,
        )
        reduce_out["ok"] = ok
        reduce_out["val"] = val
        reduce_out["reason"] = reason
        reduce_out["elapsed"] = time.monotonic() - t0

    t_bar = threading.Thread(target=_run_barrier, daemon=True)
    t_red = threading.Thread(target=_run_allreduce, daemon=True)
    t_bar.start()
    t_red.start()

    t_bar.join(timeout=3.0)
    t_red.join(timeout=3.0)

    assert not t_bar.is_alive(), "wait_barrier hung instead of waking on dead-worker eviction"
    assert not t_red.is_alive(), "allreduce_scalar_f64 hung instead of waking on dead-worker eviction"

    assert barrier_out["ok"] is False
    assert "worker-1" in barrier_out["reason"] and "evicted" in barrier_out["reason"].lower()
    assert barrier_out["elapsed"] < 2.5

    assert reduce_out["ok"] is False
    assert reduce_out["val"] is None
    assert "worker-1" in reduce_out["reason"] and "evicted" in reduce_out["reason"].lower()
    assert reduce_out["elapsed"] < 2.5


# ---------------------------------------------------------------------------
# 3. ControlClient Circuit Breaker & Jittered Retry vs Fail-Fast (401/403/SecurityError)
# ---------------------------------------------------------------------------


def test_control_client_circuit_breaker_and_retry_on_503_vs_fail_fast_auth_and_security(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = generate_cluster_token()
    ep = _make_endpoint(port=29500)

    # --- A. HTTP 503 jittered retries + circuit breaker OPEN -> cooldown -> CLOSED ---
    client = ControlClient(
        token=token,
        node_id="worker-cb",
        endpoints=[ep],
        timeout_sec=5.0,
        max_retries=2,
        backoff_base_sec=0.005,
        backoff_max_sec=0.02,
        circuit_failure_threshold=3,
        circuit_cooldown_sec=0.12,
    )
    attempts = 0
    sleep_calls: list[float] = []

    def _fake_503(*_args: Any, **_kwargs: Any) -> tuple[int, dict[str, str], bytes]:
        nonlocal attempts
        attempts += 1
        return 503, {}, b'{"error":"service unavailable"}'

    monkeypatch.setattr(client, "_raw_request", _fake_503)
    real_sleep = time.sleep
    monkeypatch.setattr(time, "sleep", lambda s: sleep_calls.append(float(s)))

    # First call: 1 initial attempt + 2 retries = 3 failures -> hits failure_threshold=3 and trips OPEN
    with pytest.raises(ControlClientError) as exc_503:
        client._request_json("GET", "/v1/plan")
    assert exc_503.value.status_code == 503
    assert attempts == 3
    assert len(sleep_calls) == 2
    assert all(0.0 < s <= 0.02 for s in sleep_calls)

    # While circuit is OPEN, immediate call MUST fast-fail with 0 network attempts
    attempts_before_open = attempts
    with pytest.raises(ControlClientError, match="Circuit breaker OPEN"):
        client._request_json("GET", "/v1/plan")
    assert attempts == attempts_before_open

    # Wait past cooldown -> circuit recovers on HTTP 200 and closes
    real_sleep(0.15)
    monkeypatch.setattr(
        client,
        "_raw_request",
        lambda *_a, **_kw: (200, {}, b'{"ok":true}'),
    )
    assert client._request_json("GET", "/v1/plan") == {"ok": True}
    client.close()

    # --- B. HTTP 401 and 403 -> strict fail-fast (0 retries), never trips breaker, triggers on_abort ---
    for fail_status in (401, 403):
        auth_client = ControlClient(
            token=token,
            node_id=f"worker-{fail_status}",
            endpoints=[ep],
            timeout_sec=5.0,
            max_retries=3,
            backoff_base_sec=0.01,
            circuit_failure_threshold=1,
            circuit_cooldown_sec=10.0,
        )
        call_count = 0

        def _fake_auth_fail(*_a: Any, _st: int = fail_status, **_kw: Any) -> tuple[int, dict[str, str], bytes]:
            nonlocal call_count
            call_count += 1
            return _st, {}, b'{"error":"auth rejected"}'

        monkeypatch.setattr(auth_client, "_raw_request", _fake_auth_fail)
        with pytest.raises(ControlClientError) as exc_auth:
            auth_client._request_json("GET", "/v1/plan")
        assert exc_auth.value.status_code == fail_status
        assert call_count == 1, f"HTTP {fail_status} must fail fast with 0 retries, got {call_count} attempts"

        # Circuit breaker must NOT have been tripped by 401/403
        assert auth_client._circuit_remaining_open_sec(ep) == 0.0

        # Heartbeat loop MUST stop and invoke on_abort on 401/403
        abort_evt = threading.Event()
        auth_client.start_heartbeat_loop(
            lambda: _make_telemetry(f"worker-{fail_status}"),
            interval_sec=0.05,
            on_abort=abort_evt.set,
            auto_upgrade_every_n=0,
        )
        assert abort_evt.wait(timeout=2.0), f"Heartbeat loop did not trigger on_abort on HTTP {fail_status}"
        assert auth_client._hb_stop.is_set()
        auth_client.close()

    # --- C. SecurityError -> strict fail-fast (0 retries), propagates directly, triggers on_abort ---
    sec_client = ControlClient(
        token=token,
        node_id="worker-sec",
        endpoints=[ep],
        timeout_sec=5.0,
        max_retries=3,
        backoff_base_sec=0.01,
        circuit_failure_threshold=1,
    )
    sec_calls = 0

    def _raise_security(*_a: Any, **_kw: Any) -> tuple[int, dict[str, str], bytes]:
        nonlocal sec_calls
        sec_calls += 1
        raise SecurityError("tampered HMAC signature")

    monkeypatch.setattr(sec_client, "_raw_request", _raise_security)
    with pytest.raises(SecurityError, match="tampered HMAC"):
        sec_client._request_json("GET", "/v1/plan")
    assert sec_calls == 1, f"SecurityError must fail fast with 0 retries, got {sec_calls} attempts"

    sec_abort = threading.Event()
    sec_client.start_heartbeat_loop(
        lambda: _make_telemetry("worker-sec"),
        interval_sec=0.05,
        on_abort=sec_abort.set,
        auto_upgrade_every_n=0,
    )
    assert sec_abort.wait(timeout=2.0), "Heartbeat loop did not trigger on_abort on SecurityError"
    assert sec_client._hb_stop.is_set()
    sec_client.close()


# ---------------------------------------------------------------------------
# 4. AtomicCheckpointStore: _fsync_file Fatal OSError & Corrupt/Stale latest.json Fallback
# ---------------------------------------------------------------------------


def test_fsync_file_reraises_fatal_oserror_and_checkpoint_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "weights.bin"
    target.write_bytes(b"payload")

    # Fatal EIO must re-raise immediately (never silently swallowed)
    with mock.patch("os.fsync", side_effect=OSError(errno.EIO, "disk I/O failure")) as m_fsync:
        with pytest.raises(OSError) as exc_io:
            _fsync_file(target, attempts=4, base_delay=0.001)
        assert exc_io.value.errno == errno.EIO
        assert m_fsync.call_count == 1

    # Persistent PermissionError must exhaust retries and re-raise (never swallowed)
    with mock.patch("os.fsync", side_effect=PermissionError(errno.EACCES, "locked")) as m_perm:
        with pytest.raises(PermissionError):
            _fsync_file(target, attempts=3, base_delay=0.001)
        assert m_perm.call_count == 3

    # Non-fsyncable descriptor (EINVAL) is logged and safely tolerated
    with mock.patch("os.fsync", side_effect=OSError(errno.EINVAL, "not fsyncable")):
        _fsync_file(target, attempts=2, base_delay=0.001)

    # AtomicCheckpointStore stale/corrupt latest.json manifest hash fallback
    store = AtomicCheckpointStore(tmp_path / "run_ckpt", keep_last_rounds=4)
    cfg = {"r": 4, "lora_alpha": 8, "target_modules": ["q_proj"]}
    lora_key = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
    lora_b_key = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"
    sd_r1 = {
        lora_key: torch.ones((2, 2), dtype=torch.float32) * 1.0,
        lora_b_key: torch.ones((2, 2), dtype=torch.float32) * 0.5,
    }
    sd_r2 = {
        lora_key: torch.ones((2, 2), dtype=torch.float32) * 2.0,
        lora_b_key: torch.ones((2, 2), dtype=torch.float32) * 1.5,
    }

    store.save_round(1, sd_r1, cfg, {"round": 1, "global_step": 10})
    store.promote_to_best(
        round_num=1,
        adapter_state_dict=sd_r1,
        adapter_config=cfg,
        loop_state={"round": 1, "global_step": 10},
        eval_loss=1.25,
    )
    store.save_round(2, sd_r2, cfg, {"round": 2, "global_step": 20})

    # Case A: Tamper latest.json with a stale/wrong latest_manifest_sha256 AND corrupt round_2 payload
    latest_path = store.latest_pointer_path
    ptr = json.loads(latest_path.read_text(encoding="utf-8"))
    ptr["latest_manifest_sha256"] = "0" * 64
    latest_path.write_text(json.dumps(ptr), encoding="utf-8")
    (store.round_dir(2) / "adapter_model.safetensors").write_bytes(b"corrupted-safetensors")

    recovered_r1 = store.load_latest_valid()
    assert recovered_r1 is not None
    assert recovered_r1.round == 1
    assert torch.allclose(recovered_r1.adapter_state_dict[lora_key], sd_r1[lora_key])

    # Case B: Corrupt round_1 too AND write invalid JSON to latest.json -> falls back cleanly to best/
    (store.round_dir(1) / "manifest.json").write_text("{truncated-json", encoding="utf-8")
    latest_path.write_text("{corrupt-latest-pointer", encoding="utf-8")

    recovered_best = store.load_latest_valid()
    assert recovered_best is not None
    assert recovered_best.checkpoint_dir.resolve() == store.best_dir.resolve()
    assert recovered_best.round == 1
    assert torch.allclose(recovered_best.adapter_state_dict[lora_key], sd_r1[lora_key])


# ---------------------------------------------------------------------------
# 5. PrefetchAsyncDataLoader.close() Thread Cleanup & compute_group_advantages NaN/Inf
# ---------------------------------------------------------------------------


def test_prefetch_async_dataloader_close_has_no_zombie_thread_leak() -> None:
    dataset = list(range(500))
    loader = PrefetchAsyncDataLoader(
        dataset,
        batch_size=4,
        prefetch_factor=2,
        pin_memory=False,
    )
    it = iter(loader)
    first_batch = next(it)
    assert len(first_batch) == 4

    worker_thread = loader._active_worker
    assert worker_thread is not None
    # Give producer a moment to fill prefetch buffer and block on queue.put
    time.sleep(0.05)

    loader.close()
    assert loader._active_worker is None
    assert not worker_thread.is_alive(), "Prefetch producer thread leaked as a zombie after close()"

    # Also verify context-manager exit terminates worker cleanly
    with PrefetchAsyncDataLoader(dataset, batch_size=4, prefetch_factor=2, pin_memory=False) as ctx_loader:
        ctx_it = iter(ctx_loader)
        _ = next(ctx_it)
        ctx_worker = ctx_loader._active_worker
        assert ctx_worker is not None
    assert ctx_loader._active_worker is None
    assert not ctx_worker.is_alive()


def test_compute_group_advantages_sanitizes_nan_and_inf_rewards() -> None:
    rewards = torch.tensor(
        [
            float("nan"),
            float("inf"),
            float("-inf"),
            4.0,  # Group 0: sanitized to [0, 0, 0, 4] -> finite non-zero advantages
            float("nan"),
            float("inf"),
            float("-inf"),
            0.0,  # Group 1: sanitized to [0, 0, 0, 0] -> zero-variance -> all 0.0
            2.0,
            2.0,
            2.0,
            2.0,  # Group 2: exact zero-variance -> all 0.0
        ],
        dtype=torch.float32,
    )
    adv = compute_group_advantages(rewards, group_size=4)
    assert adv.shape == (12,)
    assert torch.isfinite(adv).all(), f"Non-finite advantages leaked: {adv}"
    # Group 0: element 3 had positive reward 4.0 while sanitized peers were 0.0
    assert adv[3] > 0.0
    assert adv[0] < 0.0 and adv[1] < 0.0 and adv[2] < 0.0
    # Group 1 & Group 2: zero-variance groups yield exact 0.0
    assert torch.all(adv[4:8] == 0.0)
    assert torch.all(adv[8:12] == 0.0)


# ---------------------------------------------------------------------------
# 6. CLI Loopback Advertise-IP Selection Safety
# ---------------------------------------------------------------------------


def test_select_fastest_advertise_ip_respects_loopback_bind_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lan_ep = AdvertisedEndpoint(
        ip="192.168.137.2",
        port=29500,
        link_class="direct_ethernet",
        nic_name="Ethernet",
        link_speed_mbps=1000.0,
    )
    monkeypatch.setattr(
        "oflo_train.cli._discover_ranked_local_endpoints",
        lambda _port, preferred_ip=None: [lan_ep],
    )

    # Loopback-bound coordinator MUST keep 127.0.0.1 even when expected_nodes > 1
    assert _select_fastest_advertise_ip("127.0.0.1", expected_nodes=2, bind_host="127.0.0.1") == "127.0.0.1"
    assert _select_fastest_advertise_ip(None, expected_nodes=2, bind_host="127.0.0.1") == "127.0.0.1"

    # Wildcard-bound multi-node coordinator MUST still select fastest physical LAN NIC
    assert _select_fastest_advertise_ip(None, expected_nodes=2, bind_host="0.0.0.0") == "192.168.137.2"
    assert _select_fastest_advertise_ip("127.0.0.1", expected_nodes=2, bind_host="0.0.0.0") == "192.168.137.2"
    assert _select_fastest_advertise_ip("192.168.1.50", expected_nodes=2, bind_host="0.0.0.0") == "192.168.1.50"
