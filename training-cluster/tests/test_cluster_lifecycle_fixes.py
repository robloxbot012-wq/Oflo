"""Regression tests for Slice 5 cluster training lifecycle, lock, stop, and DiLoCo fixes."""
from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

import pytest

from oflo_train.oflo_bridge import OfloStatusBridge, RunLockError, RunLockManager


def test_cluster_training_active_cleared_on_terminal_states(tmp_path: Path) -> None:
    status_path = tmp_path / "training-status.json"
    bridge = OfloStatusBridge(status_path, run_id="run-1")

    active_snap = {
        "run_id": "run-1",
        "state": "running",
        "parallelism_mode": "weighted_diloco",
        "step": 16,
        "total_steps": 32,
        "nodes": [
            {"node_id": "coord", "hostname": "host-a", "mem_total_mb": 16384},
            {"node_id": "worker-1", "hostname": "host-b", "mem_total_mb": 24576},
        ],
    }
    res_active = bridge.write_snapshot(active_snap, fresh_session=True)
    assert res_active["clusterTrainingActive"] is True

    for term_state in ("completed", "failed", "error", "idle", "stopped"):
        res_term = bridge.write_snapshot({**active_snap, "state": term_state})
        assert res_term["clusterTrainingActive"] is False, f"expected False for state={term_state}"


def test_fresh_session_resets_stale_training_status(tmp_path: Path) -> None:
    status_path = tmp_path / "training-status.json"
    status_path.write_text(
        json.dumps(
            {
                "state": "completed",
                "globalStep": 32,
                "completedRounds": 4,
                "round": 4,
                "lossHistory": [2.5, 2.0, 1.5],
                "lossStepIndices": [1, 2, 3],
                "bestEvalLoss": 1.23,
                "rollbackCount": 3,
                "clusterTrainingActive": True,
            }
        ),
        encoding="utf-8",
    )
    bridge = OfloStatusBridge(status_path, run_id="run-new")
    res = bridge.write_snapshot(
        {
            "run_id": "run-new",
            "state": "starting",
            "parallelism_mode": "solo",
            "step": 0,
            "total_steps": 10,
            "nodes": [],
        },
        fresh_session=True,
    )
    assert res["completedRounds"] == 0
    assert res["round"] == 0
    assert res["lossHistory"] == []
    assert res["bestEvalLoss"] is None
    assert res["rollbackCount"] == 0
    assert res["clusterTrainingActive"] is False


def test_run_lock_ignores_self_pid_and_stale_container_pid1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock_path = tmp_path / "run-lock.json"

    # Case 1: Lock holds our own PID from a previous run (e.g., container PID 1 after SIGKILL/restart)
    lock_path.write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "hostPid": os.getpid(),
                "containerPid": os.getpid(),
                "runId": "old-crashed-run",
                "updatedUtc": datetime.now(timezone.utc).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    mgr = RunLockManager(tmp_path, "new-run-1")
    payload = mgr.acquire()
    assert payload["runId"] == "new-run-1"
    mgr.release()
    assert not lock_path.exists()

    # Case 2: Stale container PID-1 lock checked from a different PID
    stale_ts = (datetime.now(timezone.utc) - timedelta(seconds=300)).isoformat()
    lock_path.write_text(
        json.dumps(
            {
                "pid": 1,
                "hostPid": 1,
                "containerPid": 1,
                "runId": "old-pid1-run",
                "updatedUtc": stale_ts,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("oflo_train.oflo_bridge.is_pid_alive", lambda pid: True)
    mgr2 = RunLockManager(tmp_path, "new-run-2")
    payload2 = mgr2.acquire()
    assert payload2["runId"] == "new-run-2"
    mgr2.release()

    # Case 3: Genuine other live PID still raises RunLockError
    other_pid = os.getpid() + 12345
    lock_path.write_text(
        json.dumps(
            {
                "pid": other_pid,
                "hostPid": other_pid,
                "containerPid": other_pid,
                "runId": "live-other-run",
                "updatedUtc": datetime.now(timezone.utc).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    mgr3 = RunLockManager(tmp_path, "new-run-3")
    with pytest.raises(RunLockError):
        mgr3.acquire()


def test_bidirectional_stop_between_shutdown_and_control_server() -> None:
    pytest.importorskip("pydantic")
    pytest.importorskip("torch")
    from oflo_train.cli import GracefulShutdownController
    from oflo_train.control.server import ControlServer
    from oflo_train.security import generate_cluster_token

    token = generate_cluster_token()
    shutdown = GracefulShutdownController()
    ctrl_srv = ControlServer(
        token=token,
        run_id="run-stop-test",
        control_port=0,
        expected_nodes=2,
        on_stop=lambda: shutdown.trigger("control_stop"),
    )
    shutdown.set_on_stop(ctrl_srv.request_stop)

    t0 = time.monotonic()

    def _delayed_stop() -> None:
        time.sleep(0.05)
        shutdown.trigger("SIGTERM")

    th = threading.Thread(target=_delayed_stop, daemon=True)
    th.start()
    joined = ctrl_srv.wait_for_nodes(expected_nodes=2, timeout_sec=10.0)
    elapsed = time.monotonic() - t0
    th.join(timeout=1.0)
    assert joined == []
    assert ctrl_srv.abort_requested is True
    assert elapsed < 2.0

    # Reverse direction: ControlServer.request_stop() triggers shutdown without recursion
    shutdown2 = GracefulShutdownController()
    ctrl_srv2 = ControlServer(
        token=token,
        run_id="run-stop-test-2",
        control_port=0,
        expected_nodes=2,
        on_stop=lambda: shutdown2.trigger("control_stop"),
    )
    shutdown2.set_on_stop(ctrl_srv2.request_stop)
    ctrl_srv2.request_stop()
    assert shutdown2.stop_event.is_set() is True
    assert shutdown2.signal_received == "control_stop"

    # Pre-triggered shutdown invokes set_on_stop immediately
    shutdown3 = GracefulShutdownController()
    shutdown3.trigger("SIGINT")
    called = []
    shutdown3.set_on_stop(lambda: called.append(True))
    assert called == [True]


def test_register_node_seeds_heartbeat_for_dead_worker_eviction() -> None:
    pytest.importorskip("pydantic")
    from oflo_train.control.server import ControlServer
    from oflo_train.schemas import DeviceDescriptor, NodeCapability
    from oflo_train.security import generate_cluster_token

    token = generate_cluster_token()
    ctrl_srv = ControlServer(
        token=token,
        run_id="run-evict-test",
        control_port=0,
        expected_nodes=2,
        worker_heartbeat_timeout_sec=0.05,
    )
    cap = NodeCapability(
        node_id="worker-dead-early",
        hostname="worker-dead-early",
        role="worker",
        os_family="linux",
        runtime_mode="native",
        devices=[
            DeviceDescriptor(
                device_index=0,
                backend="cpu",
                device_name="test-cpu",
                device_uuid="cpu-test-0",
                arch_tag="cpu",
                mem_total_mb=8192,
                mem_free_mb=6144,
                supports_bf16=False,
                mem_ceiling_ratio=0.80,
            )
        ],
        ram_total_mb=8192,
        ram_free_mb=6144,
        advertised_endpoints=[
            {
                "ip": "127.0.0.1",
                "port": 29500,
                "link_class": "lan_ethernet",
                "nic_name": "lo",
                "link_speed_mbps": 1000.0,
            }
        ],
        container_image_digest="dev",
        torch_version="2.0",
    )
    ctrl_srv.register_node(cap)
    evicted = ctrl_srv.evict_dead_workers(now=time.monotonic() + 1.0)
    assert "worker-dead-early" in evicted


def test_diloco_run_round_excludes_nan_quarantined_steps() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from oflo_train.engine.diloco import WeightedDiLoCoEngine
    from oflo_train.engine.loop_supervisor import NanGuard

    class _DummyTransport:
        def __init__(self) -> None:
            self.rank = 0
            self.world_size = 1
            self._min_step_id = 0

        def advance_step(self, step_id: int) -> None:
            self._min_step_id = max(self._min_step_id, step_id)

        def gather_state_dict(self, state_dict: Mapping[str, Any], **_kw: Any) -> dict[int, dict[str, Any]]:
            return {0: {k: v.clone() for k, v in state_dict.items()}}

        def broadcast_state_dict(self, state_dict: Mapping[str, Any] | None, **_kw: Any) -> dict[str, Any]:
            assert state_dict is not None
            return {k: v.clone() for k, v in state_dict.items()}

        def allreduce_scalar_f64(self, value: float, **_kw: Any) -> float:
            return float(value)

    model = nn.Linear(4, 4, bias=False)
    transport = _DummyTransport()
    nan_guard = NanGuard(lr_backoff_factor=0.5, min_lr=1e-7)
    eng = WeightedDiLoCoEngine(
        model,
        transport,  # type: ignore[arg-type]
        h_sync=2,
        micro_batch_size=1,
        grad_accum_steps=1,
        coll_codec="fp32_raw",
        nan_guard=nan_guard,
    )

    step_calls = [0]

    def _step_fn(_m: nn.Module, _batch: Any, _opt: torch.optim.Optimizer) -> Mapping[str, Any]:
        step_calls[0] += 1
        if step_calls[0] == 1:
            return {"loss": float("nan"), "grad_norm": float("inf"), "tokens": 4}
        return {"loss": 1.25, "grad_norm": 0.5, "tokens": 4}

    res = eng.run_round([{"x": 1}, {"x": 2}], round_idx=1, step_fn=_step_fn)
    assert res.loss == pytest.approx(1.25)
    assert res.grad_norm == pytest.approx(0.5)
