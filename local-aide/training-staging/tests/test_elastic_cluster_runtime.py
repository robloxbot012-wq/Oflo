#!/usr/bin/env python3
"""
Unit and integration tests for Unified Warm-Model Continuous + Dynamic DiLoCo Training
and 3-Tier Worker Execution (`full_gpu`, native Unsloth `cpu_offload`, `eval_offload`).
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

TESTS_DIR = Path(__file__).resolve().parent
STAGING_DIR = TESTS_DIR.parent
if str(STAGING_DIR) not in sys.path:
    sys.path.insert(0, str(STAGING_DIR))

import cluster_client as cc  # noqa: E402
import cluster_trainer as ct  # noqa: E402
import cluster_worker_runner as cwr  # noqa: E402
import continuous_trainer as cont  # noqa: E402
import train_lora  # noqa: E402


class MockControlPlaneState:
    """In-memory mock of Rust :11438 unified control plane for deterministic tests."""

    def __init__(self, token: str = "secret-oflo-token") -> None:
        self.token = token
        self.lock = threading.Lock()
        self.round_plans: Dict[int, Dict[str, Any]] = {}
        self.shards: Dict[Tuple[int, str], bytes] = {}
        self.tamper_shard_sha: set[Tuple[int, str]] = set()
        self.deltas: Dict[int, Dict[str, Dict[str, Any]]] = {}
        self.dropped_by_round: Dict[int, List[str]] = {}
        self.barrier_delay_sec: Dict[int, float] = {}
        self.checkpoints: Dict[int, Dict[str, Any]] = {}
        self.workunits_queue: List[Dict[str, Any]] = []
        self.workunits_completed: Dict[str, Dict[str, Any]] = {}
        self.worker_phases: List[Dict[str, Any]] = []

    def configure_round(
        self,
        round_num: int,
        *,
        participants: List[Dict[str, Any]],
        is_solo: Optional[bool] = None,
        dropped_nodes: Optional[List[str]] = None,
        tier3_nodes: Optional[List[str]] = None,
        lora_r: int = 16,
        lora_alpha: int = 16,
        target_modules: Optional[List[str]] = None,
        barrier_delay_sec: float = 0.0,
        server_profile: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self.lock:
            self.round_plans[round_num] = {
                "round": round_num,
                "isSolo": bool(len(participants) <= 1) if is_solo is None else bool(is_solo),
                "serverProfile": dict(server_profile or {"batchSize": 2, "syncEverySteps": 4}),
                "participants": list(participants),
                "tier3Nodes": list(tier3_nodes or []),
                "loraR": int(lora_r),
                "loraAlpha": int(lora_alpha),
                "targetModules": list(target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"]),
            }
            if dropped_nodes is not None:
                self.dropped_by_round[round_num] = list(dropped_nodes)
            if barrier_delay_sec > 0:
                self.barrier_delay_sec[round_num] = float(barrier_delay_sec)

    def put_shard(self, round_num: int, node_id: str, rows: List[Dict[str, Any]]) -> str:
        raw = ("\n".join(json.dumps(r) for r in rows) + "\n").encode("utf-8")
        with self.lock:
            self.shards[(round_num, node_id)] = raw
        return hashlib.sha256(raw).hexdigest()


class MockControlPlaneServer:
    """Real localhost HTTP server implementing the locked :11438 canonical wire contract."""

    def __init__(self, state: MockControlPlaneState) -> None:
        self.state = state
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.url: str = ""

    def start(self) -> str:
        state = self.state

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _check_auth(self) -> bool:
                if not state.token:
                    return True
                auth = self.headers.get("Authorization", "")
                if auth != f"Bearer {state.token}":
                    self._send_json(401, {"error": "unauthorized"})
                    return False
                return True

            def _send_json(self, code: int, obj: Any) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _read_body(self) -> bytes:
                length = int(self.headers.get("Content-Length") or 0)
                return self.rfile.read(length) if length > 0 else b""

            def do_GET(self) -> None:
                if not self._check_auth():
                    return
                parsed = urlparse(self.path)
                path = parsed.path

                # GET /oflo/cluster/train/rounds/{round}/shard/{node_id}
                m_shard = re.fullmatch(r"/oflo/cluster/train/rounds/(\d+)/shard/([^/]+)", path)
                if m_shard:
                    rd = int(m_shard.group(1))
                    nid = m_shard.group(2)
                    with state.lock:
                        raw = state.shards.get((rd, nid))
                        tamper = (rd, nid) in state.tamper_shard_sha
                    if raw is None:
                        self._send_json(404, {"error": f"shard not found for round={rd} node={nid}"})
                        return
                    sha = ("0" * 64) if tamper else hashlib.sha256(raw).hexdigest()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.send_header("X-Oflo-Sha256", sha)
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                # GET /oflo/cluster/train/rounds/{round}/barrier?waitSec=5
                m_bar = re.fullmatch(r"/oflo/cluster/train/rounds/(\d+)/barrier", path)
                if m_bar:
                    rd = int(m_bar.group(1))
                    qs = parse_qs(parsed.query)
                    _wait_sec = int(qs.get("waitSec", ["5"])[0])
                    with state.lock:
                        delay = state.barrier_delay_sec.get(rd, 0.0)
                    if delay > 0:
                        time.sleep(min(delay, 1.5))
                    with state.lock:
                        plan = state.round_plans.get(rd, {})
                        expected = [
                            str(p.get("nodeId") if isinstance(p, dict) else p)
                            for p in (plan.get("participants") or [])
                        ]
                        rd_deltas = dict(state.deltas.get(rd, {}))
                        dropped = list(state.dropped_by_round.get(rd, []))
                    completed = sorted(rd_deltas.keys())
                    dropped_set = set(dropped)
                    completed_set = set(completed)
                    pending = [nid for nid in expected if nid not in completed_set and nid not in dropped_set]
                    ready = len(pending) == 0 and len(completed) >= 1
                    deltas_out = []
                    for nid, entry in rd_deltas.items():
                        deltas_out.append(
                            {
                                "nodeId": nid,
                                "nodeMode": "server" if "server" in nid.lower() else "worker",
                                "sampleCount": entry["sampleCount"],
                                "stepsCompleted": entry["stepsCompleted"],
                                "stepsPerSec": entry["stepsPerSec"],
                                "sha256": entry["sha256"],
                                "format": entry["format"],
                                "payloadBase64": base64.b64encode(entry["bytes"]).decode("ascii"),
                            }
                        )
                    self._send_json(
                        200,
                        {
                            "round": rd,
                            "readyToMerge": ready,
                            "pendingNodes": pending,
                            "completedNodes": completed,
                            "droppedNodes": dropped,
                            "deltas": deltas_out,
                        },
                    )
                    return

                # GET /oflo/cluster/train/rounds/{round}/checkpoint
                m_ckpt = re.fullmatch(r"/oflo/cluster/train/rounds/(\d+)/checkpoint", path)
                if m_ckpt:
                    rd = int(m_ckpt.group(1))
                    with state.lock:
                        ckpt = state.checkpoints.get(rd)
                    if ckpt is None:
                        self._send_json(404, {"error": f"checkpoint not found for round={rd}"})
                        return
                    raw = ckpt["bytes"]
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("X-Oflo-Sha256", ckpt["sha256"])
                    self.send_header("X-Oflo-Format", ckpt["format"])
                    if ckpt.get("adapterVersion"):
                        self.send_header("X-Oflo-Adapter-Version", ckpt["adapterVersion"])
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                self._send_json(404, {"error": f"unknown GET route {path}"})

            def do_POST(self) -> None:
                if not self._check_auth():
                    return
                parsed = urlparse(self.path)
                path = parsed.path
                body = self._read_body()

                # POST /oflo/cluster/train/rounds/begin
                if path == "/oflo/cluster/train/rounds/begin":
                    req = json.loads(body.decode("utf-8")) if body else {}
                    rd = int(req.get("round", 1))
                    with state.lock:
                        plan = state.round_plans.get(rd)
                    if plan is None:
                        plan = {
                            "round": rd,
                            "isSolo": True,
                            "serverProfile": {"batchSize": 4},
                            "participants": [{"nodeId": "server-pc", "nodeMode": "server"}],
                            "tier3Nodes": [],
                            "loraR": int(req.get("loraR") or 16),
                            "loraAlpha": int(req.get("loraAlpha") or 16),
                            "targetModules": list(req.get("targetModules") or ["q_proj", "k_proj"]),
                        }
                    self._send_json(200, plan)
                    return

                # POST /oflo/cluster/train/rounds/{round}/delta
                m_delta = re.fullmatch(r"/oflo/cluster/train/rounds/(\d+)/delta", path)
                if m_delta:
                    rd = int(m_delta.group(1))
                    hdr_sha = self.headers.get("X-Oflo-Sha256", "").strip().lower()
                    actual_sha = hashlib.sha256(body).hexdigest()
                    if hdr_sha and hdr_sha != actual_sha:
                        self._send_json(400, {"error": f"SHA-256 mismatch: {hdr_sha} != {actual_sha}"})
                        return
                    nid = self.headers.get("X-Oflo-Node-Id", "unknown").strip()
                    sample_count = int(self.headers.get("X-Oflo-Sample-Count", "1"))
                    steps_done = int(self.headers.get("X-Oflo-Steps-Completed", "1"))
                    steps_per_sec = float(self.headers.get("X-Oflo-Steps-Per-Sec", "0.0"))
                    fmt = self.headers.get("X-Oflo-Format", "safetensors").strip().lower()
                    with state.lock:
                        state.deltas.setdefault(rd, {})[nid] = {
                            "bytes": body,
                            "sha256": actual_sha,
                            "sampleCount": sample_count,
                            "stepsCompleted": steps_done,
                            "stepsPerSec": steps_per_sec,
                            "format": fmt,
                        }
                    self._send_json(200, {"ok": True, "round": rd, "nodeId": nid, "sha256": actual_sha})
                    return

                # POST /oflo/cluster/train/rounds/{round}/checkpoint
                m_ckpt = re.fullmatch(r"/oflo/cluster/train/rounds/(\d+)/checkpoint", path)
                if m_ckpt:
                    rd = int(m_ckpt.group(1))
                    hdr_sha = self.headers.get("X-Oflo-Sha256", "").strip().lower()
                    actual_sha = hashlib.sha256(body).hexdigest()
                    if hdr_sha and hdr_sha != actual_sha:
                        self._send_json(400, {"error": "checkpoint SHA-256 mismatch"})
                        return
                    fmt = self.headers.get("X-Oflo-Format", "safetensors").strip().lower()
                    ver = self.headers.get("X-Oflo-Adapter-Version", "").strip()
                    with state.lock:
                        state.checkpoints[rd] = {
                            "bytes": body,
                            "sha256": actual_sha,
                            "format": fmt,
                            "adapterVersion": ver,
                        }
                    self._send_json(200, {"ok": True, "round": rd, "sha256": actual_sha})
                    return

                # POST /oflo/cluster/train/workunits/claim
                if path == "/oflo/cluster/train/workunits/claim":
                    req = json.loads(body.decode("utf-8")) if body else {}
                    wanted = set(str(k).lower() for k in (req.get("taskKinds") or []))
                    claimed = None
                    with state.lock:
                        for i, wu in enumerate(state.workunits_queue):
                            k = str(wu.get("kind") or "").lower()
                            if not wanted or k in wanted:
                                claimed = state.workunits_queue.pop(i)
                                break
                    if claimed is None:
                        self.send_response(204)
                        self.end_headers()
                        return
                    self._send_json(200, {"workUnit": claimed})
                    return

                # POST /oflo/cluster/train/workunits/{id}/complete
                m_wu = re.fullmatch(r"/oflo/cluster/train/workunits/([^/]+)/complete", path)
                if m_wu:
                    wu_id = m_wu.group(1)
                    req = json.loads(body.decode("utf-8")) if body else {}
                    with state.lock:
                        state.workunits_completed[wu_id] = req
                    self._send_json(200, {"ok": True, "workUnitId": wu_id})
                    return

                # POST /oflo/cluster/worker/phase
                if path == "/oflo/cluster/worker/phase":
                    req = json.loads(body.decode("utf-8")) if body else {}
                    with state.lock:
                        state.worker_phases.append(req)
                    self._send_json(200, {"ok": True})
                    return

                self._send_json(404, {"error": f"unknown POST route {path}"})

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = self._httpd.server_address[1]
        self.url = f"http://127.0.0.1:{port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.url

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None


def _sample_weights(val: float, r: int = 4) -> Dict[str, List[List[float]]]:
    return {
        "model.layers.0.self_attn.q_proj.lora_A.weight": [[val + 0.01 * i + 0.001 * j for j in range(6)] for i in range(r)],
        "model.layers.0.self_attn.q_proj.lora_B.weight": [[val * 0.5 + 0.01 * i for j in range(r)] for i in range(6)],
    }


class DynamicThreeRoundClusterLoopTests(unittest.TestCase):
    def test_three_round_merge_drop_and_hot_rejoin(self) -> None:
        state = MockControlPlaneState(token="tok-3round")
        srv = MockControlPlaneServer(state)
        url = srv.start()
        try:
            # Verify Bearer auth rejection and SHA-256 tamper protection first
            unauth = cc.ClusterControlClient(url, auth_token="wrong-token", max_retries=1)
            with self.assertRaises(cc.ClusterHttpError) as ctx_auth:
                unauth.begin_round(1)
            self.assertEqual(ctx_auth.exception.status, 401)

            state.put_shard(1, "host-5080", [{"text": "hello world"}])
            state.tamper_shard_sha.add((1, "host-5080"))
            auth_client = cc.ClusterControlClient(url, auth_token="tok-3round", max_retries=1)
            with tempfile.TemporaryDirectory() as td:
                with self.assertRaises(cc.ClusterIntegrityError):
                    auth_client.download_shard(1, "host-5080", dest_path=Path(td) / "bad.jsonl")
            state.tamper_shard_sha.discard((1, "host-5080"))

            participants_2 = [
                {"nodeId": "server-pc", "nodeMode": "server", "vramTotalMb": 24467},
                {"nodeId": "host-5080", "nodeMode": "host", "vramTotalMb": 16303},
            ]
            # Round 1: 2-node active merge
            state.configure_round(1, participants=participants_2, lora_r=4, lora_alpha=8, target_modules=["q_proj"])
            # Round 2: worker drops mid-round -> barrier returns readyToMerge=True + droppedNodes in <2s
            state.configure_round(
                2,
                participants=participants_2,
                dropped_nodes=["host-5080"],
                barrier_delay_sec=0.05,
                lora_r=4,
                lora_alpha=8,
                target_modules=["q_proj"],
            )
            # Round 3: worker hot-rejoins cleanly
            state.configure_round(3, participants=participants_2, lora_r=4, lora_alpha=8, target_modules=["q_proj"])

            session = cont.DynamicClusterRoundSession(
                coordinator_url=url,
                auth_token="tok-3round",
                server_node_id="server-pc",
                outer_lr=0.7,
                outer_momentum=0.9,
                barrier_wait_sec=1,
            )
            worker_client = cc.ClusterControlClient(url, auth_token="tok-3round")
            acfg = {"peft_type": "LORA", "r": 4, "lora_alpha": 8, "target_modules": ["q_proj"]}

            # --- ROUND 1: 2-node merge ---
            r1_info = session.begin_round(1, base_model_tag="qwen4-35b", lora_r=4, lora_alpha=8, target_modules=["q_proj"])
            self.assertFalse(r1_info["isSolo"])
            base_r1 = _sample_weights(1.0, r=4)
            srv_r1 = _sample_weights(1.2, r=4)
            host_r1 = _sample_weights(1.4, r=4)

            host_bytes, host_sha, host_fmt = ct.serialize_weights_payload(host_r1, adapter_config=acfg, fmt="safetensors")
            worker_client.upload_delta(
                1,
                node_id="host-5080",
                payload_bytes=host_bytes,
                sample_count=40,
                steps_completed=8,
                steps_per_sec=1.75,
                fmt=host_fmt,
                sha256_hex=host_sha,
            )

            m1 = session.finish_round_and_merge(
                1,
                base_weights=base_r1,
                local_weights=srv_r1,
                local_sample_count=60,
                steps_completed=8,
                steps_per_sec=2.1,
                adapter_config=acfg,
                round_info=r1_info,
            )
            self.assertTrue(m1["merged"])
            self.assertEqual(sorted(m1["completedNodes"]), ["host-5080", "server-pc"])
            self.assertEqual(m1["droppedNodes"], [])
            self.assertIn(1, state.checkpoints)

            # Verify Round 1 merged checkpoint is downloadable & SHA-256 verified
            ckpt1 = worker_client.download_checkpoint(1)
            self.assertEqual(ckpt1["sha256"], m1["checkpointSha256"])

            # --- ROUND 2: host-5080 drops mid-round, barrier unblocks in <2s ---
            r2_info = session.begin_round(2, base_model_tag="qwen4-35b", lora_r=4, lora_alpha=8, target_modules=["q_proj"])
            self.assertFalse(r2_info["isSolo"])
            base_r2 = m1["weights"]
            srv_r2 = _sample_weights(1.6, r=4)

            t_drop0 = time.monotonic()
            m2 = session.finish_round_and_merge(
                2,
                base_weights=base_r2,
                local_weights=srv_r2,
                local_sample_count=60,
                steps_completed=8,
                steps_per_sec=2.3,
                adapter_config=acfg,
                round_info=r2_info,
            )
            drop_elapsed = time.monotonic() - t_drop0
            self.assertLess(drop_elapsed, 2.0, f"Barrier on worker drop must unblock in <2s (took {drop_elapsed:.3f}s)")
            self.assertTrue(m2["merged"])
            self.assertEqual(m2["completedNodes"], ["server-pc"])
            self.assertIn("host-5080", m2["droppedNodes"])
            self.assertIn(2, state.checkpoints)

            # --- ROUND 3: host-5080 hot-rejoins ---
            r3_info = session.begin_round(3, base_model_tag="qwen4-35b", lora_r=4, lora_alpha=8, target_modules=["q_proj"])
            self.assertFalse(r3_info["isSolo"])
            ckpt2 = worker_client.download_checkpoint(2)
            self.assertEqual(ckpt2["sha256"], m2["checkpointSha256"])

            base_r3 = m2["weights"]
            srv_r3 = _sample_weights(1.8, r=4)
            host_r3 = _sample_weights(1.9, r=4)
            h3_bytes, h3_sha, h3_fmt = ct.serialize_weights_payload(host_r3, adapter_config=acfg, fmt="safetensors")
            worker_client.upload_delta(
                3,
                node_id="host-5080",
                payload_bytes=h3_bytes,
                sample_count=45,
                steps_completed=8,
                steps_per_sec=1.9,
                fmt=h3_fmt,
                sha256_hex=h3_sha,
            )
            m3 = session.finish_round_and_merge(
                3,
                base_weights=base_r3,
                local_weights=srv_r3,
                local_sample_count=55,
                steps_completed=8,
                steps_per_sec=2.4,
                adapter_config=acfg,
                round_info=r3_info,
            )
            self.assertTrue(m3["merged"])
            self.assertEqual(sorted(m3["completedNodes"]), ["host-5080", "server-pc"])
            self.assertEqual(m3["droppedNodes"], [])
            self.assertIn(3, state.checkpoints)
        finally:
            srv.stop()


class WarmModelWorkerReuseTests(unittest.TestCase):
    def test_load_model_and_tokenizer_called_once_across_two_rounds(self) -> None:
        state = MockControlPlaneState(token="tok-warm")
        srv = MockControlPlaneServer(state)
        url = srv.start()
        try:
            state.put_shard(1, "host-5080", [{"text": "round 1 sample a"}, {"text": "round 1 sample b"}])
            state.put_shard(2, "host-5080", [{"text": "round 2 sample c"}, {"text": "round 2 sample d"}])

            # Publish round 1 merged checkpoint so round 2 pulls it in-memory
            acfg = {"peft_type": "LORA", "r": 8, "lora_alpha": 16, "target_modules": ["q_proj", "k_proj"]}
            ckpt1_w = _sample_weights(2.5, r=8)
            ckpt1_bytes, ckpt1_sha, ckpt1_fmt = ct.serialize_weights_payload(ckpt1_w, adapter_config=acfg, fmt="safetensors")
            state.checkpoints[1] = {
                "bytes": ckpt1_bytes,
                "sha256": ckpt1_sha,
                "format": ckpt1_fmt,
                "adapterVersion": "cluster-r1",
            }

            load_calls: List[Dict[str, Any]] = []
            runner_calls: List[Dict[str, Any]] = []

            def fake_model_loader(cfg: Any, **kwargs: Any) -> Dict[str, Any]:
                load_calls.append(dict(kwargs))
                return {
                    "model": {"warm_id": "model-instance-1"},
                    "tokenizer": {"tok_id": "tok-instance-1"},
                    "base_label": "mock-base-model",
                    "has_unsloth": True,
                }

            def fake_round_runner(**kwargs: Any) -> Dict[str, Any]:
                runner_calls.append(dict(kwargs))
                return {
                    "ok": True,
                    "stepsCompleted": 4,
                    "sampleCount": 2,
                    "stepsPerSec": 3.5,
                    "weights": _sample_weights(1.0 + len(runner_calls), r=8),
                    "adapterConfig": dict(acfg),
                }

            client = cc.ClusterControlClient(url, auth_token="tok-warm", local_worker_url=url)
            with tempfile.TemporaryDirectory() as td:
                worker = cwr.PersistentClusterWorker(
                    client,
                    node_id="host-5080",
                    tier="full_gpu",
                    work_dir=Path(td),
                    base_model="mock-qwen4.gguf",
                    lora_r=8,
                    lora_alpha=16,
                    target_modules=["q_proj", "k_proj"],
                    sync_every_steps=4,
                    model_loader=fake_model_loader,
                    round_runner=fake_round_runner,
                )
                r1 = worker.run_train_round(1)
                r2 = worker.run_train_round(2)

            # Warm model loaded ONCE across both rounds!
            self.assertEqual(len(load_calls), 1, "load_model_and_tokenizer must be called once across 2 warm rounds")
            self.assertEqual(worker.model_load_count, 1)
            self.assertEqual(r1["modelLoadCount"], 1)
            self.assertEqual(r2["modelLoadCount"], 1)

            # Same warm model object passed to both rounds; Round 2 receives Round 1 checkpoint weights in-memory
            self.assertIs(runner_calls[0]["model"], runner_calls[1]["model"])
            self.assertIsNone(runner_calls[0]["initial_weights"])
            self.assertIsNotNone(runner_calls[1]["initial_weights"])
            self.assertIn("model.layers.0.self_attn.q_proj.lora_A.weight", runner_calls[1]["initial_weights"])

            # Verify live phase transitions reported to local :11438
            phases = [p.get("workerPhase") for p in state.worker_phases]
            for expected_phase in ("syncing_model", "pulling_shard", "training", "uploading_delta", "ready"):
                self.assertIn(expected_phase, phases)
            self.assertIn("host-5080", state.deltas[1])
            self.assertIn("host-5080", state.deltas[2])
        finally:
            srv.stop()


class Tier2NativeUnslothOffloadAndShapeTests(unittest.TestCase):
    def test_tier2_native_unsloth_offload_and_hf_fallback(self) -> None:
        # 1a) High-RAM host (>=48 GiB) with Unsloth installed -> native Unsloth offload + UNSLOTH_OFFLOAD_DISK=0
        plan_unsloth = train_lora.build_tier2_offload_plan(
            {"offload_layers": 0},
            tier="cpu_offload",
            has_unsloth=True,
            offload_layers=12,
            max_cpu_ram_gb=64.0,
        )
        self.assertEqual(plan_unsloth["tier"], "cpu_offload")
        self.assertEqual(plan_unsloth["backend"], "unsloth_native_offload")
        self.assertEqual(plan_unsloth["offload_layers"], 12)
        self.assertTrue(plan_unsloth["offload_embedding"])
        self.assertTrue(plan_unsloth["unsloth_tiled_mlp"])
        self.assertEqual(plan_unsloth["env"].get("UNSLOTH_OFFLOAD_DISK"), "0")
        self.assertIsNone(plan_unsloth["hf_max_memory"])

        # 1b) 32 GiB desktop host -> in-place GGUF disk offload + offload_layers="auto" (prevents block_swap failure)
        plan_32gb = train_lora.build_tier2_offload_plan(
            {"offload_layers": 0},
            tier="cpu_offload",
            has_unsloth=True,
            offload_layers=16,
            max_cpu_ram_gb=31.1,
        )
        self.assertEqual(plan_32gb["offload_layers"], "auto")
        self.assertEqual(plan_32gb["env"].get("UNSLOTH_OFFLOAD_DISK"), "1")

        # Default offload_layers when cfg had 0 on 64 GiB host -> "auto"
        plan_auto = train_lora.build_tier2_offload_plan(
            {}, tier="cpu_offload", has_unsloth=True, max_cpu_ram_gb=64.0
        )
        self.assertEqual(plan_auto["offload_layers"], "auto")
        self.assertTrue(plan_auto["offload_embedding"])
        self.assertTrue(plan_auto["unsloth_tiled_mlp"])
        self.assertEqual(plan_auto["env"].get("UNSLOTH_OFFLOAD_DISK"), "0")

        # 2) Unsloth absent -> clean HF max_memory / device_map fallback preserving use_kernels=False & sdpa
        plan_hf = train_lora.build_tier2_offload_plan(
            {},
            tier="cpu_offload",
            has_unsloth=False,
            max_gpu_vram_gb=14.0,
            max_cpu_ram_gb=48.0,
        )
        self.assertEqual(plan_hf["backend"], "hf_device_map_offload")
        self.assertEqual(plan_hf["hf_device_map"], "auto")
        self.assertEqual(plan_hf["hf_max_memory"], {0: "14GiB", "cpu": "48GiB"})
        self.assertFalse(plan_hf["use_kernels"])
        self.assertEqual(plan_hf["attn_implementation"], "sdpa")

    def test_tier2_unified_lora_shape_enforcement(self) -> None:
        good_cfg = {"peft_type": "LORA", "r": 16, "lora_alpha": 32, "target_modules": ["q_proj", "v_proj"]}
        good_w = _sample_weights(0.5, r=16)
        cwr.assert_unified_lora_shape(
            good_cfg,
            expected_lora_r=16,
            expected_lora_alpha=32,
            expected_target_modules=["q_proj", "v_proj"],
            weights=good_w,
        )

        # Mismatched rank in tensor fails loudly
        bad_w = _sample_weights(0.5, r=8)
        with self.assertRaises(ValueError):
            cwr.assert_unified_lora_shape(
                good_cfg,
                expected_lora_r=16,
                expected_lora_alpha=32,
                expected_target_modules=["q_proj", "v_proj"],
                weights=bad_w,
            )

        # Verify PersistentClusterWorker surfaces explicit workerError on shape mismatch
        state = MockControlPlaneState(token="tok-t2")
        srv = MockControlPlaneServer(state)
        url = srv.start()
        try:
            state.put_shard(1, "host-12gb", [{"text": "tier2 sample"}])
            client = cc.ClusterControlClient(url, auth_token="tok-t2", local_worker_url=url)
            with tempfile.TemporaryDirectory() as td:
                worker = cwr.PersistentClusterWorker(
                    client,
                    node_id="host-12gb",
                    tier="cpu_offload",
                    work_dir=Path(td),
                    lora_r=16,
                    lora_alpha=32,
                    target_modules=["q_proj", "v_proj"],
                    offload_layers=14,
                    offload_embedding=True,
                    unsloth_tiled_mlp=True,
                    model_loader=lambda cfg, **kw: {
                        "model": object(),
                        "tokenizer": object(),
                        "base_label": "m",
                        "has_unsloth": True,
                    },
                    round_runner=lambda **kw: {
                        "ok": True,
                        "stepsCompleted": 2,
                        "sampleCount": 1,
                        "stepsPerSec": 1.0,
                        "weights": _sample_weights(0.2, r=8),  # mismatched rank 8 vs 16!
                        "adapterConfig": {"r": 16, "lora_alpha": 32, "target_modules": ["q_proj", "v_proj"]},
                    },
                )
                with self.assertRaises(ValueError):
                    worker.run_train_round(1)
            err_reports = [p for p in state.worker_phases if p.get("workerPhase") == "error"]
            self.assertTrue(err_reports, "Shape mismatch must report workerPhase='error' to local :11438")
            self.assertIn("Unified LoRA", str(err_reports[-1].get("workerError") or ""))
        finally:
            srv.stop()


class Tier3EvalOffloadRoundTripTests(unittest.TestCase):
    def test_eval_offload_claim_execute_complete_all_kinds(self) -> None:
        state = MockControlPlaneState(token="tok-t3")
        state.workunits_queue = [
            {
                "id": "wu-grpo-1",
                "kind": "grpo_rollout",
                "payload": {
                    "items": [
                        {"id": "p1", "prompt": "2+2?", "expected": "4", "completions": ["The answer is 4", "5"]},
                    ]
                },
            },
            {
                "id": "wu-audit-2",
                "kind": "blind_audit_eval",
                "payload": {
                    "items": [
                        {"id": "a1", "prompt": "capital of France", "response": "Paris", "expected": "Paris"},
                        {"id": "a2", "prompt": "language", "response": "Python uses indentation", "keywords": ["python", "indentation"]},
                    ]
                },
            },
            {
                "id": "wu-score-3",
                "kind": "dataset_scoring",
                "payload": {
                    "minQuality": 0.2,
                    "items": [
                        {"id": "d1", "text": "Write a clean deterministic unit test for the elastic cluster barrier timeout."},
                        {"id": "d2", "text": ""},
                    ],
                },
            },
        ]
        srv = MockControlPlaneServer(state)
        url = srv.start()
        try:
            client = cc.ClusterControlClient(url, auth_token="tok-t3", local_worker_url=url)
            worker = cwr.PersistentClusterWorker(
                client,
                node_id="oflonode-8gb",
                tier="eval_offload",
            )
            results = worker.run_loop(max_rounds=3, poll_interval_sec=0.05)
            self.assertEqual(len(results), 3)
            self.assertIsNone(worker.run_eval_workunit_once())

            self.assertIn("wu-grpo-1", state.workunits_completed)
            self.assertTrue(state.workunits_completed["wu-grpo-1"]["ok"])
            self.assertGreater(state.workunits_completed["wu-grpo-1"]["result"]["meanReward"], 0.3)

            self.assertIn("wu-audit-2", state.workunits_completed)
            self.assertEqual(state.workunits_completed["wu-audit-2"]["result"]["macroScore"], 1.0)

            self.assertIn("wu-score-3", state.workunits_completed)
            self.assertEqual(state.workunits_completed["wu-score-3"]["result"]["keptCount"], 1)

            eval_phases = [p for p in state.worker_phases if p.get("workerPhase") == "eval_offload"]
            self.assertTrue(eval_phases)
        finally:
            srv.stop()


class RunTrainingPs1ContractTests(unittest.TestCase):
    def test_eval_ollama_port_preserved_and_coordinator_url_wired(self) -> None:
        ps1_text = (STAGING_DIR / "run-training.ps1").read_text(encoding="utf-8")
        self.assertIn("$EvalOllamaPort = 11439", ps1_text)
        self.assertIn("OFLO_CLUSTER_COORDINATOR_URL", ps1_text)
        self.assertIn("http://127.0.0.1:11438", ps1_text)

    def test_worker_runner_cli_matches_rust_worker_agent_flags(self) -> None:
        parsed = cwr.build_parser().parse_args(
            [
                "--coordinator-url",
                "http://127.0.0.1:11438",
                "--node-id",
                "host-worker-1",
                "--session-id",
                "sess-42",
                "--round",
                "3",
                "--workspace",
                r"C:\oflo-worker",
                "--eval-offload",
            ]
        )
        self.assertEqual(parsed.coordinator_url, "http://127.0.0.1:11438")
        self.assertEqual(parsed.node_id, "host-worker-1")
        self.assertEqual(parsed.session_id, "sess-42")
        self.assertEqual(parsed.start_round, 3)
        self.assertEqual(parsed.work_dir, r"C:\oflo-worker")
        self.assertTrue(parsed.eval_offload)


if __name__ == "__main__":
    unittest.main()

