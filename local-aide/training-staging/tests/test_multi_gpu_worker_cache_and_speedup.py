#!/usr/bin/env python3
"""
Unit and integration tests for:
  1. Cached Ollama GGUF blob resolution (`resolve_cached_gguf_path`) picking the
     highest-tensor-count main model (e.g. 911 tensors vs 1-tensor aux blob) and
     creating a zero-copy `.gguf` hardlink.
  2. `continuous_trainer` 2-GPU proportional step split, DiLoCo merge, real
     `clusterSamplesPerSec` / `clusterTokensPerSec` / `clusterSpeedupRatio`, and
     `end_session()` lifecycle cleanup.
  3. `cluster_worker_runner` warm-model reuse (`model_load_count == 1` across 3 rounds),
     `?format=json` shard hyperparam pull, and `cluster_client.end_session()`.
  4. `requirements-training.txt`, `setup-venv.ps1`, and `run-training.ps1` contracts.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import struct
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock
from urllib.parse import parse_qs, urlparse

TESTS_DIR = Path(__file__).resolve().parent
STAGING_DIR = TESTS_DIR.parent
if str(STAGING_DIR) not in sys.path:
    sys.path.insert(0, str(STAGING_DIR))

import adapter_state  # noqa: E402
import cluster_client as cc  # noqa: E402
import cluster_trainer as ct  # noqa: E402
import cluster_worker_runner as cwr  # noqa: E402
import continuous_trainer as cont  # noqa: E402
import method_runners  # noqa: E402
import status_writer  # noqa: E402
import train_lora  # noqa: E402


def _write_fake_gguf(path: Path, *, tensor_count: int, extra_bytes: int = 64) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # GGUF header: magic (4B) + version uint32 LE (4B) + tensor_count uint64 LE (8B) + kv_count uint64 LE (8B)
    header = b"GGUF" + struct.pack("<IQQ", 3, int(tensor_count), 0)
    path.write_bytes(header + (b"\x00" * max(0, int(extra_bytes))))
    return path


def _sample_weights(val: float, r: int = 32) -> Dict[str, Any]:
    return {
        "model.layers.0.self_attn.q_proj.lora_A.weight": [[val] * 4 for _ in range(r)],
        "model.layers.0.self_attn.q_proj.lora_B.weight": [[val * 0.5] * r for _ in range(4)],
    }


class _ClusterTestServer:
    """Real localhost HTTP server supporting ?format=json shard specs, /prewarm, /train/status, and /session/end."""

    def __init__(
        self,
        *,
        token: str = "test-tok",
        support_session_end: bool = True,
        support_prewarm: bool = True,
    ) -> None:
        self.token = token
        self.support_session_end = support_session_end
        self.support_prewarm = support_prewarm
        self.lock = threading.Lock()
        self.shard_rows: Dict[Tuple[int, str], bytes] = {}
        self.shard_specs: Dict[Tuple[int, str], Dict[str, Any]] = {}
        self.deltas: Dict[int, Dict[str, Dict[str, Any]]] = {}
        self.checkpoints: Dict[int, Dict[str, Any]] = {}
        self.round_plans: Dict[int, Dict[str, Any]] = {}
        self.begin_round_requests: List[Dict[str, Any]] = []
        self.prewarm_requests: List[Dict[str, Any]] = []
        self.train_status: Optional[Dict[str, Any]] = None
        self.train_status_calls: int = 0
        self.force_delta_status: Optional[int] = None
        self.force_checkpoint_status: Optional[int] = None
        self.force_barrier_status: Optional[int] = None
        self.expected_nodes_by_round: Dict[int, List[str]] = {}
        self.leases: Optional[List[Dict[str, Any]]] = None
        self.ended_sessions: List[Dict[str, Any]] = []
        self.delta_headers: List[Dict[str, str]] = []
        self.worker_phases: List[Dict[str, Any]] = []
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.url: str = ""

    def start(self) -> str:
        srv = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _auth_ok(self) -> bool:
                if not srv.token:
                    return True
                if self.headers.get("Authorization", "") != f"Bearer {srv.token}":
                    self._send_json(401, {"ok": False, "error": "unauthorized"})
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
                n = int(self.headers.get("Content-Length", "0") or "0")
                return self.rfile.read(n) if n > 0 else b""

            def do_GET(self) -> None:
                if not self._auth_ok():
                    return
                parsed = urlparse(self.path)
                parts = [p for p in parsed.path.split("/") if p]
                qs = parse_qs(parsed.query)

                # GET /oflo/cluster/train/rounds/{r}/shard/{node}
                if len(parts) == 7 and parts[:4] == ["oflo", "cluster", "train", "rounds"] and parts[5] == "shard":
                    rnum = int(parts[4])
                    nid = parts[6]
                    want_json = (qs.get("format", [""])[0] or "").lower() == "json"
                    with srv.lock:
                        spec = srv.shard_specs.get((rnum, nid))
                        raw = srv.shard_rows.get((rnum, nid))
                    if want_json:
                        if spec is None:
                            self._send_json(404, {"ok": False, "error": "shard_not_found"})
                            return
                        self._send_json(200, spec)
                        return
                    if raw is None:
                        self._send_json(404, {"ok": False, "error": "shard_not_found"})
                        return
                    sha = hashlib.sha256(raw).hexdigest()
                    samples = sum(1 for ln in raw.splitlines() if ln.strip())
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("X-Oflo-Sha256", sha)
                    self.send_header("X-Oflo-Sample-Count", str(samples))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                # GET /oflo/cluster/train/status
                if parsed.path == "/oflo/cluster/train/status":
                    with srv.lock:
                        srv.train_status_calls += 1
                        ts_snap = None if srv.train_status is None else dict(srv.train_status)
                    if ts_snap is None:
                        self._send_json(404, {"ok": False, "error": "train_status_not_configured"})
                        return
                    self._send_json(200, ts_snap)
                    return

                # GET /oflo/cluster/status
                if parsed.path == "/oflo/cluster/status":
                    with srv.lock:
                        leases_snap = None if srv.leases is None else list(srv.leases)
                    if leases_snap is None:
                        self._send_json(404, {"ok": False, "error": "status_not_configured"})
                        return
                    self._send_json(200, {"active": True, "daemonOnline": True, "leases": leases_snap})
                    return

                # GET /oflo/cluster/train/rounds/{r}/barrier
                if len(parts) == 6 and parts[:4] == ["oflo", "cluster", "train", "rounds"] and parts[5] == "barrier":
                    with srv.lock:
                        forced_b = srv.force_barrier_status
                    if forced_b is not None:
                        self._send_json(forced_b, {"ok": False, "error": f"forced_barrier_http_{forced_b}"})
                        return
                    rnum = int(parts[4])
                    with srv.lock:
                        deltas = list(srv.deltas.get(rnum, {}).values())
                        expected = list(srv.expected_nodes_by_round.get(rnum) or [])
                    completed = [d["nodeId"] for d in deltas]
                    if expected:
                        comp_low = {c.lower() for c in completed}
                        pending = [n for n in expected if n.lower() not in comp_low]
                        ready = len(pending) == 0
                    else:
                        pending = []
                        ready = True
                    self._send_json(
                        200,
                        {
                            "round": rnum,
                            "readyToMerge": ready,
                            "pendingNodes": pending,
                            "completedNodes": completed,
                            "droppedNodes": [],
                            "deltas": deltas,
                        },
                    )
                    return

                # GET /oflo/cluster/train/rounds/{r}/checkpoint
                if len(parts) == 6 and parts[:4] == ["oflo", "cluster", "train", "rounds"] and parts[5] == "checkpoint":
                    rnum = int(parts[4])
                    with srv.lock:
                        ck = srv.checkpoints.get(rnum)
                    if ck is None:
                        self._send_json(404, {"ok": False, "error": "checkpoint_not_found"})
                        return
                    raw = ck["bytes"]
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("X-Oflo-Sha256", ck["sha256"])
                    self.send_header("X-Oflo-Format", ck["format"])
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                self._send_json(404, {"ok": False, "error": "not_found"})

            def do_POST(self) -> None:
                if not self._auth_ok():
                    return
                parsed = urlparse(self.path)
                parts = [p for p in parsed.path.split("/") if p]
                body = self._read_body()

                if parsed.path == "/oflo/cluster/worker/phase":
                    try:
                        phase_obj = json.loads(body.decode("utf-8") or "{}")
                    except Exception:
                        phase_obj = {}
                    with srv.lock:
                        srv.worker_phases.append(phase_obj)
                    self._send_json(200, {"ok": True})
                    return

                if parsed.path == "/oflo/cluster/train/prewarm":
                    if not srv.support_prewarm:
                        self._send_json(404, {"ok": False, "error": "prewarm_not_supported"})
                        return
                    req = json.loads(body.decode("utf-8") or "{}")
                    with srv.lock:
                        srv.prewarm_requests.append(req)
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "sessionId": req.get("sessionId"),
                            "startRound": req.get("startRound", 0),
                        },
                    )
                    return

                if parsed.path == "/oflo/cluster/train/session/end":
                    if not srv.support_session_end:
                        self._send_json(404, {"ok": False, "error": "not_implemented"})
                        return
                    req = json.loads(body.decode("utf-8") or "{}")
                    with srv.lock:
                        srv.ended_sessions.append(req)
                    self._send_json(200, {"ok": True})
                    return

                if parsed.path == "/oflo/cluster/train/rounds/begin":
                    req = json.loads(body.decode("utf-8") or "{}")
                    rnum = int(req.get("round", 1))
                    with srv.lock:
                        srv.begin_round_requests.append(req)
                        plan = dict(srv.round_plans.get(rnum) or {"round": rnum, "isSolo": True, "participants": []})
                    self._send_json(200, plan)
                    return

                # POST /oflo/cluster/train/rounds/{r}/delta
                if len(parts) == 6 and parts[:4] == ["oflo", "cluster", "train", "rounds"] and parts[5] == "delta":
                    with srv.lock:
                        forced_d = srv.force_delta_status
                    if forced_d is not None:
                        self._send_json(forced_d, {"ok": False, "error": f"forced_delta_http_{forced_d}"})
                        return
                    rnum = int(parts[4])
                    nid = self.headers.get("X-Oflo-Node-Id", "unknown")
                    sha = self.headers.get("X-Oflo-Sha256", "")
                    samples = int(self.headers.get("X-Oflo-Sample-Count", "1") or "1")
                    steps = int(self.headers.get("X-Oflo-Steps-Completed", "1") or "1")
                    sps = float(self.headers.get("X-Oflo-Steps-Per-Sec", "0") or "0")
                    tps_hdr = self.headers.get("X-Oflo-Tokens-Per-Sec")
                    fmt = self.headers.get("X-Oflo-Format", "safetensors")
                    entry: Dict[str, Any] = {
                        "nodeId": nid,
                        "sampleCount": samples,
                        "stepsCompleted": steps,
                        "stepsPerSec": sps,
                        "format": fmt,
                        "sha256": sha,
                        "payloadBase64": base64.b64encode(body).decode("ascii"),
                    }
                    if tps_hdr:
                        entry["tokensPerSec"] = float(tps_hdr)
                    with srv.lock:
                        srv.deltas.setdefault(rnum, {})[nid] = entry
                        srv.delta_headers.append(dict(self.headers.items()))
                    self._send_json(200, {"ok": True, "round": rnum, "nodeId": nid})
                    return

                # POST /oflo/cluster/train/rounds/{r}/checkpoint
                if len(parts) == 6 and parts[:4] == ["oflo", "cluster", "train", "rounds"] and parts[5] == "checkpoint":
                    with srv.lock:
                        forced_c = srv.force_checkpoint_status
                    if forced_c is not None:
                        self._send_json(forced_c, {"ok": False, "error": f"forced_checkpoint_http_{forced_c}"})
                        return
                    rnum = int(parts[4])
                    sha = self.headers.get("X-Oflo-Sha256", hashlib.sha256(body).hexdigest())
                    fmt = self.headers.get("X-Oflo-Format", "safetensors")
                    with srv.lock:
                        srv.checkpoints[rnum] = {"bytes": body, "sha256": sha, "format": fmt}
                    self._send_json(200, {"ok": True, "round": rnum, "sha256": sha})
                    return

                self._send_json(404, {"ok": False, "error": "not_found"})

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


class CachedGgufResolutionTests(unittest.TestCase):
    def test_picks_911_tensor_ollama_blob_over_1_tensor_blob_and_creates_hardlink(self) -> None:
        digest = "sha256:7ba9983ad09ee581bd1bd2722d915570b0b1639bf0034cfdbcae944c17f04265"
        sanitized_dir = "sha2567ba9983ad09ee581bd1bd2722d915570b0b1639bf0034cfdbcae944c17f04265"
        with tempfile.TemporaryDirectory() as td:
            work_dir = Path(td)
            cache_dir = work_dir / "model-cache"
            blob_dir = cache_dir / sanitized_dir

            # 1-tensor auxiliary blob (even given more padding bytes to prove tensor_count wins!)
            aux_blob = _write_fake_gguf(
                blob_dir / "sha256-419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                tensor_count=1,
                extra_bytes=8192,
            )
            # 911-tensor main Qwen4-35B-A3B model blob (no .gguf suffix!)
            main_blob = _write_fake_gguf(
                blob_dir / "sha256-6762535a5d5a73ff6c04c1989776f238583a9b013b628ae21b2f49ecb806ba7c",
                tensor_count=911,
                extra_bytes=1024,
            )
            # Non-GGUF junk file that must be ignored
            (blob_dir / "manifest.bin").write_bytes(b"NOT_GGUF_DATA_1234567890")

            resolved = cwr.resolve_cached_gguf_path(
                cache_dir,
                digest,
                "qwen4-35b-a3b:iq4xs",
                work_dir,
            )
            self.assertIsNotNone(resolved)
            assert resolved is not None
            self.assertEqual(resolved.suffix.lower(), ".gguf")
            self.assertEqual(resolved.parent, work_dir / "model_links")
            self.assertTrue(os.path.samefile(resolved, main_blob))
            self.assertFalse(os.path.samefile(resolved, aux_blob))

            # Idempotent second call reuses exact same hardlink cleanly
            resolved2 = cwr.resolve_cached_gguf_path(
                cache_dir,
                digest,
                "qwen4-35b-a3b:iq4xs",
                work_dir,
            )
            self.assertEqual(resolved, resolved2)
            self.assertTrue(os.path.samefile(resolved2, main_blob))

    def test_prefers_shard_00001_over_00002_for_split_gguf(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work_dir = Path(td)
            cache_dir = work_dir / "model-cache" / "qwen4"
            shard1 = _write_fake_gguf(cache_dir / "Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf", tensor_count=450)
            _write_fake_gguf(cache_dir / "Qwen4-35B-A3B-IQ4_XS-00002-of-00002.gguf", tensor_count=461)

            resolved = cwr.resolve_cached_gguf_path(work_dir / "model-cache", None, "qwen4", work_dir)
            self.assertEqual(resolved, shard1)

    def test_cli_accepts_model_cache_and_base_model_flags(self) -> None:
        args = cwr.build_parser().parse_args(
            [
                "--coordinator-url", "http://192.168.137.1:11438",
                "--node-id", "DESKTOP-UG77E1I",
                "--workspace", r"D:\OfloClusterWorker",
                "--model-cache-dir", r"D:\OfloClusterWorker\model-cache",
                "--base-model-tag", "qwen4-35b-a3b:iq4xs",
                "--base-model-digest", "sha256:7ba9983ad09ee581bd1bd2722d915570b0b1639bf0034cfdbcae944c17f04265",
                "--tier", "cpu_offload",
                "--use-rslora",
            ]
        )
        self.assertEqual(args.model_cache_dir, r"D:\OfloClusterWorker\model-cache")
        self.assertEqual(args.base_model_tag, "qwen4-35b-a3b:iq4xs")
        self.assertTrue(args.base_model_digest.startswith("sha256:7ba998"))
        self.assertTrue(args.use_rslora)


class ContinuousTrainerMultiGpuSpeedupTests(unittest.TestCase):
    def test_proportional_step_split_and_solo_preservation(self) -> None:
        # 2-GPU 60/40 split on 240 rows, 20 total steps -> ServerPC runs 12 steps
        self.assertEqual(
            cont.compute_proportional_node_steps(20, 144, 240, batch_size=1, grad_accum=8, is_solo=False),
            12,
        )
        # Equal 50/50 split -> 10 steps
        self.assertEqual(
            cont.compute_proportional_node_steps(20, 120, 240, batch_size=1, grad_accum=8, is_solo=False),
            10,
        )
        # Solo keeps full 20 steps
        self.assertEqual(
            cont.compute_proportional_node_steps(20, 240, 240, batch_size=1, grad_accum=8, is_solo=True),
            20,
        )

    def test_diloco_merge_speedup_metrics_and_end_session(self) -> None:
        srv = _ClusterTestServer(token="tok-2gpu", support_session_end=True)
        url = srv.start()
        try:
            srv.round_plans[1] = {
                "round": 1,
                "isSolo": False,
                "serverProfile": {"batchSize": 1, "syncEverySteps": 20},
                "participants": [
                    {"nodeId": "ServerPC", "nodeMode": "server"},
                    {"nodeId": "DESKTOP-UG77E1I", "nodeMode": "worker"},
                ],
                "tier3Nodes": [],
                "loraR": 32,
                "loraAlpha": 32,
                "targetModules": ["q_proj", "v_proj"],
            }
            # Pre-upload worker delta from DESKTOP-UG77E1I (96 samples, 8 steps, 180 tok/s)
            w_client = cc.ClusterControlClient(url, auth_token="tok-2gpu")
            w_bytes, w_sha, w_fmt = ct.serialize_weights_payload(
                _sample_weights(1.4, r=32),
                adapter_config={"r": 32, "lora_alpha": 32, "use_rslora": True, "target_modules": ["q_proj", "v_proj"]},
                fmt="json",
            )
            w_client.upload_delta(
                1,
                node_id="DESKTOP-UG77E1I",
                payload_bytes=w_bytes,
                sample_count=96,
                steps_completed=8,
                steps_per_sec=0.025,
                tokens_per_sec=180.0,
                fmt=w_fmt,
                sha256_hex=w_sha,
            )

            session = cont.DynamicClusterRoundSession(
                coordinator_url=url,
                auth_token="tok-2gpu",
                server_node_id="ServerPC",
                session_id="sess-2gpu-test",
            )
            r_info = session.begin_round(1, sample_count=240, lora_r=32, lora_alpha=32, target_modules=["q_proj", "v_proj"])
            self.assertFalse(r_info["isSolo"])

            merge_res = session.finish_round_and_merge(
                1,
                base_weights=_sample_weights(1.0, r=32),
                local_weights=_sample_weights(1.2, r=32),
                local_sample_count=144,
                steps_completed=12,
                steps_per_sec=0.03,
                local_tokens_per_sec=222.8,
                adapter_config={"r": 32, "lora_alpha": 32, "use_rslora": True, "target_modules": ["q_proj", "v_proj"]},
                round_info=r_info,
                delta_format="json",
            )
            self.assertTrue(merge_res["merged"])
            self.assertEqual(merge_res["totalSampleCount"], 240)
            self.assertEqual(sorted(merge_res["completedNodes"]), ["DESKTOP-UG77E1I", "ServerPC"])
            self.assertIn(1, srv.checkpoints)

            # Suppose solo ServerPC took 720s for 240 rows (0.3333 samples/sec),
            # while 2 GPUs finished 144+96=240 rows in 440s wall-clock (including barrier)
            cm = cont.compute_cluster_round_metrics(
                total_samples=merge_res["totalSampleCount"],
                round_wall_sec=440.0,
                local_samples=144,
                local_train_sec=432.0,
                avg_seq_tokens=600.0,
                node_metrics=merge_res["nodeMetrics"],
                solo_baseline_samples_per_sec=0.3333,
            )
            self.assertGreater(cm["clusterSamplesPerSec"], 0.5)
            self.assertGreater(cm["clusterTokensPerSec"], 300.0)
            self.assertGreater(cm["clusterSpeedupRatio"], 1.5)

            # Session end cleanly notifies :11438
            self.assertTrue(session.end_session(reason="stop_requested"))
            self.assertEqual(len(srv.ended_sessions), 1)
            self.assertEqual(srv.ended_sessions[0]["sessionId"], "sess-2gpu-test")
            self.assertEqual(srv.ended_sessions[0]["reason"], "stop_requested")
        finally:
            srv.stop()

    def test_end_session_is_non_fatal_on_404(self) -> None:
        srv = _ClusterTestServer(token="tok-404", support_session_end=False)
        url = srv.start()
        try:
            client = cc.ClusterControlClient(url, auth_token="tok-404")
            self.assertFalse(client.end_session("sess-missing", reason="stop"))
        finally:
            srv.stop()


class WarmWorkerMultiRoundAndSpecTests(unittest.TestCase):
    def test_warm_model_reused_across_3_rounds_with_cached_gguf_and_json_spec(self) -> None:
        digest = "sha256:7ba9983ad09ee581bd1bd2722d915570b0b1639bf0034cfdbcae944c17f04265"
        sanitized = "sha2567ba9983ad09ee581bd1bd2722d915570b0b1639bf0034cfdbcae944c17f04265"
        srv = _ClusterTestServer(token="tok-warm3")
        url = srv.start()
        try:
            for rnum in (1, 2, 3):
                srv.shard_rows[(rnum, "DESKTOP-UG77E1I")] = (
                    json.dumps({"messages": [{"role": "user", "content": f"q{rnum}"}, {"role": "assistant", "content": f"a{rnum}"}]}) + "\n"
                ).encode("utf-8")
                srv.shard_specs[(rnum, "DESKTOP-UG77E1I")] = {
                    "ok": True,
                    "round": rnum,
                    "sessionId": "sess-warm-3",
                    "baseModelTag": "qwen4-35b-a3b:iq4xs",
                    "baseModelDigest": digest,
                    "useRslora": True,
                    "participant": {
                        "nodeId": "DESKTOP-UG77E1I",
                        "tier": "cpu_offload",
                        "loraR": 32,
                        "loraAlpha": 32,
                        "targetModules": ["q_proj", "v_proj"],
                        "batchSize": 1,
                        "gradAccumSteps": 8,
                        "maxSeqLen": 1536,
                        "offloadLayers": 24,
                        "offloadEmbedding": True,
                        "syncEverySteps": 4,
                    },
                }
            # Publish merged checkpoints for rounds 1 and 2 so worker syncs them
            for rnum in (1, 2):
                ck_bytes, ck_sha, ck_fmt = ct.serialize_weights_payload(
                    _sample_weights(1.0 + 0.1 * rnum, r=32),
                    adapter_config={"r": 32, "lora_alpha": 32, "use_rslora": True, "target_modules": ["q_proj", "v_proj"]},
                    fmt="json",
                )
                srv.checkpoints[rnum] = {"bytes": ck_bytes, "sha256": ck_sha, "format": ck_fmt}

            load_calls: List[Dict[str, Any]] = []
            run_calls: List[Dict[str, Any]] = []

            def fake_loader(cfg: Dict[str, Any], **kw: Any) -> Dict[str, Any]:
                load_calls.append({"cfg": dict(cfg), "kw": dict(kw)})
                return {"model": object(), "tokenizer": object(), "base_label": "cached-qwen4", "has_unsloth": True}

            def fake_runner(**kw: Any) -> Dict[str, Any]:
                run_calls.append(dict(kw))
                return {
                    "ok": True,
                    "stepsCompleted": kw["max_steps"],
                    "sampleCount": 16,
                    "stepsPerSec": 0.25,
                    "trainTokensPerSec": 195.4,
                    "trainingLoss": 0.8123,
                    "peakVramGb": 14.2,
                    "weights": _sample_weights(1.25, r=32),
                    "adapterConfig": {
                        "r": kw["lora_r"],
                        "lora_alpha": kw["lora_alpha"],
                        "use_rslora": kw["cfg"]["use_rslora"],
                        "target_modules": list(kw["target_modules"]),
                    },
                }

            with tempfile.TemporaryDirectory() as td:
                work_dir = Path(td)
                cache_dir = work_dir / "model-cache"
                main_blob = _write_fake_gguf(cache_dir / sanitized / "sha256-main", tensor_count=911)
                _write_fake_gguf(cache_dir / sanitized / "sha256-aux", tensor_count=1)

                client = cc.ClusterControlClient(url, auth_token="tok-warm3", local_worker_url=url)
                worker = cwr.PersistentClusterWorker(
                    client,
                    node_id="DESKTOP-UG77E1I",
                    tier="cpu_offload",
                    work_dir=work_dir,
                    model_loader=fake_loader,
                    round_runner=fake_runner,
                )

                for rnum in (1, 2, 3):
                    res = worker.run_train_round(rnum, delta_format="json")
                    self.assertTrue(res["ok"])
                    self.assertEqual(res["modelLoadCount"], 1)

                # Base model loaded ONCE across all 3 rounds!
                self.assertEqual(worker.model_load_count, 1)
                self.assertEqual(len(load_calls), 1)
                loaded_cfg = load_calls[0]["cfg"]
                self.assertTrue(loaded_cfg["gguf_packed"])
                self.assertTrue(loaded_cfg["use_rslora"])
                self.assertTrue(loaded_cfg["bf16"])
                self.assertTrue(loaded_cfg["tf32"])
                self.assertTrue(os.path.samefile(loaded_cfg["local_gguf_shard1"], main_blob))
                self.assertEqual(load_calls[0]["kw"]["lora_r"], 32)
                expected_offload = "auto" if os.environ.get("UNSLOTH_OFFLOAD_DISK") == "1" else 24
                self.assertEqual(load_calls[0]["kw"]["offload_layers"], expected_offload)
                self.assertTrue(load_calls[0]["kw"]["offload_embedding"])
                self.assertTrue(load_calls[0]["kw"]["unsloth_tiled_mlp"])
                self.assertIn(os.environ.get("UNSLOTH_OFFLOAD_DISK"), ("0", "1"))

                # Rounds 2 and 3 synced merged checkpoints from rounds 1 and 2
                self.assertIsNone(run_calls[0]["initial_weights"])
                self.assertIsNotNone(run_calls[1]["initial_weights"])
                self.assertIsNotNone(run_calls[2]["initial_weights"])
                self.assertTrue(run_calls[0]["cfg"]["packing"])

                # Upload headers carried X-Oflo-Tokens-Per-Sec
                self.assertTrue(
                    any("X-Oflo-Tokens-Per-Sec" in h for h in srv.delta_headers),
                    "Expected X-Oflo-Tokens-Per-Sec header in worker delta upload",
                )
        finally:
            srv.stop()


class EvalLossAndMonotonicVersionTests(unittest.TestCase):
    def test_status_writer_preserves_eval_loss_and_histories_unless_fresh_session(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            st_path = str(Path(td) / "training-status.json")
            # 1. Baseline step-0 measurement
            status_writer.update_status(
                st_path,
                state="running",
                startedUtc="2026-12-24T07:00:00Z",
                evalLoss=1.42,
                testingLoss=1.42,
                evalLossHistory=[1.42],
                testingLossHistory=[1.42],
                testingLossStepIndices=[0],
                adapterVersion="v25",
                candidateVersion="v25",
                activeVersion="v20",
            )
            # 2. Step update omitting eval fields must preserve evalLoss, histories, and adapterVersion
            after_step = status_writer.update_status(st_path, step=1, loss=1.55)
            self.assertEqual(after_step["evalLoss"], 1.42)
            self.assertEqual(after_step["testingLoss"], 1.42)
            self.assertEqual(after_step["evalLossHistory"], [1.42])
            self.assertEqual(after_step["testingLossHistory"], [1.42])
            self.assertEqual(after_step["testingLossStepIndices"], [0])
            self.assertEqual(after_step["adapterVersion"], "v25")

            # 3. Erroneous None / [] / "" overwrite during active run must NOT clear measured state
            after_bad = status_writer.update_status(
                st_path,
                step=2,
                evalLoss=None,
                testingLoss=None,
                evalLossHistory=[],
                testingLossHistory=[],
                testingLossStepIndices=[],
                adapterVersion="",
                candidateVersion="",
            )
            self.assertEqual(after_bad["evalLoss"], 1.42)
            self.assertEqual(after_bad["evalLossHistory"], [1.42])
            self.assertEqual(after_bad["testingLossHistory"], [1.42])
            self.assertEqual(after_bad["testingLossStepIndices"], [0])
            self.assertEqual(after_bad["adapterVersion"], "v25")
            self.assertEqual(after_bad["candidateVersion"], "v25")

            # 4. Self-heal live bug: evalLoss=null when evalLossHistory has 4 entries
            Path(st_path).write_text(
                json.dumps(
                    {
                        "state": "running",
                        "evalLoss": None,
                        "evalLossHistory": [1.50, 1.44, 1.38, 1.31],
                        "testingLossHistory": [],
                        "adapterVersion": "v25",
                    }
                ),
                encoding="utf-8",
            )
            healed = status_writer.update_status(st_path, step=4)
            self.assertEqual(healed["evalLoss"], 1.31)
            self.assertEqual(healed["testingLoss"], 1.31)
            self.assertEqual(healed["evalLossHistory"], [1.50, 1.44, 1.38, 1.31])
            self.assertEqual(healed["testingLossHistory"], [1.50, 1.44, 1.38, 1.31])

            # 5. Explicit fresh_session=True cleanly clears evalLoss & histories
            reset = status_writer.update_status(
                st_path,
                fresh_session=True,
                state="running",
                step=0,
                evalLoss=None,
                testingLoss=None,
                evalLossHistory=[],
                testingLossHistory=[],
                testingLossStepIndices=[],
            )
            self.assertIsNone(reset["evalLoss"])
            self.assertEqual(reset["evalLossHistory"], [])
            self.assertEqual(reset["testingLossHistory"], [])

    def test_auto_holdout_split_and_baseline_per_round_eval_preservation(self) -> None:
        rows_200 = [{"messages": [{"role": "user", "content": f"u{i}"}, {"role": "assistant", "content": f"a{i}"}]} for i in range(200)]
        tr200, ho200 = cont.ensure_holdout_rows(rows_200, [])
        self.assertEqual(len(ho200), 20)
        self.assertEqual(len(tr200), 180)

        rows_500 = rows_200 * 2 + rows_200[:100]
        tr500, ho500 = cont.ensure_holdout_rows(rows_500, [])
        self.assertEqual(len(ho500), 32)
        self.assertEqual(len(tr500), 468)

        rows_10 = rows_200[:10]
        tr10, ho10 = cont.ensure_holdout_rows(rows_10, [])
        self.assertEqual(len(ho10), 4)
        self.assertEqual(len(tr10), 6)

        # Existing non-empty holdout is preserved untouched
        tr_keep, ho_keep = cont.ensure_holdout_rows(rows_10, rows_200[:3])
        self.assertEqual(len(tr_keep), 10)
        self.assertEqual(len(ho_keep), 3)

        # Simulate baseline (step 0) -> on_step_end -> round 1 end -> error exit via build_session_status_fields
        with tempfile.TemporaryDirectory() as td:
            st_path = str(Path(td) / "training-status.json")
            hist = [1.62]
            steps = [0]
            # Baseline step 0
            p0 = cont.build_session_status_fields(
                {"state": "running", "stage": "evaluating", "evalLoss": 1.62, "testingLoss": 1.62},
                candidate_version="v25",
                active_version="v20",
                highest_version_num=25,
                latest_eval_loss=1.62,
                eval_loss_history=hist,
                testing_loss_step_indices=steps,
            )
            st0 = status_writer.update_status(st_path, **p0)
            self.assertEqual(st0["evalLoss"], 1.62)
            self.assertEqual(st0["evalLossHistory"], [1.62])
            self.assertEqual(st0["testingLossHistory"], [1.62])
            self.assertEqual(st0["testingLossStepIndices"], [0])
            self.assertEqual(st0["adapterVersion"], "v25")
            self.assertEqual(st0["candidateVersion"], "v25")
            self.assertEqual(st0["activeVersion"], "v20")

            # Mid-round ContinuousCallback.on_step_end update (no eval kwargs passed)
            p_step = cont.build_session_status_fields(
                {"state": "running", "stage": "train_lora", "step": 4, "totalSteps": 8},
                candidate_version="v25",
                active_version="v20",
                highest_version_num=25,
                latest_eval_loss=hist[-1],
                eval_loss_history=hist,
                testing_loss_step_indices=steps,
            )
            st_step = status_writer.update_status(st_path, **p_step)
            self.assertEqual(st_step["evalLoss"], 1.62)
            self.assertEqual(st_step["evalLossHistory"], [1.62])
            self.assertEqual(st_step["testingLossHistory"], [1.62])
            self.assertEqual(st_step["adapterVersion"], "v25")

            # Round 1 completion eval
            hist.append(1.48)
            steps.append(7)
            p_r1 = cont.build_session_status_fields(
                {"state": "running", "round": 1, "evalLoss": 1.48, "testingLoss": 1.48},
                candidate_version="v25",
                active_version="v20",
                highest_version_num=25,
                latest_eval_loss=hist[-1],
                eval_loss_history=hist,
                testing_loss_step_indices=steps,
            )
            st_r1 = status_writer.update_status(st_path, **p_r1)
            self.assertEqual(st_r1["evalLoss"], 1.48)
            self.assertEqual(st_r1["evalLossHistory"], [1.62, 1.48])
            self.assertEqual(st_r1["testingLossHistory"], [1.62, 1.48])
            self.assertEqual(st_r1["testingLossStepIndices"], [0, 7])
            self.assertEqual(st_r1["adapterVersion"], "v25")

            # Error exit must keep adapterVersion="v25" and latest evalLoss/history
            p_err = cont.build_session_status_fields(
                {"state": "failed", "lastError": "simulated crash", "adapterVersion": ""},
                candidate_version="v25",
                active_version="v20",
                highest_version_num=25,
                latest_eval_loss=hist[-1],
                eval_loss_history=hist,
                testing_loss_step_indices=steps,
            )
            st_err = status_writer.update_status(st_path, **p_err)
            self.assertEqual(st_err["adapterVersion"], "v25")
            self.assertEqual(st_err["candidateVersion"], "v25")
            self.assertEqual(st_err["activeVersion"], "v20")
            self.assertEqual(st_err["evalLoss"], 1.48)
            self.assertEqual(st_err["testingLossHistory"], [1.62, 1.48])

    def test_monotonic_candidate_version_allocation_and_signature_compat(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            adapters_dir = Path(td) / "adapters"
            (adapters_dir / "v20" / "peft").mkdir(parents=True, exist_ok=True)
            (adapters_dir / "v20" / "promoted.ok").write_text("ok", encoding="utf-8")
            (adapters_dir / "_rejected" / "v24").mkdir(parents=True, exist_ok=True)

            metrics: Dict[str, Any] = {"highestVersionNum": 20}
            v1 = cont.next_candidate_version(adapters_dir, metrics=metrics, active_version="v20")
            self.assertEqual(v1, "v25")
            self.assertEqual(metrics["highestVersionNum"], 25)
            v2 = cont.next_candidate_version(adapters_dir, metrics=metrics, active_version="v20")
            self.assertEqual(v2, "v26")

            # Signature compatibility if adapter_state.next_candidate_version omits `metrics` param
            def narrow_sig(ad_dir: Path, active_version: str = "base") -> str:
                hi = max(adapter_state.parse_version_num(active_version), adapter_state.max_version_in_dir(ad_dir))
                return f"v{hi + 1}"

            with mock.patch.object(adapter_state, "next_candidate_version", side_effect=narrow_sig):
                v3 = cont.next_candidate_version(adapters_dir, metrics=metrics, active_version="v20")
                self.assertEqual(v3, "v27")
                self.assertEqual(metrics["highestVersionNum"], 27)

    def test_oflo_config_digest_fallback_and_begin_round_parity_payload(self) -> None:
        digest = "sha256:7ba9983ad09ee581bd1bd2722d915570b0b1639bf0034cfdbcae944c17f04265"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            oflo_cfg = root / "state" / "oflo-config.json"
            oflo_cfg.parent.mkdir(parents=True, exist_ok=True)
            oflo_cfg.write_text(
                json.dumps(
                    {
                        "activeModel": {
                            "tag": "qwen4-35b-a3b:iq4xs",
                            "digest": digest,
                        }
                    }
                ),
                encoding="utf-8",
            )
            ctx = cont.resolve_run_context({"oflo_config_path": str(oflo_cfg)}, training_root=root)
            self.assertEqual(ctx["baseModelTag"], "qwen4-35b-a3b:iq4xs")
            self.assertEqual(ctx["baseModelDigest"], digest)

        srv = _ClusterTestServer(token="tok-begin")
        url = srv.start()
        try:
            srv.round_plans[1] = {
                "round": 1,
                "isSolo": False,
                "participants": [
                    {"nodeId": "ServerPC", "nodeMode": "server"},
                    {"nodeId": "DESKTOP-UG77E1I", "nodeMode": "worker"},
                ],
                "loraR": 32,
                "loraAlpha": 32,
                "targetModules": [method_runners.QWEN4_TARGET_REGEX],
            }
            session = cont.DynamicClusterRoundSession(
                coordinator_url=url,
                auth_token="tok-begin",
                server_node_id="ServerPC",
            )
            r_info = session.begin_round(
                1,
                base_model_tag="qwen4-35b-a3b:iq4xs",
                base_model_digest=digest,
                sample_count=240,
                lora_r=32,
                lora_alpha=32,
                use_rslora=True,
                target_modules=[method_runners.QWEN4_TARGET_REGEX],
            )
            self.assertFalse(r_info["isSolo"])
            self.assertEqual(len(srv.begin_round_requests), 1)
            req = srv.begin_round_requests[0]
            self.assertEqual(req["baseModelTag"], "qwen4-35b-a3b:iq4xs")
            self.assertEqual(req["baseModelDigest"], digest)
            self.assertEqual(req["loraR"], 32)
            self.assertEqual(req["loraAlpha"], 32)
            self.assertTrue(req["useRslora"])
            self.assertEqual(req["targetModules"], [method_runners.QWEN4_TARGET_REGEX])
        finally:
            srv.stop()


class Round1ColdStartBarrierAndWorkerStepSplitTests(unittest.TestCase):
    def test_round1_waits_patiently_for_healthy_cold_worker_past_normal_timeout(self) -> None:
        srv = _ClusterTestServer(token="tok-r1-cold")
        url = srv.start()
        try:
            acfg = {"r": 32, "lora_alpha": 32, "use_rslora": True, "target_modules": [method_runners.QWEN4_TARGET_REGEX]}
            srv.round_plans[1] = {
                "round": 1,
                "isSolo": False,
                "participants": [
                    {"nodeId": "ServerPC", "nodeMode": "server"},
                    {"nodeId": "DESKTOP-UG77E1I", "nodeMode": "worker"},
                ],
                "loraR": 32,
                "loraAlpha": 32,
                "targetModules": [method_runners.QWEN4_TARGET_REGEX],
            }
            srv.expected_nodes_by_round[1] = ["ServerPC", "DESKTOP-UG77E1I"]
            srv.leases = [
                {
                    "nodeId": "DESKTOP-UG77E1I",
                    "leaseState": "active",
                    "capability": {"online": True, "workerPhase": "syncing_model"},
                }
            ]

            def delayed_worker_upload() -> None:
                time.sleep(0.35)
                with srv.lock:
                    srv.leases = [
                        {
                            "nodeId": "DESKTOP-UG77E1I",
                            "leaseState": "active",
                            "capability": {"online": True, "workerPhase": "training"},
                        }
                    ]
                time.sleep(0.55)
                w_client = cc.ClusterControlClient(url, auth_token="tok-r1-cold")
                w_bytes, w_sha, w_fmt = ct.serialize_weights_payload(
                    _sample_weights(1.4, r=32), adapter_config=acfg, fmt="json"
                )
                w_client.upload_delta(
                    1,
                    node_id="DESKTOP-UG77E1I",
                    payload_bytes=w_bytes,
                    sample_count=108,
                    steps_completed=9,
                    steps_per_sec=0.05,
                    tokens_per_sec=229.23,
                    fmt=w_fmt,
                    sha256_hex=w_sha,
                )

            t = threading.Thread(target=delayed_worker_upload, daemon=True)
            t.start()

            session = cont.DynamicClusterRoundSession(
                coordinator_url=url,
                auth_token="tok-r1-cold",
                server_node_id="ServerPC",
                barrier_wait_sec=1,
                barrier_max_wait_sec=0.45,
                round1_cold_barrier_max_wait_sec=10.0,
                unhealthy_drop_sec=0.3,
                barrier_poll_interval_sec=0.05,
            )
            r1 = session.begin_round(1, sample_count=240, lora_r=32, lora_alpha=32, use_rslora=True)
            t0 = time.monotonic()
            m1 = session.finish_round_and_merge(
                1,
                base_weights=_sample_weights(1.0, r=32),
                local_weights=_sample_weights(1.2, r=32),
                local_sample_count=132,
                steps_completed=11,
                steps_per_sec=0.05,
                local_tokens_per_sec=222.8,
                adapter_config=acfg,
                round_info=r1,
                delta_format="json",
            )
            elapsed = time.monotonic() - t0
            t.join(timeout=2.0)

            # Proves Round 1 waited past normal barrier_max_wait_sec=0.45s and merged BOTH GPUs!
            self.assertGreaterEqual(elapsed, 0.75)
            self.assertTrue(m1["merged"])
            self.assertEqual(sorted(m1["completedNodes"]), ["DESKTOP-UG77E1I", "ServerPC"])
            self.assertEqual(m1["droppedNodes"], [])
            self.assertEqual(m1["totalSampleCount"], 240)
        finally:
            srv.stop()

    def test_round1_fast_drops_on_worker_error_expired_idle_or_disconnect(self) -> None:
        scenarios = [
            (
                "worker_error",
                [{"nodeId": "DESKTOP-UG77E1I", "leaseState": "active", "capability": {"online": True, "workerPhase": "error", "workerError": "OOM"}}],
            ),
            (
                "lease_expired",
                [{"nodeId": "DESKTOP-UG77E1I", "leaseState": "expired", "capability": {"online": True, "workerPhase": "training"}}],
            ),
            (
                "worker_idle",
                [{"nodeId": "DESKTOP-UG77E1I", "leaseState": "active", "capability": {"online": True, "workerPhase": "idle"}}],
            ),
            (
                "worker_disconnected",
                [],
            ),
        ]
        acfg = {"r": 32, "lora_alpha": 32, "use_rslora": True, "target_modules": ["q_proj"]}
        for label, leases in scenarios:
            with self.subTest(scenario=label):
                srv = _ClusterTestServer(token=f"tok-{label}")
                url = srv.start()
                try:
                    srv.round_plans[1] = {
                        "round": 1,
                        "isSolo": False,
                        "participants": [
                            {"nodeId": "ServerPC", "nodeMode": "server"},
                            {"nodeId": "DESKTOP-UG77E1I", "nodeMode": "worker"},
                        ],
                    }
                    srv.expected_nodes_by_round[1] = ["ServerPC", "DESKTOP-UG77E1I"]
                    srv.leases = list(leases)

                    session = cont.DynamicClusterRoundSession(
                        coordinator_url=url,
                        auth_token=f"tok-{label}",
                        server_node_id="ServerPC",
                        barrier_wait_sec=1,
                        barrier_max_wait_sec=5.0,
                        round1_cold_barrier_max_wait_sec=660.0,
                        unhealthy_drop_sec=0.3,
                        barrier_poll_interval_sec=0.05,
                    )
                    r1 = session.begin_round(1, sample_count=240, lora_r=32, lora_alpha=32, use_rslora=True)
                    t0 = time.monotonic()
                    m1 = session.finish_round_and_merge(
                        1,
                        base_weights=_sample_weights(1.0, r=32),
                        local_weights=_sample_weights(1.2, r=32),
                        local_sample_count=132,
                        steps_completed=11,
                        steps_per_sec=0.05,
                        adapter_config=acfg,
                        round_info=r1,
                        delta_format="json",
                    )
                    elapsed = time.monotonic() - t0
                    self.assertLess(elapsed, 1.5, f"{label} should drop fast (took {elapsed:.2f}s)")
                    self.assertTrue(m1["merged"])
                    self.assertEqual(m1["completedNodes"], ["ServerPC"])
                    self.assertIn("DESKTOP-UG77E1I", m1["droppedNodes"])
                finally:
                    srv.stop()

    def test_round2_uses_tight_normal_barrier_timeout_even_when_lease_active(self) -> None:
        srv = _ClusterTestServer(token="tok-r2-tight")
        url = srv.start()
        try:
            acfg = {"r": 32, "lora_alpha": 32, "use_rslora": True, "target_modules": ["q_proj"]}
            srv.round_plans[2] = {
                "round": 2,
                "isSolo": False,
                "participants": [
                    {"nodeId": "ServerPC", "nodeMode": "server"},
                    {"nodeId": "DESKTOP-UG77E1I", "nodeMode": "worker"},
                ],
            }
            srv.expected_nodes_by_round[2] = ["ServerPC", "DESKTOP-UG77E1I"]
            srv.leases = [
                {
                    "nodeId": "DESKTOP-UG77E1I",
                    "leaseState": "active",
                    "capability": {"online": True, "workerPhase": "training"},
                }
            ]
            session = cont.DynamicClusterRoundSession(
                coordinator_url=url,
                auth_token="tok-r2-tight",
                server_node_id="ServerPC",
                barrier_wait_sec=1,
                barrier_max_wait_sec=0.45,
                round1_cold_barrier_max_wait_sec=660.0,
                unhealthy_drop_sec=0.3,
                barrier_poll_interval_sec=0.05,
            )
            # Mark worker warm (completed Round 1); warm Round 2 MUST use tight normal timeout.
            session._warm_remote_nodes.add("desktop-ug77e1i")
            r2 = session.begin_round(2, sample_count=240, lora_r=32, lora_alpha=32, use_rslora=True)
            t0 = time.monotonic()
            m2 = session.finish_round_and_merge(
                2,
                base_weights=_sample_weights(1.0, r=32),
                local_weights=_sample_weights(1.2, r=32),
                local_sample_count=132,
                steps_completed=11,
                steps_per_sec=0.05,
                adapter_config=acfg,
                round_info=r2,
                delta_format="json",
            )
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 1.5, f"Round 2+ must NOT wait 660s (took {elapsed:.2f}s)")
            self.assertEqual(m2["completedNodes"], ["ServerPC"])
            self.assertIn("DESKTOP-UG77E1I", m2["droppedNodes"])
        finally:
            srv.stop()

    def test_worker_proportional_steps_nested_participant_spec_logging_and_tier2_offload(self) -> None:
        # Proportional worker step scaling (45% shard of 20 sync steps -> 9 steps)
        self.assertEqual(cwr.compute_worker_round_steps(20, shard_ratio=0.45), 9)
        self.assertEqual(cwr.compute_worker_round_steps(20, shard_samples=96, total_samples=240), 8)
        self.assertEqual(cwr.compute_worker_round_steps(20, shard_ratio=0.45, explicit_steps=6), 6)
        self.assertEqual(cwr.compute_worker_round_steps(8), 8)

        # Verify Tier-2 32 GB desktop offload plan matches live RTX 5080 benchmark
        plan_5080 = train_lora.build_tier2_offload_plan(
            {},
            tier="cpu_offload",
            has_unsloth=True,
            offload_layers=24,
            max_cpu_ram_gb=32.0,
        )
        self.assertEqual(plan_5080["env"]["UNSLOTH_OFFLOAD_DISK"], "1")
        self.assertEqual(plan_5080["offload_layers"], "auto")
        self.assertTrue(plan_5080["offload_embedding"])
        self.assertTrue(plan_5080["unsloth_tiled_mlp"])

        # End-to-end worker round with Rust PlannedRoundParticipant nested fit/workUnit + logging check
        srv = _ClusterTestServer(token="tok-steps")
        url = srv.start()
        try:
            srv.shard_rows[(1, "DESKTOP-UG77E1I")] = (
                "\n".join(
                    json.dumps({"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]})
                    for i in range(108)
                )
                + "\n"
            ).encode("utf-8")
            srv.shard_specs[(1, "DESKTOP-UG77E1I")] = {
                "ok": True,
                "round": 1,
                "sessionId": "sess-nested",
                "participant": {
                    "nodeId": "DESKTOP-UG77E1I",
                    "shardRatio": 0.45,
                    "sampleCount": 108,
                    "fit": {
                        "tier": "cpu_offload",
                        "loraR": 32,
                        "loraAlpha": 32,
                        "batchSize": 1,
                        "gradAccumSteps": 8,
                        "maxSeqLen": 1536,
                        "offloadLayers": "auto",
                        "offloadEmbedding": True,
                        "unslothTiledMlp": True,
                    },
                    "workUnit": {
                        "syncEverySteps": 20,
                        "useRslora": True,
                        "targetModules": [method_runners.QWEN4_TARGET_REGEX],
                    },
                },
            }
            captured_runner: List[Dict[str, Any]] = []

            def fake_loader(cfg: Dict[str, Any], **kw: Any) -> Dict[str, Any]:
                return {"model": object(), "tokenizer": object(), "base_label": "qwen4-2shard", "has_unsloth": True}

            def fake_runner(**kw: Any) -> Dict[str, Any]:
                captured_runner.append(dict(kw))
                return {
                    "ok": True,
                    "stepsCompleted": kw["max_steps"],
                    "sampleCount": 108,
                    "stepsPerSec": 0.055,
                    "trainTokensPerSec": 229.23,
                    "trainingLoss": 1.1842,
                    "peakVramGb": 14.35,
                    "weights": _sample_weights(1.3, r=32),
                    "adapterConfig": {
                        "r": kw["lora_r"],
                        "lora_alpha": kw["lora_alpha"],
                        "use_rslora": kw["cfg"]["use_rslora"],
                        "target_modules": list(kw["target_modules"]),
                    },
                }

            with tempfile.TemporaryDirectory() as td:
                client = cc.ClusterControlClient(url, auth_token="tok-steps", local_worker_url=url)
                worker = cwr.PersistentClusterWorker(
                    client,
                    node_id="DESKTOP-UG77E1I",
                    tier="cpu_offload",
                    work_dir=Path(td),
                    model_loader=fake_loader,
                    round_runner=fake_runner,
                )
                buf = io.StringIO()
                with redirect_stdout(buf):
                    res = worker.run_train_round(1, delta_format="json")
                out_log = buf.getvalue()

                self.assertTrue(res["ok"])
                self.assertEqual(res["stepsPlanned"], 9)
                self.assertEqual(res["stepsCompleted"], 9)
                self.assertEqual(captured_runner[0]["max_steps"], 9)
                self.assertEqual(captured_runner[0]["target_modules"], [method_runners.QWEN4_TARGET_REGEX])
                self.assertIn("Loading warm model...", out_log)
                self.assertIn("Warm model loaded in ", out_log)
                self.assertIn("Round 1 step 9/9 tok/s=229.2 loss=1.1842 peak_vram_gb=14.35", out_log)
        finally:
            srv.stop()


class PackagingAndPs1ContractsTests(unittest.TestCase):
    def test_requirements_and_setup_venv_include_unsloth_and_gguf(self) -> None:
        req = (STAGING_DIR / "requirements-training.txt").read_text(encoding="utf-8")
        self.assertIn("unsloth>=", req)
        self.assertIn("unsloth_zoo>=", req)
        self.assertIn("gguf>=", req)

        setup = (STAGING_DIR / "setup-venv.ps1").read_text(encoding="utf-8")
        self.assertIn("unsloth>=", setup)
        self.assertIn("unsloth_zoo>=", setup)
        self.assertIn("gguf>=", setup)
        self.assertIn("-not $SkipUnsloth", setup)

    def test_run_training_ps1_always_forwards_coordinator_url_and_token(self) -> None:
        ps1 = (STAGING_DIR / "run-training.ps1").read_text(encoding="utf-8")
        self.assertIn('"OFLO_CLUSTER_COORDINATOR_URL"    = $contCoordUrl', ps1)
        self.assertIn('gateway-token.txt', ps1)
        self.assertIn('http://127.0.0.1:11438', ps1)


class ParallelPrewarmRoundSyncAndResilientUploadTests(unittest.TestCase):
    def test_worker_run_loop_prewarms_at_round_zero_and_jumps_to_round_4_without_reload(self) -> None:
        """Prove Host PC loads VRAM immediately at t=0s BEFORE any shard exists, discovers currentRound=4
        via /oflo/cluster/train/status, pulls round 4 shard, trains, and uploads round 4 delta with 0 reloads."""
        srv = _ClusterTestServer(token="tok-prewarm-r4")
        url = srv.start()
        try:
            # At t=0s, ServerPC is still loading / running step-0 eval: active=True, currentRound=0, NO shards yet!
            srv.train_status = {
                "active": True,
                "currentRound": 0,
                "baseModel": "qwen4-35b-a3b:iq4xs",
                "baseModelTag": "qwen4-35b-a3b:iq4xs",
                "baseModelDigest": "sha256:prewarmdigest",
                "loraR": 32,
                "loraAlpha": 32,
                "targetModules": ["q_proj", "v_proj"],
                "syncEverySteps": 20,
            }

            events: List[str] = []
            load_calls: List[Dict[str, Any]] = []
            runner_calls: List[Dict[str, Any]] = []

            def fake_loader(cfg: Dict[str, Any], **kw: Any) -> Dict[str, Any]:
                load_calls.append({"cfg": dict(cfg), "kw": dict(kw)})
                # Prove no shards exist yet when the model loads!
                with srv.lock:
                    shard_count_at_load = len(srv.shard_rows)
                events.append(f"model_loaded:shards={shard_count_at_load}")
                return {
                    "model": {"warm": True},
                    "tokenizer": {"tok": True},
                    "base_label": "qwen4-35b",
                    "has_unsloth": True,
                }

            def fake_runner(**kw: Any) -> Dict[str, Any]:
                runner_calls.append(dict(kw))
                events.append(f"trained:{kw['version']}")
                return {
                    "ok": True,
                    "stepsCompleted": kw["max_steps"],
                    "sampleCount": 2,
                    "stepsPerSec": 0.2,
                    "trainTokensPerSec": 210.5,
                    "trainingLoss": 1.05,
                    "peakVramGb": 14.1,
                    "weights": _sample_weights(1.4, r=32),
                    "adapterConfig": {
                        "r": kw["lora_r"],
                        "lora_alpha": kw["lora_alpha"],
                        "use_rslora": kw["cfg"]["use_rslora"],
                        "target_modules": list(kw["target_modules"]),
                    },
                }

            # Background thread simulates ServerPC finishing load + step-0 eval AFTER worker is already warm,
            # then publishing resumed round 4 shard and updating /oflo/cluster/train/status to currentRound=4.
            def _publish_round4_after_prewarm() -> None:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if len(load_calls) >= 1 and srv.train_status_calls >= 2:
                        break
                    time.sleep(0.02)
                with srv.lock:
                    srv.shard_rows[(4, "DESKTOP-UG77E1I")] = (
                        json.dumps({"messages": [{"role": "user", "content": "r4q1"}, {"role": "assistant", "content": "r4a1"}]}) + "\n"
                        + json.dumps({"messages": [{"role": "user", "content": "r4q2"}, {"role": "assistant", "content": "r4a2"}]}) + "\n"
                    ).encode("utf-8")
                    srv.shard_specs[(4, "DESKTOP-UG77E1I")] = {
                        "ok": True,
                        "round": 4,
                        "sessionId": "sess-r4",
                        "baseModelTag": "qwen4-35b-a3b:iq4xs",
                        "baseModelDigest": "sha256:prewarmdigest",
                        "participant": {
                            "nodeId": "DESKTOP-UG77E1I",
                            "shardRatio": 0.45,
                            "sampleCount": 2,
                            "fit": {
                                "tier": "cpu_offload",
                                "loraR": 32,
                                "loraAlpha": 32,
                                "batchSize": 1,
                                "gradAccumSteps": 8,
                                "maxSeqLen": 1536,
                                "offloadLayers": 18,
                                "offloadEmbedding": True,
                                "unslothTiledMlp": True,
                            },
                            "workUnit": {
                                "syncEverySteps": 20,
                                "useRslora": True,
                                "targetModules": ["q_proj", "v_proj"],
                            },
                        },
                    }
                    srv.train_status = dict(srv.train_status or {}, active=True, currentRound=4)
                events.append("round4_published")

            pub_thread = threading.Thread(target=_publish_round4_after_prewarm, daemon=True)
            pub_thread.start()

            with tempfile.TemporaryDirectory() as td:
                client = cc.ClusterControlClient(url, auth_token="tok-prewarm-r4", local_worker_url=url)
                worker = cwr.PersistentClusterWorker(
                    client,
                    node_id="DESKTOP-UG77E1I",
                    tier="cpu_offload",
                    work_dir=Path(td),
                    base_model_tag="qwen4-35b-a3b:iq4xs",
                    base_model_digest="sha256:prewarmdigest",
                    lora_r=32,
                    lora_alpha=32,
                    use_rslora=True,
                    target_modules=["q_proj", "v_proj"],
                    offload_layers=18,
                    offload_embedding=True,
                    unsloth_tiled_mlp=True,
                    sync_every_steps=20,
                    model_loader=fake_loader,
                    round_runner=fake_runner,
                )
                buf = io.StringIO()
                with redirect_stdout(buf):
                    results = worker.run_loop(
                        start_round=0,
                        max_rounds=1,
                        poll_interval_sec=0.05,
                        delta_format="json",
                    )
                pub_thread.join(timeout=3.0)
                out_log = buf.getvalue()

            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["round"], 4)
            self.assertTrue(results[0]["ok"])
            # CRITICAL: Model loaded ONCE during prewarm BEFORE round 4 shard existed, ZERO second reload!
            self.assertEqual(worker.model_load_count, 1)
            self.assertEqual(len(load_calls), 1)
            self.assertEqual(events[0], "model_loaded:shards=0")
            self.assertIn("round4_published", events)
            self.assertLess(events.index("model_loaded:shards=0"), events.index("round4_published"))
            self.assertIn("trained:r4_DESKTOP-UG77E1I", events)
            self.assertIn(4, srv.deltas)
            self.assertIn("DESKTOP-UG77E1I", srv.deltas[4])
            self.assertIn("Uploading round 4 delta (", out_log)
            self.assertIn("MiB) for node=DESKTOP-UG77E1I", out_log)
            phases = [p.get("workerPhase") for p in srv.worker_phases]
            self.assertIn("syncing_model", phases)
            self.assertIn("ready", phases)
            self.assertIn("training", phases)
            self.assertIn("uploading_delta", phases)
        finally:
            srv.stop()

    def test_worker_run_loop_round1_404_jumps_to_active_round4_via_train_status(self) -> None:
        """If worker starts at --round 1 while ServerPC resumed at round 4, 404 on round 1 immediately jumps to round 4."""
        srv = _ClusterTestServer(token="tok-r1-jump-r4")
        url = srv.start()
        try:
            srv.train_status = {"active": True, "currentRound": 4}
            srv.shard_rows[(4, "DESKTOP-UG77E1I")] = (
                json.dumps({"messages": [{"role": "user", "content": "q4"}, {"role": "assistant", "content": "a4"}]}) + "\n"
            ).encode("utf-8")
            load_count = [0]

            def fake_loader(cfg: Dict[str, Any], **kw: Any) -> Dict[str, Any]:
                load_count[0] += 1
                return {"model": object(), "tokenizer": object(), "base_label": "qwen4", "has_unsloth": True}

            def fake_runner(**kw: Any) -> Dict[str, Any]:
                return {
                    "ok": True,
                    "stepsCompleted": 4,
                    "sampleCount": 1,
                    "stepsPerSec": 1.0,
                    "weights": _sample_weights(1.1, r=32),
                    "adapterConfig": {"r": 32, "lora_alpha": 32, "use_rslora": True, "target_modules": ["q_proj"]},
                }

            with tempfile.TemporaryDirectory() as td:
                client = cc.ClusterControlClient(url, auth_token="tok-r1-jump-r4", local_worker_url=url)
                worker = cwr.PersistentClusterWorker(
                    client,
                    node_id="DESKTOP-UG77E1I",
                    tier="full_gpu",
                    work_dir=Path(td),
                    lora_r=32,
                    lora_alpha=32,
                    target_modules=["q_proj"],
                    sync_every_steps=4,
                    model_loader=fake_loader,
                    round_runner=fake_runner,
                )
                results = worker.run_loop(start_round=1, max_rounds=1, poll_interval_sec=0.05, delta_format="json")

            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["round"], 4)
            self.assertEqual(load_count[0], 1)
            self.assertIn("DESKTOP-UG77E1I", srv.deltas[4])
        finally:
            srv.stop()

    def test_prewarm_session_posts_payload_and_is_non_fatal_on_404(self) -> None:
        # 1) Endpoint supported -> POST /oflo/cluster/train/prewarm succeeds and delivers all fields
        srv_ok = _ClusterTestServer(token="tok-prewarm", support_prewarm=True)
        url_ok = srv_ok.start()
        try:
            cli = cc.ClusterControlClient(url_ok, auth_token="tok-prewarm", max_retries=1)
            resp = cli.prewarm_session(
                "sess-prewarm-1",
                base_model_tag="qwen4-35b-a3b:iq4xs",
                base_model_digest="sha256:deadbeef",
                lora_r=32,
                lora_alpha=32,
                target_modules=[method_runners.QWEN4_TARGET_REGEX],
                max_seq_len=1536,
                sync_every_steps=20,
                start_round=4,
            )
            self.assertIsNotNone(resp)
            self.assertTrue(resp["ok"])
            self.assertEqual(len(srv_ok.prewarm_requests), 1)
            sent = srv_ok.prewarm_requests[0]
            self.assertEqual(sent["sessionId"], "sess-prewarm-1")
            self.assertEqual(sent["baseModelTag"], "qwen4-35b-a3b:iq4xs")
            self.assertEqual(sent["baseModelDigest"], "sha256:deadbeef")
            self.assertEqual(sent["loraR"], 32)
            self.assertEqual(sent["loraAlpha"], 32)
            self.assertEqual(sent["targetModules"], [method_runners.QWEN4_TARGET_REGEX])
            self.assertEqual(sent["maxSeqLen"], 1536)
            self.assertEqual(sent["syncEverySteps"], 20)
            self.assertEqual(sent["startRound"], 4)
        finally:
            srv_ok.stop()

        # 2) Older coordinator returning 404 -> strictly non-fatal (returns None without raising)
        srv_404 = _ClusterTestServer(token="tok-prewarm404", support_prewarm=False)
        url_404 = srv_404.start()
        try:
            cli404 = cc.ClusterControlClient(url_404, auth_token="tok-prewarm404", max_retries=1)
            resp404 = cli404.prewarm_session("sess-404", base_model_tag="qwen4-35b-a3b:iq4xs", start_round=4)
            self.assertIsNone(resp404)
            self.assertIsNone(cli404.get_train_status())
        finally:
            srv_404.stop()

    def test_finish_round_and_merge_falls_back_to_local_weights_on_http_413_and_503(self) -> None:
        """HTTP 413 (Payload Too Large) or 503 on upload_delta / upload_checkpoint / barrier MUST NOT crash."""
        acfg = {"r": 32, "lora_alpha": 32, "use_rslora": True, "target_modules": ["q_proj"]}
        base_w = _sample_weights(1.0, r=32)
        local_w = _sample_weights(1.35, r=32)
        round_info = {
            "round": 4,
            "isSolo": False,
            "participants": [
                {"nodeId": "ServerPC", "nodeMode": "server"},
                {"nodeId": "DESKTOP-UG77E1I", "nodeMode": "worker"},
            ],
        }

        for status_code in (413, 503):
            srv = _ClusterTestServer(token=f"tok-err-{status_code}")
            srv.force_delta_status = status_code
            url = srv.start()
            try:
                session = cont.DynamicClusterRoundSession(
                    coordinator_url=url,
                    auth_token=f"tok-err-{status_code}",
                    server_node_id="ServerPC",
                    barrier_max_wait_sec=1.0,
                )
                session.client.max_retries = 1
                buf = io.StringIO()
                with redirect_stdout(buf):
                    res = session.finish_round_and_merge(
                        4,
                        base_weights=base_w,
                        local_weights=local_w,
                        local_sample_count=132,
                        steps_completed=11,
                        steps_per_sec=0.05,
                        local_tokens_per_sec=280.0,
                        adapter_config=acfg,
                        round_info=round_info,
                        delta_format="json",
                    )
                out_log = buf.getvalue()
                self.assertTrue(res["fallbackLocal"], f"Expected fallbackLocal=True on HTTP {status_code}")
                self.assertFalse(res["merged"])
                self.assertEqual(res["weights"], local_w)
                self.assertEqual(res["completedNodes"], ["ServerPC"])
                self.assertIn("DESKTOP-UG77E1I", res["droppedNodes"])
                self.assertIn("WARN:", out_log)
                self.assertIn(f"HTTP {status_code}", out_log)
                self.assertIn("Uploading round 4 delta (", out_log)
            finally:
                srv.stop()

        # Also verify upload_checkpoint HTTP 413 falls back cleanly without mutating outer_momentum_state
        srv_ck = _ClusterTestServer(token="tok-ck-413")
        srv_ck.force_checkpoint_status = 413
        url_ck = srv_ck.start()
        try:
            session_ck = cont.DynamicClusterRoundSession(
                coordinator_url=url_ck,
                auth_token="tok-ck-413",
                server_node_id="ServerPC",
                barrier_max_wait_sec=1.0,
            )
            session_ck.client.max_retries = 1
            buf_ck = io.StringIO()
            with redirect_stdout(buf_ck):
                res_ck = session_ck.finish_round_and_merge(
                    4,
                    base_weights=base_w,
                    local_weights=local_w,
                    local_sample_count=132,
                    steps_completed=11,
                    steps_per_sec=0.05,
                    adapter_config=acfg,
                    round_info=round_info,
                    delta_format="json",
                )
            self.assertTrue(res_ck["fallbackLocal"])
            self.assertFalse(res_ck["merged"])
            self.assertEqual(res_ck["weights"], local_w)
            self.assertIsNone(session_ck.outer_momentum_state)
            self.assertIn("WARN:", buf_ck.getvalue())
            self.assertIn("HTTP 413", buf_ck.getvalue())
        finally:
            srv_ck.stop()

    def test_continuous_trainer_invokes_prewarm_before_model_load_and_cli_accepts_round_zero(self) -> None:
        src = (STAGING_DIR / "continuous_trainer.py").read_text(encoding="utf-8")
        run_cont_idx = src.index("def run_continuous(")
        body = src[run_cont_idx:]
        prewarm_idx = body.index("cluster_session.prewarm(")
        load_idx = body.index("load_model_unsloth_gguf(")
        self.assertLess(
            prewarm_idx,
            load_idx,
            "continuous_trainer.py MUST invoke cluster_session.prewarm(...) BEFORE load_model_unsloth_gguf(...) so GPUs load in parallel",
        )

        # Verify cluster_worker_runner CLI accepts --round 0, --prewarm, and extra unknown flags cleanly
        args, unknown = cwr.build_parser().parse_known_args(
            [
                "--coordinator-url", "http://192.168.137.1:11438",
                "--node-id", "DESKTOP-UG77E1I",
                "--round", "0",
                "--prewarm",
                "--future-extra-flag", "value",
            ]
        )
        self.assertEqual(args.start_round, 0)
        self.assertTrue(args.prewarm)
        self.assertEqual(unknown, ["--future-extra-flag", "value"])


if __name__ == "__main__":
    unittest.main()
