#!/usr/bin/env python3
"""S5 Fault-Injection & Resilience Tests for `local-aide/training-staging`.

100% offline Python stdlib `unittest` — ZERO third-party imports (no torch, numpy,
pytest, requests, or zstandard).

Covers:
1. `status_writer`, `dataset_cursor`, and `adapter_state` corrupt JSON -> `.bak`
   self-healing recovery, plus invariant that a corrupt primary never clobbers a
   valid `.bak`.
2. `adapter_state._sync_latest_dir_atomic` failed rollback preserves `prev_dir`
   backup (does NOT delete it in `finally`).
3. `ClusterControlClient` and `OverlappedDeltaUploader` circuit breaker
   (`CLOSED -> OPEN -> HALF_OPEN -> CLOSED`) on transient errors vs strict fail-fast
   (0 retries) on `ClusterIntegrityError` and HTTP 401/403.
4. `wire_codec._get_zstd_backend` cached performance + mock patchability;
   `async_diloco_merge._tensor_is_finite` short-circuit and
   `compute_streaming_cosine_and_norm` parity.
"""
from __future__ import annotations

import http.server
import json
import math
import os
import socketserver
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
STAGING_DIR = TESTS_DIR.parent
if str(STAGING_DIR) not in sys.path:
    sys.path.insert(0, str(STAGING_DIR))

import adapter_state  # noqa: E402
import async_diloco_merge as adm  # noqa: E402
import background_uploader as bu  # noqa: E402
import cluster_client as cc  # noqa: E402
import dataset_cursor as dc  # noqa: E402
import status_writer as sw  # noqa: E402
import wire_codec  # noqa: E402


class _FaultInjectionHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: Tuple[str, int]) -> None:
        self.lock = threading.Lock()
        self.mode: str = "ok"
        self.status_code: int = 200
        self.response_body: bytes = b'{"ok":true}'
        self.response_headers: Dict[str, str] = {}
        self.request_count: int = 0
        super().__init__(server_address, _FaultHandler)


class _FaultHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _handle(self) -> None:
        srv: _FaultInjectionHTTPServer = self.server  # type: ignore[assignment]
        content_len = int(self.headers.get("Content-Length") or "0")
        if content_len > 0:
            _ = self.rfile.read(content_len)
        with srv.lock:
            srv.request_count += 1
            status = srv.status_code
            body = srv.response_body
            extra_headers = dict(srv.response_headers)
        self.send_response(status)
        self.send_header("Content-Type", extra_headers.pop("Content-Type", "application/json"))
        self.send_header("Content-Length", str(len(body)))
        for k, v in extra_headers.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self._handle()

    def do_POST(self) -> None:
        self._handle()


class TestJsonBakSelfHealing(unittest.TestCase):
    """Corrupt JSON -> `.bak` recovery across status_writer, dataset_cursor, and adapter_state."""

    def test_status_writer_corrupt_json_recovers_bak_and_never_clobbers_valid_bak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "training-status.json"
            bak = Path(td) / "training-status.json.bak"

            sw.atomic_write_json(p, {"state": "running", "step": 10})
            sw.atomic_write_json(p, {"state": "running", "step": 20})
            self.assertTrue(bak.is_file())
            self.assertEqual(json.loads(bak.read_text(encoding="utf-8")), {"state": "running", "step": 10})

            # Corrupt primary JSON -> read_json recovers valid v1 from .bak
            p.write_text('{"state": "running", "step": ', encoding="utf-8")
            recovered = sw.read_json(p, retries=2)
            self.assertEqual(recovered, {"state": "running", "step": 10})

            # Rotating backup while primary is corrupt MUST refuse & preserve valid .bak
            self.assertFalse(sw.rotate_validated_json_backup(p))
            self.assertEqual(json.loads(bak.read_text(encoding="utf-8")), {"state": "running", "step": 10})

            # Writing a new valid state while primary is corrupt MUST NOT clobber valid .bak
            sw.atomic_write_json(p, {"state": "running", "step": 30})
            self.assertEqual(json.loads(p.read_text(encoding="utf-8")), {"state": "running", "step": 30})
            self.assertEqual(json.loads(bak.read_text(encoding="utf-8")), {"state": "running", "step": 10})

    def test_dataset_cursor_corrupt_json_recovers_bak_and_preserves_valid_bak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cpath = Path(td) / "dataset-cursor.json"
            bak = Path(td) / "dataset-cursor.json.bak"
            store = dc.LockedCursorStore(cpath)

            def _set_cursor(offset: int, epoch: int) -> None:
                def _mut(st: dc.CursorState) -> None:
                    st.offsets["pack_a"] = offset
                    st.local_epochs["pack_a"] = epoch

                store.update(_mut)

            _set_cursor(120, 1)
            _set_cursor(240, 2)
            self.assertTrue(bak.is_file())

            # Corrupt primary cursor file
            cpath.write_text("{corrupt-cursor-bytes", encoding="utf-8")
            recovered = store.load()
            self.assertEqual(recovered.offsets.get("pack_a"), 120)
            self.assertEqual(recovered.local_epochs.get("pack_a"), 1)

            # Corrupt primary must never overwrite valid .bak during subsequent write
            _set_cursor(360, 3)
            bak_obj = json.loads(bak.read_text(encoding="utf-8"))
            self.assertEqual(bak_obj["offsets"]["pack_a"], 120)

    def test_adapter_state_corrupt_json_recovers_bak_and_preserves_valid_bak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "adapter-meta.json"
            bak = Path(td) / "adapter-meta.json.bak"

            adapter_state.atomic_write_json(mpath, {"version": "v1", "promoted": True})
            adapter_state.atomic_write_json(mpath, {"version": "v2", "promoted": True})
            self.assertTrue(bak.is_file())

            # Corrupt primary file -> read_json_strict recovers v1 from .bak
            mpath.write_text("not-valid-json{{{", encoding="utf-8")
            recovered = adapter_state.read_json_strict(mpath)
            self.assertEqual(recovered, {"version": "v1", "promoted": True})

            # Rotate while primary is corrupt MUST return False and keep valid .bak intact
            self.assertFalse(adapter_state._rotate_validated_json_backup(mpath))
            self.assertEqual(json.loads(bak.read_text(encoding="utf-8")), {"version": "v1", "promoted": True})


class TestAdapterSyncRollbackSafety(unittest.TestCase):
    """`_sync_latest_dir_atomic` preserves `prev_dir` backup if rollback itself fails."""

    def test_sync_latest_dir_atomic_failed_rollback_preserves_prev_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            adapters_dir = Path(td) / "adapters"
            latest_dir = adapters_dir / "latest"
            v2_peft = adapters_dir / "v2" / "peft"
            latest_dir.mkdir(parents=True)
            v2_peft.mkdir(parents=True)

            (latest_dir / "adapter_config.json").write_text('{"tag":"old-v1"}\n', encoding="utf-8")
            (latest_dir / "adapter_model.safetensors").write_bytes(b"old-weights")
            (v2_peft / "adapter_config.json").write_text('{"tag":"new-v2"}\n', encoding="utf-8")
            (v2_peft / "adapter_model.safetensors").write_bytes(b"new-weights")

            prev_dir = adapters_dir / f"latest.prev-{os.getpid()}"
            tmp_dir = adapters_dir / f"latest.tmp-{os.getpid()}"

            call_idx = 0

            def _faulty_replace(src: Path, dst: Path, **_kwargs: Any) -> None:
                nonlocal call_idx
                call_idx += 1
                if call_idx == 1:
                    # Step 1: latest -> prev_dir succeeds
                    os.replace(str(src), str(dst))
                    return
                if call_idx == 2:
                    # Step 2: tmp_dir -> latest fails
                    raise PermissionError("simulated promote failure")
                # Step 3: rollback prev_dir -> latest ALSO fails
                raise PermissionError("simulated rollback failure")

            with mock.patch.object(adapter_state, "_replace_with_retry", side_effect=_faulty_replace):
                with self.assertRaises(PermissionError):
                    adapter_state._sync_latest_dir_atomic(adapters_dir, "v2")

            self.assertEqual(call_idx, 3)
            self.assertFalse(latest_dir.exists())
            self.assertFalse(tmp_dir.exists(), "tmp_dir should be cleaned up in finally")
            self.assertTrue(
                prev_dir.is_dir(),
                "prev_dir backup MUST be preserved when rollback fails instead of being deleted in finally",
            )
            self.assertEqual(
                json.loads((prev_dir / "adapter_config.json").read_text(encoding="utf-8")),
                {"tag": "old-v1"},
            )

    def test_sync_latest_dir_atomic_successful_rollback_restores_latest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            adapters_dir = Path(td) / "adapters"
            latest_dir = adapters_dir / "latest"
            v2_peft = adapters_dir / "v2" / "peft"
            latest_dir.mkdir(parents=True)
            v2_peft.mkdir(parents=True)

            (latest_dir / "adapter_config.json").write_text('{"tag":"old-v1"}\n', encoding="utf-8")
            (latest_dir / "adapter_model.safetensors").write_bytes(b"old-weights")
            (v2_peft / "adapter_config.json").write_text('{"tag":"new-v2"}\n', encoding="utf-8")
            (v2_peft / "adapter_model.safetensors").write_bytes(b"new-weights")

            prev_dir = adapters_dir / f"latest.prev-{os.getpid()}"
            call_idx = 0

            def _fail_promote_only(src: Path, dst: Path, **_kwargs: Any) -> None:
                nonlocal call_idx
                call_idx += 1
                if call_idx == 2:
                    raise PermissionError("simulated promote failure")
                os.replace(str(src), str(dst))

            with mock.patch.object(adapter_state, "_replace_with_retry", side_effect=_fail_promote_only):
                with self.assertRaises(PermissionError):
                    adapter_state._sync_latest_dir_atomic(adapters_dir, "v2")

            self.assertTrue(latest_dir.is_dir())
            self.assertFalse(prev_dir.exists())
            self.assertEqual(
                json.loads((latest_dir / "adapter_config.json").read_text(encoding="utf-8")),
                {"tag": "old-v1"},
            )


class TestCircuitBreakerAndFailFast(unittest.TestCase):
    """Circuit breaker transitions (CLOSED->OPEN->HALF_OPEN->CLOSED) vs fail-fast (Integrity/401/403)."""

    def test_cluster_control_client_circuit_breaker_and_fail_fast(self) -> None:
        srv = _FaultInjectionHTTPServer(("127.0.0.1", 0))
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        t.start()
        base_url = f"http://127.0.0.1:{port}"
        try:
            # --- A. Transient HTTP 503 trips CLOSED -> OPEN -> HALF_OPEN -> CLOSED ---
            with cc.ClusterControlClient(
                base_url,
                auth_token="tok-resilience",
                max_retries=2,
                retry_backoff_sec=0.01,
                circuit_failure_threshold=2,
                circuit_recovery_timeout_sec=0.12,
                circuit_max_backoff_sec=0.20,
            ) as client:
                with srv.lock:
                    srv.status_code = 503
                    srv.response_body = b'{"error":"overloaded"}'
                    srv.request_count = 0

                self.assertEqual(client._circuit_breaker.state, "CLOSED")
                with self.assertRaises(cc.ClusterHttpError) as ctx1:
                    client._request_json("GET", "/v1/cluster/status")
                self.assertEqual(ctx1.exception.status, 503)
                self.assertEqual(client._circuit_breaker.state, "CLOSED")

                with self.assertRaises(cc.ClusterHttpError) as ctx2:
                    client._request_json("GET", "/v1/cluster/status")
                self.assertEqual(ctx2.exception.status, 503)
                self.assertEqual(client._circuit_breaker.state, "OPEN")

                # Each of the 2 calls attempted max_retries=2 requests -> 4 total hits
                with srv.lock:
                    hits_when_opened = srv.request_count
                self.assertEqual(hits_when_opened, 4)

                # While OPEN, client MUST fast-fail with 0 network calls
                with self.assertRaises(cc.ClusterClientError) as ctx_open:
                    client._request_json("GET", "/v1/cluster/status")
                self.assertIn("circuit breaker OPEN", str(ctx_open.exception))
                with srv.lock:
                    self.assertEqual(srv.request_count, hits_when_opened)

                # Wait past recovery cooldown -> transitions to HALF_OPEN
                time.sleep(0.16)
                self.assertEqual(client._circuit_breaker.state, "HALF_OPEN")

                # Probe succeeds with HTTP 200 -> breaker closes cleanly
                with srv.lock:
                    srv.status_code = 200
                    srv.response_body = b'{"ok":true,"healthy":true}'
                resp = client._request_json("GET", "/v1/cluster/status")
                self.assertTrue(resp.get("healthy"))
                self.assertEqual(client._circuit_breaker.state, "CLOSED")

            # --- B. HTTP 401 and 403 -> strict fail-fast (0 retries) and never trips breaker ---
            for status_code in (401, 403):
                with cc.ClusterControlClient(
                    base_url,
                    auth_token="bad-token",
                    max_retries=4,
                    retry_backoff_sec=0.01,
                    circuit_failure_threshold=1,
                    circuit_recovery_timeout_sec=5.0,
                ) as auth_client:
                    with srv.lock:
                        srv.status_code = status_code
                        srv.response_body = b'{"error":"unauthorized"}'
                        srv.request_count = 0

                    with self.assertRaises(cc.ClusterHttpError) as ctx_auth:
                        auth_client._request_json("GET", "/v1/cluster/status")
                    self.assertEqual(ctx_auth.exception.status, status_code)
                    with srv.lock:
                        self.assertEqual(
                            srv.request_count,
                            1,
                            f"HTTP {status_code} must fail fast with 0 retries",
                        )
                    self.assertEqual(auth_client._circuit_breaker.state, "CLOSED")

            # --- C. ClusterIntegrityError -> strict fail-fast (0 retries) and never trips breaker ---
            with cc.ClusterControlClient(
                base_url,
                auth_token="tok-integrity",
                max_retries=4,
                retry_backoff_sec=0.01,
                circuit_failure_threshold=1,
                circuit_recovery_timeout_sec=5.0,
            ) as int_client:
                with srv.lock:
                    srv.status_code = 200
                    srv.response_body = b"corrupted-checkpoint-bytes"
                    srv.response_headers = {
                        "Content-Type": "application/octet-stream",
                        "X-Oflo-Sha256": "f" * 64,
                    }
                    srv.request_count = 0

                with tempfile.TemporaryDirectory() as td:
                    out_file = Path(td) / "ckpt.safetensors"
                    with self.assertRaises(cc.ClusterIntegrityError):
                        int_client.download_checkpoint(
                            round_num=1,
                            dest_path=out_file,
                            expected_sha256="a" * 64,
                            accept_formats="safetensors",
                        )
                with srv.lock:
                    self.assertEqual(
                        srv.request_count,
                        1,
                        "ClusterIntegrityError must fail fast with 0 retries",
                    )
                self.assertEqual(int_client._circuit_breaker.state, "CLOSED")
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2.0)

    def test_overlapped_delta_uploader_circuit_breaker_and_fail_fast(self) -> None:
        def _ticket(rd: int) -> bu.UploadTicket:
            return bu.UploadTicket(
                worker_round=rd,
                node_id="wifi-node-1",
                base_checkpoint_round=0,
                base_checkpoint_sha256="0" * 64,
                tensors={"lora_a": [[0.25, -0.5], [0.75, 1.0]]},
                fmt=wire_codec.FMT_SAFETENSORS,
                wire_dtype="fp32",
            )

        # --- A. Transient errors trip CLOSED -> OPEN -> HALF_OPEN -> CLOSED ---
        state: Dict[str, Any] = {"mode": "transient", "calls": 0}

        def _upload_fn(_ticket: bu.UploadTicket, _encoded: Any) -> Mapping[str, Any]:
            state["calls"] += 1
            if state["mode"] == "transient":
                raise ConnectionError("wifi drop")
            if state["mode"] == "integrity":
                raise cc.ClusterIntegrityError("sha256 mismatch")
            if state["mode"] == "http401":
                raise cc.ClusterHttpError(401, "http://127.0.0.1/upload", "unauthorized")
            if state["mode"] == "http403":
                raise cc.ClusterHttpError(403, "http://127.0.0.1/upload", "forbidden")
            return {"ok": True, "accepted": True, "latestCheckpointRound": _ticket.worker_round}

        with bu.OverlappedDeltaUploader(
            _upload_fn,
            maxsize=4,
            max_retries=2,
            retry_delays=(0.005, 0.005),
            circuit_failure_threshold=2,
            circuit_recovery_timeout_sec=0.12,
        ) as uploader:
            self.assertEqual(uploader.stats()["circuitState"], "CLOSED")

            # Ticket 1 & 2 fail transiently (each does 1 + 2 retries = 3 calls) -> breaker trips OPEN
            self.assertTrue(uploader.enqueue(_ticket(1)))
            self.assertTrue(uploader.flush(timeout_sec=5.0))
            self.assertEqual(uploader.stats()["circuitState"], "CLOSED")

            self.assertTrue(uploader.enqueue(_ticket(2)))
            self.assertTrue(uploader.flush(timeout_sec=5.0))
            self.assertEqual(uploader.stats()["circuitState"], "OPEN")
            calls_at_open = state["calls"]
            self.assertEqual(calls_at_open, 6)

            # Ticket 3 while OPEN fast-fails with 0 upload_fn calls
            self.assertTrue(uploader.enqueue(_ticket(3)))
            self.assertTrue(uploader.flush(timeout_sec=5.0))
            self.assertEqual(state["calls"], calls_at_open)
            last_res = uploader.recent_results()[-1]
            self.assertFalse(last_res.ok)
            self.assertIn("circuit_breaker_open", last_res.error or "")

            # Wait past recovery cooldown -> HALF_OPEN -> probe succeeds -> CLOSED
            time.sleep(0.18)
            self.assertEqual(uploader.stats()["circuitState"], "HALF_OPEN")
            state["mode"] = "ok"
            self.assertTrue(uploader.enqueue(_ticket(4)))
            self.assertTrue(uploader.flush(timeout_sec=5.0))
            self.assertEqual(uploader.stats()["circuitState"], "CLOSED")
            self.assertTrue(uploader.recent_results()[-1].ok)

            # --- B. ClusterIntegrityError, HTTP 401, HTTP 403 -> 0 retries, breaker stays CLOSED ---
            for idx, fail_mode in enumerate(("integrity", "http401", "http403"), start=5):
                state["mode"] = fail_mode
                before_calls = state["calls"]
                self.assertTrue(uploader.enqueue(_ticket(idx)))
                self.assertTrue(uploader.flush(timeout_sec=5.0))
                res = uploader.recent_results()[-1]
                self.assertFalse(res.ok)
                self.assertEqual(res.attempts, 1, f"{fail_mode} must fail fast with 0 retries")
                self.assertEqual(state["calls"] - before_calls, 1)
                self.assertEqual(uploader.stats()["circuitState"], "CLOSED")


class TestWireCodecAndAsyncDilocoParity(unittest.TestCase):
    """`wire_codec._get_zstd_backend` caching/patchability + `async_diloco_merge` finite/cosine parity."""

    def test_wire_codec_zstd_backend_caching_and_mock_patchability(self) -> None:
        wire_codec._get_zstd_backend.cache_clear()
        t0 = time.perf_counter()
        first = wire_codec._get_zstd_backend()
        for _ in range(999):
            nxt = wire_codec._get_zstd_backend()
            self.assertEqual(nxt, first)
        elapsed = time.perf_counter() - t0
        info = wire_codec._get_zstd_backend.cache_info()
        self.assertEqual(info.misses, 1)
        self.assertEqual(info.hits, 999)
        self.assertLess(elapsed, 1.0)

        # Mock patchability: patching _get_zstd_backend disables zstd cleanly
        with mock.patch.object(wire_codec, "_get_zstd_backend", return_value=(None, None)):
            self.assertFalse(wire_codec.supports_zstd())
            encoded = wire_codec.encode_lora_wire_payload(
                {"w": [[1.0, 2.0], [3.0, 4.0]]},
                fmt=wire_codec.FMT_SAFETENSORS_ZSTD,
                wire_dtype="fp32",
            )
            self.assertEqual(encoded.fmt, wire_codec.FMT_SAFETENSORS)

    def test_tensor_is_finite_short_circuit_and_nonfinite_detection(self) -> None:
        with mock.patch.object(adm, "np", None):
            self.assertTrue(adm._tensor_is_finite([[1.0, -2.5], [0.0, 3.14]]))
            self.assertFalse(adm._tensor_is_finite([[1.0, float("nan")], [0.0, 1.0]]))
            self.assertFalse(adm._tensor_is_finite([[1.0, float("inf")], [0.0, 1.0]]))
            self.assertFalse(adm._tensor_is_finite([[1.0, float("-inf")], [0.0, 1.0]]))

            # Prove generator short-circuit: stops immediately at first non-finite element
            consumed = 0

            def _counting_iter(_val: Any) -> Iterator[float]:
                nonlocal consumed
                for x in (1.0, float("nan"), 2.0, 3.0, 4.0, 5.0):
                    consumed += 1
                    yield x

            with mock.patch.object(adm, "_iter_floats", side_effect=_counting_iter):
                self.assertFalse(adm._tensor_is_finite([[1.0, float("nan"), 2.0, 3.0, 4.0, 5.0]]))
            self.assertEqual(consumed, 2, "_tensor_is_finite must short-circuit immediately on first NaN/Inf")

    def test_compute_streaming_cosine_and_norm_parity(self) -> None:
        delta = {
            "layer0.lora_a": [[1.0, -2.0], [3.0, 4.0]],
            "layer1.lora_b": [0.5, -1.5, 2.0],
        }
        ref = {
            "layer0.lora_a": [[2.0, 1.0], [-1.0, 3.0]],
            "layer1.lora_b": [-0.5, 0.5, 4.0],
        }

        # Reference closed-form FP64 computation
        d_flat = [1.0, -2.0, 3.0, 4.0, 0.5, -1.5, 2.0]
        r_flat = [2.0, 1.0, -1.0, 3.0, -0.5, 0.5, 4.0]
        exp_dot = sum(x * y for x, y in zip(d_flat, r_flat))
        exp_nd = math.sqrt(sum(x * x for x in d_flat))
        exp_nr = math.sqrt(sum(y * y for y in r_flat))
        exp_cos = exp_dot / (exp_nd * exp_nr + 1e-12)

        # Pure-Python stdlib path (np=None)
        with mock.patch.object(adm, "np", None):
            cos_py, nd_py, nr_py = adm.compute_streaming_cosine_and_norm(delta, ref)
        self.assertAlmostEqual(cos_py, exp_cos, places=11)
        self.assertAlmostEqual(nd_py, exp_nd, places=11)
        self.assertAlmostEqual(nr_py, exp_nr, places=11)

        # Default path (NumPy if available in venv, pure-Python on stdlib Python 3.14) matches exact parity
        cos_def, nd_def, nr_def = adm.compute_streaming_cosine_and_norm(delta, ref)
        self.assertAlmostEqual(cos_def, cos_py, places=11)
        self.assertAlmostEqual(nd_def, nd_py, places=11)
        self.assertAlmostEqual(nr_def, nr_py, places=11)

        # Edge cases: parallel (+1), antiparallel (-1), orthogonal (0), zero-norm (0), errors
        cos_par, _, _ = adm.compute_streaming_cosine_and_norm({"w": [3.0, 4.0]}, {"w": [6.0, 8.0]})
        self.assertAlmostEqual(cos_par, 1.0, places=9)

        cos_anti, _, _ = adm.compute_streaming_cosine_and_norm({"w": [3.0, 4.0]}, {"w": [-3.0, -4.0]})
        self.assertAlmostEqual(cos_anti, -1.0, places=9)

        cos_orth, _, _ = adm.compute_streaming_cosine_and_norm({"w": [1.0, 0.0]}, {"w": [0.0, 1.0]})
        self.assertAlmostEqual(cos_orth, 0.0, places=12)

        cos_zero, nd_zero, _ = adm.compute_streaming_cosine_and_norm({"w": [0.0, 0.0]}, {"w": [1.0, 2.0]})
        self.assertEqual(cos_zero, 0.0)
        self.assertEqual(nd_zero, 0.0)

        with self.assertRaises(KeyError):
            adm.compute_streaming_cosine_and_norm({}, {"w": [1.0]})
        with self.assertRaises(ValueError):
            adm.compute_streaming_cosine_and_norm({"w": [1.0, 2.0]}, {"w": [1.0]})


if __name__ == "__main__":
    unittest.main()
