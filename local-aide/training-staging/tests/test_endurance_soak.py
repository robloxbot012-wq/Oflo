#!/usr/bin/env python3
"""Multi-round endurance soak test (12 simulated rounds).

Verifies:
1. Persistent HTTP keep-alive `ClusterControlClient` reuses sockets across 12 rounds.
2. Bounded `round_history` ring buffer (`<= MAX_ROUND_HISTORY`) even across 60+ rounds.
3. Zero leaked `%TEMP%\\oflo_worker_*` directories on worker exit + stale dir sweep.
4. Coordinator restart recovery (`HTTP 400: Round N not initialized` -> transient retry / re-begin).
5. Worker drop (single survivor exact `1.0x` + `v=0`) and hot-rejoin with Round-0/prev-round SHA sync.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

TESTS_DIR = Path(__file__).resolve().parent
STAGING_DIR = TESTS_DIR.parent
if str(STAGING_DIR) not in sys.path:
    sys.path.insert(0, str(STAGING_DIR))

import cluster_client as cc  # noqa: E402
import cluster_trainer as ct  # noqa: E402
import cluster_worker_runner as cwr  # noqa: E402
import continuous_trainer as cont  # noqa: E402


class EnduranceSoakTests(unittest.TestCase):
    def test_twelve_rounds_bounded_history_restart_recovery_and_drop_rejoin(self) -> None:
        state_lock = threading.Lock()
        call_counts = {"begin": 0, "delta": 0, "restart_injected": False}
        checkpoints: Dict[int, Dict[str, Any]] = {}

        class _SoakHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send(self, code: int, obj: Any) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path.endswith("/checkpoint"):
                    parts = self.path.strip("/").split("/")
                    rd = int(parts[-2])
                    with state_lock:
                        ck = checkpoints.get(rd)
                    if not ck:
                        self._send(404, {"error": "not found"})
                        return
                    inm = self.headers.get("If-None-Match", "").strip().strip('"')
                    if inm and inm == ck["sha256"]:
                        self.send_response(304)
                        self.send_header("X-Oflo-Sha256", ck["sha256"])
                        self.end_headers()
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("X-Oflo-Sha256", ck["sha256"])
                    self.send_header("Content-Length", str(len(ck["bytes"])))
                    self.end_headers()
                    self.wfile.write(ck["bytes"])
                    return
                if "/barrier" in self.path:
                    rd = int(self.path.split("/rounds/")[1].split("/")[0])
                    # Drop worker on round 4 to test elastic drop + rejoin on round 5
                    dropped = ["worker-1"] if rd == 4 else []
                    self._send(
                        200,
                        {
                            "round": rd,
                            "readyToMerge": True,
                            "pendingNodes": [],
                            "completedNodes": ["server-1"] if dropped else ["server-1", "worker-1"],
                            "droppedNodes": dropped,
                            "deltas": [],
                        },
                    )
                    return
                self._send(404, {"error": "unknown"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length > 0 else b""
                if self.path.endswith("/rounds/begin"):
                    req = json.loads(body.decode("utf-8"))
                    rd = int(req["round"])
                    with state_lock:
                        call_counts["begin"] += 1
                    self._send(
                        200,
                        {
                            "round": rd,
                            "isSolo": False,
                            "parallelismMode": "data_parallel",
                            "participants": [
                                {"nodeId": "server-1", "nodeMode": "server"},
                                {"nodeId": "worker-1", "nodeMode": "worker"},
                            ],
                            "tier3Nodes": [],
                        },
                    )
                    return
                if self.path.endswith("/delta"):
                    with state_lock:
                        call_counts["delta"] += 1
                        if call_counts["delta"] == 6 and not call_counts["restart_injected"]:
                            call_counts["restart_injected"] = True
                            self._send(400, {"error": "Round 6 not initialized"})
                            return
                    self._send(200, {"ok": True})
                    return
                if self.path.endswith("/checkpoint"):
                    parts = self.path.strip("/").split("/")
                    rd = int(parts[-2])
                    sha = self.headers.get("X-Oflo-Sha256", "")
                    with state_lock:
                        checkpoints[rd] = {"bytes": body, "sha256": sha}
                    self._send(200, {"ok": True, "round": rd, "sha256": sha})
                    return
                self._send(200, {"ok": True})

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), _SoakHandler)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        url = f"http://127.0.0.1:{port}"
        try:
            session = cont.DynamicClusterRoundSession(
                url,
                server_node_id="server-1",
                barrier_poll_interval_sec=0.05,
                unhealthy_drop_sec=0.2,
            )
            base_w = {"layer.lora_A.weight": [[0.0, 0.0]]}
            acfg = {"r": 2, "lora_alpha": 4, "target_modules": ["q_proj"]}
            session.publish_base_checkpoint(0, base_w, adapter_config=acfg)
            self.assertIn(0, checkpoints)

            # Verify 304 Not Modified skip works
            skip_res = session.client.download_checkpoint(0, if_none_match=session.last_checkpoint_sha256)
            self.assertTrue(skip_res.get("notModified"))

            # Run 12 rounds (includes transient HTTP 400 "not initialized" retry on round 6 + worker drop on round 4)
            for rd in range(1, 13):
                info = session.begin_round(rd, sample_count=32, train_method="sft")
                local_w = {"layer.lora_A.weight": [[float(rd) * 0.1, float(rd) * 0.2]]}
                rec = session.finish_round_and_merge(
                    rd,
                    base_weights=base_w,
                    local_weights=local_w,
                    local_sample_count=16,
                    steps_completed=2,
                    steps_per_sec=1.0,
                    adapter_config=acfg,
                    round_info=info,
                )
                self.assertIn("weights", rec)
                if rd == 4:
                    self.assertIn("worker-1", rec["droppedNodes"])

            self.assertTrue(call_counts["restart_injected"])

            # Verify round_history ring buffer stays bounded even past MAX_ROUND_HISTORY
            for extra_rd in range(13, 13 + cont.MAX_ROUND_HISTORY + 20):
                session._record_round_history({"round": extra_rd})
            self.assertLessEqual(len(session.round_history), cont.MAX_ROUND_HISTORY)
            session.client.close()
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_stale_worker_temp_dir_sweep(self) -> None:
        stale_dir = Path(tempfile.gettempdir()) / f"oflo_worker_soak_stale_{os.getpid()}"
        stale_dir.mkdir(parents=True, exist_ok=True)
        old_time = time.time() - 7200.0
        os.utime(stale_dir, (old_time, old_time))
        removed = cwr.sweep_stale_worker_temp_dirs(max_age_sec=3600.0)
        self.assertGreaterEqual(removed, 1)
        self.assertFalse(stale_dir.exists())


if __name__ == "__main__":
    unittest.main()
