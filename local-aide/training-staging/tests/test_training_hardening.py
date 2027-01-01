#!/usr/bin/env python3
"""Unit tests for Phase 4 Python training pipeline & backfill hardening (stdlib unittest only)."""
from __future__ import annotations

import datetime
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

TRAINING_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_ROOT.parent
SCRIPTS_ROOT = REPO_ROOT / "scripts"

for _p in (str(TRAINING_ROOT), str(SCRIPTS_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_and_promote
import export_adapter
import prepare_dataset
import backfill_loss_history


ISO_UTC_FMT = "%Y-%m-%dT%H:%M:%SZ"


def _assert_iso_utc(tc: unittest.TestCase, value: str) -> datetime.datetime:
    try:
        return datetime.datetime.strptime(value, ISO_UTC_FMT).replace(tzinfo=datetime.timezone.utc)
    except ValueError as exc:
        tc.fail(f"Expected ISO-8601 UTC timestamp, got {value!r}: {exc}")


class EvalAndPromoteHardeningTests(unittest.TestCase):
    def test_grade_probe_passes_valid_code_and_tests(self) -> None:
        probe = {
            "check": {
                "type": "python_exec",
                "max_lines": 10,
                "tests": ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"],
            }
        }
        ok, reason = eval_and_promote.grade_probe(probe, "```python\ndef add(a, b):\n    return a + b\n```")
        self.assertTrue(ok, reason)
        self.assertEqual(reason, "ok")

    def test_grade_probe_failing_assertion_returns_exec_failed(self) -> None:
        probe = {
            "check": {
                "type": "python_exec",
                "tests": ["assert double(4) == 8"],
            }
        }
        ok, reason = eval_and_promote.grade_probe(probe, "def double(x):\n    return x + 1\n")
        self.assertFalse(ok)
        self.assertTrue(reason.startswith("exec_failed:"), reason)
        self.assertIn("AssertionError", reason)

    def test_grade_probe_syntax_error_fails_before_exec(self) -> None:
        probe = {
            "check": {
                "type": "python_exec",
                "tests": ["assert True"],
            }
        }
        ok, reason = eval_and_promote.grade_probe(probe, "def broken(:\n    pass\n")
        self.assertFalse(ok)
        self.assertTrue(reason.startswith("syntax_error:"), reason)

    def test_grade_probe_infinite_loop_times_out_in_child_process(self) -> None:
        probe = {
            "check": {
                "type": "python_exec",
                "timeout_sec": 1,
                "tests": ["assert True"],
            }
        }
        t0 = time.monotonic()
        ok, reason = eval_and_promote.grade_probe(probe, "while True:\n    pass\n")
        elapsed = time.monotonic() - t0
        self.assertFalse(ok)
        self.assertEqual(reason, "exec_timeout:1s")
        self.assertLess(elapsed, 5.0)

    def test_grade_probe_runs_in_isolated_process_without_mutating_caller(self) -> None:
        parent_pid = os.getpid()
        sentinel_key = "LOCAL_AIDE_PROBE_ISOLATION_SENTINEL"
        os.environ.pop(sentinel_key, None)
        probe = {
            "check": {
                "type": "python_exec",
                "tests": [
                    f"assert child_pid != {parent_pid}",
                ],
            }
        }
        code = (
            "import os\n"
            f"os.environ[{sentinel_key!r}] = 'mutated'\n"
            "child_pid = os.getpid()\n"
        )
        ok, reason = eval_and_promote.grade_probe(probe, code)
        self.assertTrue(ok, reason)
        self.assertNotIn(sentinel_key, os.environ)

    def test_training_dir_env_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"LOCAL_AIDE_TRAINING_DIR": tmp}):
                self.assertEqual(eval_and_promote._training_dir(), Path(tmp))


class ExportAdapterHardeningTests(unittest.TestCase):
    def _setup_mock_export_env(self, root: Path) -> tuple[Path, Path, Path]:
        adapters_dir = root / "adapters"
        ver_dir = adapters_dir / "v1"
        (ver_dir / "peft").mkdir(parents=True, exist_ok=True)
        shard1 = root / "Qwen4-test-00001-of-00002.gguf"
        shard2 = root / "Qwen4-test-00002-of-00002.gguf"
        shard1.write_bytes(b"base-shard-1")
        shard2.write_bytes(b"base-shard-2")
        cfg_path = root / "config.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "adapters_dir": str(adapters_dir),
                    "export_mode": "merge",
                    "gguf_arch": "qwen4exp",
                    "ollama_live_tag": "qwen4-35b-a3b:iq4xs",
                    "ollama_base_tag": "qwen4-35b-a3b:iq4xs-base",
                    "ollama_candidate_tag": "qwen4-35b-a3b:iq4xs-candidate",
                    "base_gguf_shards": [str(shard1), str(shard2)],
                }
            ),
            encoding="utf-8",
        )
        merged_expected = ver_dir / shard1.name
        return cfg_path, ver_dir, merged_expected

    def test_rslora_scale_and_finally_cleanup_on_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path, _, merged_expected = self._setup_mock_export_env(Path(tmp))
            observed: dict[str, object] = {}

            def fake_convert(peft_dir: Path, adapter_gguf: Path, arch: str) -> tuple[int, float, int, bool]:
                adapter_gguf.write_bytes(b"fake-adapter")
                return (10, 32.0, 32, True)

            def fake_merge(base_s1: Path, adapter_gguf: Path, out_merged: Path, scale: float) -> None:
                observed["scale"] = scale
                out_merged.write_bytes(b"merged-data")

            def fake_create(**kwargs: object) -> None:
                merged_path = kwargs["merged_shard1"]
                assert isinstance(merged_path, Path)
                observed["existed_during_create"] = merged_path.is_file()

            with (
                mock.patch.object(export_adapter, "assert_not_llama_router", return_value="0.6.0"),
                mock.patch.object(export_adapter, "convert_peft_to_gguf", side_effect=fake_convert),
                mock.patch.object(export_adapter, "merge_lora_into_gguf", side_effect=fake_merge),
                mock.patch.object(export_adapter, "create_ollama_via_merge", side_effect=fake_create),
            ):
                rc = export_adapter.main(["--config", str(cfg_path), "--version", "v1", "--mode", "merge"])

            self.assertEqual(rc, 0)
            self.assertAlmostEqual(float(observed["scale"]), 32.0 / math.sqrt(32), places=9)
            self.assertTrue(observed.get("existed_during_create"))
            self.assertFalse(merged_expected.exists(), "merged_shard1 must be deleted after success")

    def test_finally_cleanup_on_create_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path, _, merged_expected = self._setup_mock_export_env(Path(tmp))

            def fake_convert(peft_dir: Path, adapter_gguf: Path, arch: str) -> tuple[int, float, int, bool]:
                adapter_gguf.write_bytes(b"fake-adapter")
                return (10, 64.0, 16, True)

            def fake_merge(base_s1: Path, adapter_gguf: Path, out_merged: Path, scale: float) -> None:
                self.assertAlmostEqual(scale, 64.0 / math.sqrt(16), places=9)
                out_merged.write_bytes(b"merged-data-before-failure")

            def fake_create_fail(**kwargs: object) -> None:
                merged_path = kwargs["merged_shard1"]
                assert isinstance(merged_path, Path)
                self.assertTrue(merged_path.is_file())
                raise RuntimeError("simulated ollama create failure")

            with (
                mock.patch.object(export_adapter, "assert_not_llama_router", return_value="0.6.0"),
                mock.patch.object(export_adapter, "convert_peft_to_gguf", side_effect=fake_convert),
                mock.patch.object(export_adapter, "merge_lora_into_gguf", side_effect=fake_merge),
                mock.patch.object(export_adapter, "create_ollama_via_merge", side_effect=fake_create_fail),
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated ollama create failure"):
                    export_adapter.main(["--config", str(cfg_path), "--version", "v1", "--mode", "merge"])

            self.assertFalse(merged_expected.exists(), "merged_shard1 must be deleted on failure")

    def test_training_dir_env_override_in_parser(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"LOCAL_AIDE_TRAINING_DIR": tmp}):
                args = export_adapter.build_parser().parse_args([])
                self.assertEqual(Path(args.config), Path(tmp) / "config.json")

    def test_compute_lora_scale_standard_vs_rslora(self) -> None:
        self.assertAlmostEqual(export_adapter.compute_lora_scale(32.0, 32, True), 32.0 / math.sqrt(32), places=9)
        self.assertAlmostEqual(export_adapter.compute_lora_scale(32.0, 32, False), 1.0, places=9)
        self.assertAlmostEqual(export_adapter.compute_lora_scale(64.0, 16, False), 4.0, places=9)

    def test_assert_not_llama_router_rejects_router(self) -> None:
        fake_resp = mock.MagicMock()
        fake_resp.__enter__.return_value.read.return_value = b'{"version": "0.40.22-llama-router"}'
        with mock.patch("urllib.request.urlopen", return_value=fake_resp):
            with self.assertRaisesRegex(RuntimeError, "llama-router"):
                export_adapter.assert_not_llama_router("http://127.0.0.1:11434")

    def test_ollama_env_for_url_sets_isolated_host(self) -> None:
        env = export_adapter._ollama_env_for_url("http://127.0.0.1:11439/")
        self.assertEqual(env["OLLAMA_HOST"], "127.0.0.1:11439")


class PrepareDatasetHardeningTests(unittest.TestCase):
    def test_extract_fields_accepts_system_variants(self) -> None:
        for key in ("systemPrompt", "system_prompt", "system"):
            rec = {
                "mode": "code",
                key: f"sys-via-{key}",
                "prompt": "Write a helper function",
                "response": "def helper():\n    return 1\n",
            }
            extracted = prepare_dataset.extract_fields(rec)
            self.assertIsNotNone(extracted)
            assert extracted is not None
            mode, sys_prompt, prompt, response = extracted
            self.assertEqual(mode, "code")
            self.assertEqual(sys_prompt, f"sys-via-{key}")
            self.assertEqual(prompt, rec["prompt"])
            self.assertEqual(response, rec["response"])

    def test_extract_fields_defaults_empty_when_no_system_key(self) -> None:
        extracted = prepare_dataset.extract_fields({"prompt": "hi there", "response": "hello world"})
        self.assertEqual(extracted, ("prompt", "", "hi there", "hello world"))


class BackfillLossHistoryHardeningTests(unittest.TestCase):
    def test_import_has_zero_side_effects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            isolated_root = Path(tmp) / "nonexistent-training-root"
            env = dict(os.environ)
            env["LOCAL_AIDE_TRAINING_DIR"] = str(isolated_root)
            code = (
                f"import sys; sys.path.insert(0, {str(SCRIPTS_ROOT)!r}); "
                "import backfill_loss_history; "
                "assert callable(backfill_loss_history.main)"
            )
            proc = subprocess.run(
                [sys.executable, "-B", "-c", code],
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout.strip(), "")
            self.assertFalse(isolated_root.exists(), "Importing backfill_loss_history must not create files")

    def test_backfill_creates_parent_recovers_corrupt_json_computes_elapsed_and_preserves_flat_eval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            logs_dir = root / "logs"
            logs_dir.mkdir(parents=True)

            # Log 1: timestamped, consecutive identical test losses across rounds + exact duplicate replay
            log1 = logs_dir / "train-20260401-100000.log"
            log1.write_text(
                "\n".join(
                    [
                        "2026-04-01 10:00:00 {'loss': 1.500}",
                        "2026-04-01 10:01:00 {'loss': 1.300}",
                        "2026-04-01 10:02:00 Testing Loss: 0.700 -> 0.65000",
                        "2026-04-01 10:02:00 Testing Loss: 0.700 -> 0.65000",
                        "2026-04-01 10:03:00 {'loss': 1.200}",
                        "2026-04-01 10:04:00 {'loss': 1.100}",
                        "2026-04-01 10:05:30 Testing Loss: 0.65000 -> 0.65000",
                        "2026-04-01 10:05:30 AA Intelligence: 62.5",
                        "2026-04-01 10:05:30 PROMOTED v12",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            # Log 2: no timestamps inside log -> must fall back to file mtime ISO UTC, never filename
            log2 = logs_dir / "train-notimestamp.log"
            log2.write_text(
                "\n".join(
                    [
                        "{'loss': 2.100}",
                        "{'loss': 2.000}",
                        "{'loss': 1.900}",
                        "{'loss': 1.800}",
                        "eval_loss: 0.900",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            # Case A: missing nested parent dir
            nested_state = root / "deep" / "nested" / "loss-history.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = backfill_loss_history.main(["--logs", str(logs_dir), "--state", str(nested_state)])
            self.assertEqual(rc, 0)
            self.assertTrue(nested_state.is_file())

            data = json.loads(nested_state.read_text(encoding="utf-8"))
            sessions = data["sessions"]
            self.assertEqual(len(sessions), 2)

            by_ver = {s["version"]: s for s in sessions}
            s1 = by_ver["v12"]
            _assert_iso_utc(self, s1["startedUtc"])
            _assert_iso_utc(self, s1["updatedUtc"])
            self.assertEqual(s1["startedUtc"], "2026-04-01T02:00:00Z")
            self.assertEqual(s1["updatedUtc"], "2026-04-01T02:05:30Z")
            self.assertEqual(s1["elapsedSec"], 330)
            self.assertEqual(s1["testLosses"], [0.65, 0.65])
            self.assertEqual(s1["testStepIndices"], [1, 3])
            self.assertTrue(s1["promoted"])
            self.assertEqual(s1["aaScore"], 62.5)

            s2 = [s for s in sessions if s is not s1][0]
            self.assertNotEqual(s2["startedUtc"], "train-notimestamp")
            _assert_iso_utc(self, s2["startedUtc"])
            _assert_iso_utc(self, s2["updatedUtc"])
            self.assertEqual(s2["elapsedSec"], 0)
            self.assertEqual(s2["testLosses"], [0.9])

            # Case B: corrupt existing JSON is recovered cleanly
            corrupt_state = root / "corrupt-loss-history.json"
            corrupt_state.write_text("{corrupt json", encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                rc2 = backfill_loss_history.main(["--logs", str(logs_dir), "--state", str(corrupt_state)])
            self.assertEqual(rc2, 0)
            data2 = json.loads(corrupt_state.read_text(encoding="utf-8"))
            self.assertEqual(len(data2["sessions"]), 2)

    def test_hf_unreachable_skips_streaming_sources(self):
        import dataset_stream
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = {
                "round_tmp_dir": str(root / "tmp"),
                "stream_cursor_file": str(root / "cursor.json"),
                "test_hashes_path": str(root / "test_hashes.json"),
                "dataset_test_path": str(root / "missing_test.jsonl"),
                "dataset_audit_test_path": str(root / "missing_audit.jsonl"),
                "inbox_dataset_path": str(root / "missing_inbox.jsonl"),
                "gold_dataset_path": str(root / "missing_gold.jsonl"),
                "round_examples": 64,
                "streaming_sources": [
                    {"id": "magicoder", "repo": "x/y", "weight": 1.0, "category": "coding"}
                ],
            }
            with mock.patch.object(dataset_stream, "_hf_reachable", return_value=False), \
                 mock.patch.object(dataset_stream, "_stream_from_hf") as m_stream:
                out_p, cnt, brk = dataset_stream.fetch_round_chunk(cfg, round_num=1, mark_inbox_consumed=False)
                fresh_p, fresh_cnt, fresh_brk = dataset_stream.fetch_fresh_eval_slice(cfg, round_num=1)
                self.assertEqual(m_stream.call_count, 0)
                self.assertEqual(fresh_p, None)
                self.assertEqual(fresh_cnt, 0)
                self.assertEqual(fresh_brk, {})
                self.assertEqual(cnt, 0)
                self.assertTrue(out_p.exists())
            self.assertTrue(dataset_stream._is_network_abort_error(RuntimeError("[Errno 11001] getaddrinfo failed")))
            self.assertTrue(dataset_stream._is_network_abort_error(RuntimeError("Could not resolve host")))
            self.assertFalse(dataset_stream._is_network_abort_error(RuntimeError("Dataset column missing")))

    def test_fast_parallel_binary_splice_matches_gguf_writer_and_sha256(self) -> None:
        import hashlib
        try:
            import numpy as np
            from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter
            from gguf.quants import dequantize, quantize
        except ImportError as exc:
            self.skipTest(f"optional training dependency not installed: {exc}")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_path = root / "base-00001-of-00002.gguf"
            lora_path = root / "adapter.gguf"
            out_path = root / "merged-00001-of-00002.gguf"

            rng = np.random.default_rng(7)
            w0 = (rng.standard_normal((64, 64)).astype(np.float32) * 0.05)
            w1 = (rng.standard_normal((64, 64)).astype(np.float32) * 0.05)
            untouched = rng.standard_normal((32, 32)).astype(np.float32)
            a0 = (rng.standard_normal((64, 8)).astype(np.float32) * 0.02)
            b0 = (rng.standard_normal((8, 64)).astype(np.float32) * 0.02)
            a1 = (rng.standard_normal((64, 8)).astype(np.float32) * 0.02)
            b1 = (rng.standard_normal((8, 64)).astype(np.float32) * 0.02)
            scale = 2.0

            wb = GGUFWriter(str(base_path), "llama")
            wb.add_string("general.name", "synthetic-test")
            wb.add_uint32("llama.block_count", 2)
            wb.add_tensor("blk.0.attn_q.weight", quantize(w0, GGMLQuantizationType.Q8_0), raw_dtype=GGMLQuantizationType.Q8_0)
            wb.add_tensor("blk.0.unchanged.weight", untouched, raw_dtype=GGMLQuantizationType.F32)
            wb.add_tensor("blk.1.attn_q.weight", quantize(w1, GGMLQuantizationType.Q8_0), raw_dtype=GGMLQuantizationType.Q8_0)
            wb.write_header_to_file()
            wb.write_kv_data_to_file()
            wb.write_tensors_to_file(progress=False)
            wb.close()

            wl = GGUFWriter(str(lora_path), "llama")
            wl.add_tensor("blk.0.attn_q.weight.lora_a", a0, raw_dtype=GGMLQuantizationType.F32)
            wl.add_tensor("blk.0.attn_q.weight.lora_b", b0, raw_dtype=GGMLQuantizationType.F32)
            wl.add_tensor("blk.1.attn_q.weight.lora_a", a1, raw_dtype=GGMLQuantizationType.F32)
            wl.add_tensor("blk.1.attn_q.weight.lora_b", b1, raw_dtype=GGMLQuantizationType.F32)
            wl.write_header_to_file()
            wl.write_kv_data_to_file()
            wl.write_tensors_to_file(progress=False)
            wl.close()

            merged_cnt, got_sha = export_adapter.merge_lora_into_gguf_with_sha256(base_path, lora_path, out_path, scale=scale)
            self.assertEqual(merged_cnt, 2)
            self.assertEqual(got_sha, hashlib.sha256(out_path.read_bytes()).hexdigest())

            # Compare every tensor against exact dequant -> add -> quantize reference.
            base_r = GGUFReader(str(base_path))
            out_r = GGUFReader(str(out_path))
            base_t = {t.name: t for t in base_r.tensors}
            out_t = {t.name: t for t in out_r.tensors}
            self.assertEqual(set(out_t.keys()), set(base_t.keys()))
            self.assertEqual(out_t["blk.0.unchanged.weight"].data.tobytes(), base_t["blk.0.unchanged.weight"].data.tobytes())
            for name, a, b in (("blk.0.attn_q.weight", a0, b0), ("blk.1.attn_q.weight", a1, b1)):
                bt = base_t[name]
                np_shape = tuple(reversed(tuple(int(x) for x in bt.shape)))
                raw = np.frombuffer(np.ascontiguousarray(np.asarray(bt.data)), dtype=np.uint8)
                expected_w = np.asarray(dequantize(raw, bt.tensor_type), dtype=np.float32).reshape(np_shape)
                delta = a @ b
                expected_w = expected_w + scale * (delta if delta.shape == expected_w.shape else delta.T)
                expected_q = np.ascontiguousarray(quantize(np.ascontiguousarray(expected_w), bt.tensor_type)).view(np.uint8).tobytes()
                self.assertEqual(out_t[name].data.tobytes(), expected_q)
            self.assertEqual(str(out_r.fields["general.name"].contents()), "synthetic-test")
            export_adapter._close_gguf_reader(out_r)
            export_adapter._close_gguf_reader(base_r)
            base_t.clear()
            out_t.clear()
            del bt, base_t, out_t, out_r, base_r
            import gc
            gc.collect()

    def test_direct_blob_api_create_overwrites_candidate_and_gcs_orphan_blob(self) -> None:
        import hashlib
        import http.server
        import threading

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models_root = root / "ollama_models"
            blobs_dir = models_root / "blobs"
            live_manifest = models_root / "manifests" / "registry.ollama.ai" / "library" / "mymodel" / "live"
            cand_manifest = models_root / "manifests" / "registry.ollama.ai" / "library" / "mymodel" / "cand"
            blobs_dir.mkdir(parents=True)
            live_manifest.parent.mkdir(parents=True)

            old_unique_bytes = b"old-candidate-only-blob"
            shared_bytes = b"shared-shard2-bytes"
            new_s1_bytes = b"new-merged-shard1-bytes"
            old_unique_sha = hashlib.sha256(old_unique_bytes).hexdigest()
            shared_sha = hashlib.sha256(shared_bytes).hexdigest()
            new_s1_sha = hashlib.sha256(new_s1_bytes).hexdigest()

            (blobs_dir / f"sha256-{old_unique_sha}").write_bytes(old_unique_bytes)
            (blobs_dir / f"sha256-{shared_sha}").write_bytes(shared_bytes)

            live_manifest.write_text(json.dumps({
                "config": {"digest": f"sha256:{shared_sha}"},
                "layers": [{"digest": f"sha256:{shared_sha}"}],
            }), encoding="utf-8")
            cand_manifest.write_text(json.dumps({
                "config": {"digest": f"sha256:{old_unique_sha}"},
                "layers": [
                    {"digest": f"sha256:{old_unique_sha}"},
                    {"digest": f"sha256:{shared_sha}"},
                ],
            }), encoding="utf-8")

            merged_tmp = blobs_dir / ".oflo-merge-test.tmp"
            merged_tmp.write_bytes(new_s1_bytes)
            extra_shard = root / "model-00002-of-00002.gguf"
            extra_shard.write_bytes(shared_bytes)

            captured: dict[str, Any] = {}

            class _Handler(http.server.BaseHTTPRequestHandler):
                def log_message(self, *_a: Any) -> None:
                    return

                def do_HEAD(self) -> None:
                    if self.path.startswith("/api/blobs/sha256:"):
                        dg = self.path.split("sha256:", 1)[1]
                        self.send_response(200 if (blobs_dir / f"sha256-{dg}").is_file() else 404)
                        self.end_headers()
                        return
                    self.send_response(404)
                    self.end_headers()

                def do_POST(self) -> None:
                    if self.path == "/api/create":
                        length = int(self.headers.get("Content-Length", "0"))
                        body = json.loads(self.rfile.read(length).decode("utf-8"))
                        captured["payload"] = body
                        # Simulate Ollama overwriting candidate manifest in place.
                        cand_manifest.write_text(json.dumps({
                            "config": {"digest": f"sha256:{new_s1_sha}"},
                            "layers": [
                                {"digest": f"sha256:{new_s1_sha}"},
                                {"digest": f"sha256:{shared_sha}"},
                            ],
                        }), encoding="utf-8")
                        resp = b'{"status":"success"}\n'
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(resp)))
                        self.end_headers()
                        self.wfile.write(resp)
                        return
                    self.send_response(404)
                    self.end_headers()

            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                url = f"http://127.0.0.1:{srv.server_address[1]}"
                with mock.patch.dict(os.environ, {"OLLAMA_MODELS": str(models_root)}):
                    export_adapter.create_ollama_via_merge(
                        merged_shard1=merged_tmp,
                        extra_shards=[extra_shard],
                        candidate_tag="mymodel:cand",
                        modelfile_path=root / "Modelfile",
                        params={"num_ctx": 4096, "temperature": 0},
                        ollama_url=url,
                        shard1_filename="model-00001-of-00002.gguf",
                        merged_sha256=new_s1_sha,
                        state_dir=root / "state",
                    )
            finally:
                srv.shutdown()
                srv.server_close()

            self.assertEqual(
                captured["payload"]["files"],
                {
                    "model-00001-of-00002.gguf": f"sha256:{new_s1_sha}",
                    "model-00002-of-00002.gguf": f"sha256:{shared_sha}",
                },
            )
            self.assertEqual(captured["payload"]["parameters"], {"num_ctx": 4096, "temperature": 0})
            self.assertFalse(merged_tmp.exists(), "temp merged file should be atomically renamed into blob")
            self.assertTrue((blobs_dir / f"sha256-{new_s1_sha}").is_file())
            self.assertFalse((blobs_dir / f"sha256-{old_unique_sha}").exists(), "unreferenced old candidate blob must be GC'd")
            self.assertTrue((blobs_dir / f"sha256-{shared_sha}").is_file(), "shared blob referenced by live tag must be preserved")

    def test_direct_blob_api_create_falls_back_to_cli_on_head_404(self) -> None:
        import http.server
        import threading

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models_root = root / "ollama_models"
            (models_root / "blobs").mkdir(parents=True)
            merged_path = root / "model-00001-of-00002.gguf"
            merged_path.write_bytes(b"merged-data")

            class _Handler(http.server.BaseHTTPRequestHandler):
                def log_message(self, *_a: Any) -> None:
                    return

                def do_HEAD(self) -> None:
                    self.send_response(404)
                    self.end_headers()

            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            calls: list[list[str]] = []

            def fake_run(cmd: list[str], **_kw: Any) -> mock.MagicMock:
                calls.append(cmd)
                m = mock.MagicMock()
                m.returncode = 0
                m.stdout = ""
                m.stderr = ""
                return m

            try:
                url = f"http://127.0.0.1:{srv.server_address[1]}"
                with (
                    mock.patch.dict(os.environ, {"OLLAMA_MODELS": str(models_root)}),
                    mock.patch.object(export_adapter.subprocess, "run", side_effect=fake_run),
                ):
                    export_adapter.create_ollama_via_merge(
                        merged_shard1=merged_path,
                        extra_shards=[],
                        candidate_tag="mymodel:cand",
                        modelfile_path=root / "Modelfile",
                        params={"temperature": 0},
                        ollama_url=url,
                    )
            finally:
                srv.shutdown()
                srv.server_close()

            self.assertTrue(any("rm" in c for c in calls))
            self.assertTrue(any("create" in c for c in calls))
            self.assertTrue((root / "Modelfile").is_file())

    def test_extra_shard_sha256_cache_avoids_rehash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard = root / "extra-00002-of-00002.gguf"
            shard.write_bytes(b"first-content")
            state_dir = root / "state"

            d1 = export_adapter._get_cached_file_sha256(shard, state_dir=state_dir)
            with mock.patch.object(export_adapter, "_compute_file_sha256", side_effect=AssertionError("should use cache")):
                d2 = export_adapter._get_cached_file_sha256(shard, state_dir=state_dir)
            self.assertEqual(d1, d2)

            shard.write_bytes(b"second-content-different-size")
            d3 = export_adapter._get_cached_file_sha256(shard, state_dir=state_dir)
            self.assertNotEqual(d3, d1)


if __name__ == "__main__":
    unittest.main()
