#!/usr/bin/env python3
"""Unit & integration tests for reliability v2.1 hardening:
- Offline DNS/network failure fail-fast (<15s) into datasets/local_buffer/<pack_id>.jsonl
  with [offline-fallback] logging, capped retries (max_retries=2), and opportunistic disk cache
- Chunked streaming tokenization (chunk_size=512), malformed/oversized row filtering,
  and deterministic cursor persistence across all packs & methods (SFT/GRPO/DPO)
- Non-Qwen4 dense model targeting (require_shexp=False, dynamic num_hidden_layers)
  even when gguf_arch='qwen4exp' is left in config.json
- Dynamic base model resolution (base_model_tag, base_model_gguf_paths, base_model_hf_repo, ollama_live_tag)
- Feature detection & universal prompt/response token-offset fallback for return_assistant_tokens_mask
- OOM step-down ladder (bs 2 -> 1, seq 2048 -> 1024 -> 512, gradient checkpointing ON, gc/empty_cache, checkpoint)
  across SFT, GRPO, and DPO
- Atomic checkpoint_meta.json write/load & auto-resume + --window-end-epoch honoring
- UTF-8 / TQDM_ASCII=1 safety and run-training.ps1 syntax, no-ollama-pipe-hang, timeout tree-kill,
  SetThreadExecutionState wake-lock, stale lock reaping (dead PID & >20m heartbeat), and 3-retry recovery
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

TRAINING_ROOT = Path(__file__).resolve().parents[1]
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

import continuous_trainer as ct
import dataset_packs
import dataset_stream
import method_runners
import status_writer


class _FakeLinear:
    def __init__(self) -> None:
        self.in_features = 64
        self.out_features = 64


class _FakeConfig:
    def __init__(self, num_hidden_layers: int) -> None:
        self.num_hidden_layers = num_hidden_layers
        self.use_cache = True


class _FakeDenseModel:
    def __init__(self, num_layers: int = 32) -> None:
        self.config = _FakeConfig(num_layers)
        self.gc_enabled = False
        self.input_req_grads = False
        self._mods = [
            ("model.embed_tokens", object()),
            ("model.layers.0.self_attn.q_proj", _FakeLinear()),
            ("model.layers.0.self_attn.k_proj", _FakeLinear()),
            ("model.layers.0.self_attn.v_proj", _FakeLinear()),
            ("model.layers.0.self_attn.o_proj", _FakeLinear()),
            ("model.layers.0.mlp.gate_proj", _FakeLinear()),
            ("model.layers.0.mlp.up_proj", _FakeLinear()),
            ("model.layers.0.mlp.down_proj", _FakeLinear()),
            ("lm_head", object()),
        ]

    def named_modules(self):
        return iter(self._mods)

    def gradient_checkpointing_enable(self) -> None:
        self.gc_enabled = True

    def enable_input_require_grads(self) -> None:
        self.input_req_grads = True


class _FakePeftParam:
    def __init__(self, requires_grad: bool = True) -> None:
        self.requires_grad = requires_grad


class _FakeDensePeftModel:
    def named_parameters(self):
        return iter(
            [
                ("base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight", _FakePeftParam(True)),
                ("base_model.model.model.layers.0.self_attn.o_proj.lora_B.default.weight", _FakePeftParam(True)),
            ]
        )


class _StrictNoMaskTokenizer:
    chat_template = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        txt = "".join(f"[{m['role']}] {m['content']}\n" for m in messages)
        if add_generation_prompt:
            txt += "[assistant] "
        return txt

    def __call__(self, text, truncation=True, max_length=2048, add_special_tokens=False):
        # Simple deterministic byte-like tokenization where prefix strictly matches full text
        ids = [ord(ch) % 250 + 1 for ch in text[:max_length]]
        return {"input_ids": ids}


class _KwargsMaskTokenizer(_StrictNoMaskTokenizer):
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        if kwargs.get("return_assistant_tokens_mask"):
            raise TypeError("return_assistant_tokens_mask not supported on this template")
        return super().apply_chat_template(messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt)


class OfflineDnsAndLocalBufferTests(unittest.TestCase):
    def test_dataset_stream_dns_failure_fails_fast_into_local_buffer(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            buf_dir = root / "datasets" / "local_buffer"
            cached_rows = [
                dataset_stream.make_example(
                    f"Write Python function fn_{i} to return x + {i}.",
                    f"```python\ndef fn_{i}(x):\n    return x + {i}\n```",
                    "coding",
                    "magicoder",
                )
                for i in range(12)
            ]
            added = dataset_stream.append_to_local_buffer(buf_dir, "coding", cached_rows, max_rows=4000)
            self.assertEqual(added, 12)

            cfg = {
                "round_tmp_dir": str(root / "tmp"),
                "stream_cursor_file": str(root / "state" / "cursor.json"),
                "test_hashes_path": str(root / "datasets" / "test_hashes.json"),
                "dataset_train_path": str(root / "datasets" / "train.jsonl"),
                "dataset_test_path": str(root / "datasets" / "test_v2.jsonl"),
                "dataset_audit_test_path": str(root / "datasets" / "audit_test.jsonl"),
                "inbox_dataset_path": str(root / "missing_inbox.jsonl"),
                "gold_dataset_path": str(root / "missing_gold.jsonl"),
                "local_buffer_dir": str(buf_dir),
                "round_examples": 10,
                "streaming_sources": [
                    {"id": "magicoder", "repo": "ise-uiuc/Magicoder-Evol-Instruct-110K", "weight": 1.0, "category": "coding"}
                ],
            }

            t0 = time.monotonic()
            buf = io.StringIO()
            with redirect_stdout(buf), \
                 mock.patch.object(dataset_stream, "_hf_reachable", return_value=True), \
                 mock.patch.object(
                     dataset_stream,
                     "_stream_from_hf",
                     side_effect=RuntimeError("[Errno 11001] getaddrinfo failed"),
                 ) as m_stream:
                out_path, count, breakdown = dataset_stream.fetch_round_chunk(cfg, round_num=1, mark_inbox_consumed=False)
            elapsed = time.monotonic() - t0

            self.assertLess(elapsed, 15.0)
            self.assertEqual(m_stream.call_count, 1, "DNS/network abort must fail-fast without looping sources")
            self.assertEqual(count, 10)
            self.assertEqual(breakdown.get("local_buffer"), 10)
            self.assertIn("[offline-fallback]", buf.getvalue())
            self.assertTrue(out_path.is_file())

    def test_dataset_stream_detects_all_network_and_local_entry_errors(self) -> None:
        self.assertTrue(dataset_stream._is_network_abort_error(OSError("[Errno 11001] getaddrinfo failed")))
        self.assertTrue(dataset_stream._is_network_abort_error(ConnectionError("Connection reset by peer")))
        self.assertTrue(dataset_stream._is_network_abort_error(TimeoutError("Read timed out")))
        self.assertTrue(dataset_stream._is_network_abort_error(RuntimeError("LocalEntryNotFoundError: cannot reach hub")))
        self.assertTrue(dataset_packs._is_network_abort_error(RuntimeError("LocalEntryNotFoundError: offline")))
        self.assertFalse(dataset_stream._is_network_abort_error(ValueError("Malformed JSON column")))

    def test_dataset_packs_offline_buffer_cap_chunking_and_cursor_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            buf_dir = root / "datasets" / "local_buffer"
            cursor_path = root / "state" / "pack-cursor.json"
            inbox_path = root / "state" / "training-inbox.jsonl"

            # Verify local_buffer cap (test with small cap=5 and verify default constant is 4000)
            self.assertEqual(dataset_packs.LOCAL_BUFFER_MAX_ROWS, 4000)
            many_rows = [
                {
                    "messages": [
                        {"role": "user", "content": f"Question number {i} asking about coding patterns."},
                        {"role": "assistant", "content": f"Answer number {i} explaining clean modular Python."},
                    ]
                }
                for i in range(10)
            ]
            dataset_packs.append_to_local_buffer(buf_dir, "coding", many_rows, max_rows=5)
            loaded_cap = dataset_packs.load_local_buffer(buf_dir, "coding")
            self.assertEqual(len(loaded_cap), 5)

            # Populate inbox with extra valid rows & malformed rows
            inbox_path.parent.mkdir(parents=True, exist_ok=True)
            inbox_path.write_text(
                "\n".join(
                    [
                        json.dumps({"prompt": "Explain BFS traversal in Python.", "response": "BFS explores neighbors level by level using collections.deque."}),
                        "{bad json",
                        json.dumps({"prompt": "x", "response": "y"}),  # too short -> filtered
                        json.dumps({"prompt": "a" * 9000, "response": "b" * 100}),  # oversized -> filtered
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            # Offline fallback for reasoning pack (alias -> math) + coding + general across SFT
            out_buf = io.StringIO()
            with redirect_stdout(out_buf), \
                 mock.patch.object(dataset_packs, "_hf_reachable", return_value=False):
                built = dataset_packs.build_pack_datasets(
                    [{"packId": "coding", "weight": 0.5}, {"packId": "reasoning", "weight": 0.25}, {"packId": "general", "weight": 0.25}],
                    method="sft",
                    target_train_count=6,
                    target_eval_count=2,
                    inbox_path=inbox_path,
                    buffer_dir=buf_dir,
                    cursor_path=cursor_path,
                    allow_hf_stream=True,
                )
            self.assertGreater(len(built["train"]), 0)
            self.assertIn("[offline-fallback]", out_buf.getvalue())
            self.assertTrue(cursor_path.is_file())
            cur_data = dataset_packs.load_pack_cursor(cursor_path)
            self.assertTrue(cur_data["offsets"], "Deterministic cursor offsets must be persisted")

            # Chunked streaming tokenization (chunk_size=512) + malformed/oversized filtering
            big_rows = many_rows * 60 + [{"bad": "row"}, {"text": "z" * 9500}]  # 600 valid + 2 invalid
            tok = _StrictNoMaskTokenizer()
            chunks, stats = dataset_packs.stream_tokenize_chunks(big_rows, tok, chunk_size=512, max_chars=8000, max_seq_len=256)
            self.assertEqual(stats["accepted"], 600)
            self.assertEqual(stats["dropped_invalid"], 2)
            self.assertEqual(stats["chunks"], 2)
            self.assertEqual(len(chunks[0]), 512)
            self.assertEqual(len(chunks[1]), 88)

    def test_hf_stream_retry_cap_is_strictly_2_and_aborts_immediately_on_dns(self) -> None:
        calls = {"n": 0}

        def _fake_load_dataset(*args, **kwargs):
            calls["n"] += 1
            raise OSError("[Errno 11001] getaddrinfo failed")

        fake_datasets = mock.MagicMock()
        fake_datasets.load_dataset.side_effect = _fake_load_dataset
        with mock.patch.dict(sys.modules, {"datasets": fake_datasets}):
            with self.assertRaises(OSError):
                dataset_packs._stream_hf_rows("org/repo", "train", None, 0, 10, max_retries=10)
        self.assertEqual(calls["n"], 1, "DNS errors must abort immediately without retrying")

        calls["n"] = 0

        def _fake_transient(*args, **kwargs):
            calls["n"] += 1
            raise ValueError("temporary parquet read glitch")

        fake_datasets.load_dataset.side_effect = _fake_transient
        with mock.patch.dict(sys.modules, {"datasets": fake_datasets}), \
             mock.patch.object(dataset_packs.time, "sleep"):
            with self.assertRaises(ValueError):
                dataset_packs._stream_hf_rows("org/repo", "train", None, 0, 10, max_retries=10)
        self.assertEqual(calls["n"], 2, "Retries must be strictly capped at HF_MAX_RETRIES=2")


class NonQwen4ModelAndTokenizerTests(unittest.TestCase):
    def test_dense_model_overrides_stale_qwen4exp_arch_and_uses_dynamic_num_layers(self) -> None:
        dense_model = _FakeDenseModel(num_layers=28)
        plan = method_runners.discover_target_modules(dense_model, arch="qwen4exp")
        self.assertNotEqual(plan.architecture_mode, "qwen4_shared_expert")
        self.assertFalse(plan.is_regex)
        self.assertEqual(
            plan.target_modules,
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )

        # validate_peft_keys_and_coverage defaults to require_shexp=False and passes dense PEFT models
        total, shexp = ct.validate_peft_keys_and_coverage(_FakeDensePeftModel(), require_shexp=False)
        self.assertEqual(total, 2)
        self.assertEqual(shexp, 0)

        # Dynamic num_hidden_layers replaces hardcoded 40
        self.assertEqual(ct.resolve_num_hidden_layers(dense_model), 28)
        self.assertEqual(ct.format_gpu_layers_tag(28, 4), "24/28L")
        self.assertEqual(ct.resolve_num_hidden_layers(object()), 40)

    def test_dynamic_base_model_config_resolution(self) -> None:
        cfg = {
            "base_model_tag": "llama3.1:8b-instruct",
            "base_model_gguf_paths": ["D:/models/llama3.1-8b-Q4_K_M.gguf"],
            "base_model_hf_repo": "meta-llama/Llama-3.1-8B-Instruct",
            "ollama_live_tag": "llama3.1:8b-live",
            "baseModelDigest": "sha256:1234567890abcdef",
        }
        ctx = ct.resolve_run_context(cfg, training_root=Path(tempfile.gettempdir()))
        self.assertEqual(ctx["base_model_tag"], "llama3.1:8b-instruct")
        self.assertEqual(ctx["base_model_gguf_paths"], ["D:/models/llama3.1-8b-Q4_K_M.gguf"])
        self.assertEqual(ctx["base_model_hf_repo"], "meta-llama/Llama-3.1-8B-Instruct")
        self.assertEqual(ctx["ollama_live_tag"], "llama3.1:8b-live")
        self.assertEqual(ctx["baseModelTag"], "llama3.1:8b-instruct")

    def test_assistant_mask_feature_detection_and_offset_fallback(self) -> None:
        strict_tok = _StrictNoMaskTokenizer()
        kwargs_tok = _KwargsMaskTokenizer()
        self.assertFalse(ct.supports_assistant_tokens_mask(strict_tok))
        self.assertTrue(ct.supports_assistant_tokens_mask(kwargs_tok))

        rows = [
            {
                "prompt_hash": "h1",
                "category": "coding",
                "messages": [
                    {"role": "user", "content": "Write a function add(a, b)."},
                    {"role": "assistant", "content": "def add(a, b):\n    return a + b\n"},
                ],
            }
        ]
        torch_mod = mock.MagicMock()
        torch_mod.long = "long"
        torch_mod.tensor.side_effect = lambda data, dtype=None: data

        with mock.patch.dict(sys.modules, {"torch": torch_mod}):
            res_strict = ct.prepare_frozen_test_tensors(rows, strict_tok, max_seq_len=256)
            res_kwargs = ct.prepare_frozen_test_tensors(rows, kwargs_tok, max_seq_len=256)

        self.assertEqual(len(res_strict), 1)
        self.assertEqual(len(res_kwargs), 1)
        # Prompt tokens must be masked with -100 while assistant suffix remains unmasked
        labels_s = res_strict[0][3][0]
        self.assertEqual(labels_s[0], -100)
        self.assertTrue(any(x != -100 for x in labels_s))


class OomBackoffCheckpointAndWindowTests(unittest.TestCase):
    def test_oom_stepdown_ladder_sft_grpo_dpo_enables_gc_and_checkpoints(self) -> None:
        self.assertEqual(method_runners.next_oom_stepdown(2, 2048), (1, 2048))
        self.assertEqual(method_runners.next_oom_stepdown(1, 2048), (1, 1024))
        self.assertEqual(method_runners.next_oom_stepdown(1, 1024), (1, 512))
        self.assertIsNone(method_runners.next_oom_stepdown(1, 512))

        for method_name in ("sft", "grpo", "dpo"):
            model = _FakeDenseModel(num_layers=24)
            attempts: List[tuple[int, int]] = []
            checkpoints: List[tuple[int, int]] = []

            def _step(bs: int, seq_len: int) -> str:
                attempts.append((bs, seq_len))
                if (bs, seq_len) != (1, 512):
                    raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
                return f"ok:{method_name}"

            with mock.patch.object(method_runners, "clear_cuda_cache") as m_clear:
                res, final_bs, final_seq, retries = method_runners.run_with_oom_backoff(
                    _step,
                    batch_size=2,
                    max_seq_len=2048,
                    model=model,
                    on_checkpoint=lambda b, s: checkpoints.append((b, s)),
                )

            self.assertEqual(res, f"ok:{method_name}")
            self.assertEqual((final_bs, final_seq), (1, 512))
            self.assertEqual(retries, 3)
            self.assertEqual(attempts, [(2, 2048), (1, 2048), (1, 1024), (1, 512)])
            self.assertEqual(checkpoints, [(1, 2048), (1, 1024), (1, 512)])
            self.assertTrue(model.gc_enabled, f"Gradient checkpointing must be enabled for {method_name}")
            self.assertFalse(model.config.use_cache)
            self.assertEqual(m_clear.call_count, 3)

    def test_atomic_checkpoint_meta_and_window_end_epoch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            state_dir = Path(td) / "state"
            meta = {
                "round": 7,
                "globalStep": 140,
                "method": "sft",
                "baseModelTag": "qwen3:14b",
                "baseModelDigest": "sha256:abcd1234",
                "batchSize": 1,
                "maxSeqLen": 1024,
                "checkpointDir": str(state_dir / "ckpt"),
                "reason": "pause_for_query",
            }
            p = ct.save_checkpoint_meta(state_dir, meta)
            self.assertEqual(p.name, "checkpoint_meta.json")
            self.assertTrue(p.is_file())

            loaded = ct.load_checkpoint_meta(state_dir, expected_digest="sha256:abcd1234")
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded["round"], 7)
            self.assertEqual(loaded["batchSize"], 1)
            self.assertEqual(loaded["maxSeqLen"], 1024)

            # Different model digest must NOT auto-resume incompatible weights
            self.assertIsNone(ct.load_checkpoint_meta(state_dir, expected_digest="sha256:deadbeef"))

            # --window-end-epoch check
            self.assertFalse(ct.is_window_end_epoch_reached(0.0))
            self.assertFalse(ct.is_window_end_epoch_reached(time.time() + 300.0))
            self.assertTrue(ct.is_window_end_epoch_reached(time.time() - 5.0))
            args = ct.build_parser().parse_args(["--window-end-epoch", "1799999999"])
            self.assertEqual(args.window_end_epoch, 1799999999.0)
            self.assertTrue(ct.is_stop_requested({"stop_flag_file": str(state_dir / "none.flag")}, window_end_epoch=time.time() - 1.0))

    def test_status_writer_includes_structured_failure_fields(self) -> None:
        for key in ("lastError", "lastErrorStage", "recoveryAction", "baseModelTag"):
            self.assertIn(key, status_writer.DEFAULT_STATUS_KEYS)


class RunTrainingPs1ReliabilityTests(unittest.TestCase):
    def test_ps1_static_contracts_utf8_no_ollama_pipe_hang_wakelock_and_window_arg(self) -> None:
        ps1_path = TRAINING_ROOT / "run-training.ps1"
        src = ps1_path.read_text(encoding="utf-8")

        # Must NEVER call ollama stop via Invoke-ProcessClean
        self.assertNotIn('Invoke-ProcessClean -Tag "ollama"', src)
        self.assertNotIn('@("stop", $OllamaLiveTag)', src)
        # Uses HTTP /api/ps + keep_alive = 0 + Stop-Process instead
        self.assertIn("/api/ps", src)
        self.assertIn("keep_alive = 0", src)
        self.assertIn('Stop-Process -Name "ollama", "ollama app" -Force', src)

        # Mandatory timeout + process-tree kill in Invoke-ProcessClean
        self.assertIn("[int]$TimeoutSec", src)
        self.assertIn("taskkill.exe", src)
        self.assertIn("WaitForExit(3000)", src)

        # Wake lock via SetThreadExecutionState cleared in finally
        self.assertIn("SetThreadExecutionState", src)
        self.assertIn("Enable-SystemWakeLock", src)
        self.assertIn("Disable-SystemWakeLock", src)

        # UTF-8 / ASCII tqdm / short HF timeouts for Python subprocesses
        self.assertIn('"TQDM_ASCII"', src)
        self.assertNotIn('"TQDM_ASCII"] = "1"', src)
        self.assertNotIn('"TQDM_ASCII"                      = "1"', src)
        self.assertIn('"PYTHONUTF8"', src)
        self.assertIn('"PYTHONIOENCODING"', src)
        self.assertIn('"HF_HUB_ETAG_TIMEOUT"', src)
        self.assertIn('"HF_HUB_DOWNLOAD_TIMEOUT"', src)
        self.assertIn('"25"', src)

        # Stale lock heartbeat + 20m threshold + recovery retries + failure fields + window-end-epoch
        self.assertIn("lastHeartbeatUtc", src)
        self.assertIn("$StaleHeartbeatMinutes = 20", src)
        self.assertIn("$maxAttempts = 3", src)
        self.assertIn("lastError", src)
        self.assertIn("lastErrorStage", src)
        self.assertIn("recoveryAction", src)
        self.assertIn("--window-end-epoch", src)

    def test_ps1_ast_valid_and_zero_bash_chaining_and_stale_lock_heartbeat_reap(self) -> None:
        ps1_path = TRAINING_ROOT / "run-training.ps1"
        cmd = (
            f"$f = '{str(ps1_path)}'; "
            "$tokens = $null; $errors = $null; "
            "$null = [System.Management.Automation.Language.Parser]::ParseFile($f, [ref]$tokens, [ref]$errors); "
            "$badOps = @($tokens | Where-Object { $_.Kind -in @('AndAnd','OrOr') -or ($_.TokenFlags -band [System.Management.Automation.Language.TokenFlags]::BinaryOperator -and $_.Text -in @('&&','||')) }); "
            "if ($errors.Count -gt 0 -or $badOps.Count -gt 0) { "
            "  Write-Error \"errors=$($errors.Count) badOps=$($badOps.Count)\"; "
            "  foreach ($e in $errors) { Write-Error $e.ToString() }; "
            "  exit 1 "
            "}; Write-Output 'AST_OK'"
        )
        proc = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
        self.assertIn("AST_OK", proc.stdout)

        # Verify stale >20m heartbeat lock on a LIVE PID is reaped cleanly by run-training.ps1 -DryRun
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            state = base / "state"
            state.mkdir(parents=True, exist_ok=True)
            (base / "config.json").write_text(
                json.dumps(
                    {
                        "schedule_enabled": True,
                        "window_start_local": "08:00",
                        "window_end_local": "12:00",
                        "window_days": [],
                    }
                ),
                encoding="utf-8",
            )
            # Use current python process PID (guaranteed alive!) with a 35-minute-old heartbeat
            old_hb = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 35 * 60))
            (state / "run-lock.json").write_text(
                json.dumps({"pid": os.getpid(), "startedUtc": old_hb, "lastHeartbeatUtc": old_hb}),
                encoding="utf-8",
            )
            run_proc = subprocess.run(
                [
                    "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                    "-File", str(ps1_path),
                    "-BaseDir", str(base),
                    "-DryRun",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(run_proc.returncode, 0, run_proc.stdout + "\n" + run_proc.stderr)
            self.assertIn("heartbeat", run_proc.stdout.lower())
            self.assertIn("reaping stale run-lock.json", run_proc.stdout.lower())

    def test_ps1_infers_basedir_from_psscriptroot_without_env_or_arg(self) -> None:
        ps1_path = TRAINING_ROOT / "run-training.ps1"
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            copied = base / "run-training.ps1"
            copied.write_bytes(ps1_path.read_bytes())
            (base / "TrainingEnv.ps1").write_bytes((TRAINING_ROOT / "TrainingEnv.ps1").read_bytes())
            (base / "config.json").write_text(
                json.dumps(
                    {
                        "schedule_enabled": True,
                        "window_start_local": "08:00",
                        "window_end_local": "12:00",
                        "window_days": [],
                        "base_model_tag": "custom-model:latest",
                    }
                ),
                encoding="utf-8",
            )
            env = dict(os.environ)
            env.pop("OFLO_TRAINING_DIR", None)
            env.pop("LOCAL_AIDE_TRAINING_DIR", None)
            run_proc = subprocess.run(
                [
                    "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                    "-File", str(copied),
                    "-DryRun",
                ],
                capture_output=True,
                text=True,
                env=env,
                timeout=30,
            )
            self.assertEqual(run_proc.returncode, 0, run_proc.stdout + "\n" + run_proc.stderr)
            self.assertTrue((base / "logs").is_dir())
            self.assertTrue(any((base / "logs").glob("train-*.log")), "Expected log file inside $PSScriptRoot, not ~/oflo/training")


if __name__ == "__main__":
    unittest.main()
