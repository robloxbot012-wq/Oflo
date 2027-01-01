#!/usr/bin/env python3
"""Unit tests for audit performance bug fixes & training crash redundancy (stdlib unittest only)."""
from __future__ import annotations

import io
import json
import math
import os
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

TRAINING_ROOT = Path(__file__).resolve().parents[1]
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

import aa_intelligence_eval as aa_mod  # noqa: E402
import continuous_trainer as ct  # noqa: E402
import eval_and_promote as ep  # noqa: E402
import probe_grader  # noqa: E402


class _FakeTensor:
    """Minimal pure-Python stand-in for torch.Tensor used in tokenizer/eval unit tests."""

    def __init__(self, data: list, dtype: object = None) -> None:
        self.data = data
        self.dtype = dtype

    def tolist(self) -> list:
        return self.data

    def size(self, dim: int = 0) -> int:
        if dim == 0:
            return len(self.data)
        if dim == 1 and self.data and isinstance(self.data[0], list):
            return len(self.data[0])
        return 0


def _make_fake_torch(
    *,
    cuda_available: bool = True,
    bf16_supported: bool = True,
    bf16_raises: bool = False,
) -> types.ModuleType:
    mod = types.ModuleType("torch")
    mod.long = "torch.int64"  # type: ignore[attr-defined]
    mod.bfloat16 = "torch.bfloat16"  # type: ignore[attr-defined]
    mod.float16 = "torch.float16"  # type: ignore[attr-defined]
    mod.tensor = lambda data, dtype=None: _FakeTensor(data, dtype=dtype)  # type: ignore[attr-defined]

    class FakeOutOfMemoryError(RuntimeError):
        pass

    cuda = types.SimpleNamespace()
    cuda.OutOfMemoryError = FakeOutOfMemoryError
    cuda.is_available = lambda: cuda_available
    cuda.empty_cache_calls = 0

    def _empty_cache() -> None:
        cuda.empty_cache_calls += 1

    cuda.empty_cache = _empty_cache
    cuda.synchronize = lambda: None
    cuda.ipc_collect = lambda: None

    if bf16_raises:
        def _bf16_fail() -> bool:
            raise RuntimeError("CUDA driver does not support bf16 query")
        cuda.is_bf16_supported = _bf16_fail
    else:
        cuda.is_bf16_supported = lambda: bf16_supported

    mod.cuda = cuda  # type: ignore[attr-defined]
    mod.OutOfMemoryError = FakeOutOfMemoryError  # type: ignore[attr-defined]
    mod.empty = lambda shape, dtype=None, device=None: _FakeTensor([0], dtype=dtype)  # type: ignore[attr-defined]
    return mod


def _write_minimal_eval_fixture(root: Path) -> tuple[Path, Path, Path]:
    probes = root / "probes.jsonl"
    probes.write_text(
        json.dumps({"id": "p1", "prompt": "say ok", "check": {"type": "regex", "must_match": ["ok"]}}) + "\n",
        encoding="utf-8",
    )
    cfg = root / "config.json"
    cfg.write_text(
        json.dumps(
            {
                "adapters_dir": str(root / "adapters"),
                "active_model_file": str(root / "state" / "active-model.json"),
                "local_aide_active_model_file": str(root / "local-aide" / "active-model.json"),
                "local_aide_cache_dir": str(root / "local-aide" / "cache"),
                "continuous_metrics_file": str(root / "state" / "continuous-metrics.json"),
                "pending_promotion_file": str(root / "state" / "pending-promotion.json"),
                "status_file": str(root / "state" / "training-status.json"),
            }
        ),
        encoding="utf-8",
    )
    reports_dir = root / "reports"
    return cfg, probes, reports_dir


class EvalAndPromoteAuditTests(unittest.TestCase):
    def test_blind_audit_gate_improvement_regression_none_and_nan(self) -> None:
        # Improvement passes
        ok, reason = ep.evaluate_blind_audit_gate(0.6422, 0.6636, paired_z=-5.0)
        self.assertTrue(ok, reason)

        # Significant regression rejects
        ok_reg, reason_reg = ep.evaluate_blind_audit_gate(0.6800, 0.6636, paired_z=3.2)
        self.assertFalse(ok_reg, reason_reg)
        self.assertIn("audit_regressed", reason_reg)

        # Missing live baseline passes with explicit reason
        ok_none, reason_none = ep.evaluate_blind_audit_gate(0.65, None)
        self.assertTrue(ok_none)
        self.assertEqual(reason_none, "no_live_audit_baseline")

        # NaN / Inf candidate audit loss MUST ALWAYS reject (even if live baseline is None)
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            ok_bad, reason_bad = ep.evaluate_blind_audit_gate(bad_val, 0.66)
            self.assertFalse(ok_bad, f"Expected non-finite {bad_val} to reject")
            self.assertIn("non_finite_candidate_audit_loss", reason_bad)

            ok_bad_no_base, reason_bad_no_base = ep.evaluate_blind_audit_gate(bad_val, None)
            self.assertFalse(ok_bad_no_base, f"Expected non-finite {bad_val} with None baseline to reject")
            self.assertIn("non_finite_candidate_audit_loss", reason_bad_no_base)

        # NaN paired_z must not silently bypass an unpaired regression
        ok_nan_z, reason_nan_z = ep.evaluate_blind_audit_gate(0.75, 0.60, paired_z=float("nan"))
        self.assertFalse(ok_nan_z, reason_nan_z)

    def test_main_nan_audit_loss_and_none_live_baseline_never_typeerror(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, probes, reports_dir = _write_minimal_eval_fixture(root)
            fake_eval = {"score": 100.0, "passed": 1, "total": 1, "probes": []}

            with (
                mock.patch.object(aa_mod, "assert_native_ollama", return_value="0.40.25"),
                mock.patch.object(ep, "ensure_base_snapshot", return_value={"status": "cold_backup_verified"}),
                mock.patch.object(ep, "evaluate_model", return_value=fake_eval),
                mock.patch.object(ep, "list_ollama_tags", return_value=["qwen4-35b-a3b:iq4xs-candidate"]),
                mock.patch.object(ep, "get_model_digest", return_value="deadbeef"),
                mock.patch.object(ep, "cleanup_non_live_qwen4_tags", return_value=1),
                mock.patch.object(ep, "status_writer", None),
                redirect_stdout(io.StringIO()),
            ):
                # Case 1: NaN candidate audit loss with missing live baseline -> must reject cleanly, no TypeError
                rc = ep.main(
                    [
                        "--config", str(cfg),
                        "--version", "v9",
                        "--probes", str(probes),
                        "--reports-dir", str(reports_dir),
                        "--skip-aa",
                        "--dry-run",
                        "--audit-loss", "nan",
                    ]
                )
                self.assertEqual(rc, 0)
                rep = json.loads((reports_dir / "latest.json").read_text(encoding="utf-8"))
                self.assertFalse(rep["promoted"])
                self.assertTrue(rep["decision"].startswith("rejected_blind_audit_regression"), rep["decision"])
                self.assertIn("non_finite_candidate_audit_loss", rep["audit_reason"])
                self.assertIsNone(rep["audit_loss"])

                # Case 2: Finite candidate audit loss with missing live baseline -> allowed with no_live_audit_baseline
                rc2 = ep.main(
                    [
                        "--config", str(cfg),
                        "--version", "v10",
                        "--probes", str(probes),
                        "--reports-dir", str(reports_dir),
                        "--skip-aa",
                        "--dry-run",
                        "--audit-loss", "0.62",
                    ]
                )
                self.assertEqual(rc2, 0)
                rep2 = json.loads((reports_dir / "latest.json").read_text(encoding="utf-8"))
                self.assertEqual(rep2["decision"], "would_promote")
                self.assertEqual(rep2["audit_reason"], "no_live_audit_baseline")

    def test_malformed_cand_aa_res_skips_aa_gate_cleanly_without_keyerror(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, probes, reports_dir = _write_minimal_eval_fixture(root)
            fake_eval = {"score": 100.0, "passed": 1, "total": 1, "probes": []}
            fake_identity = probe_grader.SuiteIdentity(
                suite_hash="abc123",
                probes_sha256="0" * 64,
                probe_count=1,
                grader_version=2,
            )

            with (
                mock.patch.object(aa_mod, "assert_native_ollama", return_value="0.40.25"),
                mock.patch.object(probe_grader, "load_probe_suite", return_value=([], fake_identity)),
                mock.patch.object(
                    aa_mod,
                    "evaluate_side_by_side",
                    return_value=({"partial": True}, {}, None),  # missing raw_unclamped
                ),
                mock.patch.object(ep, "ensure_base_snapshot", return_value={"status": "exists"}),
                mock.patch.object(ep, "evaluate_model", return_value=fake_eval),
                mock.patch.object(ep, "list_ollama_tags", return_value=["qwen4-35b-a3b:iq4xs-candidate"]),
                mock.patch.object(ep, "get_model_digest", return_value="deadbeef"),
                mock.patch.object(ep, "cleanup_non_live_qwen4_tags", return_value=1),
                mock.patch.object(ep, "status_writer", None),
                redirect_stdout(io.StringIO()),
            ):
                rc = ep.main(
                    [
                        "--config", str(cfg),
                        "--version", "v11",
                        "--probes", str(probes),
                        "--reports-dir", str(reports_dir),
                        "--dry-run",
                    ]
                )
                self.assertEqual(rc, 0)
                rep = json.loads((reports_dir / "latest.json").read_text(encoding="utf-8"))
                self.assertEqual(rep["aa_gate_reason"], "incomplete_aa_result")
                self.assertEqual(rep["decision"], "would_promote")

    def test_baseline_only_and_disappeared_candidate_tag_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, probes, reports_dir = _write_minimal_eval_fixture(root)
            fake_eval = {"score": 90.0, "passed": 9, "total": 10, "probes": []}

            with (
                mock.patch.object(aa_mod, "assert_native_ollama", return_value="0.40.25"),
                mock.patch.object(ep, "ensure_base_snapshot", return_value={"status": "exists"}),
                mock.patch.object(ep, "evaluate_model", return_value=fake_eval),
                mock.patch.object(ep, "list_ollama_tags", return_value=["qwen4-35b-a3b:iq4xs"]),
                mock.patch.object(ep, "get_model_digest", return_value="abc123"),
                mock.patch.object(ep, "cleanup_non_live_qwen4_tags", return_value=1),
                mock.patch.object(ep, "status_writer", None),
                redirect_stdout(io.StringIO()),
            ):
                rc_base = ep.main(
                    [
                        "--config", str(cfg),
                        "--probes", str(probes),
                        "--reports-dir", str(reports_dir),
                        "--baseline-only",
                    ]
                )
                self.assertEqual(rc_base, 0)
                rep_base = json.loads((reports_dir / "latest.json").read_text(encoding="utf-8"))
                self.assertEqual(rep_base["decision"], "baseline_only")
                self.assertIsNone(rep_base["candidate"])

            # Candidate present at start of eval, then disappears before run_ollama_cp
            tag_calls = iter([
                ["qwen4-35b-a3b:iq4xs", "qwen4-35b-a3b:iq4xs-candidate"],
                ["qwen4-35b-a3b:iq4xs"],  # vanished right before promote
            ])
            with (
                mock.patch.object(aa_mod, "assert_native_ollama", return_value="0.40.25"),
                mock.patch.object(ep, "ensure_base_snapshot", return_value={"status": "exists"}),
                mock.patch.object(ep, "evaluate_model", return_value=fake_eval),
                mock.patch.object(ep, "list_ollama_tags", side_effect=lambda _url: next(tag_calls)),
                mock.patch.object(ep, "run_ollama_cp") as mock_cp,
                mock.patch.object(ep, "run_ollama_rm", return_value=True),
                mock.patch.object(ep, "get_model_digest", return_value="abc123"),
                mock.patch.object(ep, "cleanup_non_live_qwen4_tags", return_value=1),
                mock.patch.object(ep, "status_writer", None),
                redirect_stdout(io.StringIO()),
            ):
                rc_vanished = ep.main(
                    [
                        "--config", str(cfg),
                        "--version", "v12",
                        "--probes", str(probes),
                        "--reports-dir", str(reports_dir),
                        "--skip-aa",
                    ]
                )
                self.assertEqual(rc_vanished, 1)
                self.assertEqual(mock_cp.call_count, 0)
                rep_v = json.loads((reports_dir / "latest.json").read_text(encoding="utf-8"))
                self.assertEqual(rep_v["decision"], "promote_failed: candidate_tag_disappeared")
                self.assertFalse(rep_v["promoted"])

    def test_zero_personal_or_legacy_hardcodes_in_eval_and_promote(self) -> None:
        src = (TRAINING_ROOT / "eval_and_promote.py").read_text(encoding="utf-8").lower()
        forbidden = (
            "jay" + "don",
            "a:\\qwen4-" + "lora",
            "192.168." + "137.1",
            "192.168." + "1.29",
            "100.68." + "207.44",
            "desktop-" + "ug77e1i",
        )
        for token in forbidden:
            self.assertNotIn(token, src, f"Forbidden hardcode {token!r} found in eval_and_promote.py")


class ContinuousTrainerRedundancyTests(unittest.TestCase):
    def test_prepare_frozen_test_tensors_fallback_when_assistant_mask_unsupported(self) -> None:
        fake_torch = _make_fake_torch()

        class LlamaStyleTokenizer:
            chat_template = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"

            def __init__(self) -> None:
                self.mask_kwarg_attempts = 0
                self.vocab: dict[str, int] = {}

            def _tok_id(self, word: str) -> int:
                if word not in self.vocab:
                    self.vocab[word] = len(self.vocab) + 10
                return self.vocab[word]

            def apply_chat_template(
                self,
                messages: list[dict[str, str]],
                tokenize: bool = False,
                add_generation_prompt: bool = False,
                **kwargs: object,
            ) -> str:
                if "return_assistant_tokens_mask" in kwargs:
                    self.mask_kwarg_attempts += 1
                    raise TypeError("apply_chat_template() got an unexpected keyword argument 'return_assistant_tokens_mask'")
                parts = [f"<{m['role']}> {m['content']} </{m['role']}>" for m in messages]
                if add_generation_prompt:
                    parts.append("<assistant>")
                return " ".join(parts)

            def __call__(self, text: str, truncation: bool = True, max_length: int = 1024, add_special_tokens: bool = False) -> dict[str, list[int]]:
                ids = [self._tok_id(w) for w in text.split()][:max_length]
                return {"input_ids": ids}

        tok = LlamaStyleTokenizer()
        rows = [
            {
                "prompt_hash": "h1",
                "category": "coding",
                "messages": [
                    {"role": "user", "content": "Write python code to sum two numbers"},
                    {"role": "assistant", "content": "def add a b return a plus b done"},
                ],
            },
            {
                "prompt_hash": "h2",
                "category": "reasoning",
                "messages": [
                    {"role": "user", "content": "Explain why binary search is fast"},
                    {"role": "assistant", "content": "Binary search halves the search interval every single iteration"},
                ],
            },
        ]

        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            prepared = ct.prepare_frozen_test_tensors(rows, tok, max_seq_len=128)

        self.assertEqual(len(prepared), 2)
        # Should cache native_mask_supported=False after first TypeError instead of retrying every row
        self.assertEqual(tok.mask_kwarg_attempts, 1)

        tid, cat, inp_t, lbl_t = prepared[0]
        self.assertEqual(tid, "h1")
        self.assertEqual(cat, "coding")
        inp_ids = inp_t.tolist()[0]
        lbl_ids = lbl_t.tolist()[0]
        self.assertEqual(len(inp_ids), len(lbl_ids))
        # Prompt tokens masked with -100, assistant tokens unmasked and equal to input_ids
        masked_prefix = [x for x in lbl_ids if x == -100]
        unmasked_tail = [x for x in lbl_ids if x != -100]
        self.assertGreaterEqual(len(masked_prefix), 5)
        self.assertGreaterEqual(len(unmasked_tail), 5)
        self.assertEqual(lbl_ids[: len(masked_prefix)], [-100] * len(masked_prefix))
        self.assertEqual(lbl_ids[len(masked_prefix) :], inp_ids[len(masked_prefix) :])

    def test_resolve_amp_dtype_bf16_fp16_and_cpu(self) -> None:
        t_bf16 = _make_fake_torch(cuda_available=True, bf16_supported=True)
        self.assertEqual(ct.resolve_amp_dtype(t_bf16), t_bf16.bfloat16)

        t_fp16 = _make_fake_torch(cuda_available=True, bf16_supported=False)
        self.assertEqual(ct.resolve_amp_dtype(t_fp16), t_fp16.float16)

        t_fp16_err = _make_fake_torch(cuda_available=True, bf16_raises=True)
        self.assertEqual(ct.resolve_amp_dtype(t_fp16_err), t_fp16_err.float16)

        t_cpu = _make_fake_torch(cuda_available=False, bf16_supported=False)
        self.assertIsNone(ct.resolve_amp_dtype(t_cpu))

        with mock.patch.dict(sys.modules, {"torch": t_fp16}):
            self.assertEqual(ct.resolve_amp_dtype(), t_fp16.float16)

    def test_oom_detection_and_handle_cuda_oom_exits_44(self) -> None:
        fake_torch = _make_fake_torch(cuda_available=True)
        oom_cls = fake_torch.cuda.OutOfMemoryError

        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            self.assertTrue(ct.is_oom_error(oom_cls("GPU memory exhausted")))
            self.assertTrue(ct.is_oom_error(RuntimeError("CUDA out of memory. Tried to allocate 1.50 GiB")))
            self.assertFalse(ct.is_oom_error(ValueError("unrelated schema mismatch")))

            # Chained exception wrapping an OOM cause
            try:
                try:
                    raise RuntimeError("CUDA out of memory")
                except RuntimeError as inner:
                    raise ValueError("forward pass failed") from inner
            except ValueError as outer:
                self.assertTrue(ct.is_oom_error(outer))

            with tempfile.TemporaryDirectory() as tmp:
                status_file = Path(tmp) / "state" / "training-status.json"
                rc = ct._handle_cuda_oom("evaluating_test", "OOM step-down test", status_path=status_file)
                self.assertEqual(rc, 44)
                self.assertGreaterEqual(fake_torch.cuda.empty_cache_calls, 1)
                saved = json.loads(status_file.read_text(encoding="utf-8"))
                self.assertEqual(saved["stage"], "evaluating_test")
                self.assertEqual(saved["stageDetail"], "OOM step-down test")

    def test_safe_cfg_and_missing_status_file_reads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.dict(
                os.environ,
                {"OFLO_TRAINING_DIR": str(root), "LOCAL_AIDE_TRAINING_DIR": str(root)},
            ):
                ctx = ct.resolve_run_context(None, training_root=root)  # type: ignore[arg-type]
                self.assertEqual(ctx["method"], "sft")
                self.assertTrue(ct.is_continuous_armed(None))  # type: ignore[arg-type]
            qtags, digest, freed = ct._get_live_status_extras(
                {
                    "status_file": str(root / "missing-status.json"),
                    "active_model_file": str(root / "missing-active.json"),
                }
            )
            self.assertEqual(qtags, 1)
            self.assertEqual(digest, "")
            self.assertEqual(freed, 0.0)


class RunTrainingPs1RedundancyTests(unittest.TestCase):
    def test_powershell_ast_zero_parse_errors(self) -> None:
        ps1 = TRAINING_ROOT / "run-training.ps1"
        cmd = (
            "$tokens = $null; $errors = $null; "
            f"[void][System.Management.Automation.Language.Parser]::ParseFile('{ps1}', [ref]$tokens, [ref]$errors); "
            "Write-Output $errors.Count; "
            "foreach ($e in $errors) { Write-Error $e.ToString() }"
        )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", cmd],
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "0", f"PowerShell AST parse errors: {proc.stderr}")

    def test_finally_guarantees_lock_release_engine_recovery_and_backoff_contracts(self) -> None:
        body = (TRAINING_ROOT / "run-training.ps1").read_text(encoding="utf-8")
        self.assertIn("$EvalOllamaPort = 11439", body)
        self.assertIn("function Test-AndReapStaleRunLock", body)
        self.assertIn("Get-Process -Id $lkPid -ErrorAction SilentlyContinue", body)
        self.assertIn("$script:CrashBackoffSec    = @(15, 45, 120)", body)
        self.assertIn("$script:MaxCrashRetries    = 3", body)
        self.assertIn("function Get-CrashBackoffSeconds", body)
        self.assertIn("function Wait-ForGpuVramFree", body)

        # Verify outer finally block performs all 4 crash-redundancy guarantees in safe order
        outer_finally_idx = body.rfind("} finally {")
        self.assertGreater(outer_finally_idx, 0, "Missing outer finally block in run-training.ps1")
        finally_code = "\n".join(
            line for line in body[outer_finally_idx:].splitlines() if not line.lstrip().startswith("#")
        )
        idx_child = finally_code.find("Stop-ActiveChild")
        idx_lock = finally_code.find("Release-RunLock")
        idx_stuck = finally_code.find('@("running", "evaluating")')
        idx_engine = finally_code.find("Invoke-EngineRecovery")
        self.assertGreater(idx_child, 0)
        self.assertGreater(idx_lock, 0)
        self.assertGreater(idx_stuck, 0)
        self.assertGreater(idx_engine, 0)
        self.assertLess(idx_lock, idx_engine, "Release-RunLock must execute before Invoke-EngineRecovery")

    def test_stale_run_lock_reaped_and_cleaned_up_on_dry_run_exit(self) -> None:
        ps1 = TRAINING_ROOT / "run-training.ps1"
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            state_dir = base / "state"
            state_dir.mkdir(parents=True, exist_ok=True)
            lock_file = state_dir / "run-lock.json"
            lock_file.write_text(
                json.dumps({"pid": 999999, "startUtc": "2020-01-01T00:00:00.0000000Z"}),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(ps1),
                    "-BaseDir",
                    str(base),
                    "-Force",
                    "-DryRun",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            # Missing .venv in temp BaseDir exits 1 cleanly AFTER reaping stale lock & releasing its own lock
            self.assertEqual(proc.returncode, 1, proc.stdout + "\n" + proc.stderr)
            self.assertIn("Reaping stale run-lock.json (dead PID 999999)", proc.stdout)
            self.assertFalse(lock_file.exists(), "Outer finally must always remove run-lock.json on exit")
            status_file = state_dir / "training-status.json"
            self.assertTrue(status_file.is_file(), "training-status.json must be written on failure")
            status = json.loads(status_file.read_text(encoding="utf-8"))
            self.assertEqual(status.get("state"), "failed")
            self.assertEqual(status.get("pid"), 0)
            self.assertEqual(status.get("childPid"), 0)

    def test_live_run_lock_is_respected_and_not_reaped(self) -> None:
        ps1 = TRAINING_ROOT / "run-training.ps1"
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            state_dir = base / "state"
            state_dir.mkdir(parents=True, exist_ok=True)
            lock_file = state_dir / "run-lock.json"
            # Current Python test process PID is live -> must NOT be reaped!
            lock_file.write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(ps1),
                    "-BaseDir",
                    str(base),
                    "-Force",
                    "-DryRun",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            self.assertIn(f"Another training run owns run-lock.json (PID {os.getpid()})", proc.stdout)
            self.assertTrue(lock_file.exists(), "Live owner run-lock.json must remain untouched")


if __name__ == "__main__":
    unittest.main()
