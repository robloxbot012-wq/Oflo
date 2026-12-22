#!/usr/bin/env python3
"""Comprehensive unit & sandbox integration tests for V2:
- Configurable local Training Schedule Window (same-day, overnight wrap, day filter, pause_on_active_query)
- Pure deterministic AUTO dataset pack solver (50% telemetry + 35% workspace + 15% safety floor, cold-start fallback)
- PowerShell 5.1 AST syntax & zero-bash-chaining validation across all modified/created PS1/PSM1 files
- Live sandboxed -WhatIf, live temp-dir reset, hardlink preservation, and NTFS junction overlap abort (exit 2)
  for scripts/reset-server-backend.ps1.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

TRAINING_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_ROOT.parents[1]
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

import continuous_trainer as ct  # noqa: E402
import dataset_packs  # noqa: E402


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


class TrainingScheduleWindowTests(unittest.TestCase):
    def test_schedule_disabled_always_allows_training(self) -> None:
        cfg = {
            "schedule_enabled": False,
            "window_start_local": "08:00",
            "window_end_local": "12:00",
            "window_days": [],
        }
        in_win, reason = ct.is_within_training_window(cfg, now=datetime(2026, 12, 21, 15, 30))
        self.assertTrue(in_win)
        self.assertEqual(reason, "schedule_disabled")
        self.assertFalse(ct.is_schedule_window_closed(cfg, now=datetime(2026, 12, 21, 15, 30)))

    def test_same_day_window_0800_to_1200_boundaries(self) -> None:
        cfg = {
            "schedule_enabled": True,
            "window_start_local": "08:00",
            "window_end_local": "12:00",
            "window_days": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
        }
        # 2026-12-21 is Monday
        self.assertFalse(ct.is_within_training_window(cfg, now=datetime(2026, 12, 21, 7, 59))[0])
        self.assertTrue(ct.is_within_training_window(cfg, now=datetime(2026, 12, 21, 8, 0))[0])
        self.assertTrue(ct.is_within_training_window(cfg, now=datetime(2026, 12, 21, 10, 15))[0])
        self.assertTrue(ct.is_within_training_window(cfg, now=datetime(2026, 12, 21, 11, 59))[0])
        self.assertFalse(ct.is_within_training_window(cfg, now=datetime(2026, 12, 21, 12, 0))[0])
        self.assertFalse(ct.is_within_training_window(cfg, now=datetime(2026, 12, 21, 23, 0))[0])

    def test_overnight_window_2200_to_0600_wraps_midnight(self) -> None:
        cfg = {
            "schedule_enabled": True,
            "window_start_local": "22:00",
            "window_end_local": "06:00",
            "window_days": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
        }
        self.assertFalse(ct.is_within_training_window(cfg, now=datetime(2026, 12, 21, 21, 59))[0])
        self.assertTrue(ct.is_within_training_window(cfg, now=datetime(2026, 12, 21, 22, 0))[0])
        self.assertTrue(ct.is_within_training_window(cfg, now=datetime(2026, 12, 21, 23, 59))[0])
        self.assertTrue(ct.is_within_training_window(cfg, now=datetime(2026, 12, 22, 0, 0))[0])
        self.assertTrue(ct.is_within_training_window(cfg, now=datetime(2026, 12, 22, 3, 30))[0])
        self.assertTrue(ct.is_within_training_window(cfg, now=datetime(2026, 12, 22, 5, 59))[0])
        self.assertFalse(ct.is_within_training_window(cfg, now=datetime(2026, 12, 22, 6, 0))[0])
        self.assertFalse(ct.is_within_training_window(cfg, now=datetime(2026, 12, 22, 14, 0))[0])

    def test_day_of_week_filter_same_day_and_overnight_wrap(self) -> None:
        # 2026-12-21=Mon, 22=Tue, 23=Wed, 24=Thu, 25=Fri, 26=Sat, 27=Sun
        same_day_cfg = {
            "schedule_enabled": True,
            "window_start_local": "08:00",
            "window_end_local": "12:00",
            "window_days": ["Mon", "Wed", "Fri"],
        }
        self.assertTrue(ct.is_within_training_window(same_day_cfg, now=datetime(2026, 12, 21, 9, 0))[0])   # Mon
        self.assertFalse(ct.is_within_training_window(same_day_cfg, now=datetime(2026, 12, 22, 9, 0))[0])  # Tue
        self.assertTrue(ct.is_within_training_window(same_day_cfg, now=datetime(2026, 12, 23, 9, 0))[0])   # Wed
        self.assertFalse(ct.is_within_training_window(same_day_cfg, now=datetime(2026, 12, 27, 9, 0))[0])  # Sun

        # Friday-only overnight 22:00-06:00 continues cleanly into Saturday early morning, not Saturday night
        overnight_fri = {
            "schedule_enabled": True,
            "window_start_local": "22:00",
            "window_end_local": "06:00",
            "window_days": ["Fri"],
        }
        self.assertFalse(ct.is_within_training_window(overnight_fri, now=datetime(2026, 12, 25, 2, 0))[0])   # Fri 02:00 (Thu night)
        self.assertTrue(ct.is_within_training_window(overnight_fri, now=datetime(2026, 12, 25, 22, 30))[0])  # Fri 22:30
        self.assertTrue(ct.is_within_training_window(overnight_fri, now=datetime(2026, 12, 26, 2, 0))[0])    # Sat 02:00 (Fri wrap)
        self.assertFalse(ct.is_within_training_window(overnight_fri, now=datetime(2026, 12, 26, 6, 0))[0])   # Sat 06:00 (ended)
        self.assertFalse(ct.is_within_training_window(overnight_fri, now=datetime(2026, 12, 26, 22, 30))[0]) # Sat 22:30
        self.assertFalse(ct.is_within_training_window(overnight_fri, now=datetime(2026, 12, 27, 2, 0))[0])   # Sun 02:00

    def test_nested_oflo_schedule_schema_and_stop_trigger(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pause_file = root / "pause-for-query.json"
            cfg = {
                "stop_flag_file": str(root / "stop.flag"),
                "continuous_state_file": str(root / "continuous.json"),
                "pause_for_query_file": str(pause_file),
                "schedule": {
                    "enabled": True,
                    "startTimeLocal": "08:00",
                    "endTimeLocal": "12:00",
                    "daysOfWeek": ["Mon"],
                    "pauseOnActiveQuery": True,
                },
            }
            # Inside window, no pause flag -> should NOT stop
            self.assertFalse(ct.is_stop_requested(cfg, now=datetime(2026, 12, 21, 9, 30)))
            # Clock exits window at 12:00 -> MUST trigger graceful stop
            self.assertTrue(ct.is_stop_requested(cfg, now=datetime(2026, 12, 21, 12, 0)))

            # Active query pause flag honored when pauseOnActiveQuery=True
            pause_file.write_text('{"reason":"interactive"}', encoding="utf-8")
            self.assertTrue(ct.is_stop_requested(cfg, now=datetime(2026, 12, 21, 9, 30)))

            # Disabled pause_on_active_query ignores pause flag
            cfg["pause_on_active_query"] = False
            self.assertFalse(ct.is_stop_requested(cfg, now=datetime(2026, 12, 21, 9, 30)))

    def test_run_training_ps1_has_no_hardcoded_shanghai_cutoff_and_enforces_window(self) -> None:
        ps1 = TRAINING_ROOT / "run-training.ps1"
        src = ps1.read_text(encoding="utf-8")
        self.assertNotIn("05:50", src, "Hardcoded 05:50 cutoff must be removed from run-training.ps1")
        self.assertNotIn("00:30", src, "Hardcoded 00:30 cutoff must be removed from run-training.ps1")
        self.assertIn("schedule_enabled", src)
        self.assertIn("window_start_local", src)
        self.assertIn("window_end_local", src)
        self.assertIn("window_days", src)
        self.assertIn("pause_on_active_query", src)

        # Live dry-run with schedule_enabled=True and window_days=[] -> guaranteed outside window at any hour
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "config.json").write_text(
                json.dumps(
                    {
                        "schedule_enabled": True,
                        "window_start_local": "08:00",
                        "window_end_local": "12:00",
                        "window_days": [],
                        "pause_on_active_query": True,
                    }
                ),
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
                    "-DryRun",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            self.assertIn("outside configured training schedule window", proc.stdout)
            status = json.loads((base / "state" / "training-status.json").read_text(encoding="utf-8"))
            self.assertEqual(status.get("state"), "idle")
            self.assertEqual(status.get("stage"), "outside_schedule_window")


class AutoDatasetPacksTests(unittest.TestCase):
    def test_cold_start_fallback_is_exact_60_coding_40_general(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            res = dataset_packs.resolve_auto_packs(
                telemetry_path=root / "missing-telemetry.jsonl",
                workspace_roots=[root / "missing-ws"],
                inbox_path=root / "missing-inbox.jsonl",
            )
            self.assertTrue(res["coldStart"])
            self.assertEqual(
                res["datasets"],
                [{"packId": "coding", "weight": 0.6}, {"packId": "general", "weight": 0.4}],
            )

    def test_50_35_15_exact_weighted_blend_coding_math_and_literature_fixtures(self) -> None:
        # 1. Pure coding telemetry (50%) + pure coding workspace (35%) + 15% general safety floor
        res_code = dataset_packs.resolve_auto_packs(
            telemetry_events=[{"mode": "repomap"}, {"mode": "diff"}, {"mode": "local-agent"}, {"mode": "search"}],
            workspace_extensions={".rs": 50, ".py": 30, ".ts": 20},
            inbox_count=10,
        )
        self.assertFalse(res_code["coldStart"])
        w_code = {d["packId"]: d["weight"] for d in res_code["datasets"]}
        self.assertAlmostEqual(sum(w_code.values()), 1.0, places=4)
        self.assertAlmostEqual(w_code["coding"], 0.85, places=4)
        self.assertAlmostEqual(w_code["general"], 0.15, places=4)

        # 2. Pure math telemetry (50%) + 50/50 coding/math workspace (35%) + 15% general floor
        # Expected: math = 0.50 + 0.175 = 0.675, coding = 0.175, general = 0.15
        res_math = dataset_packs.resolve_auto_packs(
            telemetry_events=[{"mode": "math"}, {"mode": "proof"}],
            workspace_extensions={".tex": 20, ".py": 20},
            inbox_count=0,
        )
        w_math = {d["packId"]: d["weight"] for d in res_math["datasets"]}
        self.assertAlmostEqual(sum(w_math.values()), 1.0, places=4)
        self.assertAlmostEqual(w_math["math"], 0.675, places=4)
        self.assertAlmostEqual(w_math["coding"], 0.175, places=4)
        self.assertAlmostEqual(w_math["general"], 0.15, places=4)

        # 3. Literature telemetry (50%) + docs workspace (35%) + 15% general floor
        res_lit = dataset_packs.resolve_auto_packs(
            telemetry_events=[{"mode": "writing"}, {"mode": "prose"}],
            workspace_extensions={".md": 40, ".txt": 10},
            inbox_count=5,
        )
        w_lit = {d["packId"]: d["weight"] for d in res_lit["datasets"]}
        self.assertAlmostEqual(sum(w_lit.values()), 1.0, places=4)
        self.assertAlmostEqual(w_lit["literature"], 0.85, places=4)
        self.assertAlmostEqual(w_lit["general"], 0.15, places=4)

        # Determinism check
        res_math_2 = dataset_packs.resolve_auto_packs(
            telemetry_events=[{"mode": "math"}, {"mode": "proof"}],
            workspace_extensions={".tex": 20, ".py": 20},
            inbox_count=0,
        )
        self.assertEqual(res_math["datasets"], res_math_2["datasets"])

    def test_auto_dataset_packs_config_integration_scans_real_files_and_skips_vendor_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tel_file = _write_jsonl(
                root / "telemetry.jsonl",
                [
                    {"mode": "repomap", "summary": "Mapped crate"},
                    {"mode": "local-agent", "summary": "Edited main.rs"},
                    {"mode": "math", "summary": "Verified equation"},
                    {"mode": "triage", "summary": "General question"},
                ],
            )
            ws = root / "workspace"
            (ws / "src").mkdir(parents=True)
            (ws / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")
            (ws / "src" / "lib.rs").write_text("pub fn x() {}\n", encoding="utf-8")
            (ws / "docs").mkdir(parents=True)
            (ws / "docs" / "paper.tex").write_text("\\documentclass{article}\n", encoding="utf-8")
            (ws / "docs" / "README.md").write_text("# Docs\n", encoding="utf-8")
            # Noise inside node_modules / target must be ignored!
            (ws / "node_modules" / "pkg").mkdir(parents=True)
            for i in range(50):
                (ws / "node_modules" / "pkg" / f"doc_{i}.md").write_text("ignored", encoding="utf-8")
            (ws / "target" / "debug").mkdir(parents=True)
            for i in range(50):
                (ws / "target" / "debug" / f"gen_{i}.rs").write_text("ignored", encoding="utf-8")

            inbox_file = _write_jsonl(root / "training-inbox.jsonl", [{"prompt": "hi", "response": "hello"}])

            cfg = {
                "auto_dataset_packs": True,
                "telemetry_path": str(tel_file),
                "workspace_roots": [str(ws)],
                "inbox_dataset_path": str(inbox_file),
            }
            resolved_auto = dataset_packs.resolve_auto_packs(cfg)
            self.assertEqual(resolved_auto["signals"]["workspaceFiles"], 4)
            self.assertEqual(resolved_auto["signals"]["telemetryEvents"], 4)
            self.assertEqual(resolved_auto["signals"]["inboxRows"], 1)

            # resolve_pack_selections & continuous_trainer.resolve_run_context must both honor auto_dataset_packs=True
            selections = dataset_packs.resolve_pack_selections(cfg)
            self.assertAlmostEqual(sum(s["weight"] for s in selections), 1.0, places=4)
            ctx = ct.resolve_run_context(cfg, training_root=root)
            self.assertTrue(ctx["auto_dataset_packs"])
            self.assertIn("AUTO pack mix", ctx["auto_pack_rationale"])
            self.assertEqual([s["packId"] for s in ctx["datasets"]], [s["packId"] for s in selections])


class PowerShell51AstAndResetScriptTests(unittest.TestCase):
    def test_powershell_51_ast_zero_errors_and_no_bash_chaining_on_all_owned_scripts(self) -> None:
        ps_files = [
            REPO_ROOT / "server-mode" / "lib" / "ServerMode.Core.psm1",
            REPO_ROOT / "server-mode" / "server-mode.ps1",
            REPO_ROOT / "server-mode" / "scripts" / "ram-optimizer.ps1",
            REPO_ROOT / "server-mode" / "tests" / "ServerMode.Tests.ps1",
            REPO_ROOT / "scripts" / "reset-server-backend.ps1",
            REPO_ROOT / "local-aide" / "training-staging" / "run-training.ps1",
        ]
        for f in ps_files:
            self.assertTrue(f.is_file(), f"Expected PowerShell file missing: {f}")

        paths_ps = ",".join(f"'{str(p)}'" for p in ps_files)
        cmd = (
            f"$files = @({paths_ps}); "
            "$failed = 0; "
            "foreach ($f in $files) { "
            "  $tokens = $null; $errors = $null; "
            "  $null = [System.Management.Automation.Language.Parser]::ParseFile($f, [ref]$tokens, [ref]$errors); "
            "  $badOps = @($tokens | Where-Object { $_.Kind -in @('AndAnd','OrOr') -or ($_.TokenFlags -band [System.Management.Automation.Language.TokenFlags]::BinaryOperator -and $_.Text -in @('&&','||')) }); "
            "  if ($errors.Count -gt 0 -or $badOps.Count -gt 0) { "
            "    Write-Error \"FAIL ${f}: errors=$($errors.Count) badOps=$($badOps.Count)\"; "
            "    foreach ($e in $errors) { Write-Error $e.ToString() }; "
            "    $failed++; "
            "  } else { Write-Output \"OK:$f\" } "
            "}; "
            "exit $failed"
        )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", cmd],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
        for f in ps_files:
            self.assertIn(f"OK:{f}", proc.stdout)

    def _seed_sandbox(self, root: Path) -> dict[str, Path]:
        ollama_dir = root / "ollama-models"
        blobs_dir = ollama_dir / "blobs"
        manifests_dir = ollama_dir / "manifests" / "registry.ollama.ai" / "library" / "testmodel"
        blobs_dir.mkdir(parents=True, exist_ok=True)
        manifests_dir.mkdir(parents=True, exist_ok=True)

        blob1 = blobs_dir / "sha256-modelblob111"
        blob1.write_bytes(b"GGUF-MODEL-WEIGHTS-PROTECTED-" * 256)
        manifest1 = manifests_dir / "latest"
        manifest1.write_text('{"schemaVersion":2,"layers":[]}', encoding="utf-8")

        training_dir = root / "oflo-training"
        adapter_file = training_dir / "adapters" / "v1" / "peft" / "adapter_model.safetensors"
        ckpt_file = training_dir / "checkpoints" / "step-40" / "weights.safetensors"
        export_file = training_dir / "exports" / "v1.gguf"
        promoted_file = training_dir / "promoted" / "active.safetensors"
        for pf, payload in [
            (adapter_file, b"LORA-ADAPTER-WEIGHTS-V1-" * 128),
            (ckpt_file, b"LORA-CHECKPOINT-STEP40-" * 128),
            (export_file, b"LORA-EXPORT-GGUF-" * 64),
            (promoted_file, b"LORA-PROMOTED-WEIGHTS-" * 64),
        ]:
            pf.parent.mkdir(parents=True, exist_ok=True)
            pf.write_bytes(payload)

        la_dir = root / "local-aide"
        state_dir = la_dir / "state"
        engine_dir = la_dir / "engine"
        active_shards = engine_dir / "active-shards"
        active_shards.mkdir(parents=True, exist_ok=True)
        state_dir.mkdir(parents=True, exist_ok=True)

        # Real NTFS hardlink in active-shards pointing to Ollama blob (just like switch-engine.mjs!)
        staged_shard = active_shards / "model-00001-of-00001.gguf"
        os.link(blob1, staged_shard)

        # Allowlisted files/dirs that SHOULD be removed on live reset
        allowlisted_files = [
            la_dir / "config.json",
            la_dir / "swarm-config.json",
            engine_dir / "engine-config.json",
            engine_dir / "active-shards.manifest.json",
            la_dir / "monitor" / "Oflo.exe.dummy",
            state_dir / "oflo-config.json",
            state_dir / "oflo-secrets.bin",
            state_dir / "paired-clients.json",
            state_dir / "resolved-endpoint.json",
            state_dir / "gateway-token.txt",
            state_dir / "active-model.json",
            state_dir / "monitor-settings.json",
            state_dir / "monitor-prefs.json",
            state_dir / "circuit-breaker-host.json",
            state_dir / "slots" / "slot-0.json",
            state_dir / "agents" / "agent-1.json",
            state_dir / "cache" / "entry.json",
            state_dir / "outputs" / "job-1.txt",
        ]
        for af in allowlisted_files:
            af.parent.mkdir(parents=True, exist_ok=True)
            af.write_text('{"disposable":true}', encoding="utf-8")

        # Never-touch state files that MUST survive byte-for-byte
        keep_files = {
            "telemetry": state_dir / "telemetry.jsonl",
            "inbox": state_dir / "training-inbox.jsonl",
            "loss1": state_dir / "loss-history.json",
            "loss2": state_dir / "loss-history-digest123.json",
            "pricing": state_dir / "pricing-overrides.json",
        }
        for name, kf in keep_files.items():
            kf.write_text(f'{{"preserve":"{name}"}}\n', encoding="utf-8")

        return {
            "ollama_dir": ollama_dir,
            "blob1": blob1,
            "manifest1": manifest1,
            "training_dir": training_dir,
            "adapter_file": adapter_file,
            "ckpt_file": ckpt_file,
            "export_file": export_file,
            "promoted_file": promoted_file,
            "la_dir": la_dir,
            "state_dir": state_dir,
            "engine_dir": engine_dir,
            **keep_files,
        }

    def test_reset_server_backend_whatif_and_live_sandbox_preserve_models_and_lora_byte_for_byte(self) -> None:
        script = REPO_ROOT / "scripts" / "reset-server-backend.ps1"
        self.assertTrue(script.is_file())

        with tempfile.TemporaryDirectory() as td:
            sb = self._seed_sandbox(Path(td))
            protected_keys = ("blob1", "manifest1", "adapter_file", "ckpt_file", "export_file", "promoted_file",
                              "telemetry", "inbox", "loss1", "loss2", "pricing")
            pre_hashes = {k: _sha256_file(sb[k]) for k in protected_keys}

            # 1. -WhatIf dry-run: zero files deleted, receipt verified
            whatif = subprocess.run(
                [
                    "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                    "-File", str(script),
                    "-WhatIf", "-SkipSystemHooks", "-SkipLegacyLoraPaths",
                    "-OllamaModelsDir", str(sb["ollama_dir"]),
                    "-TrainingDir", str(sb["training_dir"]),
                    "-LocalAideDir", str(sb["la_dir"]),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(whatif.returncode, 0, whatif.stdout + "\n" + whatif.stderr)
            self.assertIn("VERIFIED 100% UNCHANGED", whatif.stdout)
            self.assertTrue((sb["la_dir"] / "config.json").is_file(), "-WhatIf must not delete config.json")
            self.assertTrue((sb["state_dir"] / "oflo-config.json").is_file(), "-WhatIf must not delete oflo-config.json")

            # 2. Live sandboxed reset (-Force): allowlisted removed, Ollama + LoRA + preserved state 100% intact!
            live = subprocess.run(
                [
                    "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                    "-File", str(script),
                    "-Force", "-SkipSystemHooks", "-SkipLegacyLoraPaths",
                    "-OllamaModelsDir", str(sb["ollama_dir"]),
                    "-TrainingDir", str(sb["training_dir"]),
                    "-LocalAideDir", str(sb["la_dir"]),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(live.returncode, 0, live.stdout + "\n" + live.stderr)
            self.assertIn("VERIFIED 100% UNCHANGED", live.stdout)

            # Verify allowlisted backend runtime items were removed
            for gone in [
                sb["la_dir"] / "config.json",
                sb["la_dir"] / "swarm-config.json",
                sb["engine_dir"] / "engine-config.json",
                sb["engine_dir"] / "active-shards",
                sb["engine_dir"] / "active-shards.manifest.json",
                sb["la_dir"] / "monitor",
                sb["state_dir"] / "oflo-config.json",
                sb["state_dir"] / "oflo-secrets.bin",
                sb["state_dir"] / "paired-clients.json",
                sb["state_dir"] / "resolved-endpoint.json",
                sb["state_dir"] / "gateway-token.txt",
                sb["state_dir"] / "active-model.json",
                sb["state_dir"] / "monitor-settings.json",
                sb["state_dir"] / "monitor-prefs.json",
                sb["state_dir"] / "circuit-breaker-host.json",
                sb["state_dir"] / "slots",
                sb["state_dir"] / "agents",
                sb["state_dir"] / "cache",
                sb["state_dir"] / "outputs",
            ]:
                self.assertFalse(gone.exists(), f"Allowlisted path should have been removed: {gone}")

            # Verify ALL Ollama models, LoRA weights, and never-touch state files survived BYTE-FOR-BYTE!
            for k in protected_keys:
                self.assertTrue(sb[k].is_file(), f"Protected file missing after reset: {sb[k]}")
                self.assertEqual(_sha256_file(sb[k]), pre_hashes[k], f"Protected file mutated: {sb[k]}")

    def test_reset_server_backend_aborts_exit_2_on_ntfs_junction_overlap(self) -> None:
        script = REPO_ROOT / "scripts" / "reset-server-backend.ps1"
        with tempfile.TemporaryDirectory() as td:
            sb = self._seed_sandbox(Path(td))
            # Replace state/cache with an NTFS directory junction pointing directly at protected Ollama models!
            cache_dir = sb["state_dir"] / "cache"
            for child in list(cache_dir.iterdir()):
                child.unlink()
            cache_dir.rmdir()
            mk = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(cache_dir), str(sb["ollama_dir"])],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(mk.returncode, 0, mk.stdout + "\n" + mk.stderr)

            blob_hash_before = _sha256_file(sb["blob1"])
            cfg_file = sb["la_dir"] / "config.json"

            proc = subprocess.run(
                [
                    "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                    "-File", str(script),
                    "-Force", "-SkipSystemHooks", "-SkipLegacyLoraPaths",
                    "-OllamaModelsDir", str(sb["ollama_dir"]),
                    "-TrainingDir", str(sb["training_dir"]),
                    "-LocalAideDir", str(sb["la_dir"]),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            # Clean up junction before assertions so TemporaryDirectory teardown never traverses it
            try:
                os.rmdir(cache_dir)
            except OSError:
                pass

            self.assertEqual(proc.returncode, 2, f"Expected exit code 2 on junction overlap, got {proc.returncode}:\n{proc.stdout}\n{proc.stderr}")
            self.assertTrue(cfg_file.is_file(), "Overlap abort must exit BEFORE deleting any allowlisted file!")
            self.assertTrue(sb["blob1"].is_file(), "Protected Ollama blob must survive junction overlap abort!")
            self.assertEqual(_sha256_file(sb["blob1"]), blob_hash_before)


if __name__ == "__main__":
    unittest.main()
