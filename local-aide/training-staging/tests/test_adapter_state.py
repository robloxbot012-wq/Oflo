"""Unit tests for training-staging/adapter_state.py."""
from __future__ import annotations

import json, shutil, sys, tempfile, unittest
from pathlib import Path
from unittest import mock

STAGING_DIR = Path(__file__).resolve().parent.parent
if str(STAGING_DIR) not in sys.path:
    sys.path.insert(0, str(STAGING_DIR))
import adapter_state  # noqa: E402
import cluster_trainer  # noqa: E402
import eval_and_promote  # noqa: E402
import export_adapter  # noqa: E402


def _make_peft(vdir: Path, r: int = 32, alpha: int = 32, rslora: bool = True, promoted: bool = False) -> Path:
    peft = vdir / "peft"
    peft.mkdir(parents=True, exist_ok=True)
    (peft / "adapter_model.safetensors").write_bytes(b"weights")
    (peft / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": alpha, "use_rslora": rslora}), encoding="utf-8")
    if promoted:
        adapter_state.atomic_write_json(vdir / "promoted.ok", {"version": vdir.name, "digest": "abc123"})
    return peft


class AdapterStateTests(unittest.TestCase):
    def test_resolve_promoted_ignores_latest_txt_and_unpromoted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); adapters = root / "adapters"
            _make_peft(adapters / "v11", promoted=True); _make_peft(adapters / "v14", promoted=False)
            (adapters / "latest.txt").write_text("v14\n", encoding="utf-8")
            ap = root / "state" / "active-model.json"
            adapter_state.atomic_write_json(ap, {"version": "v11", "digest": "abc123"})
            peft, ver = adapter_state.resolve_promoted_adapter(adapters, ap, 32, 32, True)
            self.assertEqual((ver, peft), ("v11", adapters / "v11" / "peft"))

    def test_next_version_and_promote_and_quarantine(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); adapters = root / "adapters"
            _make_peft(adapters / "v11", promoted=True); _make_peft(adapters / "_rejected" / "v15-20261219-010203")
            m = {"highestVersionNum": 15}
            self.assertEqual(adapter_state.next_candidate_version(adapters, metrics=m, active_version="v11"), "v16")
            _make_peft(adapters / "v16", promoted=False)
            with self.assertRaises(ValueError):
                adapter_state.promote_adapter_atomic(adapters, "v16", {"digest": ""}, [root / "a.json"])
            adapter_state.promote_adapter_atomic(adapters, "v16", {"version": "v16", "digest": "deadbeef"}, [root / "a.json"], keep_promoted_count=2)
            self.assertTrue((adapters / "v16" / "promoted.ok").is_file())
            self.assertEqual((adapters / "latest.txt").read_text(encoding="utf-8").strip(), "v16")
            for idx, st in ((17, "20261219-010000"), (18, "20261219-020000"), (19, "20261219-030000")):
                _make_peft(adapters / f"v{idx}", promoted=False)
                dst, _ = adapter_state.quarantine_rejected_adapter(adapters, f"v{idx}", {"decision": "rejected_aa_regression"}, aa_diff={"wins": 1}, keep_rejected_count=2, stamp=st)
                assert dst is not None and (dst / "reject_meta.json").is_file() and (dst / "aa_diff.json").is_file()
            kept = sorted(p.name for p in (adapters / "_rejected").iterdir() if p.is_dir())
            self.assertTrue(len(kept) == 2 and kept[-1].startswith("v19-"))
            with self.assertRaises(RuntimeError):
                adapter_state.quarantine_rejected_adapter(adapters, "v16", {"decision": "nope"})

    def test_check_disk_warning(self) -> None:
        with mock.patch("adapter_state.shutil.disk_usage", return_value=mock.Mock(free=int(25.0 * (1024**3)))):
            free_gb, warn = adapter_state.check_disk_warning(warn_free_gb=40.0)
        self.assertTrue(abs(free_gb - 25.0) < 0.2 and warn is not None and "LOW_DISK" in warn)

    def test_quarantine_and_delete_monotonicity(self) -> None:
        # Scenario A: allocate v1..v3, quarantine with keep_rejected_count=0 (deletes all), next must be v4
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapters = root / "adapters"
            state_dir = root / "state"
            allocated = []
            for idx in range(1, 4):
                ver = adapter_state.next_candidate_version(adapters)
                allocated.append(ver)
                _make_peft(adapters / ver, promoted=False)
                adapter_state.quarantine_rejected_adapter(
                    adapters,
                    ver,
                    {"decision": "rejected_aa_regression"},
                    keep_rejected_count=0,
                    stamp=f"20261224-00000{idx}",
                )
            self.assertEqual(allocated, ["v1", "v2", "v3"])
            # Confirm all v* dirs and _rejected dirs are completely gone from disk
            live_v = [p.name for p in adapters.iterdir() if p.is_dir() and adapter_state.parse_version_num(p.name) > 0]
            rej_v = [p.name for p in (adapters / "_rejected").iterdir() if p.is_dir()]
            self.assertEqual(live_v, [])
            self.assertEqual(rej_v, [])

            counter_file = state_dir / "version-counter.json"
            self.assertTrue(counter_file.is_file())
            counter_obj = json.loads(counter_file.read_text(encoding="utf-8"))
            self.assertEqual(counter_obj["lastAllocatedVersion"], 3)
            self.assertTrue(bool(counter_obj.get("updatedUtc")))

            # Peek with persist=False must NOT bump counter on disk
            self.assertEqual(adapter_state.next_candidate_version(adapters, persist=False), "v4")
            self.assertEqual(adapter_state.read_version_counter(state_dir), 3)

            # Real allocation advances monotonically to v4 and persists
            self.assertEqual(adapter_state.next_candidate_version(adapters, persist=True), "v4")
            self.assertEqual(adapter_state.read_version_counter(state_dir), 4)

            # Counter must never decrement
            self.assertEqual(adapter_state.write_version_counter(state_dir, 2), 4)
            self.assertEqual(adapter_state.read_version_counter(state_dir), 4)

        # Scenario B: pre-existing v1..v3 without version-counter.json quarantined+deleted -> still allocates v4
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapters = root / "adapters"
            for idx in (1, 2, 3):
                _make_peft(adapters / f"v{idx}", promoted=False)
                adapter_state.quarantine_rejected_adapter(
                    adapters,
                    f"v{idx}",
                    {"decision": "rejected_not_better"},
                    keep_rejected_count=0,
                    stamp=f"20261224-01000{idx}",
                )
            shutil.rmtree(adapters / "_rejected", ignore_errors=True)
            self.assertEqual(adapter_state.next_candidate_version(adapters), "v4")

        # Scenario C: <adapters_dir>/rejected/v7 (non-underscored) is scanned
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapters = root / "adapters"
            _make_peft(adapters / "rejected" / "v7", promoted=False)
            self.assertEqual(adapter_state.next_candidate_version(adapters), "v8")

    def test_loss_history_high_water_allocates_v25(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapters = root / "adapters"
            state_dir = root / "state"
            state_dir.mkdir(parents=True, exist_ok=True)
            _make_peft(adapters / "v19", promoted=True)
            loss_history = {
                "schemaVersion": 1,
                "updatedUtc": "2026-12-24T00:00:00Z",
                "sessions": [
                    {"sessionId": "s1", "version": "v19"},
                    {"sessionId": "s2", "version": "v21"},
                    {"sessionId": "s3", "version": "r1"},
                    {"sessionId": "s4", "version": "v24"},
                    {"sessionId": "s5", "version": "base"},
                ],
            }
            adapter_state.atomic_write_json(state_dir / "loss-history.json", loss_history)

            nxt = adapter_state.next_candidate_version(adapters, active_version="v19", state_dir=state_dir, persist=True)
            self.assertEqual(nxt, "v25")
            self.assertEqual(adapter_state.read_version_counter(state_dir), 25)

            # Even if loss-history.json is later reset/removed, counter preserves monotonicity
            (state_dir / "loss-history.json").unlink()
            self.assertEqual(adapter_state.next_candidate_version(adapters, active_version="v19", state_dir=state_dir), "v26")

    def test_numeric_version_sort_and_no_counter_decrement(self) -> None:
        self.assertEqual(adapter_state.sort_versions(["v20", "v2", "v10"]), ["v2", "v10", "v20"])
        self.assertLess(adapter_state.parse_version_num("v2"), adapter_state.parse_version_num("v10"))
        self.assertLess(adapter_state.parse_version_num("v10"), adapter_state.parse_version_num("v20"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapters = root / "adapters"
            state_dir = root / "state"
            for v in ("v2", "v10", "v20"):
                _make_peft(adapters / v, promoted=True)
            adapter_state.write_version_counter(state_dir, 25)

            # export_adapter.resolve_version must pick v20 (not lexicographic "v2") and not touch counter
            self.assertEqual(export_adapter.resolve_version(adapters, None), "v20")
            self.assertEqual(adapter_state.read_version_counter(state_dir), 25)

            # eval_and_promote.prune_adapters_and_sync_latest keeps v20 and v10 (drops v2), counter stays 25
            eval_and_promote.prune_adapters_and_sync_latest(adapters, promoted_version="v20", keep_count=2)
            self.assertTrue((adapters / "v20").is_dir())
            self.assertTrue((adapters / "v10").is_dir())
            self.assertFalse((adapters / "v2").exists())
            self.assertEqual(adapter_state.read_version_counter(state_dir), 25)

            # adapter_state.prune_rejected_adapters sorts rejected dirs numerically (keeps v20, v10 over v2)
            for v in ("v2", "v10", "v20"):
                _make_peft(adapters / "_rejected" / v, promoted=False)
            adapter_state.prune_rejected_adapters(adapters, keep_rejected_count=2)
            kept_rej = adapter_state.sort_versions(p.name for p in (adapters / "_rejected").iterdir() if p.is_dir())
            self.assertEqual(kept_rej, ["v10", "v20"])
            self.assertEqual(adapter_state.read_version_counter(state_dir), 25)

    def test_cluster_trainer_round_fallback_never_collides_with_monotonic_versions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapters = root / "adapters"
            state_dir = root / "state"
            adapter_state.write_version_counter(state_dir, 24)
            base_w = {"layer0.lora_A.weight": [[1.0, 2.0]]}
            updates = [
                {"nodeId": "srv-1", "nodeMode": "server", "sampleCount": 10, "vramTotalMb": 16384, "weights": {"layer0.lora_A.weight": [[1.5, 2.5]]}},
            ]
            res1 = cluster_trainer.aggregate_lora_deltas(
                base_w,
                updates,
                round_num=1,
                adapters_dir=adapters,
                state_path=state_dir / "cluster_training_state.json",
                status_path=state_dir / "training-status.json",
            )
            self.assertEqual(res1["adapterVersion"], "r1")
            self.assertEqual(adapter_state.parse_version_num(res1["adapterVersion"]), 0)
            self.assertTrue((adapters / "r1" / "peft" / "adapter_model.safetensors").is_file())

            # Explicit adapter_version is respected
            res_exp = cluster_trainer.aggregate_lora_deltas(
                base_w,
                updates,
                round_num=2,
                adapters_dir=adapters,
                adapter_version="v25",
                state_path=state_dir / "cluster_training_state.json",
            )
            self.assertEqual(res_exp["adapterVersion"], "v25")
            self.assertTrue((adapters / "v25" / "peft" / "adapter_model.safetensors").is_file())
            # Monotonic allocator advances cleanly past v25
            self.assertEqual(adapter_state.next_candidate_version(adapters, state_dir=state_dir), "v26")
