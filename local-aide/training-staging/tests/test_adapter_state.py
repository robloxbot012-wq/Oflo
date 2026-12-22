"""Unit tests for training-staging/adapter_state.py."""
from __future__ import annotations

import json, sys, tempfile, unittest
from pathlib import Path
from unittest import mock

STAGING_DIR = Path(__file__).resolve().parent.parent
if str(STAGING_DIR) not in sys.path:
    sys.path.insert(0, str(STAGING_DIR))
import adapter_state  # noqa: E402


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
