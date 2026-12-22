r"""
Regression tests for the 2026-12-17 continuous_trainer StopIteration crash:
  cleanup_round_data() used to wipe all files in state/round_tmp/, deleting
  the async-prefetched next-round JSONL chunk and causing UnslothSFTTrainer
  to crash with StopIteration on every second round (3/3 consecutive crashes).

Run: A:\qwen4-lora\.venv\Scripts\python.exe A:\qwen4-lora\scripts\verify_prefetch_cleanup.py
"""
import json
import py_compile
import sys
import tempfile
import threading
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
import dataset_stream


def main() -> int:
    # 1. Syntax check both trainer scripts
    py_compile.compile(str(SCRIPTS_DIR / "dataset_stream.py"), doraise=True)
    py_compile.compile(str(SCRIPTS_DIR / "continuous_trainer.py"), doraise=True)
    print("PASS 1: dataset_stream.py and continuous_trainer.py compile cleanly")

    with tempfile.TemporaryDirectory(prefix="la_prefetch_test_") as td:
        root = Path(td)
        round_tmp = root / "round_tmp"
        hf_home = root / "hf_cache"
        adapters_dir = root / "adapters"
        ckpt_dir = adapters_dir / "_checkpoints"
        cursor_path = root / "stream-cursor.json"
        inbox_path = root / "training-inbox.jsonl"

        round_tmp.mkdir(parents=True)
        hf_home.mkdir(parents=True)
        ckpt_dir.mkdir(parents=True)

        cfg = {
            "round_tmp_dir": str(round_tmp),
            "hf_home": str(hf_home),
            "adapters_dir": str(adapters_dir),
            "stream_cursor_file": str(cursor_path),
            "inbox_dataset_path": str(inbox_path),
        }

        # 2. Mid-round cleanup (sweep_all=False) must delete ONLY consumed round_1
        #    and keep prefetched round_2 + active HF .lock/.incomplete intact.
        r1 = round_tmp / "round_1_1000.jsonl"
        r2 = round_tmp / "round_2_1001.jsonl"
        r1.write_text('{"messages":[{"role":"user","content":"a"},{"role":"assistant","content":"b"}]}\n', encoding="utf-8")
        r2_body = '{"messages":[{"role":"user","content":"c"},{"role":"assistant","content":"d"}]}\n'
        r2.write_text(r2_body, encoding="utf-8")
        (ckpt_dir / "tmp.bin").write_bytes(b"1234")
        hf_lock = hf_home / "active.lock"
        hf_lock.write_text("lock", encoding="utf-8")

        freed = dataset_stream.cleanup_round_data(r1, cfg, sweep_all=False)
        assert not r1.exists(), "Consumed round_1 must be deleted"
        assert r2.exists() and r2.read_text(encoding="utf-8") == r2_body, "Prefetched round_2 must be preserved!"
        assert not ckpt_dir.exists(), "Temp _checkpoints dir must be cleaned"
        assert hf_lock.exists(), "Active HF .lock must NOT be deleted while prefetch is active"
        assert freed > 0, "Expected freed > 0 bytes"
        print("PASS 2: Mid-round cleanup (sweep_all=False) preserves prefetched next-round chunk & HF locks")

        # 3. keep_paths protects files even when sweep_all=True
        stray = round_tmp / "stray_old.jsonl"
        stray.write_text("{}\n", encoding="utf-8")
        dataset_stream.cleanup_round_data(None, cfg, sweep_all=True, keep_paths=[r2])
        assert not stray.exists(), "Stray file must be swept when sweep_all=True"
        assert r2.exists(), "keep_paths file must survive sweep_all=True"
        assert not hf_lock.exists(), "HF .lock must be swept on shutdown (sweep_all=True)"
        print("PASS 3: keep_paths protects active file while sweep_all=True sweeps stray files & HF locks")

        # 4. Shutdown cleanup (sweep_all=True) clears remaining round_2
        dataset_stream.cleanup_round_data(r2, cfg, sweep_all=True)
        assert not r2.exists(), "Shutdown cleanup must delete r2"
        assert list(round_tmp.iterdir()) == [], "round_tmp must be empty after shutdown sweep"
        print("PASS 4: Shutdown cleanup (sweep_all=True) leaves round_tmp empty")

        # 5. Concurrent cursor lock safety (inbox trim vs offset updates)
        inbox_path.write_text('{"a":1}\n{"a":2}\n{"a":3}\n', encoding="utf-8")
        cursor_path.write_text(json.dumps({"offsets": {"srcA": 10}, "recent_hashes": [], "pending_inbox_trim": 2}), encoding="utf-8")
        errs = []

        def writer_thread():
            try:
                for i in range(10):
                    with dataset_stream._CURSOR_LOCK:
                        c = dataset_stream._load_cursor(cfg)
                        c.setdefault("offsets", {})["srcB"] = 100 + i
                        dataset_stream._save_cursor(cfg, c)
            except Exception as e:
                errs.append(e)

        t = threading.Thread(target=writer_thread)
        t.start()
        dataset_stream.cleanup_round_data(None, cfg, sweep_all=False)
        t.join()
        assert not errs, f"Concurrent cursor errors: {errs}"
        final_cursor = dataset_stream._load_cursor(cfg)
        assert final_cursor["offsets"].get("srcB") == 109, f"Lost concurrent offset update: {final_cursor}"
        assert "pending_inbox_trim" not in final_cursor, f"pending_inbox_trim not popped: {final_cursor}"
        remaining_inbox = [ln for ln in inbox_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(remaining_inbox) == 1, f"Expected 1 inbox line left, got {remaining_inbox}"
        print("PASS 5: _CURSOR_LOCK prevents concurrent cursor/inbox-trim clobbering")

    # 6. Static check that continuous_trainer.py uses sweep_all=False mid-round and guards empty chunks
    ct_src = (SCRIPTS_DIR / "continuous_trainer.py").read_text(encoding="utf-8")
    assert "cleanup_round_data(round_path, cfg, sweep_all=False)" in ct_src, "continuous_trainer.py missing sweep_all=False"
    assert "cleanup_round_data(pf_path, cfg, sweep_all=True)" in ct_src, "continuous_trainer.py missing shutdown sweep_all=True"
    assert "re-fetching synchronously" in ct_src, "continuous_trainer.py missing prefetched-file re-fetch guard"
    assert "produced 0 usable training examples" in ct_src, "continuous_trainer.py missing empty-dataset guard"
    print("PASS 6: continuous_trainer.py guards verified")

    print("\nALL PREFETCH/CLEANUP REGRESSION TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
