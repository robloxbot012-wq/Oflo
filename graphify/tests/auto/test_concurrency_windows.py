from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from graphify.auto.config import read_json_resilient
from graphify.auto.dirty import enqueue_pending_drop
from graphify.auto.worker import run_worker


def _writer_proc(repo: Path, auto_home: Path, idx: int) -> subprocess.Popen:
    script = f"""
import os, time
from pathlib import Path
from graphify.auto.dirty import enqueue_pending_drop
from graphify.auto.worker import run_worker

os.environ['GRAPHIFY_AUTO_HOME'] = {str(auto_home)!r}
repo = Path({str(repo)!r})
for step in range(3):
    f = repo / f'mod_{{idx}}.py'
    f.write_text(f'def worker_{{idx}}_step_{{step}}():\\n    return {{step}}\\n', encoding='utf-8')
    enqueue_pending_drop(repo, (f.name,), reason='post_tool_use')
    run_worker(repo, reason='post_tool_use', blocking=False, coalesce_ms=20)
    time.sleep(0.05)
""".replace("{idx}", str(idx))
    return subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _reader_proc(repo: Path, stop_after_s: float) -> subprocess.Popen:
    script = f"""
import json, time
from pathlib import Path

out = Path({str(repo / 'graphify-out')!r})
deadline = time.time() + {stop_after_s}
decode_errors = 0
reads = 0
while time.time() < deadline:
    for name in ('graph.json', 'manifest.json', 'auto_state.json'):
        p = out / name
        if not p.exists():
            continue
        for attempt in range(4):
            try:
                raw = p.read_text(encoding='utf-8')
                json.loads(raw)
                reads += 1
                break
            except PermissionError:
                time.sleep(0.015)
            except json.JSONDecodeError:
                decode_errors += 1
                break
            except FileNotFoundError:
                break
    time.sleep(0.01)
print(json.dumps({{'reads': reads, 'decode_errors': decode_errors}}))
"""
    return subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def test_windows_multiprocess_writers_readers_and_crash_recovery(monkeypatch, tmp_path):
    auto_home = tmp_path / "auto_home"
    monkeypatch.setenv("GRAPHIFY_AUTO_HOME", str(auto_home))
    repo = tmp_path / "conc_repo"
    repo.mkdir()
    (repo / "pyproject.toml").write_text("[project]\nname='conc'\n", encoding="utf-8")
    (repo / "base.py").write_text("def base_fn():\n    return 1\n", encoding="utf-8")

    # Initial cold build
    assert run_worker(repo, reason="cold", blocking=True) is True

    # Launch 4 concurrent writers + 4 concurrent readers
    readers = [_reader_proc(repo, 4.0) for _ in range(4)]
    writers = [_writer_proc(repo, auto_home, i) for i in range(4)]

    for w in writers:
        out_b, err_b = w.communicate(timeout=30)
        if w.stdout is not None:
            w.stdout.close()
        if w.stderr is not None:
            w.stderr.close()
        assert w.returncode == 0, f"writer failed: {err_b.decode(errors='replace')}"

    # Final blocking sync ensures all pending drops drain
    assert run_worker(repo, reason="turn_start", blocking=True, coalesce_ms=0) is True

    total_reads = 0
    for r in readers:
        out_s, err_s = r.communicate(timeout=20)
        if r.stdout is not None:
            r.stdout.close()
        if r.stderr is not None:
            r.stderr.close()
        assert r.returncode == 0, f"reader failed: {err_s}"
        res = json.loads(out_s.strip())
        assert res["decode_errors"] == 0, f"corrupt JSON observed by reader: {res}"
        total_reads += res["reads"]
    assert total_reads > 0

    out_dir = repo / "graphify-out"
    assert not list(out_dir.glob("*.tmp")), "orphan .tmp files left behind"
    assert not list((out_dir / ".auto_pending").glob("*.json")), "undrained pending drops"

    idx = read_json_resilient(out_dir / ".auto_symbol_index.json")
    assert idx is not None
    for i in range(4):
        fname = f"mod_{i}.py"
        assert fname in idx["files"], f"{fname} missing from final index"
        labels = {v["label"].removesuffix("()") for v in idx["files"][fname].values()}
        assert f"worker_{i}_step_2" in labels

    # Crash recovery: spawn a lock-holding subprocess and kill it abruptly, then verify immediate reclaim
    holder_code = (
        "from pathlib import Path\n"
        "import time\n"
        "from graphify.watch import _rebuild_lock\n"
        f"out = Path({str(out_dir)!r})\n"
        "with _rebuild_lock(out, blocking=True) as got:\n"
        "    print('LOCKED' if got else 'FAIL', flush=True)\n"
        "    time.sleep(30)\n"
    )
    holder = subprocess.Popen(
        [sys.executable, "-c", holder_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    line = holder.stdout.readline().strip()
    assert line == "LOCKED"
    holder.kill()
    holder.wait(timeout=5)
    if holder.stdout is not None:
        holder.stdout.close()
    if holder.stderr is not None:
        holder.stderr.close()

    (repo / "after_crash.py").write_text("def survived_crash():\n    return True\n", encoding="utf-8")
    assert run_worker(repo, reason="recovery", blocking=True, coalesce_ms=0) is True
    idx_after = read_json_resilient(out_dir / ".auto_symbol_index.json")
    assert "after_crash.py" in idx_after["files"]
