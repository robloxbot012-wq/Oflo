"""S4 Auto-Graphify resilience & fault-injection tests (Wave 4C Passes A35 + A36)."""

from __future__ import annotations

import importlib.util
import json
import struct
import subprocess
import sys
from pathlib import Path

import networkx as nx
import pytest

import graphify.auto.worker as worker_mod
import graphify.cache as cache_mod
import graphify.cluster as cluster_mod
from graphify.auto import SCHEMA_VERSION
from graphify.auto.config import load_valid_auto_state
from graphify.auto.cursor_store import cursor_path, load_cursor, save_cursor
from graphify.auto.dirty import _is_pid_alive, check_dirty, is_rebuild_locked
from graphify.auto.models import DirtyResult, SessionCursor
from graphify.auto.worker import _is_gidx_fresh, publish_after_rebuild, run_worker
from graphify.cues import (
    GCUE_MAGIC,
    GCUE_VERSION,
    HEADER_FMT,
    HEADER_SIZE,
    _is_gidx_header_valid,
    lookup_file_gidx,
    read_gidx,
)
from graphify.watch import _rebuild_lock


def _seed_warm_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Create a real minimal Python repo and run a full cold Auto-Graphify build."""
    monkeypatch.setenv("GRAPHIFY_AUTO_HOME", str(tmp_path / "auto_home"))
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "pyproject.toml").write_text("[project]\nname = 'fault-test'\n", encoding="utf-8")
    (repo / "src" / "engine.py").write_text(
        '"""Core routing engine for fault injection verification."""\n'
        "from src.utils import compute_score\n\n"
        "def run_engine(value: int) -> int:\n"
        "    return compute_score(value) + 1\n",
        encoding="utf-8",
    )
    (repo / "src" / "utils.py").write_text(
        '"""Utility scoring helpers."""\n'
        "def compute_score(value: int) -> int:\n"
        "    return value * 2\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_engine.py").write_text(
        "from src.engine import run_engine\n\n"
        "def test_run_engine():\n"
        "    assert run_engine(3) == 7\n",
        encoding="utf-8",
    )

    assert run_worker(repo, reason="init", blocking=True, coalesce_ms=0) is True
    out_dir = repo / "graphify-out"
    assert (out_dir / "graph.json").is_file()
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "auto_state.json").is_file()
    assert (out_dir / "cues.gidx").is_file()
    assert load_valid_auto_state(out_dir) is not None
    return repo, out_dir


def _corrupt_gidx_variants(valid_bytes: bytes) -> list[tuple[str, bytes]]:
    assert len(valid_bytes) >= HEADER_SIZE
    bad_magic = b"XXXX" + valid_bytes[4:]

    hdr = list(struct.unpack(HEADER_FMT, valid_bytes[:HEADER_SIZE]))
    bad_ver_hdr = list(hdr)
    bad_ver_hdr[1] = 99
    bad_version = struct.pack(HEADER_FMT, *bad_ver_hdr) + valid_bytes[HEADER_SIZE:]

    oob_hdr = list(hdr)
    oob_hdr[8] = len(valid_bytes) + 4096  # file_dir_offset past EOF
    oob_offsets = struct.pack(HEADER_FMT, *oob_hdr) + valid_bytes[HEADER_SIZE:]

    return [
        ("truncated_0b", b""),
        ("truncated_16b", b"GCUE" + b"\x00" * 12),
        ("bad_magic", bad_magic),
        ("bad_version", bad_version),
        ("oob_offsets", oob_offsets),
    ]


def test_corrupt_gidx_rejected_and_rebuilt_without_fast_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Truncated (0B, 16B) and bad-magic/bad-header cues.gidx must bypass fast path and rebuild valid GCUE v1."""
    repo, out_dir = _seed_warm_repo(tmp_path, monkeypatch)
    graph_path = out_dir / "graph.json"
    gidx_path = out_dir / "cues.gidx"
    sidecar_path = out_dir / "cues-sidecar.json"

    st_graph = graph_path.stat()
    graph_size = st_graph.st_size
    graph_mtime_ns = st_graph.st_mtime_ns
    orig_gidx_bytes = gidx_path.read_bytes()
    initial_state = load_valid_auto_state(out_dir)
    assert initial_state is not None
    initial_rev = initial_state["revision"]

    assert _is_gidx_fresh(gidx_path, sidecar_path, graph_size, graph_mtime_ns) is True
    assert _is_gidx_header_valid(gidx_path, sidecar_path, graph_size, graph_mtime_ns) is True

    orig_read_json = worker_mod.read_json_resilient
    orig_build_gidx = worker_mod.build_and_write_cue_index

    for label, corrupt_payload in _corrupt_gidx_variants(orig_gidx_bytes):
        gidx_path.write_bytes(corrupt_payload)

        assert _is_gidx_fresh(gidx_path, sidecar_path, graph_size, graph_mtime_ns) is False, label
        assert (
            _is_gidx_header_valid(gidx_path, sidecar_path, graph_size, graph_mtime_ns) is False
        ), label

        counters = {"graph_reads": 0, "gidx_rebuilds": 0}

        def _spy_read(path: Path, *args, **kwargs):
            if Path(path).name == "graph.json":
                counters["graph_reads"] += 1
            return orig_read_json(path, *args, **kwargs)

        def _spy_build(*args, **kwargs):
            counters["gidx_rebuilds"] += 1
            return orig_build_gidx(*args, **kwargs)

        monkeypatch.setattr(worker_mod, "read_json_resilient", _spy_read)
        monkeypatch.setattr(worker_mod, "build_and_write_cue_index", _spy_build)

        # graph.json mtime/size and auto_state.json are untouched: a broken _is_gidx_fresh
        # would erroneously take the zero-parse fast path and leave cues.gidx corrupt.
        updated = publish_after_rebuild(repo, trigger="auto")

        assert updated is not None, label
        assert updated["revision"] == initial_rev, label
        assert counters["graph_reads"] >= 1, f"{label}: must not take zero-parse fast path"
        assert counters["gidx_rebuilds"] == 1, f"{label}: must rebuild cues.gidx"

        rebuilt = gidx_path.read_bytes()
        assert len(rebuilt) >= HEADER_SIZE, label
        assert rebuilt[:4] == GCUE_MAGIC, label
        assert _is_gidx_fresh(gidx_path, sidecar_path, graph_size, graph_mtime_ns) is True, label
        assert (
            _is_gidx_header_valid(gidx_path, sidecar_path, graph_size, graph_mtime_ns) is True
        ), label

        decoded = read_gidx(gidx_path)
        assert decoded["header"]["magic"] == "GCUE", label
        assert decoded["header"]["version"] == GCUE_VERSION, label
        assert decoded["header"]["fileCount"] >= 2, label
        rec = lookup_file_gidx(gidx_path, "src/engine.py")
        assert rec is not None and rec["relPath"] == "src/engine.py", label

        # Immediately verify that once repaired, the subsequent publish DOES hit the zero-parse fast path.
        counters["graph_reads"] = 0
        counters["gidx_rebuilds"] = 0
        warm = publish_after_rebuild(repo, trigger="auto")
        assert warm is not None, label
        assert counters["graph_reads"] == 0, f"{label}: repaired warm cues.gidx should hit fast path"
        assert counters["gidx_rebuilds"] == 0, label


def _get_dead_pid() -> int:
    """Spawn a trivial child process, wait for exit, and return a verified-dead PID."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait(timeout=15)
    candidate = proc.pid
    if not _is_pid_alive(candidate):
        return candidate
    for fallback in (999_999_999, 2_147_483_000):
        if not _is_pid_alive(fallback):
            return fallback
    raise AssertionError("Unable to obtain a non-running PID for stale-lock test")


def test_stale_and_empty_rebuild_lock_reclaimed_without_zombie(tmp_path: Path) -> None:
    """Dead-PID and 0-byte .rebuild.lock must be unlocked & unlinked; absent lock must not create zombie file."""
    out_dir = tmp_path / "graphify-out"
    out_dir.mkdir()
    lock_file = out_dir / ".rebuild.lock"

    # 1. Absent lockfile -> False and must not create a 0-byte zombie .rebuild.lock
    assert not lock_file.exists()
    assert is_rebuild_locked(out_dir) is False
    assert not lock_file.exists()

    # 2. Empty 0-byte .rebuild.lock -> False and unlinked cleanly
    lock_file.write_bytes(b"")
    assert lock_file.is_file() and lock_file.stat().st_size == 0
    assert is_rebuild_locked(out_dir) is False
    assert not lock_file.exists()

    # 3. Stale dead-PID .rebuild.lock -> False and unlinked cleanly
    dead_pid = _get_dead_pid()
    assert _is_pid_alive(dead_pid) is False
    lock_file.write_text(f"{dead_pid}\n", encoding="ascii")
    assert lock_file.is_file()
    assert is_rebuild_locked(out_dir) is False
    assert not lock_file.exists()

    # 4. Corrupt non-numeric payload -> False and unlinked cleanly
    lock_file.write_bytes(b"corrupt-pid-header\n")
    assert is_rebuild_locked(out_dir) is False
    assert not lock_file.exists()

    # 5. Re-probe after cleanup -> still False and no zombie file created
    assert is_rebuild_locked(out_dir) is False
    assert not lock_file.exists()

    # 6. Positive control: live lock held by _rebuild_lock reports True and stays intact until release
    with _rebuild_lock(out_dir, blocking=False) as acquired:
        assert acquired is True
        assert lock_file.is_file()
        assert is_rebuild_locked(out_dir) is True
        assert lock_file.is_file()
    assert is_rebuild_locked(out_dir) is False
    assert not lock_file.exists()


@pytest.mark.parametrize(
    ("label", "disk_payload", "dirty_state_arg"),
    [
        ("empty_0b", "", {"revision": 0}),
        ("truncated_json", '{"schema_version": 1, "revision": 1', {"revision": "bad"}),
        ("non_dict_list", "[]", []),
        ("non_dict_null", "null", {"revision": True, "epoch_id": "e1", "dir_mtimes": {".": 1}, "revisions": []}),
        (
            "zero_revision",
            json.dumps({"schema_version": 1, "revision": 0, "epoch_id": "e1", "dir_mtimes": {".": 1}, "revisions": []}),
            {"schema_version": 1, "revision": 0, "epoch_id": "e1", "dir_mtimes": {".": 1}, "revisions": []},
        ),
        (
            "blank_epoch",
            json.dumps({"schema_version": 1, "revision": 1, "epoch_id": "   ", "dir_mtimes": {".": 1}, "revisions": []}),
            {"schema_version": 1, "revision": 1, "epoch_id": "   ", "dir_mtimes": {".": 1}, "revisions": []},
        ),
        (
            "empty_dir_mtimes",
            json.dumps({"schema_version": 1, "revision": 1, "epoch_id": "e1", "dir_mtimes": {}, "revisions": []}),
            {"schema_version": 1, "revision": 1, "epoch_id": "e1", "dir_mtimes": {}, "revisions": []},
        ),
        (
            "bad_dir_mtime_type",
            json.dumps({"schema_version": 1, "revision": 1, "epoch_id": "e1", "dir_mtimes": {".": "nope"}, "revisions": []}),
            {"schema_version": 1, "revision": 1, "epoch_id": "e1", "dir_mtimes": {".": "nope"}, "revisions": []},
        ),
        (
            "revisions_not_list",
            json.dumps({"schema_version": 1, "revision": 1, "epoch_id": "e1", "dir_mtimes": {".": 1}, "revisions": {}}),
            {"schema_version": 1, "revision": 1, "epoch_id": "e1", "dir_mtimes": {".": 1}, "revisions": {}},
        ),
    ],
)
def test_corrupt_auto_state_rejected_and_recovered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    disk_payload: str,
    dirty_state_arg: object,
) -> None:
    """Corrupt/0B/schema-invalid auto_state.json -> None from load_valid_auto_state, corrupt_state from check_dirty, clean recovery."""
    repo, out_dir = _seed_warm_repo(tmp_path, monkeypatch)
    state_path = out_dir / "auto_state.json"
    state_path.write_text(disk_payload, encoding="utf-8")

    assert load_valid_auto_state(out_dir) is None, label
    assert check_dirty(repo, dirty_state_arg) == DirtyResult(dirty=True, reason="corrupt_state"), label  # type: ignore[arg-type]

    recovered = publish_after_rebuild(repo, trigger="auto")
    assert recovered is not None, label

    valid = load_valid_auto_state(out_dir)
    assert valid is not None, label
    assert isinstance(valid["revision"], int) and valid["revision"] >= 1, label
    assert isinstance(valid["epoch_id"], str) and valid["epoch_id"].strip(), label
    assert isinstance(valid["dir_mtimes"], dict) and len(valid["dir_mtimes"]) > 0, label
    assert check_dirty(repo, valid) == DirtyResult(dirty=False, reason="clean"), label


@pytest.mark.parametrize("kind", ["ast", "semantic"])
@pytest.mark.parametrize(
    ("label", "corrupt_bytes"),
    [
        ("non_dict_list", b"[]"),
        ("non_dict_null", b"null"),
        ("non_dict_scalar", b"42"),
        ("invalid_json_truncated", b'{"nodes": ['),
        ("empty_0b", b""),
        ("invalid_utf8", b"\xff\xfe\xfd"),
    ],
)
def test_cache_load_cached_rejects_corrupt_and_non_dict_json_and_unlinks(
    tmp_path: Path,
    kind: str,
    label: str,
    corrupt_bytes: bytes,
) -> None:
    """Corrupt non-dict and invalid JSON cache entries return None, increment _corrupt_cache_entries, and unlink."""
    src = tmp_path / "sample.py"
    src.write_text("def greet(name: str) -> str:\n    return f'hi {name}'\n", encoding="utf-8")

    healthy_payload = {
        "nodes": [{"id": "sample_greet", "label": "greet()", "source_file": str(src)}],
        "edges": [],
    }
    cache_mod.save_cached(src, healthy_payload, root=tmp_path, kind=kind)
    assert cache_mod.load_cached(src, root=tmp_path, kind=kind) is not None

    digest = cache_mod.file_hash(src, tmp_path, include_frontmatter=(kind == "ast"))
    entry_path = cache_mod._cache_entry_path(tmp_path, kind, digest)
    assert entry_path.is_file(), f"expected cache entry at {entry_path}"

    entry_path.write_bytes(corrupt_bytes)
    assert entry_path.is_file()

    before = cache_mod._corrupt_cache_entries
    got = cache_mod.load_cached(src, root=tmp_path, kind=kind)

    assert got is None, f"{kind}/{label}"
    assert cache_mod._corrupt_cache_entries == before + 1, f"{kind}/{label}"
    assert not entry_path.exists(), f"{kind}/{label}: corrupt cache file must be unlinked"

    # Self-healing: subsequent save + load works cleanly after unlink.
    cache_mod.save_cached(src, healthy_payload, root=tmp_path, kind=kind)
    healed = cache_mod.load_cached(src, root=tmp_path, kind=kind)
    assert isinstance(healed, dict) and healed["nodes"][0]["id"] == "sample_greet"


@pytest.mark.parametrize(
    ("label", "corrupt_bytes"),
    [
        ("empty_0b", b""),
        ("truncated_json", b'{"schema_version": 1, "last_seen_revision":'),
        ("non_dict_list", b"[]"),
        ("non_dict_null", b"null"),
        ("invalid_utf8", b"\xff\xfe\x00"),
        ("bad_int_field", json.dumps({"schema_version": "not-an-int"}).encode("utf-8")),
        ("bad_revision_field", json.dumps({"schema_version": 1, "last_seen_revision": "NaN"}).encode("utf-8")),
        ("bad_float_field", json.dumps({"schema_version": 1, "updated_at": ["not-float"]}).encode("utf-8")),
    ],
)
def test_corrupt_session_cursor_returns_fresh_cursor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    corrupt_bytes: bytes,
) -> None:
    """Corrupt SessionCursor JSON must never raise; load_cursor returns a fresh SessionCursor."""
    monkeypatch.setenv("GRAPHIFY_AUTO_HOME", str(tmp_path / "auto_home"))
    repo_root = str(tmp_path / "repo")

    seeded = SessionCursor(
        schema_version=SCHEMA_VERSION,
        host="antigravity",
        conversation_id="conv-fault",
        project_id="proj-fault",
        repo_root=repo_root,
        epoch_id="epoch-1",
        seed_injected=True,
        last_seen_revision=9,
        updated_at=123.0,
    )
    saved_path = save_cursor(seeded, best_effort=False)
    assert saved_path == cursor_path("antigravity", "proj-fault", "conv-fault")
    assert load_cursor("antigravity", "proj-fault", "conv-fault", repo_root).last_seen_revision == 9

    assert saved_path is not None
    saved_path.write_bytes(corrupt_bytes)

    recovered = load_cursor("antigravity", "proj-fault", "conv-fault", repo_root)
    assert isinstance(recovered, SessionCursor), label
    assert recovered.schema_version == SCHEMA_VERSION, label
    assert recovered.host == "antigravity", label
    assert recovered.project_id == "proj-fault", label
    assert recovered.conversation_id == "conv-fault", label
    assert recovered.repo_root == repo_root, label
    assert recovered.seed_injected is False, label
    assert recovered.last_seen_revision == 0, label
    assert recovered.epoch_id == "", label
    assert recovered.updated_at > 0, label


def test_topology_hash_v2_multigraph_non_cancellation_and_backend_sensitivity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_topology_hash v2 must not cancel parallel MultiGraph edges and must vary with active backend id."""
    kwargs = {"resolution": 1.0, "exclude_hubs_percentile": None, "ambiguous_scale": 0.5}

    g_zero = nx.MultiGraph()
    g_zero.add_nodes_from(["a", "b", "c"])

    g_one = nx.MultiGraph()
    g_one.add_nodes_from(["a", "b", "c"])
    g_one.add_edge("a", "b", weight=1.0, confidence="EXTRACTED")

    g_two_ab = nx.MultiGraph()
    g_two_ab.add_nodes_from(["a", "b", "c"])
    g_two_ab.add_edge("a", "b", weight=1.0, confidence="EXTRACTED")
    g_two_ab.add_edge("a", "b", weight=1.0, confidence="EXTRACTED")

    # Same node count (3) and edge count (2) as g_two_ab: naive XOR cancels both pairs to 0 and collides.
    g_two_bc = nx.MultiGraph()
    g_two_bc.add_nodes_from(["a", "b", "c"])
    g_two_bc.add_edge("b", "c", weight=1.0, confidence="EXTRACTED")
    g_two_bc.add_edge("b", "c", weight=1.0, confidence="EXTRACTED")

    # Reversed node insertion and edge endpoint orientation: must match g_two_ab.
    g_two_ba = nx.MultiGraph()
    g_two_ba.add_nodes_from(["c", "b", "a"])
    g_two_ba.add_edge("b", "a", weight=1.0, confidence="EXTRACTED")
    g_two_ba.add_edge("a", "b", weight=1.0, confidence="EXTRACTED")

    # Three identical parallel edges: naive XOR collapses 3 edges to 1 edge.
    g_three_ab = nx.MultiGraph()
    g_three_ab.add_nodes_from(["a", "b", "c"])
    for _ in range(3):
        g_three_ab.add_edge("a", "b", weight=1.0, confidence="EXTRACTED")

    g_simple = nx.Graph()
    g_simple.add_nodes_from(["a", "b", "c"])
    g_simple.add_edge("a", "b", weight=1.0, confidence="EXTRACTED")

    h_zero = cluster_mod._topology_hash(g_zero, **kwargs)
    h_one = cluster_mod._topology_hash(g_one, **kwargs)
    h_two_ab = cluster_mod._topology_hash(g_two_ab, **kwargs)
    h_two_bc = cluster_mod._topology_hash(g_two_bc, **kwargs)
    h_two_ba = cluster_mod._topology_hash(g_two_ba, **kwargs)
    h_three_ab = cluster_mod._topology_hash(g_three_ab, **kwargs)
    h_simple = cluster_mod._topology_hash(g_simple, **kwargs)

    for digest in (h_zero, h_one, h_two_ab, h_two_bc, h_two_ba, h_three_ab, h_simple):
        assert digest.startswith("v2:")

    assert len({h_zero, h_one, h_two_ab, h_two_bc, h_three_ab, h_simple}) == 6
    assert h_two_ab == h_two_ba

    # Backend-id sensitivity via direct _active_partition_backend monkeypatch
    backend_hashes: dict[str, str] = {}
    for backend_id in ("louvain", "graspologic", "graspologic_native"):
        monkeypatch.setattr(cluster_mod, "_active_partition_backend", lambda b=backend_id: b)
        backend_hashes[backend_id] = cluster_mod._topology_hash(g_two_ab, **kwargs)
    assert len(set(backend_hashes.values())) == 3

    # Restore real _active_partition_backend and verify sys.modules/find_spec sensitivity end-to-end
    monkeypatch.undo()
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)

    monkeypatch.setitem(sys.modules, "graspologic_native", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "graspologic", None)  # type: ignore[arg-type]
    assert cluster_mod._active_partition_backend() == "louvain"
    h_end_louvain = cluster_mod._topology_hash(g_two_ab, **kwargs)

    monkeypatch.setitem(sys.modules, "graspologic", object())  # type: ignore[arg-type]
    assert cluster_mod._active_partition_backend() == "graspologic"
    h_end_grasp = cluster_mod._topology_hash(g_two_ab, **kwargs)

    monkeypatch.setitem(sys.modules, "graspologic_native", object())  # type: ignore[arg-type]
    assert cluster_mod._active_partition_backend() == "graspologic_native"
    h_end_native = cluster_mod._topology_hash(g_two_ab, **kwargs)

    assert len({h_end_louvain, h_end_grasp, h_end_native}) == 3
    assert h_end_louvain == backend_hashes["louvain"]
    assert h_end_grasp == backend_hashes["graspologic"]
    assert h_end_native == backend_hashes["graspologic_native"]
