from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from graphify.auto.cursor_store import load_cursor, locked_cursor, save_cursor
from graphify.auto.models import SessionCursor
from graphify.auto.pending_delta import pending_delta_path, record_pending_delta


def test_concurrent_pending_delta_keeps_union_range(tmp_path, monkeypatch):
    monkeypatch.setenv("GRAPHIFY_AUTO_HOME", str(tmp_path / "auto_home"))
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "graphify-out").mkdir()

    def _record(pair: tuple[int, int]) -> None:
        record_pending_delta(
            str(repo),
            "cursor",
            from_rev=pair[0],
            to_rev=pair[1],
            epoch_id="e1",
            epoch_mismatch=False,
        )

    ranges = [(2, 3), (3, 8), (1, 4), (7, 9), (0, 2), (5, 6)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(_record, ranges))

    stored = json.loads(pending_delta_path(str(repo), "cursor").read_text(encoding="utf-8"))
    assert stored["from_rev"] == 0
    assert stored["to_rev"] == 9


def test_concurrent_cursor_increments_are_not_lost(tmp_path, monkeypatch):
    monkeypatch.setenv("GRAPHIFY_AUTO_HOME", str(tmp_path / "auto_home"))
    repo = str(tmp_path)
    host = "antigravity"
    project_id = "proj-race"
    conv = "conv-race"
    save_cursor(
        SessionCursor(
            schema_version=1,
            host=host,
            conversation_id=conv,
            project_id=project_id,
            repo_root=repo,
        )
    )

    def _bump(_: int) -> None:
        with locked_cursor(host, project_id, conv):
            cursor = load_cursor(host, project_id, conv, repo)
            save_cursor(replace(cursor, turn_full_code_reads=cursor.turn_full_code_reads + 1))

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_bump, range(40)))

    final = load_cursor(host, project_id, conv, repo)
    assert final.turn_full_code_reads == 40
