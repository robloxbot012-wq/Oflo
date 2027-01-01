from __future__ import annotations

import json
from pathlib import Path

from graphify.auto.config import load_auto_config


def test_load_auto_config_honors_string_false_and_invalid_ints(monkeypatch, tmp_path: Path):
    home = tmp_path / "auto_home"
    home.mkdir()
    monkeypatch.setenv("GRAPHIFY_AUTO_HOME", str(home))
    (home / "auto_config.json").write_text(
        json.dumps(
            {
                "enabled": "false",
                "cursor_prompt_context_injection": "true",
                "enforce_graph_first_guard": "off",
                "seed_token_budget": "not-a-number",
                "session_wait_ms": None,
                "max_auto_code_files": "250",
            }
        ),
        encoding="utf-8",
    )

    cfg = load_auto_config()
    assert cfg.enabled is False
    assert cfg.cursor_prompt_context_injection is True
    assert cfg.enforce_graph_first_guard is False
    assert cfg.seed_token_budget == 1400
    assert cfg.session_wait_ms == 2500
    assert cfg.max_auto_code_files == 250
