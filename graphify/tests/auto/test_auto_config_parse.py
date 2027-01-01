from __future__ import annotations

import json

from graphify.auto.config import auto_config_path, load_auto_config


def test_load_auto_config_parses_string_bools_ints_and_root_lists(monkeypatch, tmp_path):
    home = tmp_path / "auto_home"
    home.mkdir()
    monkeypatch.setenv("GRAPHIFY_AUTO_HOME", str(home))
    auto_config_path().write_text(
        json.dumps(
            {
                "enabled": "false",
                "disabled_roots": str(tmp_path / "skip-me"),
                "allow_roots": str(tmp_path / "allow-me"),
                "seed_token_budget": "900",
                "seed_token_hard_cap": "not-a-number",
                "cursor_prompt_context_injection": "true",
                "enforce_graph_first_guard": "false",
                "max_auto_code_files": "bogus",
            }
        ),
        encoding="utf-8",
    )

    cfg = load_auto_config()
    assert cfg.enabled is False
    assert cfg.cursor_prompt_context_injection is True
    assert cfg.enforce_graph_first_guard is False
    assert cfg.seed_token_budget == 900
    assert cfg.seed_token_hard_cap == 1500
    assert cfg.max_auto_code_files >= 100
    assert any(p.endswith("skip-me") for p in cfg.disabled_roots)
    assert any(p.endswith("allow-me") for p in cfg.allow_roots)
