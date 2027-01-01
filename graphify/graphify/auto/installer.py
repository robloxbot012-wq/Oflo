from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from graphify.auto.config import (
    format_hook_command,
    graphify_out_dir,
    load_auto_config,
    normalize_path,
    read_json_resilient,
    resolve_real_python,
    write_json_atomic_stdlib,
    write_text_atomic_stdlib,
)
from graphify.auto.guardrails import evaluate_repo
from graphify.auto.pending_delta import claim_pending_delta

HOOK_MARKER = "--auto-graphify-hook"
PLUGIN_NAME = "auto-graphify"


def _templates_dir() -> Path:
    return Path(__file__).resolve().parent / "templates"


def _fastpath_script() -> str:
    return str((Path(__file__).resolve().parent / "hook_fastpath.py").resolve())


def _package_version() -> str:
    try:
        from graphify import __version__

        return str(__version__)
    except Exception:
        return "0.9.130"


def _cli_prefix_for(python_exe: str) -> str:
    if shutil.which("graphify"):
        return "graphify"
    exe = f'"{python_exe}"' if " " in python_exe else python_exe
    return f"{exe} -m graphify"


def _render_template(name: str, cli_prefix: str) -> str:
    raw = (_templates_dir() / name).read_text(encoding="utf-8")
    return raw.replace("{CLI_PREFIX}", cli_prefix)


def _antigravity_plugin_dir(home: Path) -> Path:
    return home / ".gemini" / "config" / "plugins" / PLUGIN_NAME


def _legacy_antigravity_rule(home: Path) -> Path:
    return home / ".gemini" / "config" / "plugins" / "migrated-settings" / "rules" / "graphify.md"


def _legacy_cursor_rule(home: Path) -> Path:
    return home / ".cursor" / "rules" / "graphify.mdc"


def _build_antigravity_hooks(python_exe: str, script_path: str) -> dict[str, Any]:
    def _cmd(event: str) -> str:
        return format_hook_command(python_exe, script_path, f"--host antigravity --event {event} {HOOK_MARKER}")

    return {
        PLUGIN_NAME: {
            "enabled": True,
            "SessionStart": [
                {
                    "type": "command",
                    "command": _cmd("SessionStart"),
                    "timeout": 5,
                }
            ],
            "PreInvocation": [
                {
                    "type": "command",
                    "command": _cmd("PreInvocation"),
                    "timeout": 5,
                }
            ],
            "PreToolUse": [
                {
                    "matcher": "^(read_file|view_file|grep_search)$",
                    "hooks": [
                        {
                            "type": "command",
                            "command": _cmd("PreToolUse"),
                            "timeout": 3,
                        }
                    ],
                }
            ],
            "PostToolUse": [
                {
                    "matcher": "^(write_file|edit_file|replace_file_content|multi_replace_file_content|write_to_file|mcp_.*local_execute.*)$",
                    "hooks": [
                        {
                            "type": "command",
                            "command": _cmd("PostToolUse"),
                            "timeout": 3,
                        }
                    ],
                },
                {
                    "matcher": "^(run_command|mcp_.*local_analyze.*)$",
                    "hooks": [
                        {
                            "type": "command",
                            "command": _cmd("PostToolUse"),
                            "timeout": 2,
                        }
                    ],
                },
            ],
        }
    }


def _build_cursor_hook_entries(python_exe: str, script_path: str) -> dict[str, list[dict[str, Any]]]:
    def _cmd(event: str) -> str:
        return format_hook_command(python_exe, script_path, f"--host cursor --event {event} {HOOK_MARKER}")

    return {
        "sessionStart": [
            {
                "command": _cmd("sessionStart"),
                "timeout": 5,
            }
        ],
        "beforeSubmitPrompt": [
            {
                "command": _cmd("beforeSubmitPrompt"),
                "timeout": 4,
            }
        ],
        "preToolUse": [
            {
                "command": _cmd("preToolUse"),
                "matcher": "^(Read|Grep)$",
                "timeout": 3,
            }
        ],
        "afterFileEdit": [
            {
                "command": _cmd("afterFileEdit"),
                "timeout": 3,
            }
        ],
        "postToolUse": [
            {
                "command": _cmd("postToolUse"),
                "matcher": "^(Write|StrReplace|Edit|EditNotebook|Shell|local_execute|local_analyze|mcp_.*local_.*)$",
                "timeout": 3,
            }
        ],
    }


def _is_managed_cursor_entry(entry: Any) -> bool:
    return isinstance(entry, dict) and HOOK_MARKER in str(entry.get("command") or "")


def _merge_cursor_hooks(existing: dict[str, Any] | None, new_entries: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    doc: dict[str, Any] = dict(existing) if isinstance(existing, dict) else {}
    if "version" not in doc:
        doc["version"] = 1
    hooks_map = dict(doc.get("hooks")) if isinstance(doc.get("hooks"), dict) else {}
    for event_name, entries in new_entries.items():
        current = hooks_map.get(event_name)
        kept = [item for item in current if not _is_managed_cursor_entry(item)] if isinstance(current, list) else []
        hooks_map[event_name] = kept + list(entries)
    doc["hooks"] = hooks_map
    return doc


def _strip_cursor_hooks(existing: dict[str, Any]) -> dict[str, Any]:
    doc = dict(existing)
    hooks_map = dict(doc.get("hooks")) if isinstance(doc.get("hooks"), dict) else {}
    cleaned: dict[str, Any] = {}
    for event_name, current in hooks_map.items():
        if not isinstance(current, list):
            cleaned[event_name] = current
            continue
        kept = [item for item in current if not _is_managed_cursor_entry(item)]
        if kept:
            cleaned[event_name] = kept
    doc["hooks"] = cleaned
    return doc


def _backup_legacy_file(path: Path, *, dry_run: bool) -> bool:
    if not path.is_file():
        return False
    bak = path.with_name(path.name + ".disabled.bak")
    if not dry_run:
        if bak.exists():
            bak.unlink()
        shutil.move(str(path), str(bak))
    return True


def _restore_legacy_file(path: Path, *, dry_run: bool) -> bool:
    bak = path.with_name(path.name + ".disabled.bak")
    if not bak.is_file():
        return False
    if not dry_run and not path.exists():
        shutil.move(str(bak), str(path))
    return True


def install_auto(
    *,
    targets: tuple[str, ...] = ("antigravity", "cursor"),
    cleanup_legacy: bool = False,
    dry_run: bool = False,
    home_dir: Path | None = None,
    python_exe: str | None = None,
) -> dict[str, Any]:
    home = home_dir or Path.home()
    real_py = resolve_real_python(python_exe)
    script_path = _fastpath_script()
    cli_prefix = _cli_prefix_for(real_py)
    report: dict[str, Any] = {
        "python": real_py,
        "fastpath": script_path,
        "targets": list(targets),
        "dry_run": dry_run,
        "actions": [],
        "warnings": [],
    }

    if "antigravity" in targets:
        pdir = _antigravity_plugin_dir(home)
        plugin_json = {
            "name": PLUGIN_NAME,
            "displayName": "Auto-Graphify",
            "version": _package_version(),
            "description": "Automatic zero-LLM-cost knowledge graph sync, cache-optimal seed/delta injection, and graph-first token guard.",
        }
        hooks_json = _build_antigravity_hooks(real_py, script_path)
        rule_md = _render_template("antigravity_rules_AGENTS.md", cli_prefix)
        skill_md = _render_template("SKILL.md", cli_prefix)

        if not dry_run:
            write_json_atomic_stdlib(pdir / "plugin.json", plugin_json)
            write_json_atomic_stdlib(pdir / "hooks.json", hooks_json)
            write_text_atomic_stdlib(pdir / "rules" / "AGENTS.md", rule_md)
            write_text_atomic_stdlib(pdir / "skills" / PLUGIN_NAME / "SKILL.md", skill_md)
            # Ensure config.json does not have auto-graphify disabled
            cfg_path = home / ".gemini" / "config" / "config.json"
            cfg_data = read_json_resilient(cfg_path)
            if isinstance(cfg_data, dict):
                plugins_cfg = cfg_data.get("plugins")
                if isinstance(plugins_cfg, dict) and isinstance(plugins_cfg.get(PLUGIN_NAME), dict):
                    if plugins_cfg[PLUGIN_NAME].get("enabled") is False:
                        plugins_cfg[PLUGIN_NAME]["enabled"] = True
                        write_json_atomic_stdlib(cfg_path, cfg_data)
                        report["actions"].append(f"re-enabled {PLUGIN_NAME} in {cfg_path}")

        report["actions"].append(f"installed Antigravity plugin at {pdir}")

        legacy_ag = _legacy_antigravity_rule(home)
        if legacy_ag.is_file():
            if cleanup_legacy:
                _backup_legacy_file(legacy_ag, dry_run=dry_run)
                report["actions"].append(f"archived legacy rule {legacy_ag} -> .disabled.bak")
            else:
                report["warnings"].append(
                    f"legacy rule exists at {legacy_ag} (run with --cleanup-legacy to archive)"
                )

    if "cursor" in targets:
        cursor_dir = home / ".cursor"
        hooks_path = cursor_dir / "hooks.json"
        existing: dict[str, Any] | None
        if hooks_path.is_file():
            existing = read_json_resilient(hooks_path)
            if not isinstance(existing, dict):
                report["warnings"].append(
                    f"refusing to modify malformed Cursor hooks at {hooks_path}"
                )
                existing = None
                merged = None
            else:
                merged = _merge_cursor_hooks(existing, _build_cursor_hook_entries(real_py, script_path))
        else:
            existing = None
            merged = _merge_cursor_hooks(None, _build_cursor_hook_entries(real_py, script_path))
        rule_mdc = _render_template("cursor_rule_auto_graphify.mdc", cli_prefix)
        skill_md = _render_template("SKILL.md", cli_prefix)

        if merged is not None:
            if not dry_run:
                write_json_atomic_stdlib(hooks_path, merged)
                write_text_atomic_stdlib(cursor_dir / "rules" / "auto-graphify.mdc", rule_mdc)
                write_text_atomic_stdlib(cursor_dir / "skills" / "graphify" / "SKILL.md", skill_md)

            report["actions"].append(f"merged Cursor hooks into {hooks_path}")
            report["actions"].append(f"wrote Cursor alwaysApply rule at {cursor_dir / 'rules' / 'auto-graphify.mdc'}")

        legacy_cur = _legacy_cursor_rule(home)
        if legacy_cur.is_file():
            if cleanup_legacy:
                _backup_legacy_file(legacy_cur, dry_run=dry_run)
                report["actions"].append(f"archived legacy Cursor rule {legacy_cur} -> .disabled.bak")
            else:
                report["warnings"].append(
                    f"legacy Cursor rule exists at {legacy_cur} (run with --cleanup-legacy to archive)"
                )

    return report


def uninstall_auto(
    *,
    targets: tuple[str, ...] = ("antigravity", "cursor"),
    dry_run: bool = False,
    home_dir: Path | None = None,
) -> dict[str, Any]:
    home = home_dir or Path.home()
    report: dict[str, Any] = {"targets": list(targets), "dry_run": dry_run, "actions": []}

    if "antigravity" in targets:
        pdir = _antigravity_plugin_dir(home)
        if pdir.is_dir():
            if not dry_run:
                shutil.rmtree(pdir)
            report["actions"].append(f"removed Antigravity plugin {pdir}")
        if _restore_legacy_file(_legacy_antigravity_rule(home), dry_run=dry_run):
            report["actions"].append("restored archived legacy Antigravity rule")

    if "cursor" in targets:
        cursor_dir = home / ".cursor"
        hooks_path = cursor_dir / "hooks.json"
        if hooks_path.is_file():
            existing = read_json_resilient(hooks_path)
            if not isinstance(existing, dict):
                report["actions"].append(f"left malformed Cursor hooks untouched at {hooks_path}")
            else:
                stripped = _strip_cursor_hooks(existing)
                if not dry_run:
                    write_json_atomic_stdlib(hooks_path, stripped)
                report["actions"].append(f"removed auto-graphify entries from {hooks_path}")
        rule_path = cursor_dir / "rules" / "auto-graphify.mdc"
        if rule_path.is_file():
            if not dry_run:
                rule_path.unlink()
            report["actions"].append(f"removed {rule_path}")
        skill_path = cursor_dir / "skills" / "graphify" / "SKILL.md"
        if skill_path.is_file():
            try:
                skill_body = skill_path.read_text(encoding="utf-8")
            except OSError:
                skill_body = ""
            if "name: auto-graphify" in skill_body or "Auto-Graphify" in skill_body:
                if not dry_run:
                    skill_path.unlink()
                    skill_dir = skill_path.parent
                    try:
                        skill_dir.rmdir()
                    except OSError:
                        pass
                report["actions"].append(f"removed {skill_path}")
        if _restore_legacy_file(_legacy_cursor_rule(home), dry_run=dry_run):
            report["actions"].append("restored archived legacy Cursor rule")

    return report


def auto_status(repo_root: str | Path | None = None, *, home_dir: Path | None = None) -> dict[str, Any]:
    home = home_dir or Path.home()
    cfg = load_auto_config()
    pdir = _antigravity_plugin_dir(home)
    ag_hooks = read_json_resilient(pdir / "hooks.json")
    cur_hooks = read_json_resilient(home / ".cursor" / "hooks.json")
    cur_managed = 0
    if isinstance(cur_hooks, dict) and isinstance(cur_hooks.get("hooks"), dict):
        for entries in cur_hooks["hooks"].values():
            if isinstance(entries, list):
                cur_managed += sum(1 for e in entries if _is_managed_cursor_entry(e))

    target_dir = str(repo_root or os.getcwd())
    verdict = evaluate_repo(target_dir, target_dir, cfg)
    repo_info: dict[str, Any] = {
        "path": normalize_path(target_dir),
        "eligibility": verdict.status,
        "reason": verdict.reason,
        "repo_root": verdict.repo_root,
    }
    if verdict.repo_root:
        st = read_json_resilient(graphify_out_dir(verdict.repo_root) / "auto_state.json")
        if st:
            repo_info["revision"] = st.get("revision")
            repo_info["stats"] = st.get("stats")
            repo_info["seed_tokens"] = (st.get("base_seed_cache") or {}).get("token_estimate")
            repo_info["revisions_retained"] = len(st.get("revisions") or ())

    return {
        "python": resolve_real_python(),
        "enabled": cfg.enabled,
        "enforce_graph_first_guard": cfg.enforce_graph_first_guard,
        "antigravity_installed": bool(ag_hooks and PLUGIN_NAME in ag_hooks),
        "antigravity_rule_present": (pdir / "rules" / "AGENTS.md").is_file(),
        "cursor_hooks_managed": cur_managed,
        "cursor_rule_present": (home / ".cursor" / "rules" / "auto-graphify.mdc").is_file(),
        "legacy_antigravity_rule_active": _legacy_antigravity_rule(home).is_file(),
        "legacy_cursor_rule_active": _legacy_cursor_rule(home).is_file(),
        "repo": repo_info,
    }


def _parse_targets(argv: list[str]) -> tuple[str, ...] | None:
    raw: list[str] | None = None
    for i, tok in enumerate(argv):
        if tok == "--targets" and i + 1 < len(argv):
            raw = [t.strip().lower() for t in argv[i + 1].split(",") if t.strip()]
            break
        if tok.startswith("--targets="):
            raw = [t.strip().lower() for t in tok.split("=", 1)[1].split(",") if t.strip()]
            break
    if raw is None:
        return ("antigravity", "cursor")
    valid = tuple(t for t in raw if t in ("antigravity", "cursor"))
    return valid or None


def cli_install_auto(argv: list[str]) -> None:
    targets = _parse_targets(argv)
    if not targets:
        print("[auto-graphify] error: --targets must include antigravity and/or cursor", file=sys.stderr)
        sys.exit(1)
    cleanup = "--cleanup-legacy" in argv or "--clean-legacy" in argv
    dry_run = "--dry-run" in argv
    res = install_auto(targets=targets, cleanup_legacy=cleanup, dry_run=dry_run)
    for act in res["actions"]:
        print(f"[auto-graphify] {act}")
    for warn in res["warnings"]:
        print(f"[auto-graphify] warning: {warn}")


def cli_uninstall_auto(argv: list[str]) -> None:
    targets = _parse_targets(argv)
    if not targets:
        print("[auto-graphify] error: --targets must include antigravity and/or cursor", file=sys.stderr)
        sys.exit(1)
    dry_run = "--dry-run" in argv
    res = uninstall_auto(targets=targets, dry_run=dry_run)
    for act in res["actions"]:
        print(f"[auto-graphify] {act}")


def _flag_value(argv: list[str], flag: str) -> str | None:
    for i, tok in enumerate(argv):
        if tok == flag and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return None


def cli_auto_command(argv: list[str]) -> None:
    sub = argv[0].strip().lower() if argv else "status"
    rest = argv[1:]
    target_path = next((a for a in rest if not a.startswith("-")), os.getcwd())

    if sub == "status":
        info = auto_status(target_path)
        if "--json" in rest:
            print(json.dumps(info, indent=2))
            return
        print(f"Auto-Graphify status (python: {info['python']})")
        print(f"  enabled: {info['enabled']} | graph-first guard: {info['enforce_graph_first_guard']}")
        print(f"  antigravity: plugin={info['antigravity_installed']}, rule={info['antigravity_rule_present']}")
        print(f"  cursor: managed_hooks={info['cursor_hooks_managed']}, rule={info['cursor_rule_present']}")
        if info["legacy_antigravity_rule_active"] or info["legacy_cursor_rule_active"]:
            print("  warning: legacy Graphify rules active (run `install-auto --cleanup-legacy`)")
        r = info["repo"]
        print(f"  repo: {r['path']} ({r['eligibility']}: {r['reason']})")
        if r.get("revision") is not None:
            print(f"  graph: rev={r['revision']} stats={r.get('stats')} seed_tokens={r.get('seed_tokens')}")
        return

    if sub == "refresh":
        from graphify.auto.worker import run_worker

        force = "--force" in rest
        ok = run_worker(target_path, reason="cli_refresh", blocking=True, coalesce_ms=0, force=force)
        if not ok:
            print("[auto-graphify] refresh failed", file=sys.stderr)
            sys.exit(1)
        st = read_json_resilient(graphify_out_dir(target_path) / "auto_state.json") or {}
        print(f"[auto-graphify] refreshed rev={st.get('revision')} stats={st.get('stats')}")
        return

    if sub == "seed":
        out_dir = graphify_out_dir(target_path)
        st = read_json_resilient(out_dir / "auto_state.json")
        if not st:
            from graphify.auto.worker import run_worker

            run_worker(target_path, reason="cli_seed", blocking=True, coalesce_ms=0)
            st = read_json_resilient(out_dir / "auto_state.json")
        text = str(((st or {}).get("base_seed_cache") or {}).get("text") or "").strip()
        if text:
            print(text)
        else:
            print("[auto-graphify] no graph seed available for this path", file=sys.stderr)
            sys.exit(1)
        return

    if sub == "delta":
        if _flag_value(rest, "--workspace") is not None or _flag_value(rest, "--host") is not None:
            # Claim the delta a host's turn hook could not inject (Cursor -> turn_context); prints it or nothing.
            text = claim_pending_delta(_flag_value(rest, "--workspace") or os.getcwd(), _flag_value(rest, "--host") or "cursor")
            if text:
                print(text)
            return
        out_dir = graphify_out_dir(target_path)
        latest = out_dir / ".auto_latest_delta.md"
        if latest.is_file():
            print(latest.read_text(encoding="utf-8").strip())
        else:
            print("[auto-graphify] no delta recorded yet.")
        return

    print("Usage: graphify auto <status|seed|delta|refresh> [path] [--json] [--force] | auto delta --workspace DIR --host cursor", file=sys.stderr)
    sys.exit(1)
