"""Opt-in local-GPU hub summary enricher writing graphify-out/cues-sidecar.json."""

from __future__ import annotations

import ipaddress
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from graphify.auto.config import graphify_out_dir, normalize_path, read_json_resilient, write_text_atomic_stdlib
from graphify.auto.git_exclude import ensure_git_exclude
from graphify.cues import (
    MAX_SUMMARY_CHARS,
    build_and_write_cue_index,
    clamp_summary,
    load_sidecar_entries,
    read_gidx,
)

DEFAULT_LOCAL_ENDPOINT = "http://127.0.0.1:11434"
MIN_KV_CAP_TOKENS = 2048
MAX_PROMPT_CHARS = 3200


def _is_local_endpoint(url: str) -> bool:
    """Strictly allow loopback or private LAN hosts; never call cloud endpoints."""
    try:
        parsed = urllib.parse.urlparse(url)
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False
    if host in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_loopback or ip.is_private or ip.is_link_local
    except ValueError:
        return False


def _http_get_json(url: str, timeout_s: float) -> tuple[int, dict[str, Any] | None]:
    req = urllib.request.Request(url, method="GET", headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status = getattr(resp, "status", 200)
            body = resp.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(body) if body.strip() else {}
            except ValueError:
                parsed = {}
            return status, parsed if isinstance(parsed, dict) else {}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return 0, None


def _http_post_json(url: str, payload: dict[str, Any], timeout_s: float) -> tuple[int, dict[str, Any] | None]:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status = getattr(resp, "status", 200)
            body = resp.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(body) if body.strip() else {}
            except ValueError:
                parsed = {}
            return status, parsed if isinstance(parsed, dict) else {}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return 0, None


def check_local_gpu_health(endpoint: str, timeout_s: float = 1.5) -> dict[str, Any]:
    """Probe local :11434 health and KV cap without throwing."""
    base = endpoint.rstrip("/")
    if not _is_local_endpoint(base):
        return {"online": False, "reason": "non_local_endpoint_blocked"}

    status, health = _http_get_json(f"{base}/health", timeout_s=timeout_s)
    models: dict[str, Any] | None = None
    if status == 200 and isinstance(health, dict):
        state = str(health.get("status") or "ok").lower()
        if state not in ("ok", "ready", "healthy", ""):
            return {"online": False, "reason": f"health_status_{state}"}
        slots_idle = health.get("slots_idle")
        if isinstance(slots_idle, int) and slots_idle <= 0:
            return {"online": False, "reason": "no_idle_slots"}
        kv_cap = int(health.get("n_ctx") or health.get("kv_cap") or 4096)
        if kv_cap < MIN_KV_CAP_TOKENS:
            return {"online": False, "reason": f"kv_cap_too_small_{kv_cap}"}
    elif status != 200:
        # Try OpenAI-compatible /v1/models fallback on local server
        m_status, models = _http_get_json(f"{base}/v1/models", timeout_s=timeout_s)
        if m_status != 200 or not isinstance(models, dict):
            return {"online": False, "reason": "endpoint_unreachable"}
        kv_cap = 4096
    else:
        kv_cap = 4096

    # Discover active local model tag (reuse fallback /v1/models response when already fetched)
    model_tag = "local-gpu"
    if models is None:
        m_status, fetched = _http_get_json(f"{base}/v1/models", timeout_s=timeout_s)
        if m_status == 200 and isinstance(fetched, dict):
            models = fetched
    if isinstance(models, dict):
        data = models.get("data")
        if isinstance(data, list) and data and isinstance(data[0], dict):
            mid = str(data[0].get("id") or "").strip()
            if mid:
                model_tag = mid

    return {"online": True, "modelTag": model_tag, "kvCap": kv_cap}


def _read_bounded_head(repo_root: Path, rel_path: str, max_lines: int = 30) -> str:
    try:
        with open(repo_root / rel_path, "r", encoding="utf-8", errors="replace") as fh:
            lines = []
            for _ in range(max_lines):
                ln = fh.readline()
                if not ln:
                    break
                lines.append(ln.rstrip("\r\n"))
        return "\n".join(lines)[:1600]
    except OSError:
        return ""


def _summarize_hub_locally(
    endpoint: str,
    model_tag: str,
    repo_root: Path,
    rec: dict[str, Any],
    timeout_s: float,
) -> str | None:
    rel = str(rec.get("relPath") or "")
    syms = ", ".join(str(s.get("label") or "") for s in (rec.get("symbols") or [])[:8])
    cues = ", ".join(
        f"{c.get('rel')}:{c.get('file')}" for c in (rec.get("cues") or [])[:5]
    )
    head = _read_bounded_head(repo_root, rel, max_lines=30)
    user_prompt = (
        f"File: {rel}\n"
        f"Symbols: {syms or 'none'}\n"
        f"Neighbors: {cues or 'none'}\n"
        f"Top lines:\n{head}\n\n"
        "Write ONE factual sentence (<= 140 chars) describing this file's exact architectural role. "
        "No markdown, no quotes, no preamble."
    )[:MAX_PROMPT_CHARS]

    payload = {
        "model": model_tag,
        "temperature": 0.0,
        "max_tokens": 48,
        "messages": [
            {"role": "system", "content": "Output a single concise factual sentence under 140 characters."},
            {"role": "user", "content": user_prompt},
        ],
    }
    status, resp = _http_post_json(
        f"{endpoint.rstrip('/')}/v1/chat/completions",
        payload,
        timeout_s=timeout_s,
    )
    if status != 200 or not isinstance(resp, dict):
        return None
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    msg = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = str((msg or {}).get("content") or "").strip().strip('"').strip("'")
    clamped = clamp_summary(content, MAX_SUMMARY_CHARS)
    return clamped if len(clamped) >= 12 else None


def enrich_cues_sidecar(
    repo_root: str | Path,
    *,
    max_hubs: int = 40,
    endpoint: str | None = None,
    timeout_s: float = 2.0,
) -> dict[str, Any]:
    """Opt-in local-GPU hub enricher. Fails open cleanly when local :11434 is offline."""
    root = Path(normalize_path(repo_root))
    out_dir = graphify_out_dir(root)
    ep = (endpoint or os.environ.get("OFLO_LOCAL_ENDPOINT") or DEFAULT_LOCAL_ENDPOINT).strip()

    health = check_local_gpu_health(ep, timeout_s=min(timeout_s, 1.5))
    if not health.get("online"):
        return {
            "skippedGpuOffline": True,
            "reason": str(health.get("reason") or "offline"),
            "enrichedCount": 0,
            "sidecarPath": None,
            "pluginOverhead": True,
        }

    gidx_path = out_dir / "cues.gidx"
    graph_path = out_dir / "graph.json"
    if not gidx_path.is_file():
        if not graph_path.is_file():
            return {
                "skippedGpuOffline": False,
                "reason": "missing_graph_and_gidx",
                "enrichedCount": 0,
                "sidecarPath": None,
                "pluginOverhead": True,
            }
        graph_data = read_json_resilient(graph_path)
        if not graph_data:
            return {
                "skippedGpuOffline": False,
                "reason": "unreadable_graph",
                "enrichedCount": 0,
                "sidecarPath": None,
                "pluginOverhead": True,
            }
        st = graph_path.stat()
        build_and_write_cue_index(
            root,
            graph_data,
            out_dir=out_dir,
            graph_mtime_ns=st.st_mtime_ns,
            graph_size=st.st_size,
        )

    decoded = read_gidx(gidx_path)
    files = decoded["files"]
    if not files:
        return {
            "skippedGpuOffline": False,
            "reason": "empty_gidx",
            "enrichedCount": 0,
            "sidecarPath": None,
            "pluginOverhead": True,
        }

    # Rank hubs by total structural degree + blast radius
    hubs = sorted(
        files,
        key=lambda r: (
            -(int(r.get("inDegree", 0)) + int(r.get("outDegree", 0))),
            -int(r.get("affectedFilesEst", 0)),
            str(r.get("relPath", "")),
        ),
    )[: max(1, int(max_hubs))]

    sidecar_path = out_dir / "cues-sidecar.json"
    existing = load_sidecar_entries(sidecar_path)
    model_tag = str(health.get("modelTag") or "local-gpu")
    entries: dict[str, dict[str, Any]] = dict(existing)

    enriched = 0
    reused = 0
    for rec in hubs:
        rel = str(rec.get("relPath") or "")
        sig = str(rec.get("sigHash") or "")
        if not rel or not sig:
            continue
        prev = existing.get(rel)
        if prev and prev.get("sigHash") == sig and prev.get("summary"):
            reused += 1
            continue
        summary = _summarize_hub_locally(ep, model_tag, root, rec, timeout_s=max(timeout_s, 10.0))
        if summary:
            entries[rel] = {
                "sigHash": sig,
                "summary": summary,
                "modelTag": model_tag,
                "updatedAt": int(time.time()),
            }
            enriched += 1

    if enriched == 0 and (reused == 0 or decoded["header"].get("sidecarMerged")):
        return {
            "skippedGpuOffline": False,
            "modelTag": model_tag,
            "enrichedCount": 0,
            "reusedCount": reused,
            "totalEntries": len(entries),
            "recompiledGidx": False,
            "sidecarPath": str(sidecar_path) if sidecar_path.is_file() else None,
            "pluginOverhead": True,
        }

    ensure_git_exclude(root)
    payload = {
        "schemaVersion": 1,
        "modelTag": model_tag,
        "updatedAt": int(time.time()),
        "entries": entries,
    }
    write_text_atomic_stdlib(sidecar_path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    # Recompile cues.gidx so merged sidecar summaries take effect immediately
    recompiled = False
    if graph_path.is_file():
        graph_data = read_json_resilient(graph_path)
        if graph_data:
            st = graph_path.stat()
            prev_rev = int(decoded["header"].get("revision") or 0)
            build_and_write_cue_index(
                root,
                graph_data,
                out_dir=out_dir,
                revision=prev_rev,
                graph_mtime_ns=st.st_mtime_ns,
                graph_size=st.st_size,
            )
            recompiled = True

    return {
        "skippedGpuOffline": False,
        "modelTag": model_tag,
        "enrichedCount": enriched,
        "reusedCount": reused,
        "totalEntries": len(entries),
        "recompiledGidx": recompiled,
        "sidecarPath": str(sidecar_path),
        "pluginOverhead": True,
    }
