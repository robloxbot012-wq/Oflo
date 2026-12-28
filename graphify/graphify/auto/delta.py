from __future__ import annotations

import hashlib
import re
import time
from collections import defaultdict
from typing import Any

from graphify.auto import SCHEMA_VERSION
from graphify.auto.seed import is_noise_source_path, is_non_symbol_node, parse_line_number
from graphify.auto.models import estimate_tokens

_MAX_FILES_PER_REV = 30
_MAX_SYMS_PER_REV = 25
_MAX_EDGES_PER_REV = 20
_SYM_TAG_WITH_LINE_RE = re.compile(r"^(.*):\d+ (.*)$")


def _symbol_kind(node: dict[str, Any]) -> str:
    if node.get("_callable_class"):
        return "class"
    if node.get("_callable"):
        return "callable"
    return str(node.get("file_type") or "symbol")


def build_symbol_index(graph_data: dict[str, Any], *, revision: int = 0) -> dict[str, Any]:
    """Extract compact per-file symbol index with community-independent sig_hash."""
    nodes = graph_data.get("nodes") or []
    links = graph_data.get("links") or graph_data.get("edges") or []

    id_to_label: dict[str, str] = {}
    non_symbol_ids: set[str] = set()
    for node in nodes:
        nid = str(node.get("id") or "")
        if nid:
            id_to_label[nid] = str(node.get("label") or nid)
            if is_non_symbol_node(node):
                non_symbol_ids.add(nid)

    outgoing: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for link in links:
        src = str(link.get("source") or "")
        tgt = str(link.get("target") or "")
        rel = str(link.get("relation") or "")
        if rel == "rationale_for" or src in non_symbol_ids or tgt in non_symbol_ids:
            continue
        if src and tgt:
            outgoing[src].append((rel, id_to_label.get(tgt, tgt)))

    files: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for node in nodes:
        nid = str(node.get("id") or "")
        src_file = str(node.get("source_file") or "").replace("\\", "/").strip()
        label = str(node.get("label") or "").strip()
        if not nid or not src_file or not label:
            continue
        if is_non_symbol_node(node) or is_noise_source_path(src_file):
            continue
        line = parse_line_number(node.get("source_location"))
        kind = _symbol_kind(node)
        outs = sorted(set(outgoing.get(nid, ())))
        sig_payload = "\n".join(f"{r}:{t}" for r, t in outs)
        sig_hash = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:12]
        files[src_file][nid] = {
            "label": label,
            "line": line,
            "kind": kind,
            "sig_hash": sig_hash,
            "outs": [f"{r}:{t}" for r, t in outs[:12]],
        }

    # Deterministic structural hash ignoring community ids and line-only whitespace shifts
    hasher = hashlib.sha256()
    for src_file in sorted(files.keys()):
        hasher.update(src_file.encode("utf-8"))
        hasher.update(b"\0")
        syms = files[src_file]
        for nid in sorted(syms.keys()):
            entry = syms[nid]
            row = f"{nid}|{entry['label']}|{entry['kind']}|{entry['sig_hash']}\n"
            hasher.update(row.encode("utf-8"))

    return {
        "schema_version": SCHEMA_VERSION,
        "revision": revision,
        "structural_hash": f"sha256:{hasher.hexdigest()}",
        "files": dict(files),
    }


def _sym_tag(file_path: str, entry: dict[str, Any]) -> str:
    label = str(entry.get("label") or "")
    line = int(entry.get("line") or 0)
    return f"{file_path}:{line} {label}" if line else f"{file_path} {label}"


def compute_structural_delta(
    prev_index: dict[str, Any] | None,
    next_index: dict[str, Any],
    *,
    rev: int,
    reason: str,
) -> dict[str, Any] | None:
    """Compute structural symbol and edge delta between two symbol indices.

    Returns None if structural_hash is identical (whitespace/comment/community-only rebuild).
    """
    prev_files: dict[str, dict[str, dict[str, Any]]] = (prev_index or {}).get("files") or {}
    next_files: dict[str, dict[str, dict[str, Any]]] = next_index.get("files") or {}

    if prev_index and prev_index.get("structural_hash") == next_index.get("structural_hash"):
        return None

    prev_file_set = set(prev_files.keys())
    next_file_set = set(next_files.keys())
    added_files = sorted(next_file_set - prev_file_set)
    removed_files = sorted(prev_file_set - next_file_set)

    added_symbols: list[str] = []
    removed_symbols: list[str] = []
    modified_symbols: list[str] = []
    changed_edges: list[str] = []
    changed_files_set: set[str] = set(added_files) | set(removed_files)

    for fp in added_files:
        for nid in sorted(next_files[fp].keys()):
            added_symbols.append(_sym_tag(fp, next_files[fp][nid]))

    for fp in removed_files:
        for nid in sorted(prev_files[fp].keys()):
            removed_symbols.append(_sym_tag(fp, prev_files[fp][nid]))

    for fp in sorted(prev_file_set & next_file_set):
        old_syms = prev_files[fp]
        new_syms = next_files[fp]
        if old_syms == new_syms:
            continue
        file_changed = False
        old_ids = set(old_syms.keys())
        new_ids = set(new_syms.keys())

        for nid in sorted(new_ids - old_ids):
            added_symbols.append(_sym_tag(fp, new_syms[nid]))
            file_changed = True
        for nid in sorted(old_ids - new_ids):
            removed_symbols.append(_sym_tag(fp, old_syms[nid]))
            file_changed = True
        for nid in sorted(old_ids & new_ids):
            o = old_syms[nid]
            n = new_syms[nid]
            if o.get("label") != n.get("label") or o.get("kind") != n.get("kind") or o.get("sig_hash") != n.get("sig_hash"):
                modified_symbols.append(_sym_tag(fp, n))
                file_changed = True
                old_outs = set(o.get("outs") or ())
                new_outs = set(n.get("outs") or ())
                lbl = n.get("label") or nid
                for e in sorted(new_outs - old_outs):
                    rel, _, tgt = e.partition(":")
                    changed_edges.append(f"+{lbl} -> {tgt} ({rel})")
                for e in sorted(old_outs - new_outs):
                    rel, _, tgt = e.partition(":")
                    changed_edges.append(f"-{lbl} -> {tgt} ({rel})")
        if file_changed:
            changed_files_set.add(fp)

    if not changed_files_set and not added_symbols and not removed_symbols and not modified_symbols:
        return None

    return {
        "rev": rev,
        "ts": time.time(),
        "reason": reason,
        "changed_files": sorted(changed_files_set)[:_MAX_FILES_PER_REV],
        "added_files": added_files[:_MAX_FILES_PER_REV],
        "removed_files": removed_files[:_MAX_FILES_PER_REV],
        "added_symbols": added_symbols[:_MAX_SYMS_PER_REV],
        "removed_symbols": removed_symbols[:_MAX_SYMS_PER_REV],
        "modified_symbols": modified_symbols[:_MAX_SYMS_PER_REV],
        "changed_edges_summary": changed_edges[:_MAX_EDGES_PER_REV],
        "overflow_files": max(0, len(changed_files_set) - _MAX_FILES_PER_REV),
        "overflow_symbols": (
            max(0, len(added_symbols) - _MAX_SYMS_PER_REV)
            + max(0, len(removed_symbols) - _MAX_SYMS_PER_REV)
            + max(0, len(modified_symbols) - _MAX_SYMS_PER_REV)
        ),
    }


def _symbol_key(tag: str) -> tuple[str, str]:
    m = _SYM_TAG_WITH_LINE_RE.match(tag)
    if m:
        return (m.group(1), m.group(2))
    file_part, sep, name = tag.rpartition(" ")
    if not sep:
        return (tag, "")
    return (file_part, name)


def _iter_str_items(raw: Any) -> list[str]:
    if not isinstance(raw, (list, tuple)):
        return []
    return [item for item in raw if isinstance(item, str) and item]


def fold_revisions(
    revisions: list[dict[str, Any]],
    from_rev: int,
    to_rev: int,
    *,
    epoch_mismatch: bool = False,
    stats: dict[str, Any] | None = None,
    budget: int = 300,
) -> str:
    """Fold revisions (from_rev, to_rev] into a compact <=300-token delta string."""
    if not epoch_mismatch and from_rev >= to_rev:
        return ""

    valid_revs: list[tuple[int, dict[str, Any]]] = []
    if isinstance(revisions, (list, tuple)):
        for r in revisions:
            if not isinstance(r, dict):
                continue
            raw_rev = r.get("rev")
            if isinstance(raw_rev, bool) or raw_rev is None:
                continue
            try:
                rev_num = int(raw_rev)
            except (ValueError, TypeError):
                continue
            valid_revs.append((rev_num, r))

    min_rev = min((rev_num for rev_num, _ in valid_revs), default=to_rev + 1)
    if epoch_mismatch or not valid_revs or (from_rev + 1) < min_rev:
        st = stats if isinstance(stats, dict) else {}
        files_n = st.get("code_files", "?")
        nodes_n = st.get("nodes", "?")
        edges_n = st.get("edges", "?")
        text = (
            f"[Auto-Graphify Resync r{from_rev}->r{to_rev}] Graph rebuilt or advanced past delta window "
            f"({files_n} files, {nodes_n} nodes, {edges_n} edges). "
            "Use `graphify outline FILE`, `graphify def NAME`, or `graphify callers NAME` for current locations."
        )
        return _clamp_tokens(text, budget)

    slice_revs = [r for rev_num, r in valid_revs if from_rev < rev_num <= to_rev]
    if not slice_revs:
        return ""

    changed_files: list[str] = []
    seen_files: set[str] = set()
    added_map: dict[tuple[str, str], str] = {}
    removed_map: dict[tuple[str, str], str] = {}
    modified_map: dict[tuple[str, str], str] = {}
    edge_changes: list[str] = []
    seen_edges: set[str] = set()
    extra_overflow = 0

    for entry in slice_revs:
        raw_ov = entry.get("overflow_symbols")
        if not isinstance(raw_ov, bool) and raw_ov is not None:
            try:
                extra_overflow += max(0, int(raw_ov))
            except (ValueError, TypeError):
                pass
        for fp in _iter_str_items(entry.get("changed_files")):
            if fp not in seen_files:
                seen_files.add(fp)
                changed_files.append(fp)
        for tag in _iter_str_items(entry.get("added_symbols")):
            k = _symbol_key(tag)
            if k in removed_map:
                del removed_map[k]
                modified_map[k] = tag
            else:
                added_map[k] = tag
        for tag in _iter_str_items(entry.get("modified_symbols")):
            k = _symbol_key(tag)
            if k in added_map:
                added_map[k] = tag
            else:
                modified_map[k] = tag
        for tag in _iter_str_items(entry.get("removed_symbols")):
            k = _symbol_key(tag)
            if k in added_map:
                # Added then removed across folded revisions -> cancel out completely
                del added_map[k]
                modified_map.pop(k, None)
            else:
                modified_map.pop(k, None)
                removed_map[k] = tag
        for edge in _iter_str_items(entry.get("changed_edges_summary")):
            if edge not in seen_edges:
                seen_edges.add(edge)
                edge_changes.append(edge)

    added_list = list(added_map.values())
    removed_list = list(removed_map.values())
    modified_list = list(modified_map.values())

    if not changed_files and not added_list and not removed_list and not modified_list:
        return ""

    lines: list[str] = [f"[Auto-Graphify Delta r{from_rev}->r{to_rev}]"]

    def _append_group(label: str, items: list[str]) -> int:
        if not items:
            return 0
        kept: list[str] = []
        dropped = 0
        for idx, item in enumerate(items):
            trial_items = kept + [item]
            suffix = f" (+{len(items) - idx - 1} more)" if idx + 1 < len(items) else ""
            trial_line = f"{label}: {', '.join(trial_items)}{suffix}"
            if estimate_tokens("\n".join(lines + [trial_line])) <= budget - 8:
                kept.append(item)
            else:
                dropped = len(items) - len(kept)
                break
        if kept:
            tail = f" (+{dropped} more)" if dropped else ""
            lines.append(f"{label}: {', '.join(kept)}{tail}")
            return dropped
        return len(items)

    dropped_total = extra_overflow
    dropped_total += _append_group("Files", changed_files)
    dropped_total += _append_group("+Symbols", added_list)
    dropped_total += _append_group("-Symbols", removed_list)
    dropped_total += _append_group("~Symbols", modified_list)
    dropped_total += _append_group("Edges", edge_changes)

    if dropped_total > 0:
        footer = f"(+{dropped_total} more changes; run `graphify outline FILE`)"
        if estimate_tokens("\n".join(lines + [footer])) <= budget:
            lines.append(footer)

    return _clamp_tokens("\n".join(lines), budget)


def _clamp_tokens(text: str, budget: int) -> str:
    if estimate_tokens(text) <= budget:
        return text
    lines = text.splitlines()
    while len(lines) > 1 and estimate_tokens("\n".join(lines)) > budget:
        lines.pop()
    result = "\n".join(lines)
    if estimate_tokens(result) <= budget:
        return result
    return result[: max(60, budget * 3)].rstrip()


def render_file_outline(symbol_index: dict[str, Any] | None, rel_path: str, *, max_symbols: int = 18) -> str:
    if not symbol_index:
        return ""
    files = symbol_index.get("files") or {}
    norm = rel_path.replace("\\", "/").lstrip("./")
    syms = files.get(norm)
    if not syms:
        lower = norm.lower()
        for k, v in files.items():
            if k.lower() == lower:
                syms = v
                break
    if not syms:
        return ""
    ordered = sorted(
        syms.values(),
        key=lambda e: (int(e.get("line") or 0), str(e.get("label") or "")),
    )
    base_low = norm.rsplit("/", 1)[-1].lower()
    non_file = [
        e for e in ordered
        if not (
            int(e.get("line") or 0) <= 1
            and str(e.get("label") or "").strip().lower() == base_low
            and str(e.get("kind") or "") not in ("callable", "class")
        )
    ]
    if non_file:
        ordered = non_file
    shown = ordered[:max_symbols]
    parts = [
        f"{e['label']}:{e['line']}" if int(e.get("line") or 0) > 0 else str(e["label"])
        for e in shown
    ]
    extra = len(ordered) - len(shown)
    suffix = f", +{extra} more" if extra > 0 else ""
    return ", ".join(parts) + suffix


def lookup_symbol_locations(
    symbol_index: dict[str, Any] | None,
    query: str,
    *,
    max_hits: int = 10,
) -> list[str]:
    if not symbol_index or not query:
        return []
    q = query.strip().lower()
    if len(q) < 2:
        return []
    files = symbol_index.get("files") or {}
    exact: list[str] = []
    partial: list[str] = []
    for fp in sorted(files.keys()):
        for entry in files[fp].values():
            lbl = str(entry.get("label") or "")
            lbl_low = lbl.lower()
            lbl_base = lbl_low[:-2] if lbl_low.endswith("()") else lbl_low
            line = int(entry.get("line") or 0)
            loc = f"{fp}:{line} ({lbl})" if line else f"{fp} ({lbl})"
            if lbl_low == q or lbl_base == q:
                exact.append(loc)
            elif q in lbl_low:
                partial.append(loc)
    return (exact + partial)[:max_hits]
