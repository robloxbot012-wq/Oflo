from __future__ import annotations

import re
import shutil
from collections import Counter, defaultdict
from typing import Any

from graphify.auto.models import estimate_tokens

_LINE_RE = re.compile(r"^L(\d+)")

NON_SYMBOL_FILE_TYPES = frozenset({
    "rationale",
    "document",
    "concept",
    "paper",
    "section",
    "doc",
    "image",
    "video",
    "url",
})

_NOISE_DIR_SEGMENTS = frozenset({
    "test",
    "tests",
    "__tests__",
    "spec",
    "specs",
    "fixture",
    "fixtures",
    "__fixtures__",
    "mock",
    "mocks",
    "__mocks__",
    "testdata",
    "test_data",
    "worked",
    "benchmark",
    "benchmarks",
    "docs",
    "doc",
    ".github",
})

_NOISE_EXTENSIONS = frozenset({
    ".md",
    ".mdx",
    ".qmd",
    ".rst",
    ".txt",
    ".adoc",
    ".json",
    ".jsonc",
    ".yaml",
    ".yml",
    ".toml",
    ".lock",
    ".ini",
    ".cfg",
    ".csv",
    ".tsv",
    ".svg",
})

_NOISE_BASENAMES = frozenset({
    "changelog",
    "readme",
    "license",
    "contributing",
    "code_of_conduct",
    "security",
    "releasing",
    "support",
    "notice",
    "conftest.py",
    "manifest.json",
    "package.json",
    "package-lock.json",
    "tsconfig.json",
    "pyproject.toml",
    "cargo.toml",
    "cargo.lock",
})

_TEST_FILE_RE = re.compile(
    r"(?:^test_.*\.(?:py|js|mjs|cjs|ts|tsx)$"
    r"|.*_test\.(?:py|go|rs|js|mjs|cjs|ts|tsx)$"
    r"|.*\.(?:test|spec)\.[^.]+$"
    r"|.*tests?\.(?:cs|java|kt|scala|swift|cpp|cc)$)",
    re.IGNORECASE,
)


def parse_line_number(source_location: str | None) -> int:
    if not source_location:
        return 0
    m = _LINE_RE.match(str(source_location).strip())
    return int(m.group(1)) if m else 0


def graphify_cli_prefix() -> str:
    if shutil.which("graphify"):
        return "graphify"
    return "python -m graphify"


def is_non_symbol_node(node: dict[str, Any]) -> bool:
    ft = str(node.get("file_type") or "").strip().lower()
    return ft in NON_SYMBOL_FILE_TYPES


def is_noise_source_path(source_file: str | None) -> bool:
    norm = str(source_file or "").replace("\\", "/").strip().lstrip("./")
    if not norm:
        return True
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return True
    for seg in parts[:-1]:
        if seg.lower() in _NOISE_DIR_SEGMENTS:
            return True
    base = parts[-1]
    base_low = base.lower()
    stem_low = base_low.rsplit(".", 1)[0] if "." in base_low else base_low
    if base_low in _NOISE_BASENAMES or stem_low in _NOISE_BASENAMES:
        return True
    if "." in base_low:
        ext = "." + base_low.rsplit(".", 1)[1]
        if ext in _NOISE_EXTENSIONS:
            return True
    if _TEST_FILE_RE.match(base):
        return True
    return False


def _is_file_module_node(node: dict[str, Any], src_file: str, label: str, line: int) -> bool:
    if node.get("_callable") or node.get("_callable_class"):
        return False
    if line > 1:
        return False
    norm_lbl = label.replace("\\", "/").strip().lower()
    norm_src = src_file.replace("\\", "/").strip().lower()
    base = norm_src.rsplit("/", 1)[-1]
    return norm_lbl == base or norm_lbl == norm_src or norm_src.endswith("/" + norm_lbl)


MIN_NET_TOKEN_REPO_FILES = 8


def compute_dynamic_seed_budget(prod_files: int) -> int:
    """Scale startup seed budget dynamically by production code file count.

    NetTokenGate: tiny repos (< 8 code files) suppress startup seed injection (0 tokens).
    """
    n = max(0, int(prod_files))
    if n < MIN_NET_TOKEN_REPO_FILES:
        return 0
    return min(700, 150 + 6 * n)


def _is_meaningful_symbol(node: dict[str, Any]) -> bool:
    if is_non_symbol_node(node):
        return False
    src = str(node.get("source_file") or "").replace("\\", "/").strip()
    label = str(node.get("label") or "").strip()
    if not src or not label or is_noise_source_path(src):
        return False
    if node.get("_callable") or node.get("_callable_class"):
        return True
    if parse_line_number(node.get("source_location")) > 0:
        return True
    return False


def render_seed(
    graph_data: dict[str, Any],
    *,
    repo_name: str,
    revision: int,
    code_files: int,
    commit_sha: str = "",
    token_budget: int | None = None,
    hard_cap: int = 700,
    cli_prefix: str | None = None,
) -> tuple[str, int]:
    """Render a deterministic compact structural map scaled by production file count."""
    nodes = graph_data.get("nodes") or []
    links = graph_data.get("links") or graph_data.get("edges") or []
    prefix = cli_prefix or graphify_cli_prefix()

    id_to_node: dict[str, dict[str, Any]] = {}
    prod_node_ids: set[str] = set()
    prod_files_set: set[str] = set()
    degree: Counter[str] = Counter()
    comm_nodes: dict[int, list[dict[str, Any]]] = defaultdict(list)
    comm_names: dict[int, Counter[str]] = defaultdict(Counter)
    file_symbols: dict[str, list[tuple[int, str, int]]] = defaultdict(list)

    for node in nodes:
        nid = str(node.get("id") or "")
        if not nid:
            continue
        id_to_node[nid] = node
        if is_non_symbol_node(node):
            continue
        src_file = str(node.get("source_file") or "").replace("\\", "/").strip()
        if not src_file or is_noise_source_path(src_file):
            continue
        prod_node_ids.add(nid)
        prod_files_set.add(src_file)
        cid = node.get("community")
        if isinstance(cid, int):
            comm_nodes[cid].append(node)
            cname = str(node.get("community_name") or "").strip()
            if cname and not cname.startswith("Community ") and not is_noise_source_path(cname):
                comm_names[cid][cname] += 1

    prod_edges_count = 0
    for link in links:
        rel = str(link.get("relation") or "").strip().lower()
        if rel == "rationale_for":
            continue
        src = str(link.get("source") or "")
        tgt = str(link.get("target") or "")
        if src in prod_node_ids and tgt in prod_node_ids:
            prod_edges_count += 1
            degree[src] += 1
            degree[tgt] += 1
        elif src in prod_node_ids and tgt:
            degree[src] += 1
        elif tgt in prod_node_ids and src:
            degree[tgt] += 1

    for nid in prod_node_ids:
        node = id_to_node[nid]
        if not _is_meaningful_symbol(node):
            continue
        src_file = str(node.get("source_file") or "").replace("\\", "/").strip()
        label = str(node.get("label") or "").strip()
        line = parse_line_number(node.get("source_location"))
        if _is_file_module_node(node, src_file, label, line):
            continue
        file_symbols[src_file].append((degree.get(nid, 0), label, line))

    prod_files = len(prod_files_set) if prod_files_set else max(0, int(code_files))
    if prod_files < MIN_NET_TOKEN_REPO_FILES:
        return "", 0
    dynamic_budget = compute_dynamic_seed_budget(prod_files)
    effective_cap = min(hard_cap, dynamic_budget) if hard_cap > 0 else dynamic_budget
    target = min(dynamic_budget, effective_cap)
    if token_budget is not None:
        target = min(target, token_budget)

    commit_tag = f" | commit={commit_sha[:7]}" if commit_sha else ""
    header_lines = [
        f"[Auto-Graphify Map | repo={repo_name} | rev={revision} | files={prod_files} nodes={len(prod_node_ids)} edges={prod_edges_count}{commit_tag}]",
        "Graph-First Policy: Consult this map and terse CLI before Read/Grep/Find. Only read_file targeted line ranges.",
        f"Commands: `{prefix} def|callers|callees NAME` | `{prefix} outline|importers FILE` | `{prefix} query \"Q\"`",
    ]

    # Top communities ranked by production code node count
    comm_lines: list[str] = []
    ranked_comms = sorted(comm_nodes.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    for cid, cnodes in ranked_comms[:10]:
        files_counter = Counter(
            str(n.get("source_file") or "").replace("\\", "/").strip()
            for n in cnodes
            if n.get("source_file")
        )
        if comm_names[cid]:
            cname = comm_names[cid].most_common(1)[0][0]
        else:
            cname = files_counter.most_common(1)[0][0] if files_counter else f"C{cid}"
        top_files = [f for f, _ in files_counter.most_common(3)]
        file_str = ", ".join(top_files) if top_files else "n/a"
        comm_lines.append(f"- C{cid} {cname} ({len(cnodes)}n): {file_str}")

    # Top god nodes (meaningful production symbols ranked by degree)
    god_lines: list[str] = []
    ranked_gods = sorted(
        (
            (
                degree.get(nid, 0),
                str(id_to_node[nid].get("label") or "").strip(),
                str(id_to_node[nid].get("source_file") or "").replace("\\", "/").strip(),
                parse_line_number(id_to_node[nid].get("source_location")),
            )
            for nid in prod_node_ids
            if _is_meaningful_symbol(id_to_node[nid])
            and not _is_file_module_node(
                id_to_node[nid],
                str(id_to_node[nid].get("source_file") or "").replace("\\", "/").strip(),
                str(id_to_node[nid].get("label") or "").strip(),
                parse_line_number(id_to_node[nid].get("source_location")),
            )
        ),
        key=lambda row: (-row[0], row[2], row[3], row[1]),
    )
    seen_gods: set[tuple[str, str, int]] = set()
    for deg, label, src_file, line in ranked_gods:
        key = (label, src_file, line)
        if key in seen_gods:
            continue
        seen_gods.add(key)
        loc = f"{src_file}:{line}" if line else src_file
        god_lines.append(f"- {label} ({loc}, deg={deg})")
        if len(god_lines) >= 12:
            break

    # Top file hotspots by production symbol count
    hotspot_lines: list[str] = []
    ranked_files = sorted(file_symbols.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    for src_file, syms in ranked_files[:12]:
        top_syms = sorted(syms, key=lambda r: (-r[0], r[2], r[1]))[:4]
        sym_preview = ", ".join(f"{lbl}:{ln}" if ln else lbl for _, lbl, ln in top_syms)
        hotspot_lines.append(f"- {src_file} ({len(syms)}): {sym_preview}")

    out_lines: list[str] = list(header_lines)
    header_tok = estimate_tokens("\n".join(header_lines))
    avail = max(0, target - header_tok)

    def _try_append_section(title: str, items: list[str], section_ceiling: int) -> None:
        if not items:
            return
        cap = min(target, section_ceiling)
        cand_title = out_lines + ["", title]
        if estimate_tokens("\n".join(cand_title + [items[0]])) > target:
            return
        out_lines.append("")
        out_lines.append(title)
        for idx, item in enumerate(items):
            candidate = "\n".join(out_lines + [item])
            tok_est = estimate_tokens(candidate)
            if tok_est > target:
                break
            if idx > 0 and tok_est > cap:
                break
            out_lines.append(item)

    _try_append_section("Communities:", comm_lines, header_tok + int(avail * 0.40))
    _try_append_section("God Nodes:", god_lines, header_tok + int(avail * 0.72))
    _try_append_section("File Hotspots:", hotspot_lines, target)

    text = "\n".join(out_lines)
    tokens = estimate_tokens(text)
    while tokens > effective_cap and len(out_lines) > len(header_lines):
        out_lines.pop()
        text = "\n".join(out_lines)
        tokens = estimate_tokens(text)
    if tokens > effective_cap:
        max_chars = max(120, effective_cap * 3)
        text = text[:max_chars].rstrip()
        tokens = estimate_tokens(text)
    return text, tokens
