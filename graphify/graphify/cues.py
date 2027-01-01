"""Deterministic 1-line file summaries, associative cues, and atomic GCUE v1 binary compiler."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import struct
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# GCUE v1 Binary Format Constants (byte-for-byte parity with Rust oflo-core)
# ---------------------------------------------------------------------------
GCUE_MAGIC = b"GCUE"
GCUE_VERSION = 1
FLAG_SIDECAR_MERGED = 1 << 0

HEADER_FMT = "<4sHHQQQIIQQQ"
_HEADER_STRUCT = struct.Struct(HEADER_FMT)
HEADER_SIZE = _HEADER_STRUCT.size  # 64 bytes
FILE_DIR_FMT = "<QQII"
_FILE_DIR_STRUCT = struct.Struct(FILE_DIR_FMT)
FILE_DIR_SIZE = _FILE_DIR_STRUCT.size  # 24 bytes
TOKEN_DIR_FMT = "<QQHH"
_TOKEN_DIR_STRUCT = struct.Struct(TOKEN_DIR_FMT)
TOKEN_DIR_SIZE = _TOKEN_DIR_STRUCT.size  # 20 bytes
POSTING_FMT = "<IH"
_POSTING_STRUCT = struct.Struct(POSTING_FMT)
POSTING_SIZE = _POSTING_STRUCT.size  # 6 bytes
_U64_STRUCT = struct.Struct("<Q")
_COMPACT_JSON_ENCODE = json.JSONEncoder(ensure_ascii=False, separators=(",", ":")).encode

FNV_OFFSET_BASIS = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
MASK64 = 0xFFFFFFFFFFFFFFFF

MAX_SUMMARY_CHARS = 160
MAX_SYMBOLS_PER_FILE = 12
MAX_CUES_PER_FILE = 5
MAX_CUES_PER_REL = 2
MAX_POSTINGS_PER_TOKEN = 24
PPR_ALPHA = 0.35
MMR_LAMBDA = 0.72
VALID_CUE_RELS = frozenset({"caller", "callee", "importer", "test", "sibling", "concept"})

_NON_SYMBOL_FILE_TYPES = frozenset({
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

_CALL_RELATIONS = frozenset({"calls", "indirect_call"})
_IMPORT_RELATIONS = frozenset({"imports", "imports_from"})
_CONCEPT_RELATIONS = frozenset({"semantically_similar_to", "conceptually_related_to", "relates_to"})

_EDGE_REL_WEIGHT: dict[str, float] = {
    "calls": 1.00,
    "indirect_call": 0.90,
    "inherits": 0.90,
    "implements": 0.90,
    "imports": 0.85,
    "imports_from": 0.85,
    "references": 0.65,
    "defines": 0.60,
    "contains": 0.40,
    "method": 0.45,
    "semantically_similar_to": 0.55,
    "conceptually_related_to": 0.55,
    "relates_to": 0.50,
}

_LINE_RE = re.compile(r"^L?(\d+)")
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_TOKEN_SPLIT_RE = re.compile(r"[^A-Za-z0-9]+")
_WS_RE = re.compile(r"\s+")

_TEST_DIR_SEGS = frozenset({"test", "tests", "__tests__", "spec", "specs"})
_TEST_FILE_RE = re.compile(
    r"(?:^test_.*\.(?:py|js|mjs|cjs|ts|tsx|rb|php)$"
    r"|.*_test\.(?:py|go|rs|js|mjs|cjs|ts|tsx|c|cc|cpp)$"
    r"|.*\.(?:test|spec)\.[^.]+$"
    r"|.*tests?\.(?:cs|java|kt|scala|swift|cpp|cc)$)",
    re.IGNORECASE,
)

_BOILERPLATE_RE = re.compile(
    r"(?:copyright\s*(?:\(c\)|\u00a9|\d{4})|spdx-license-identifier|all rights reserved"
    r"|licensed under|apache license|mit license|bsd license|mozilla public license"
    r"|auto-?generated|do not edit|this file is generated|pylint:|flake8:|ruff:"
    r"|mypy:|type:\s*ignore|noqa|eslint-|ts-ignore|ts-nocheck|clang-format"
    r"|#!\s*\[|coding[:=]\s*[-\w.]+|frozen_string_literal)",
    re.IGNORECASE,
)

_STOP_TOKENS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "into", "onto",
    "get", "set", "run", "init", "new", "self", "cls", "def", "class",
    "return", "import", "async", "await", "true", "false", "none", "null",
    "void", "var", "let", "const", "pub", "fn", "func", "function", "struct",
    "enum", "impl", "trait", "mod", "module", "pkg", "package", "use",
    "data", "item", "items", "list", "dict", "map", "str", "int", "bool",
    "float", "bytes", "string", "object", "value", "values", "val", "key",
    "keys", "arg", "args", "kwargs", "param", "params", "opt", "opts",
    "res", "result", "results", "ret", "err", "error", "errors", "ctx",
    "cfg", "config", "conf", "util", "utils", "helper", "helpers", "common",
    "core", "base", "main", "index", "src", "lib", "app", "test", "tests",
    "spec", "specs", "mock", "mocks", "file", "files", "path", "paths",
    "dir", "name", "names", "line", "lines", "text", "json", "node", "nodes",
    "edge", "edges", "type", "types", "kind", "info", "meta", "out", "tmp",
})


# ---------------------------------------------------------------------------
# Path, Hash & Tokenization Primitives
# ---------------------------------------------------------------------------
def normalize_rel_path(path: str | Path) -> str:
    """Normalize a repository-relative path to POSIX form without leading './' or '/'."""
    if type(path) is str:
        if not path:
            return ""
        if (
            "\\" not in path
            and not path.startswith(("/", "./"))
            and not path[0].isspace()
            and not path[-1].isspace()
        ):
            return path
        norm = path.replace("\\", "/").strip()
    else:
        norm = str(path or "").replace("\\", "/").strip()
    while norm.startswith("./"):
        norm = norm[2:]
    norm = norm.lstrip("/")
    return norm


def fnv1a_64(text: str) -> int:
    """FNV-1a 64-bit hash over UTF-8 bytes (exact match with Rust oflo-core)."""
    h = FNV_OFFSET_BASIS
    prime = FNV_PRIME
    mask = MASK64
    for b in text.encode():
        h = ((h ^ b) * prime) & mask
    return h


def hash_rel_path(rel_path: str) -> int:
    """FNV-1a 64-bit hash of lowercase POSIX relative path."""
    if (
        type(rel_path) is str
        and rel_path
        and "\\" not in rel_path
        and not rel_path.startswith(("/", "./"))
        and not rel_path[0].isspace()
        and not rel_path[-1].isspace()
    ):
        return fnv1a_64(rel_path.lower())
    return fnv1a_64(normalize_rel_path(rel_path).lower())


def hash_token(token: str) -> int:
    """FNV-1a 64-bit hash of lowercase search token."""
    return fnv1a_64(token.strip().lower())


def _is_test_path(rel_path: str) -> bool:
    norm = normalize_rel_path(rel_path)
    if not norm:
        return False
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return False
    for seg in parts[:-1]:
        if seg.lower() in _TEST_DIR_SEGS:
            return True
    return bool(_TEST_FILE_RE.match(parts[-1]))


def _canonical_stem(rel_path: str) -> str:
    """Strip extension and test prefixes/suffixes so foo.py matches test_foo.py / foo_test.rs."""
    base = normalize_rel_path(rel_path).rsplit("/", 1)[-1].lower()
    if "." in base:
        base = base.rsplit(".", 1)[0]
    # Require a separator before test/spec so ordinary names like contest.py
    # and latest.py are not truncated to con/la and paired with unrelated files.
    for suffix in (".test", ".spec", "_test", "_spec", "-test", "-spec", "_tests", "-tests"):
        if base.endswith(suffix) and len(base) > len(suffix) + 1:
            base = base[: -len(suffix)]
            break
    for prefix in ("test_", "spec_", "test-", "spec-"):
        if base.startswith(prefix) and len(base) > len(prefix) + 1:
            base = base[len(prefix) :]
            break
    return base.strip("_-.")


def tokenize_identifier(text: str) -> list[str]:
    """Split camelCase / snake_case / path strings into lowercase non-stop tokens."""
    if not text:
        return []
    expanded = _CAMEL_SPLIT_RE.sub(" ", text)
    out: list[str] = []
    for raw in _TOKEN_SPLIT_RE.split(expanded):
        tok = raw.lower()
        if len(tok) < 3 or tok.isdigit() or tok in _STOP_TOKENS:
            continue
        out.append(tok)
    return out


def _parse_line_int(loc: object) -> int:
    if isinstance(loc, int):
        return max(0, loc)
    if not loc:
        return 0
    m = _LINE_RE.match(str(loc).strip())
    return int(m.group(1)) if m else 0


def _edge_src(edge: dict[str, Any]) -> str:
    raw = edge.get("_src")
    return str(edge.get("source") if raw in (None, "") else raw)


def _edge_tgt(edge: dict[str, Any]) -> str:
    raw = edge.get("_tgt")
    return str(edge.get("target") if raw in (None, "") else raw)


def _symbol_kind(node: dict[str, Any]) -> str:
    if node.get("_callable_class"):
        return "class"
    if node.get("_callable"):
        return "callable"
    ft = str(node.get("file_type") or "").strip().lower()
    if ft and ft != "code":
        return ft
    return "symbol"


def _is_file_module_node(node: dict[str, Any], rel_path: str, label: str, line: int) -> bool:
    if node.get("_callable") or node.get("_callable_class"):
        return False
    if line > 1:
        return False
    norm_lbl = label.replace("\\", "/").strip().lower()
    norm_src = rel_path.lower()
    base = norm_src.rsplit("/", 1)[-1]
    return norm_lbl == base or norm_lbl == norm_src or norm_src.endswith("/" + norm_lbl)


def clamp_summary(text: str, max_chars: int = MAX_SUMMARY_CHARS) -> str:
    """Force single-line whitespace-collapsed summary strictly <= max_chars."""
    clean = _WS_RE.sub(" ", str(text or "").replace("\r", " ").replace("\n", " ")).strip()
    if not clean:
        return ""
    if len(clean) <= max_chars:
        return clean
    cut = clean[: max_chars - 3]
    if " " in cut and cut.rfind(" ") >= max_chars // 2:
        cut = cut[: cut.rfind(" ")]
    return cut.rstrip(" ,;:-") + "..."


# ---------------------------------------------------------------------------
# Deterministic 1-Line File Summaries (<= 160 chars)
# ---------------------------------------------------------------------------
def _first_meaningful_sentence(raw_text: str, rel_path: str) -> str:
    """Extract first non-boilerplate sentence from extracted docstring/comment text."""
    lines: list[str] = []
    for raw_line in raw_text.splitlines():
        line = raw_line.strip().lstrip("/*#!>-=").rstrip("*").strip()
        if not line:
            if lines:
                break
            continue
        if len(line) <= 2 or set(line) <= {"-", "=", "*", "_", "#", "/"}:
            continue
        if _BOILERPLATE_RE.search(line):
            continue
        if line.startswith("@") or line.lower().startswith(("param ", "returns ", "return ", "raises ", "args:")):
            break
        lines.append(line)
        if len(" ".join(lines)) >= MAX_SUMMARY_CHARS + 40:
            break
    joined = _WS_RE.sub(" ", " ".join(lines)).strip()
    if not joined or len(joined) < 12:
        return ""
    # Drop pure path echoes like "graphify/cues.py"
    base = normalize_rel_path(rel_path).rsplit("/", 1)[-1].lower()
    if joined.lower().rstrip(".") in (normalize_rel_path(rel_path).lower(), base):
        return ""
    if _BOILERPLATE_RE.search(joined):
        return ""
    # Take first sentence if there is a clean period boundary after >= 20 chars
    m = re.search(r"^(.{20,}?\.)(?:\s|$)", joined)
    sentence = m.group(1) if m else joined
    sentence = sentence.strip().rstrip(":")
    return clamp_summary(sentence, MAX_SUMMARY_CHARS)


def _extract_doc_or_comment_from_head(head: str, rel_path: str) -> tuple[str, str]:
    """Parse leading module docstring or top comment from the top of a source file.

    Returns (summary, source_kind) where source_kind is 'docstring', 'comment', or ''.
    """
    if not head:
        return "", ""
    lines = head.splitlines()[:60]
    i = 0
    n = len(lines)

    # Skip shebang, BOM, blank lines, encoding cookies, crate attributes, and __future__ imports
    while i < n:
        s = lines[i].lstrip("\ufeff").strip()
        if not s:
            i += 1
            continue
        if s.startswith("#!"):
            i += 1
            continue
        if s.startswith("from __future__ import"):
            i += 1
            continue
        if s.startswith("#") and _BOILERPLATE_RE.search(s):
            i += 1
            continue
        if s.startswith("//") and not s.startswith("///") and not s.startswith("//!") and _BOILERPLATE_RE.search(s):
            i += 1
            continue
        break

    if i >= n:
        return "", ""

    first = lines[i].lstrip("\ufeff").strip()

    # 1. Python triple-quoted module docstring ("""...""" or '''...''')
    for q in ('"""', "'''"):
        if first.startswith(q) or first.startswith("r" + q) or first.startswith("u" + q):
            q_idx = first.find(q)
            rest = first[q_idx + 3 :]
            if q in rest:
                body = rest[: rest.find(q)]
                s = _first_meaningful_sentence(body, rel_path)
                if s:
                    return s, "docstring"
            else:
                buf = [rest]
                j = i + 1
                while j < n:
                    if q in lines[j]:
                        buf.append(lines[j][: lines[j].find(q)])
                        break
                    buf.append(lines[j])
                    j += 1
                s = _first_meaningful_sentence("\n".join(buf), rel_path)
                if s:
                    return s, "docstring"

    # 2. Rust inner/outer module doc comments (//! or ///)
    if first.startswith("//!") or first.startswith("///"):
        prefix = "//!" if first.startswith("//!") else "///"
        buf = []
        j = i
        while j < n and lines[j].strip().startswith(prefix):
            buf.append(lines[j].strip()[len(prefix) :].strip())
            j += 1
        s = _first_meaningful_sentence("\n".join(buf), rel_path)
        if s:
            return s, "docstring"

    # 3. C/JS/TS/Java/Go/Rust block comments (/** ... */ or /* ... */)
    if first.startswith("/**") or first.startswith("/*"):
        is_doc = first.startswith("/**")
        buf = []
        j = i
        while j < n:
            cur = lines[j]
            if j == i:
                cur = cur.lstrip("\ufeff").strip()[3 if is_doc else 2 :]
            if "*/" in cur:
                buf.append(cur[: cur.find("*/")])
                break
            buf.append(cur)
            j += 1
        s = _first_meaningful_sentence("\n".join(buf), rel_path)
        if s:
            return s, "docstring" if is_doc else "comment"

    # 4. Leading single-line comments (# or //)
    if first.startswith("#") or first.startswith("//"):
        marker = "#" if first.startswith("#") else "//"
        buf = []
        j = i
        while j < n:
            st = lines[j].strip()
            if not st.startswith(marker):
                break
            body = st[len(marker) :].strip()
            if _BOILERPLATE_RE.search(body):
                j += 1
                continue
            buf.append(body)
            j += 1
        s = _first_meaningful_sentence("\n".join(buf), rel_path)
        if s:
            return s, "comment"
        # Python files sometimes have leading # comment followed by """docstring"""
        if marker == "#" and j < n:
            while j < n and (not lines[j].strip() or lines[j].strip().startswith("from __future__ import")):
                j += 1
            if j < n:
                nxt = lines[j].strip()
                for q in ('"""', "'''"):
                    if nxt.startswith(q) or nxt.startswith("r" + q):
                        sub_head = "\n".join(lines[j:])
                        return _extract_doc_or_comment_from_head(sub_head, rel_path)

    return "", ""


def _build_ast_fallback_summary(
    rel_path: str,
    symbols: list[dict[str, Any]],
    dominant_rel: str,
    top_neighbors: list[str],
    community_id: int,
) -> str:
    """Deterministic AST fallback summary strictly <= 160 chars."""
    exported = [s["label"] for s in symbols if not str(s["label"]).lstrip(".").startswith("_")]
    picked_syms = exported[:3] if exported else [s["label"] for s in symbols[:3]]
    if picked_syms:
        head = f"Defines {', '.join(picked_syms)}"
    else:
        head = f"Module {rel_path.rsplit('/', 1)[-1]}"

    if top_neighbors:
        rel_phrase = dominant_rel or "links to"
        tail = f"{rel_phrase} {', '.join(top_neighbors[:2])}"
    elif community_id >= 0:
        tail = f"in community C{community_id}"
    else:
        tail = f"in {rel_path.rsplit('/', 1)[0] if '/' in rel_path else 'root'}"

    return clamp_summary(f"{head}; {tail}", MAX_SUMMARY_CHARS)


def extract_file_summary(
    repo_root: Path | None,
    rel_path: str,
    *,
    symbols: list[dict[str, Any]] | None = None,
    dominant_rel: str = "",
    top_neighbors: list[str] | None = None,
    community_id: int = -1,
    head_text: str | None = None,
) -> tuple[str, str]:
    """Extract deterministic 1-line summary (<= 160 chars) and summarySource."""
    if head_text is None and repo_root is not None:
        fpath = repo_root / rel_path
        try:
            with open(fpath, "rb") as fh:
                raw = fh.read(4096)
            head_text = raw.decode("utf-8", errors="replace")
        except OSError:
            head_text = ""

    if head_text:
        doc_summary, doc_src = _extract_doc_or_comment_from_head(head_text, rel_path)
        if doc_summary:
            return doc_summary, doc_src

    ast_summary = _build_ast_fallback_summary(
        rel_path,
        symbols or [],
        dominant_rel,
        top_neighbors or [],
        community_id,
    )
    return ast_summary, "ast"


# ---------------------------------------------------------------------------
# File Stats & Sidecar Reader
# ---------------------------------------------------------------------------
def _stat_and_head(repo_root: Path | None, rel_path: str) -> tuple[bool, int, int, str]:
    """Return (exists_on_disk, line_count, byte_size, head_4kb_text)."""
    if repo_root is None:
        return False, 0, 0, ""
    fpath = repo_root / rel_path
    try:
        st = fpath.stat()
    except OSError:
        return False, 0, 0, ""
    if not os.path.isfile(fpath):
        return False, 0, 0, ""
    byte_size = int(st.st_size)
    head_bytes = b""
    line_count = 0
    try:
        with open(fpath, "rb") as fh:
            first_chunk = fh.read(65536)
            head_bytes = first_chunk[:4096]
            line_count += first_chunk.count(b"\n")
            last_byte = first_chunk[-1:] if first_chunk else b""
            while True:
                chunk = fh.read(65536)
                if not chunk:
                    break
                line_count += chunk.count(b"\n")
                last_byte = chunk[-1:]
            if byte_size > 0 and last_byte != b"\n":
                line_count += 1
    except OSError:
        return True, 0, byte_size, ""
    return True, line_count, byte_size, head_bytes.decode("utf-8", errors="replace")


def load_sidecar_entries(sidecar_path: Path | None) -> dict[str, dict[str, Any]]:
    """Resiliently load graphify-out/cues-sidecar.json; silently ignore missing/corrupt files."""
    if sidecar_path is None or not sidecar_path.is_file():
        return {}
    try:
        raw = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    entries = raw.get("entries")
    if isinstance(entries, dict):
        source = entries
    else:
        source = raw
    cleaned: dict[str, dict[str, Any]] = {}
    for k, v in source.items():
        if isinstance(k, str) and isinstance(v, dict):
            cleaned[normalize_rel_path(k)] = v
    return cleaned


# ---------------------------------------------------------------------------
# Core Cue Ranker (Adamic-Adar + 2-hop PPR + Community + TF-IDF + Test + MMR)
# ---------------------------------------------------------------------------
def build_cue_records(
    graph_data: dict[str, Any],
    repo_root: str | Path | None = None,
    *,
    sidecar_path: str | Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, list[tuple[str, float]]], bool]:
    """Compute FileCueRecord dicts + token weights from graph_data.

    Returns (records, token_weights_by_rel_path, sidecar_merged).
    """
    root_path = Path(repo_root).resolve() if repo_root is not None else None
    nodes = graph_data.get("nodes") or []
    links = graph_data.get("links") or graph_data.get("edges") or []

    # 1. Index real code/symbol nodes and exclude rationale/prose noise nodes
    id_to_node: dict[str, dict[str, Any]] = {}
    id_to_file: dict[str, str] = {}
    file_nodes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    file_comms: dict[str, Counter[int]] = defaultdict(Counter)
    excluded_ids: set[str] = set()

    for node in nodes:
        nid = str(node.get("id") or "")
        if not nid:
            continue
        ft = str(node.get("file_type") or "").strip().lower()
        if ft in _NON_SYMBOL_FILE_TYPES:
            excluded_ids.add(nid)
            continue
        rel = normalize_rel_path(str(node.get("source_file") or ""))
        if not rel:
            excluded_ids.add(nid)
            continue
        id_to_node[nid] = node
        id_to_file[nid] = rel
        file_nodes[rel].append(node)
        cid = node.get("community")
        if isinstance(cid, int):
            file_comms[rel][cid] += 1

    # Check disk presence & read heads/stats once per file
    disk_stats: dict[str, tuple[bool, int, int, str]] = {}
    any_disk_file = False
    for rel in file_nodes:
        exists, lcnt, bsz, head = _stat_and_head(root_path, rel)
        disk_stats[rel] = (exists, lcnt, bsz, head)
        if exists:
            any_disk_file = True

    # If repo_root has real files on disk, keep cue targets strictly to real disk files
    valid_cue_files: set[str] = (
        {rel for rel, st in disk_stats.items() if st[0]}
        if any_disk_file
        else set(file_nodes.keys())
    )

    # 2. Parse directed edges honoring _src/_tgt and reverse_call, excluding rationale_for
    node_in: Counter[str] = Counter()
    node_out: Counter[str] = Counter()
    directed_edges: list[tuple[str, str, str, int]] = []  # (src_id, tgt_id, rel, line)

    for e in links:
        rel = str(e.get("relation") or "").strip().lower()
        if rel == "rationale_for":
            continue
        u = _edge_src(e)
        v = _edge_tgt(e)
        if not u or not v or u == v:
            continue
        if u in excluded_ids or v in excluded_ids:
            continue
        if u not in id_to_file or v not in id_to_file:
            continue
        line = _parse_line_int(e.get("source_location"))
        directed_edges.append((u, v, rel, line))
        node_out[u] += 1
        node_in[v] += 1

        # Honor reverse_call stamp from undirected graph canonicalization (#5944)
        rev_stamp = e.get("reverse_call")
        if rev_stamp and rel in _CALL_RELATIONS:
            rev_line = (
                _parse_line_int(rev_stamp.get("source_location"))
                if isinstance(rev_stamp, dict)
                else 0
            )
            directed_edges.append((v, u, rel, rev_line))
            node_out[v] += 1
            node_in[u] += 1

    # 3. Aggregate cross-file edges with Adamic-Adar inverse-degree dampening
    file_in_deg: Counter[str] = Counter()
    file_out_deg: Counter[str] = Counter()
    file_in_neighbors: dict[str, set[str]] = defaultdict(set)
    file_out_neighbors: dict[str, set[str]] = defaultdict(set)

    # pair_aa[a][b] = accumulated AA score for directed/undirected structural affinity
    pair_aa: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    # Track directional relation counts and best target anchor node per (file_a, file_b)
    pair_rel_votes: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    pair_best_anchor: dict[tuple[str, str], tuple[float, str, int]] = {}  # (aa_score, label, line)
    # File-level weighted transitions for 2-hop PPR (directed + reverse-call adjacency)
    ppr_adj_raw: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    def _record_anchor(fa: str, fb: str, target_nid: str, aa_w: float) -> None:
        node = id_to_node[target_nid]
        lbl = str(node.get("label") or fb.rsplit("/", 1)[-1]).strip()
        ln = _parse_line_int(node.get("source_location")) or 1
        if _is_file_module_node(node, fb, lbl, ln):
            # Prefer a real symbol anchor over module filename node
            eff_w = aa_w * 0.25
        else:
            eff_w = aa_w
        prev = pair_best_anchor.get((fa, fb))
        if prev is None or eff_w > prev[0]:
            pair_best_anchor[(fa, fb)] = (eff_w, lbl, ln)

    for u, v, rel, _line in directed_edges:
        fu = id_to_file[u]
        fv = id_to_file[v]
        if fu == fv:
            continue
        file_out_deg[fu] += 1
        file_in_deg[fv] += 1
        file_out_neighbors[fu].add(fv)
        file_in_neighbors[fv].add(fu)

        rel_w = _EDGE_REL_WEIGHT.get(rel, 0.50)
        deg_u = node_in[u] + node_out[u]
        deg_v = node_in[v] + node_out[v]
        # Adamic-Adar inverse-degree weight on the endpoint node (crushes god-nodes like deg=1646)
        aa_to_v = rel_w / math.log2(2.0 + deg_v)
        aa_to_u = rel_w / math.log2(2.0 + deg_u)

        pair_aa[fu][fv] += aa_to_v
        pair_aa[fv][fu] += aa_to_u * 0.90

        # Transition weights for 2-hop PPR (outgoing + dampened reverse-call/incoming)
        ppr_adj_raw[fu][fv] += aa_to_v
        rev_factor = 0.85 if rel in _CALL_RELATIONS else 0.55
        ppr_adj_raw[fv][fu] += aa_to_u * rev_factor

        # Classify directional relation votes from fu's perspective and fv's perspective
        if rel in _CALL_RELATIONS:
            pair_rel_votes[(fu, fv)]["callee"] += 1
            pair_rel_votes[(fv, fu)]["caller"] += 1
        elif rel in _IMPORT_RELATIONS:
            pair_rel_votes[(fu, fv)]["importer"] += 1
            pair_rel_votes[(fv, fu)]["importer"] += 1
        elif rel in _CONCEPT_RELATIONS:
            pair_rel_votes[(fu, fv)]["concept"] += 1
            pair_rel_votes[(fv, fu)]["concept"] += 1
        else:
            pair_rel_votes[(fu, fv)]["sibling"] += 1
            pair_rel_votes[(fv, fu)]["sibling"] += 1

        _record_anchor(fu, fv, v, aa_to_v)
        _record_anchor(fv, fu, u, aa_to_u)

    # 4. Normalize 2-hop PPR transition matrix (cap fanout to top 64 per file for O(F) speed)
    ppr_trans: dict[str, list[tuple[str, float]]] = {}
    for fa, nbrs in ppr_adj_raw.items():
        top_nbrs = sorted(nbrs.items(), key=lambda kv: (-kv[1], kv[0]))[:64]
        total = sum(w for _, w in top_nbrs)
        if total > 0.0:
            ppr_trans[fa] = [(fb, w / total) for fb, w in top_nbrs]

    # 5. Communities and community-size dampening (1 / log2(2 + |comm|))
    file_comm: dict[str, int] = {}
    comm_files: dict[int, list[str]] = defaultdict(list)
    for rel in file_nodes:
        if file_comms[rel]:
            cid = file_comms[rel].most_common(1)[0][0]
            file_comm[rel] = cid
            if rel in valid_cue_files:
                comm_files[cid].append(rel)
        else:
            file_comm[rel] = -1

    # 6. Precompute per-file symbol lists (top <= 12) and test-pairing index
    file_top_symbols: dict[str, list[dict[str, Any]]] = {}
    stem_to_files: dict[str, list[str]] = defaultdict(list)
    dir_to_files: dict[str, list[str]] = defaultdict(list)

    for rel, fnodes in file_nodes.items():
        syms: list[dict[str, Any]] = []
        seen_sym: set[tuple[str, int]] = set()
        for node in fnodes:
            nid = str(node.get("id") or "")
            lbl = str(node.get("label") or "").strip()
            ln = _parse_line_int(node.get("source_location"))
            if not lbl or _is_file_module_node(node, rel, lbl, ln):
                continue
            key = (lbl, ln)
            if key in seen_sym:
                continue
            seen_sym.add(key)
            deg = int(node_in[nid] + node_out[nid])
            syms.append({
                "label": lbl,
                "line": ln if ln > 0 else 1,
                "kind": _symbol_kind(node),
                "degree": deg,
            })
        syms.sort(key=lambda s: (-s["degree"], s["line"], s["label"]))
        file_top_symbols[rel] = syms[:MAX_SYMBOLS_PER_FILE]

        if rel in valid_cue_files:
            stem = _canonical_stem(rel)
            if len(stem) >= 2:
                stem_to_files[stem].append(rel)
            parent_dir = rel.rsplit("/", 1)[0] if "/" in rel else ""
            dir_to_files[parent_dir].append(rel)

    # 7. Identifier TF-IDF vectors + inverted index (reused for GCUE TokenDir!)
    n_files = max(1, len(file_nodes))
    file_tf: dict[str, Counter[str]] = {}
    df: Counter[str] = Counter()

    for rel in file_nodes:
        toks: Counter[str] = Counter()
        for t in tokenize_identifier(rel):
            toks[t] += 2  # path/filename tokens carry stronger identity weight
        for sym in file_top_symbols[rel]:
            for t in tokenize_identifier(sym["label"]):
                toks[t] += 1
        file_tf[rel] = toks
        for t in toks:
            df[t] += 1

    idf: dict[str, float] = {
        tok: math.log((1.0 + n_files) / (1.0 + cnt)) + 1.0
        for tok, cnt in df.items()
    }

    file_tfidf: dict[str, dict[str, float]] = {}
    file_norm: dict[str, float] = {}
    token_inverted: dict[str, list[tuple[str, float]]] = defaultdict(list)

    for rel, tf_map in file_tf.items():
        vec: dict[str, float] = {}
        sq = 0.0
        for tok, cnt in tf_map.items():
            w = (1.0 + math.log(cnt)) * idf[tok]
            vec[tok] = w
            sq += w * w
        norm = math.sqrt(sq) if sq > 0.0 else 1.0
        # Store unit-normalized weights for fast dot-product cosine similarity
        unit_vec = {tok: w / norm for tok, w in vec.items()}
        file_tfidf[rel] = unit_vec
        file_norm[rel] = norm
        for tok, uw in unit_vec.items():
            token_inverted[tok].append((rel, uw))

    # Keep top postings per token (for fast candidate generation & TokenDir)
    max_df_for_candidates = max(40, int(n_files * 0.12))
    token_top_files: dict[str, list[tuple[str, float]]] = {}
    for tok, plist in token_inverted.items():
        plist.sort(key=lambda kv: (-kv[1], kv[0]))
        token_top_files[tok] = plist[:MAX_POSTINGS_PER_TOKEN]

    def _tfidf_cosine(fa: str, fb: str) -> float:
        va = file_tfidf.get(fa)
        vb = file_tfidf.get(fb)
        if not va or not vb:
            return 0.0
        if len(va) > len(vb):
            va, vb = vb, va
        dot = 0.0
        for tok, wa in va.items():
            wb = vb.get(tok)
            if wb is not None:
                dot += wa * wb
        return dot

    # 8. Sidecar load (opt-in local-GPU enriched hub summaries)
    sidecar_map = load_sidecar_entries(Path(sidecar_path) if sidecar_path else None)
    sidecar_merged = False

    # 9. Compute FileCueRecord for every indexed file
    records: list[dict[str, Any]] = []
    beta = 1.0 - PPR_ALPHA

    for rel in sorted(file_nodes.keys()):
        exists, lcnt, bsz, head_text = disk_stats[rel]
        syms = file_top_symbols[rel]
        cid = file_comm[rel]
        in_d = int(file_in_deg[rel])
        out_d = int(file_out_deg[rel])
        is_test_a = _is_test_path(rel)
        stem_a = _canonical_stem(rel)
        dir_a = rel.rsplit("/", 1)[0] if "/" in rel else ""

        # Compute 2-hop truncated PPR from rel (alpha = 0.35)
        ppr_scores: dict[str, float] = defaultdict(float)
        hop1 = ppr_trans.get(rel, ())
        for v_file, p1_prob in hop1:
            if v_file == rel:
                continue
            m1 = beta * p1_prob
            ppr_scores[v_file] += m1
            for w_file, p2_prob in ppr_trans.get(v_file, ()):
                if w_file == rel:
                    continue
                ppr_scores[w_file] += m1 * beta * p2_prob

        # Estimate blast radius (1-hop + 2-hop incoming affected files)
        affected_set: set[str] = set(file_in_neighbors.get(rel, ()))
        for caller_f in list(affected_set)[:48]:
            affected_set.update(file_in_neighbors.get(caller_f, ()))
        affected_set.discard(rel)
        affected_est = len(affected_set)

        # Gather bounded candidate pool (direct edges + 2-hop PPR + test stem + same dir + top TF-IDF)
        candidates: set[str] = set()
        candidates.update(pair_aa.get(rel, {}).keys())
        candidates.update(ppr_scores.keys())
        if len(stem_a) >= 2:
            candidates.update(stem_to_files.get(stem_a, ()))
        candidates.update(dir_to_files.get(dir_a, ())[:24])
        if cid >= 0 and len(comm_files[cid]) <= 40:
            candidates.update(comm_files[cid][:24])
        # Top TF-IDF co-occurring files via rare/distinctive tokens
        top_file_toks = sorted(file_tfidf[rel].items(), key=lambda kv: -kv[1])[:8]
        for tok, _ in top_file_toks:
            if df[tok] <= max_df_for_candidates:
                for cand_f, _ in token_top_files.get(tok, ())[:10]:
                    candidates.add(cand_f)
        candidates.discard(rel)
        candidates &= valid_cue_files

        # Score each candidate across all 5 signals
        scored_cands: list[dict[str, Any]] = []
        comm_size = len(comm_files[cid]) if cid >= 0 else 0
        comm_damp = (1.0 / math.log2(2.0 + comm_size)) if comm_size > 0 else 0.0

        for cand in candidates:
            # Signal 1: Adamic-Adar inverse-degree typed edge affinity (log-compressed)
            raw_aa = pair_aa.get(rel, {}).get(cand, 0.0)
            aa_score = math.log1p(raw_aa) if raw_aa > 0.0 else 0.0

            # Signal 2: 2-hop truncated PPR score
            ppr_score = ppr_scores.get(cand, 0.0)

            # Signal 3: Community-size dampening
            same_comm = cid >= 0 and file_comm.get(cand, -2) == cid
            comm_score = comm_damp if same_comm else 0.0

            # Signal 4: Identifier TF-IDF cosine similarity
            tfidf_score = _tfidf_cosine(rel, cand)

            # Signal 5: Test-pairing boost
            is_test_b = _is_test_path(cand)
            stem_b = _canonical_stem(cand)
            test_boost = 0.0
            is_test_pair = is_test_a != is_test_b
            if is_test_pair:
                if stem_a and stem_a == stem_b:
                    test_boost = 0.38
                elif (stem_a and stem_b and (stem_a in stem_b or stem_b in stem_a)) and (
                    raw_aa > 0.0 or tfidf_score >= 0.15
                ):
                    test_boost = 0.24
                elif raw_aa > 0.0 and pair_rel_votes.get((rel, cand), {}).get("caller", 0) > 0:
                    test_boost = 0.18

            # Adamic-Adar file-level hub dampening (crushes top-1% god-node files in both AA and PPR)
            cand_file_deg = file_in_deg[cand] + file_out_deg[cand]
            hub_damp = 1.0 / math.log2(2.0 + cand_file_deg)
            if cand_file_deg >= 40:
                hub_damp *= 1.0 / math.log2(2.0 + (cand_file_deg - 38))

            total_score = (
                (0.55 * aa_score + 0.32 * ppr_score) * hub_damp
                + 0.10 * tfidf_score
                + 0.06 * comm_score
                + test_boost
            )
            if total_score <= 0.005:
                continue

            # Determine ordered truthful cue relations (strictly in caller|callee|importer|test|sibling|concept)
            votes = pair_rel_votes.get((rel, cand))
            rel_candidates: list[str] = []
            if is_test_pair and (test_boost > 0.0 or is_test_b):
                rel_candidates.append("test")
            if votes:
                if votes.get("caller", 0) > 0 and votes.get("caller", 0) >= votes.get("callee", 0):
                    rel_candidates.append("caller")
                    if votes.get("callee", 0) > 0:
                        rel_candidates.append("callee")
                elif votes.get("callee", 0) > 0:
                    rel_candidates.append("callee")
                    if votes.get("caller", 0) > 0:
                        rel_candidates.append("caller")
                if votes.get("importer", 0) > 0:
                    rel_candidates.append("importer")
            if same_comm or (dir_a and dir_a == (cand.rsplit("/", 1)[0] if "/" in cand else "")):
                rel_candidates.append("sibling")
            if raw_aa > 0.0 and not rel_candidates:
                rel_candidates.append("sibling")
            rel_candidates.append("concept")
            # Deduplicate preserving priority
            ordered_rels: list[str] = []
            for rc in rel_candidates:
                if rc not in ordered_rels:
                    ordered_rels.append(rc)
            cue_rel = ordered_rels[0]

            # Anchor label + line inside target file
            anchor = pair_best_anchor.get((rel, cand))
            if anchor is not None:
                _, anchor_lbl, anchor_line = anchor
            elif file_top_symbols.get(cand):
                top_s = file_top_symbols[cand][0]
                anchor_lbl = top_s["label"]
                anchor_line = top_s["line"]
            else:
                anchor_lbl = cand.rsplit("/", 1)[-1]
                anchor_line = 1

            cand_lines = disk_stats[cand][1]
            if cand_lines > 0 and anchor_line > cand_lines:
                anchor_line = max(1, cand_lines)
            if anchor_line < 1:
                anchor_line = 1

            scored_cands.append({
                "label": anchor_lbl,
                "file": cand,
                "line": int(anchor_line),
                "rel": cue_rel,
                "alt_rels": ordered_rels,
                "raw_score": total_score,
            })

        # Normalize scores to [0, 1] and apply MMR diversity selection (lambda = 0.72, max 2 per rel)
        selected_cues: list[dict[str, Any]] = []
        if scored_cands:
            max_raw = max(c["raw_score"] for c in scored_cands) or 1.0
            for c in scored_cands:
                c["norm_score"] = c["raw_score"] / max_raw

            # Pre-filter to top 40 by normalized relevance for fast MMR
            pool = sorted(
                scored_cands,
                key=lambda c: (-c["norm_score"], c["file"], c["line"], c["label"]),
            )[:40]

            rel_counts: Counter[str] = Counter()
            remaining = list(pool)

            while remaining and len(selected_cues) < MAX_CUES_PER_FILE:
                best_idx = -1
                best_rel = ""
                best_mmr = -1e9
                best_tie: tuple[str, int, str] = ("", 0, "")

                for idx, cand in enumerate(remaining):
                    eff_rel = next((r for r in cand["alt_rels"] if rel_counts[r] < MAX_CUES_PER_REL), "")
                    if not eff_rel:
                        continue
                    if not selected_cues:
                        mmr_val = cand["norm_score"]
                    else:
                        cand_dir = cand["file"].rsplit("/", 1)[0] if "/" in cand["file"] else ""
                        max_sim = 0.0
                        for picked in selected_cues:
                            p_dir = picked["file"].rsplit("/", 1)[0] if "/" in picked["file"] else ""
                            sim = (
                                0.60 * _tfidf_cosine(cand["file"], picked["file"])
                                + (0.25 if cand_dir and cand_dir == p_dir else 0.0)
                                + (0.15 if eff_rel == picked["rel"] else 0.0)
                            )
                            if sim > max_sim:
                                max_sim = sim
                        mmr_val = MMR_LAMBDA * cand["norm_score"] - (1.0 - MMR_LAMBDA) * max_sim

                    tie = (cand["file"], cand["line"], cand["label"])
                    if mmr_val > best_mmr + 1e-12 or (abs(mmr_val - best_mmr) <= 1e-12 and tie < best_tie):
                        best_mmr = mmr_val
                        best_idx = idx
                        best_rel = eff_rel
                        best_tie = tie

                if best_idx < 0:
                    break
                chosen = remaining.pop(best_idx)
                rel_counts[best_rel] += 1
                selected_cues.append({
                    "label": chosen["label"],
                    "file": chosen["file"],
                    "line": chosen["line"],
                    "rel": best_rel,
                    "score": round(float(chosen["norm_score"]), 4),
                })

        # Dominant relation + top 2 neighbor basenames for AST summary fallback
        rel_tally: Counter[str] = Counter()
        for c in selected_cues:
            rel_tally[c["rel"]] += 1
        dom_rel_key = rel_tally.most_common(1)[0][0] if rel_tally else ""
        dom_rel_verb = {
            "caller": "called by",
            "callee": "calls",
            "importer": "imports",
            "test": "tested by",
            "sibling": "pairs with",
            "concept": "relates to",
        }.get(dom_rel_key, "connects to")
        top_neighbor_names = [c["file"].rsplit("/", 1)[-1] for c in selected_cues[:2]]

        summary, summary_source = extract_file_summary(
            root_path,
            rel,
            symbols=syms,
            dominant_rel=dom_rel_verb,
            top_neighbors=top_neighbor_names,
            community_id=cid,
            head_text=head_text,
        )

        # Deterministic sigHash covering file path, symbols, edges, and summary input
        sig_hasher = hashlib.sha256()
        sig_hasher.update(rel.encode("utf-8"))
        sig_hasher.update(b"\0")
        for s in syms:
            sig_hasher.update(f"{s['label']}|{s['kind']}\n".encode("utf-8"))
        for c in selected_cues:
            sig_hasher.update(f"{c['rel']}:{c['file']}\n".encode("utf-8"))
        sig_hasher.update(summary.encode("utf-8"))
        sig_hash = sig_hasher.hexdigest()[:16]

        # Merge opt-in sidecar summary ONLY when sigHash matches exactly
        sc_entry = sidecar_map.get(rel)
        if sc_entry is not None and sc_entry.get("sigHash") == sig_hash:
            sc_sum = clamp_summary(str(sc_entry.get("summary") or ""), MAX_SUMMARY_CHARS)
            if sc_sum:
                summary = sc_sum
                summary_source = "llm_sidecar"
                sidecar_merged = True

        # Estimate raw tokens
        if not exists and lcnt == 0:
            max_sym_line = max((s["line"] for s in syms), default=0)
            lcnt = max_sym_line
        raw_tokens = max(1, (bsz + 3) // 4) if bsz > 0 else max(1, lcnt * 8)

        records.append({
            "relPath": rel,
            "sigHash": sig_hash,
            "lines": int(lcnt),
            "bytes": int(bsz),
            "rawTokens": int(raw_tokens),
            "communityId": int(cid),
            "inDegree": in_d,
            "outDegree": out_d,
            "affectedFilesEst": int(affected_est),
            "summary": summary,
            "summarySource": summary_source,
            "symbols": syms,
            "cues": selected_cues,
        })

    return records, token_top_files, sidecar_merged


# ---------------------------------------------------------------------------
# GCUE v1 Binary Compiler & Atomic Writer
# ---------------------------------------------------------------------------
def compile_gidx_bytes(
    records: list[dict[str, Any]],
    token_postings: dict[str, list[tuple[str, float]]],
    *,
    revision: int = 0,
    graph_mtime_ns: int = 0,
    graph_size: int = 0,
    sidecar_merged: bool = False,
) -> bytes:
    """Serialize FileCueRecords and TokenDir posting lists into GCUE v1 binary format."""
    _fnv1a = fnv1a_64
    _norm = normalize_rel_path
    _json_encode = _COMPACT_JSON_ENCODE

    # Sort FileDir ascending by (path_hash, relPath) so binary search + collision scan works cleanly
    indexed_records: list[tuple[int, str, dict[str, Any]]] = []
    for rec in records:
        rel = rec["relPath"]
        rel_low = rel.lower()
        if (
            type(rel) is str
            and rel
            and "\\" not in rel
            and not rel.startswith(("/", "./"))
            and not rel[0].isspace()
            and not rel[-1].isspace()
        ):
            phash = _fnv1a(rel_low)
        else:
            phash = _fnv1a(_norm(rel).lower())
        indexed_records.append((phash, rel_low, rec))
    indexed_records.sort(key=lambda item: (item[0], item[1]))

    file_count = len(indexed_records)
    rel_to_fidx: dict[str, int] = {}
    encoded_records: list[tuple[int, int, bytes]] = []  # (path_hash, file_idx, json_bytes)
    total_record_bytes = 0

    for fidx, (phash, _rel_low, rec) in enumerate(indexed_records):
        rel_to_fidx[rec["relPath"]] = fidx
        payload_bytes = _json_encode(rec).encode()
        total_record_bytes += len(payload_bytes)
        encoded_records.append((phash, fidx, payload_bytes))

    # Build deduplicated token postings keyed by token_hash (sorted asc by token_hash)
    token_hash_cache: dict[str, int] = {}
    hash_to_postings: dict[int, dict[int, int]] = {}

    for tok, plist in token_postings.items():
        key = tok.strip().lower()
        thash = token_hash_cache.get(key)
        if thash is None:
            thash = _fnv1a(key)
            token_hash_cache[key] = thash
        bucket = hash_to_postings.get(thash)
        if bucket is None:
            bucket = {}
            hash_to_postings[thash] = bucket
        for rel, weight in plist:
            fidx = rel_to_fidx.get(rel)
            if fidx is None:
                continue
            w_u16 = int(round(weight * 10000.0))
            if w_u16 < 1:
                w_u16 = 1
            elif w_u16 > 65535:
                w_u16 = 65535
            prev_w = bucket.get(fidx, 0)
            if w_u16 > prev_w:
                bucket[fidx] = w_u16

    # Also index exact lowercase symbol labels and file basenames so lookups like `def` / `cues` hit O(log T)
    for fidx, (_phash, rel_low, rec) in enumerate(indexed_records):
        base = rel_low.rsplit("/", 1)[-1]
        stem = base.rsplit(".", 1)[0] if "." in base else base
        for exact_tok, exact_w in ((base, 60000), (stem, 50000)):
            if exact_tok:
                key = exact_tok.strip()
                th = token_hash_cache.get(key)
                if th is None:
                    th = _fnv1a(key)
                    token_hash_cache[key] = th
                bucket = hash_to_postings.get(th)
                if bucket is None:
                    hash_to_postings[th] = {fidx: exact_w}
                elif exact_w > bucket.get(fidx, 0):
                    bucket[fidx] = exact_w
        syms = rec.get("symbols")
        if syms:
            for sym in syms:
                lbl = str(sym.get("label") or "").strip().rstrip("()").lstrip(".").lower()
                if len(lbl) >= 2:
                    key = lbl.strip()
                    th = token_hash_cache.get(key)
                    if th is None:
                        th = _fnv1a(key)
                        token_hash_cache[key] = th
                    sym_w = 30000 + int(sym.get("degree") or 0) * 50
                    if sym_w > 65000:
                        sym_w = 65000
                    bucket = hash_to_postings.get(th)
                    if bucket is None:
                        hash_to_postings[th] = {fidx: sym_w}
                    elif sym_w > bucket.get(fidx, 0):
                        bucket[fidx] = sym_w

    sorted_tokens: list[tuple[int, list[tuple[int, int]]]] = []
    total_postings = 0
    for thash in sorted(hash_to_postings):
        bucket = hash_to_postings[thash]
        blen = len(bucket)
        if blen == 0:
            continue
        if blen == 1:
            pairs = list(bucket.items())
        else:
            pairs = sorted(
                bucket.items(),
                key=lambda kv: (-kv[1], kv[0]),
            )
            if blen > MAX_POSTINGS_PER_TOKEN:
                pairs = pairs[:MAX_POSTINGS_PER_TOKEN]
        sorted_tokens.append((thash, pairs))
        total_postings += len(pairs)

    token_count = len(sorted_tokens)
    file_dir_offset = HEADER_SIZE
    token_dir_offset = file_dir_offset + file_count * FILE_DIR_SIZE
    payload_offset = token_dir_offset + token_count * TOKEN_DIR_SIZE
    total_size = payload_offset + total_record_bytes + total_postings * POSTING_SIZE

    buf = bytearray(total_size)

    flags = FLAG_SIDECAR_MERGED if sidecar_merged else 0
    _HEADER_STRUCT.pack_into(
        buf,
        0,
        GCUE_MAGIC,
        GCUE_VERSION,
        flags,
        max(0, int(revision)),
        max(0, int(graph_mtime_ns)),
        max(0, int(graph_size)),
        file_count,
        token_count,
        file_dir_offset,
        token_dir_offset,
        payload_offset,
    )

    # Lay out payload: FileCueRecord JSONs first, then packed PostingLists
    pack_file_dir = _FILE_DIR_STRUCT.pack_into
    fdir_pos = file_dir_offset
    cursor = payload_offset
    for phash, fidx, blob in encoded_records:
        blen = len(blob)
        pack_file_dir(buf, fdir_pos, phash, cursor, blen, fidx)
        fdir_pos += FILE_DIR_SIZE
        end = cursor + blen
        buf[cursor:end] = blob
        cursor = end

    pack_token_dir = _TOKEN_DIR_STRUCT.pack_into
    pack_posting = _POSTING_STRUCT.pack_into
    tdir_pos = token_dir_offset
    for thash, pairs in sorted_tokens:
        pack_token_dir(buf, tdir_pos, thash, cursor, len(pairs), 0)
        tdir_pos += TOKEN_DIR_SIZE
        for fidx, weight in pairs:
            pack_posting(buf, cursor, fidx, weight)
            cursor += POSTING_SIZE

    return bytes(buf)


def write_gidx_atomic(path: str | Path, data: bytes) -> Path:
    """Atomically write binary bytes to path using temp-file + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}"
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        last_err: OSError | None = None
        for attempt in range(8):
            try:
                os.replace(tmp_path, target)
                last_err = None
                break
            except PermissionError as exc:
                last_err = exc
                time.sleep(0.015 * (attempt + 1))
        if last_err is not None:
            raise last_err
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return target


def build_and_write_cue_index(
    repo_root: str | Path,
    graph_data: dict[str, Any],
    *,
    out_dir: str | Path | None = None,
    revision: int = 0,
    graph_mtime_ns: int = 0,
    graph_size: int = 0,
) -> dict[str, Any]:
    """Compile cues and write graphify-out/cues.gidx atomically."""
    root = Path(repo_root).resolve()
    target_dir = Path(out_dir) if out_dir is not None else (root / "graphify-out")
    target_dir.mkdir(parents=True, exist_ok=True)

    sidecar_path = target_dir / "cues-sidecar.json"
    t0 = time.perf_counter()
    records, token_postings, sidecar_merged = build_cue_records(
        graph_data,
        root,
        sidecar_path=sidecar_path,
    )
    raw_bytes = compile_gidx_bytes(
        records,
        token_postings,
        revision=revision,
        graph_mtime_ns=graph_mtime_ns,
        graph_size=graph_size,
        sidecar_merged=sidecar_merged,
    )
    gidx_path = write_gidx_atomic(target_dir / "cues.gidx", raw_bytes)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "path": str(gidx_path),
        "bytes": len(raw_bytes),
        "fileCount": len(records),
        "sidecarMerged": sidecar_merged,
        "elapsedMs": round(elapsed_ms, 2),
    }


# ---------------------------------------------------------------------------
# Pure-Python GCUE v1 Reader & O(log N) Seek+Read Lookups
# ---------------------------------------------------------------------------
def _unpack_header(raw_header: bytes) -> dict[str, Any]:
    if len(raw_header) < HEADER_SIZE:
        raise ValueError(f"cues.gidx truncated header ({len(raw_header)} < {HEADER_SIZE})")
    (
        magic,
        version,
        flags,
        revision,
        graph_mtime_ns,
        graph_size,
        file_count,
        token_count,
        file_dir_offset,
        token_dir_offset,
        payload_offset,
    ) = _HEADER_STRUCT.unpack_from(raw_header, 0)
    if magic != GCUE_MAGIC:
        raise ValueError(f"invalid GCUE magic: {magic!r}")
    if version != GCUE_VERSION:
        raise ValueError(f"unsupported GCUE version: {version}")
    return {
        "magic": magic.decode("ascii"),
        "version": version,
        "flags": flags,
        "sidecarMerged": bool(flags & FLAG_SIDECAR_MERGED),
        "revision": revision,
        "graphMtimeNs": graph_mtime_ns,
        "graphSize": graph_size,
        "fileCount": file_count,
        "tokenCount": token_count,
        "fileDirOffset": file_dir_offset,
        "tokenDirOffset": token_dir_offset,
        "payloadOffset": payload_offset,
    }


def _is_gidx_header_valid(
    gidx_path: str | Path,
    sidecar_path: str | Path | None = None,
    graph_size: int = 0,
    graph_mtime_ns: int = 0,
) -> bool:
    """Validate 64-byte GCUE v1 header, offset bounds, and optional graph/sidecar freshness."""
    p = Path(gidx_path)
    try:
        st_gidx = p.stat()
    except OSError:
        return False
    if st_gidx.st_size < HEADER_SIZE:
        return False

    if sidecar_path is not None:
        sp = Path(sidecar_path)
        try:
            st_sc = sp.stat()
            if st_sc.st_mtime_ns > st_gidx.st_mtime_ns:
                return False
        except FileNotFoundError:
            pass
        except OSError:
            return False

    try:
        with open(p, "rb") as fh:
            raw_header = fh.read(HEADER_SIZE)
        hdr = _unpack_header(raw_header)
    except (OSError, ValueError):
        return False

    expected_tdir = HEADER_SIZE + hdr["fileCount"] * FILE_DIR_SIZE
    expected_payload = expected_tdir + hdr["tokenCount"] * TOKEN_DIR_SIZE
    if (
        hdr["fileDirOffset"] != HEADER_SIZE
        or hdr["tokenDirOffset"] != expected_tdir
        or hdr["payloadOffset"] != expected_payload
        or expected_payload > st_gidx.st_size
    ):
        return False

    if graph_size > 0 and hdr["graphSize"] != graph_size:
        return False
    if graph_mtime_ns > 0 and hdr["graphMtimeNs"] != graph_mtime_ns:
        return False
    return True


def read_gidx(path: str | Path) -> dict[str, Any]:
    """Read and decode an entire GCUE v1 cues.gidx file for tests and inspection."""
    p = Path(path)
    data = p.read_bytes()
    hdr = _unpack_header(data)

    files: list[dict[str, Any]] = []
    fdir_off = hdr["fileDirOffset"]
    unpack_fdir = _FILE_DIR_STRUCT.unpack_from
    for i in range(hdr["fileCount"]):
        entry_off = fdir_off + i * FILE_DIR_SIZE
        _phash, rec_off, rec_len, _fidx = unpack_fdir(data, entry_off)
        rec = json.loads(data[rec_off : rec_off + rec_len].decode("utf-8"))
        files.append(rec)

    tokens: dict[int, list[tuple[int, int]]] = {}
    tdir_off = hdr["tokenDirOffset"]
    unpack_tdir = _TOKEN_DIR_STRUCT.unpack_from
    unpack_post = _POSTING_STRUCT.unpack_from
    for i in range(hdr["tokenCount"]):
        entry_off = tdir_off + i * TOKEN_DIR_SIZE
        thash, post_off, post_cnt, _res = unpack_tdir(data, entry_off)
        postings: list[tuple[int, int]] = []
        for j in range(post_cnt):
            poff = post_off + j * POSTING_SIZE
            fidx, w = unpack_post(data, poff)
            postings.append((fidx, w))
        tokens[thash] = postings

    return {"header": hdr, "files": files, "tokens": tokens}


def _read_record_by_idx(fh: Any, hdr: dict[str, Any], fidx: int) -> dict[str, Any] | None:
    if fidx < 0 or fidx >= hdr["fileCount"]:
        return None
    fh.seek(hdr["fileDirOffset"] + fidx * FILE_DIR_SIZE)
    raw_entry = fh.read(FILE_DIR_SIZE)
    if len(raw_entry) < FILE_DIR_SIZE:
        return None
    _phash, rec_off, rec_len, _idx = _FILE_DIR_STRUCT.unpack_from(raw_entry, 0)
    fh.seek(rec_off)
    blob = fh.read(rec_len)
    if len(blob) < rec_len:
        return None
    return json.loads(blob.decode("utf-8"))


def lookup_file_gidx(path: str | Path, rel_path: str) -> dict[str, Any] | None:
    """O(log N) seek+read binary search for rel_path in cues.gidx (handles hash collisions)."""
    p = Path(path)
    if not p.is_file():
        return None
    norm_low = normalize_rel_path(rel_path).lower()
    if not norm_low:
        return None
    target_hash = fnv1a_64(norm_low)

    try:
        with open(p, "rb") as fh:
            hdr = _unpack_header(fh.read(HEADER_SIZE))
            n = hdr["fileCount"]
            if n == 0:
                return None
            fdir_off = hdr["fileDirOffset"]
            unpack_u64 = _U64_STRUCT.unpack_from
            unpack_fdir = _FILE_DIR_STRUCT.unpack_from

            # Lower-bound binary search for target_hash
            lo, hi = 0, n
            while lo < hi:
                mid = (lo + hi) // 2
                fh.seek(fdir_off + mid * FILE_DIR_SIZE)
                entry = fh.read(FILE_DIR_SIZE)
                if len(entry) < FILE_DIR_SIZE:
                    return None
                phash = unpack_u64(entry, 0)[0]
                if phash < target_hash:
                    lo = mid + 1
                else:
                    hi = mid

            # Linear scan across any equal-hash collision run
            idx = lo
            while idx < n:
                fh.seek(fdir_off + idx * FILE_DIR_SIZE)
                entry = fh.read(FILE_DIR_SIZE)
                if len(entry) < FILE_DIR_SIZE:
                    break
                phash, rec_off, rec_len, _fidx = unpack_fdir(entry, 0)
                if phash != target_hash:
                    break
                fh.seek(rec_off)
                blob = fh.read(rec_len)
                if len(blob) == rec_len:
                    rec = json.loads(blob.decode("utf-8"))
                    if normalize_rel_path(rec.get("relPath", "")).lower() == norm_low:
                        return rec
                idx += 1
    except Exception:
        return None
    return None


def search_token_gidx(path: str | Path, token: str, *, limit: int = 12) -> list[tuple[dict[str, Any], int]]:
    """O(log T) seek+read token lookup returning [(FileCueRecord, weight), ...]."""
    p = Path(path)
    if not p.is_file():
        return []
    tok_low = token.strip().lower()
    if not tok_low:
        return []
    target_hash = fnv1a_64(tok_low)

    try:
        with open(p, "rb") as fh:
            hdr = _unpack_header(fh.read(HEADER_SIZE))
            t_count = hdr["tokenCount"]
            if t_count == 0:
                return []
            tdir_off = hdr["tokenDirOffset"]
            unpack_u64 = _U64_STRUCT.unpack_from

            lo, hi = 0, t_count
            while lo < hi:
                mid = (lo + hi) // 2
                fh.seek(tdir_off + mid * TOKEN_DIR_SIZE)
                entry = fh.read(TOKEN_DIR_SIZE)
                if len(entry) < TOKEN_DIR_SIZE:
                    return []
                thash = unpack_u64(entry, 0)[0]
                if thash < target_hash:
                    lo = mid + 1
                else:
                    hi = mid

            if lo >= t_count:
                return []
            fh.seek(tdir_off + lo * TOKEN_DIR_SIZE)
            entry = fh.read(TOKEN_DIR_SIZE)
            if len(entry) < TOKEN_DIR_SIZE:
                return []
            thash, post_off, post_cnt, _res = _TOKEN_DIR_STRUCT.unpack_from(entry, 0)
            if thash != target_hash or post_cnt == 0:
                return []

            fh.seek(post_off)
            raw_post = fh.read(post_cnt * POSTING_SIZE)
            results: list[tuple[dict[str, Any], int]] = []
            unpack_post = _POSTING_STRUCT.unpack_from
            for j in range(min(post_cnt, limit)):
                poff = j * POSTING_SIZE
                if poff + POSTING_SIZE > len(raw_post):
                    break
                fidx, weight = unpack_post(raw_post, poff)
                rec = _read_record_by_idx(fh, hdr, fidx)
                if rec is not None:
                    results.append((rec, weight))
            return results
    except Exception:
        return []


def find_file_gidx(path: str | Path, target: str) -> dict[str, Any] | None:
    """Resolve exact relPath, basename, stem, or symbol token from cues.gidx."""
    rec = lookup_file_gidx(path, target)
    if rec is not None:
        return rec
    base = normalize_rel_path(target).rsplit("/", 1)[-1]
    hits = search_token_gidx(path, base, limit=8)
    if hits:
        norm_target = normalize_rel_path(target).lower()
        for cand, _w in hits:
            rp = normalize_rel_path(cand.get("relPath", "")).lower()
            if rp == norm_target or rp.endswith("/" + norm_target):
                return cand
        return hits[0][0]
    for tok in tokenize_identifier(target):
        hits = search_token_gidx(path, tok, limit=4)
        if hits:
            return hits[0][0]
    return None
