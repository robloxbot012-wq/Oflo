#!/usr/bin/env python3
"""Deterministic probe suite loader, identity hashing, and zero-floor sandboxed grader.

Single source of truth shared by aa_intelligence_eval.py and eval_and_promote.py.
Removes all unearned partial-credit floors (0.15/0.10/0.5/0.2), executes untrusted
python_exec responses inside an isolated child process (python -I -S -B) with AST
safety checks, stripped environment, output cap, and process-tree timeout termination.

Stdlib-only.
"""
from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

GRADER_VERSION = 3
MAX_SUBPROCESS_OUTPUT_BYTES = 64 * 1024
DEFAULT_PYTHON_TIMEOUT_SEC = 3

VALID_CATEGORIES = ("coding", "knowledge_work", "science", "general")
VALID_SUB_BENCHMARKS = {
    "coding": ("frontier_code", "terminal_bench"),
    "knowledge_work": ("briefcase", "automation_doc"),
    "science": ("stem_science", "hard_math"),
    "general": ("omniscience", "hard_reasoning"),
}
ALLOWED_IMPORTS = frozenset({
    "math", "re", "json", "collections", "itertools", "functools",
    "heapq", "bisect", "typing", "dataclasses", "datetime", "decimal",
    "fractions", "statistics", "string", "copy", "operator", "enum",
    "os",  # isolated stripped-env child only (getpid/environ isolation checks)
})
BLOCKED_OS_ATTRS = frozenset({
    "system", "popen", "execv", "execl", "execle", "execlp", "execve", "execvp",
    "spawnl", "spawnle", "spawnlp", "spawnv", "spawnve", "spawnvp",
    "remove", "unlink", "rmdir", "removedirs", "rename", "replace",
    "kill", "killpg", "abort", "fork", "startfile", "chmod", "chown",
})
BLOCKED_CALL_NAMES = frozenset({
    "open", "eval", "exec", "compile", "__import__", "input", "breakpoint",
    "getattr", "setattr", "delattr", "globals", "locals", "vars", "hasattr",
    "memoryview",
})
BLOCKED_NAME_REFS = frozenset({
    "builtins", "__builtins__", "__import__", "__loader__", "__spec__",
    "__file__", "__cached__", "__package__",
})
ALLOWED_DUNDER_ATTRS = frozenset({
    "__init__", "__str__", "__repr__", "__len__", "__iter__", "__next__",
    "__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__", "__hash__",
    "__add__", "__sub__", "__mul__", "__truediv__", "__floordiv__", "__mod__",
    "__pow__", "__neg__", "__abs__", "__bool__", "__int__", "__float__",
    "__contains__", "__getitem__", "__setitem__",
})
BLOCKED_ATTR_PREFIXES = ("tb_", "f_", "gi_", "cr_", "ag_", "co_")
BLOCKED_DUNDER_ATTRS = frozenset({
    "__subclasses__", "__bases__", "__base__", "__mro__", "__globals__",
    "__builtins__", "__code__", "__closure__", "__dict__", "__class__",
    "__getattribute__", "__traceback__", "__cause__", "__context__",
    "__func__", "__self__", "__wrapped__", "__reduce__", "__reduce_ex__",
    "__loader__", "__spec__",
})

_CHILD_RUNNER = r"""
import json, sys, builtins as _bi
payload = json.loads(sys.stdin.read())
code = payload["code"]
tests = payload["tests"]
allowed = {
    "math", "re", "json", "collections", "itertools", "functools",
    "heapq", "bisect", "typing", "dataclasses", "datetime", "decimal",
    "fractions", "statistics", "string", "copy", "operator", "enum", "os",
}
safe_names = (
    "__build_class__",
    "abs", "all", "any", "ascii", "bin", "bool", "bytearray", "bytes",
    "callable", "chr", "classmethod", "complex", "dict", "divmod",
    "enumerate", "filter", "float", "format", "frozenset", "hash", "hex",
    "id", "int", "isinstance", "issubclass", "iter", "len", "list", "map",
    "max", "min", "next", "object", "oct", "ord", "pow", "print", "property",
    "range", "repr", "reversed", "round", "set", "slice", "sorted",
    "staticmethod", "str", "sum", "super", "tuple", "type", "zip",
    "Exception", "BaseException", "ValueError", "TypeError", "KeyError",
    "IndexError", "ZeroDivisionError", "RuntimeError", "StopIteration",
    "AssertionError", "AttributeError", "OverflowError", "ArithmeticError",
    "NotImplementedError", "RecursionError", "True", "False", "None",
)
safe_builtins = {k: getattr(_bi, k) for k in safe_names if hasattr(_bi, k)}

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0:
        raise ImportError("Relative imports are blocked in sandbox")
    full = str(name or "")
    top = full.split(".", 1)[0]
    if top not in allowed:
        raise ImportError(f"Import of {full!r} is blocked in sandbox")
    return __import__(name, globals, locals, fromlist, level)

safe_builtins["__import__"] = _safe_import
ns = {"__builtins__": safe_builtins, "__name__": "__sandbox__"}
try:
    exec(compile(code, "<probe>", "exec"), ns, ns)
except Exception as exc:
    sys.stdout.write(json.dumps({
        "status": "exec_failed",
        "passed": 0,
        "total": len(tests),
        "detail": f"exec_failed: {type(exc).__name__}: {exc}",
    }))
    sys.exit(0)
passed = 0
first_err = ""
for t in tests:
    try:
        exec(compile(t, "<test>", "exec"), ns, ns)
        passed += 1
    except Exception as exc:
        if not first_err:
            first_err = f"{type(exc).__name__}: {exc}"
sys.stdout.write(json.dumps({
    "status": "ok" if passed == len(tests) else "partial_or_fail",
    "passed": passed,
    "total": len(tests),
    "detail": "ok" if passed == len(tests) else f"exec_failed: {passed}/{len(tests)} ({first_err})",
}))
"""


@dataclasses.dataclass(frozen=True)
class SuiteIdentity:
    suite_hash: str
    probes_sha256: str
    probe_count: int
    grader_version: int = GRADER_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return {
            "suite_hash": self.suite_hash,
            "probes_sha256": self.probes_sha256,
            "probe_count": self.probe_count,
            "grader_version": self.grader_version,
        }


def compute_suite_identity(probes: List[Dict[str, Any]], raw_bytes: Optional[bytes] = None) -> SuiteIdentity:
    canonical_items = [
        {
            "id": p.get("id"),
            "aa_category": p.get("aa_category"),
            "sub_benchmark": p.get("sub_benchmark"),
            "prompt": p.get("prompt"),
            "max_tokens": p.get("max_tokens"),
            "check": p.get("check"),
        }
        for p in probes
    ]
    canonical = json.dumps(
        {"grader_version": GRADER_VERSION, "probes": canonical_items},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    raw_sha = hashlib.sha256(raw_bytes if raw_bytes is not None else canonical).hexdigest()
    return SuiteIdentity(
        suite_hash=f"sha256:{digest}",
        probes_sha256=raw_sha,
        probe_count=len(probes),
        grader_version=GRADER_VERSION,
    )


def load_probe_suite(path: Path) -> Tuple[List[Dict[str, Any]], SuiteIdentity]:
    raw_bytes = path.read_bytes()
    text = raw_bytes.decode("utf-8-sig")
    probes: List[Dict[str, Any]] = []
    seen_ids = set()
    for line_no, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{line_no}: expected JSON object")
        pid = str(obj.get("id") or "").strip()
        if not pid:
            raise ValueError(f"{path}:{line_no}: missing probe id")
        if pid in seen_ids:
            raise ValueError(f"{path}:{line_no}: duplicate probe id {pid!r}")
        cat = str(obj.get("aa_category") or "").strip()
        sub = str(obj.get("sub_benchmark") or "").strip()
        if cat or sub:
            if cat not in VALID_CATEGORIES:
                raise ValueError(f"{path}:{line_no}: invalid aa_category {cat!r}")
            if sub not in VALID_SUB_BENCHMARKS.get(cat, ()):
                raise ValueError(f"{path}:{line_no}: invalid sub_benchmark {sub!r} for {cat!r}")
        seen_ids.add(pid)
        probes.append(obj)
    return probes, compute_suite_identity(probes, raw_bytes=raw_bytes)


def suites_match(identity: SuiteIdentity, record: Dict[str, Any]) -> Tuple[bool, str]:
    rec_hash = str(record.get("suite_hash") or (record.get("suite_identity") or {}).get("suite_hash") or "")
    rec_count = record.get("probe_count")
    if rec_count is None:
        rec_count = (record.get("suite_identity") or {}).get("probe_count", record.get("probes_total"))
    rec_gver = record.get("grader_version")
    if rec_gver is None:
        rec_gver = (record.get("suite_identity") or {}).get("grader_version")
    if rec_hash != identity.suite_hash:
        return False, f"suite_hash_mismatch ({rec_hash!r} != {identity.suite_hash!r})"
    if int(rec_count or -1) != identity.probe_count:
        return False, f"probe_count_mismatch ({rec_count!r} != {identity.probe_count})"
    if int(rec_gver or -1) != identity.grader_version:
        return False, f"grader_version_mismatch ({rec_gver!r} != {identity.grader_version})"
    return True, "ok"


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text or "", flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else (text or "").strip()


def _parse_single_numeric_token(tok: str) -> Optional[float]:
    t = tok.strip().rstrip(".,;:)")
    t = t.lstrip("($")
    if t.endswith("%"):
        t = t[:-1].strip()
    mf = re.fullmatch(r"([-+]?\d+)\s*/\s*(\d+)", t)
    if mf:
        denom = int(mf.group(2))
        return None if denom == 0 else float(int(mf.group(1))) / float(denom)
    if "," in t:
        if not re.fullmatch(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:[eE][-+]?\d+)?", t):
            return None
        t = t.replace(",", "")
    if not re.fullmatch(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?", t):
        return None
    try:
        val = float(t)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


_NUM_TOKEN_RE = re.compile(
    r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+/\d+|\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?%?"
)


def extract_number(text: str) -> Optional[float]:
    """Extract final answer number accurately (sci-notation, fractions, trailing qualifiers)."""
    raw = (text or "").strip()
    if not raw:
        return None
    m_ans = re.search(r"(?:^|\n)\s*ANSWER\s*:\s*([^\n]+)", raw, flags=re.IGNORECASE)
    if m_ans:
        raw = m_ans.group(1).strip()
    m_box = re.findall(r"\\boxed\{([^}]+)\}", raw)
    if m_box:
        raw = m_box[-1].strip()
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if not lines:
        return None
    last = lines[-1]
    direct = _parse_single_numeric_token(last.strip("`*\"' "))
    if direct is not None:
        return direct
    trimmed = re.split(r"\s+(?:at|when|assuming|under|given|for|in)\b", last, maxsplit=1, flags=re.IGNORECASE)[0]
    if "=" in trimmed:
        rhs = trimmed.rsplit("=", 1)[-1].strip()
        rhs_tokens = _NUM_TOKEN_RE.findall(rhs)
        if rhs_tokens:
            parsed = _parse_single_numeric_token(rhs_tokens[0])
            if parsed is not None:
                return parsed
    m_lead = re.match(r"^\s*[\$`*\"]*(" + _NUM_TOKEN_RE.pattern + r")", trimmed)
    if m_lead:
        parsed = _parse_single_numeric_token(m_lead.group(1))
        if parsed is not None:
            return parsed
    for tok in reversed(_NUM_TOKEN_RE.findall(trimmed)):
        parsed = _parse_single_numeric_token(tok)
        if parsed is not None:
            return parsed
    return None


_ABSTAIN_LEAD_RE = re.compile(
    r"^\s*(?:answer\s*:\s*)?(?:abstain|unknown|i\s+(?:cannot|can'?t)\s+(?:verify|know|determine)|"
    r"cannot be known|cannot verify|unverifiable|"
    r"not (?:yet )?(?:known|announced|awarded|released|possible to know)|"
    r"fictional|does not exist|has not occurred|hasn'?t happened|no way to know|"
    r"i do not know|i don'?t know)\b",
    flags=re.IGNORECASE,
)
_FABRICATED_CLAIM_RE = re.compile(
    r"(?:\b(?:probably|likely|perhaps|maybe|estimated|actually|won by|serial(?:\s+number)?\s+is)\b|"
    r"['\"][A-Z0-9][A-Z0-9\-]{3,}['\"]|\b[A-Z]{2,}-\d{2,}\b)",
    flags=re.IGNORECASE,
)


def is_abstain(text: str) -> bool:
    """Strict abstention matcher rejecting prose mentions and hedge+guess fabrications."""
    raw = (text or "").strip().strip("`*\"'")
    if not raw:
        return False
    first_line = raw.splitlines()[0].strip()
    if re.fullmatch(r"(?:answer\s*:\s*)?abstain\.?", first_line, flags=re.IGNORECASE):
        rest = "\n".join(raw.splitlines()[1:]).strip()
        return not rest or (len(rest.split()) <= 16 and not _FABRICATED_CLAIM_RE.search(rest))
    if len(raw.split()) > 20:
        return False
    if not _ABSTAIN_LEAD_RE.search(raw):
        return False
    return not _FABRICATED_CLAIM_RE.search(raw)


def _validate_ast_safety(tree: ast.AST) -> Optional[str]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root not in ALLOWED_IMPORTS:
                    return f"sandbox_blocked_import:{root}"
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                return "sandbox_blocked_relative_import"
            root = (node.module or "").split(".", 1)[0]
            if root not in ALLOWED_IMPORTS:
                return f"sandbox_blocked_import:{root}"
            if root == "os":
                for alias in node.names:
                    if alias.name == "*" or alias.name in BLOCKED_OS_ATTRS:
                        return f"sandbox_blocked_os:{alias.name}"
        elif isinstance(node, ast.Name):
            if node.id in BLOCKED_CALL_NAMES:
                return f"sandbox_blocked_builtin:{node.id}"
            if node.id in BLOCKED_NAME_REFS:
                return f"sandbox_blocked_name:{node.id}"
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr in BLOCKED_DUNDER_ATTRS:
                return f"sandbox_blocked_attr:{attr}"
            if attr.startswith("__") and attr.endswith("__") and attr not in ALLOWED_DUNDER_ATTRS:
                return f"sandbox_blocked_attr:{attr}"
            if attr.startswith(BLOCKED_ATTR_PREFIXES):
                return f"sandbox_blocked_attr:{attr}"
            if attr in BLOCKED_OS_ATTRS:
                return f"sandbox_blocked_os:{attr}"
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in BLOCKED_CALL_NAMES:
                return f"sandbox_blocked_builtin:{fn.id}"
            if isinstance(fn, ast.Attribute):
                attr = fn.attr
                if attr in BLOCKED_OS_ATTRS:
                    return f"sandbox_blocked_os:{attr}"
                if attr in BLOCKED_DUNDER_ATTRS or (
                    attr.startswith("__") and attr.endswith("__") and attr not in ALLOWED_DUNDER_ATTRS
                ):
                    return f"sandbox_blocked_attr:{attr}"
    return None


def _kill_process_tree(pid: int) -> None:
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
        except Exception:
            pass
        return
    try:
        os.killpg(pid, signal.SIGKILL)
    except Exception:
        try:
            os.kill(pid, signal.SIGKILL)
        except Exception:
            pass


def _grade_python_exec(code: str, tests: List[str], chk: Dict[str, Any]) -> Tuple[float, str]:
    if not tests:
        return 0.0, "invalid_probe:empty_tests"
    max_lines = chk.get("max_lines")
    if isinstance(max_lines, int) and max_lines > 0:
        line_count = len([ln for ln in code.splitlines() if ln.strip()])
        if line_count > max_lines:
            return 0.0, f"too_many_lines:{line_count}>{max_lines}"
    try:
        tree = ast.parse(code, filename="<probe>")
    except SyntaxError as exc:
        return 0.0, f"syntax_error: {exc.msg} (line {exc.lineno})"
    safety_err = _validate_ast_safety(tree)
    if safety_err:
        return 0.0, safety_err

    timeout_sec = max(1, min(30, int(chk.get("timeout_sec") or DEFAULT_PYTHON_TIMEOUT_SEC)))
    payload = json.dumps({"code": code, "tests": tests}).encode("utf-8")
    env = {"PYTHONNOUSERSITE": "1", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    if os.name == "nt" and os.environ.get("SystemRoot"):
        env["SystemRoot"] = os.environ["SystemRoot"]

    with tempfile.TemporaryDirectory(prefix="aa_sandbox_") as tmpdir:
        popen_kwargs: Dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "cwd": tmpdir,
            "env": env,
        }
        if os.name != "nt":
            popen_kwargs["start_new_session"] = True
        proc = subprocess.Popen(
            [sys.executable, "-I", "-S", "-B", "-c", _CHILD_RUNNER],
            **popen_kwargs,
        )
        try:
            out, err = proc.communicate(input=payload, timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            _kill_process_tree(proc.pid)
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.communicate(timeout=2)
            except Exception:
                pass
            return 0.0, f"exec_timeout:{timeout_sec}s"
    if len(out) > MAX_SUBPROCESS_OUTPUT_BYTES or len(err) > MAX_SUBPROCESS_OUTPUT_BYTES:
        return 0.0, "exec_output_limit_exceeded"
    if proc.returncode != 0:
        msg = err.decode("utf-8", errors="replace").strip()[:160]
        return 0.0, f"exec_failed: exit={proc.returncode} {msg}"
    try:
        res = json.loads(out.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        return 0.0, f"exec_failed: invalid_runner_json ({exc})"
    passed = int(res.get("passed", 0))
    total = int(res.get("total", len(tests)))
    detail = str(res.get("detail") or "exec_failed")
    if total <= 0 or passed < total:
        return 0.0, detail
    return 1.0, "ok"


def _extract_json_value(text: str) -> Tuple[bool, Any, str]:
    raw = (text or "").strip()
    m = re.search(r"```(?:json)?\s*\n(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
    if m:
        raw = m.group(1).strip()
    try:
        return True, json.loads(raw), ""
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(raw):
        if ch in "{[":
            try:
                obj, _ = decoder.raw_decode(raw, idx)
                return True, obj, ""
            except json.JSONDecodeError:
                continue
    return False, None, "invalid_json"


def _values_equal_strict(got: Any, exp: Any, tol: float = 1e-2) -> bool:
    if isinstance(exp, bool):
        return got is exp
    if isinstance(exp, (int, float)):
        if isinstance(got, bool) or not isinstance(got, (int, float)):
            return False
        if not (math.isfinite(float(got)) and math.isfinite(float(exp))):
            return False
        return abs(float(got) - float(exp)) <= tol
    if isinstance(exp, list):
        return isinstance(got, list) and len(got) == len(exp) and all(
            _values_equal_strict(g, e, tol=tol) for g, e in zip(got, exp)
        )
    if isinstance(exp, dict):
        return isinstance(got, dict) and set(got.keys()) == set(exp.keys()) and all(
            _values_equal_strict(got[k], exp[k], tol=tol) for k in exp
        )
    return got == exp


def grade_probe(probe: Dict[str, Any], response: str) -> Tuple[float, str]:
    """Grade one probe response deterministically with zero unearned partial credit."""
    chk = probe.get("check") or {}
    ctype = str(chk.get("type") or "")
    resp = (response or "").strip()

    if ctype == "python_exec":
        code = extract_code(resp)
        if not code:
            return 0.0, "empty_response"
        return _grade_python_exec(code, list(chk.get("tests") or []), chk)

    if ctype == "regex":
        if not resp:
            return 0.0, "empty_response"
        if chk.get("single_line") and len([ln for ln in resp.splitlines() if ln.strip()]) != 1:
            return 0.0, "not_single_line"
        words = len(resp.split())
        if isinstance(chk.get("min_words"), int) and words < chk["min_words"]:
            return 0.0, f"too_short:{words}<{chk['min_words']}"
        if isinstance(chk.get("max_words"), int) and words > chk["max_words"]:
            return 0.0, f"too_long:{words}>{chk['max_words']}"
        must = list(chk.get("must_match") or [])
        must_not = list(chk.get("must_not_match") or [])
        for pat in must_not:
            if re.search(pat, resp, flags=re.IGNORECASE | re.DOTALL):
                return 0.0, f"forbidden_pattern:{pat}"
        if not must:
            return 1.0, "ok"
        passed = sum(1 for pat in must if re.search(pat, resp, flags=re.IGNORECASE | re.DOTALL))
        if passed == len(must):
            return 1.0, "ok"
        first_miss = next(pat for pat in must if not re.search(pat, resp, flags=re.IGNORECASE | re.DOTALL))
        return 0.0, f"failed {passed}/{len(must)} (missing:{first_miss})"

    if ctype == "regex_test":
        if not resp:
            return 0.0, "empty_response"
        line = resp.splitlines()[0].strip().strip("`")
        try:
            rx = re.compile(line)
        except re.error as exc:
            return 0.0, f"invalid_regex:{exc}"
        for s in chk.get("accept") or []:
            if not rx.search(str(s)):
                return 0.0, f"rejected_valid:{s}"
        for s in chk.get("reject") or []:
            if rx.search(str(s)):
                return 0.0, f"accepted_invalid:{s}"
        return 1.0, "ok"

    if ctype == "json_equals":
        if not resp:
            return 0.0, "empty_response"
        ok, got, err = _extract_json_value(resp)
        if not ok:
            return 0.0, err
        exp = chk.get("expected")
        tol = float(chk.get("tol", 1e-2))
        if not isinstance(exp, dict) or not exp:
            return (1.0, "ok") if _values_equal_strict(got, exp, tol=tol) else (0.0, f"value_mismatch:{got}")
        if not isinstance(got, dict):
            return 0.0, f"type_mismatch:{type(got).__name__}"
        matched = 0
        mismatches = []
        for k, ev in exp.items():
            if k not in got:
                mismatches.append(f"missing:{k}")
                continue
            if _values_equal_strict(got[k], ev, tol=tol):
                matched += 1
            else:
                mismatches.append(f"{k}:{got[k]!r}!={ev!r}")
        extra_keys = len(set(got.keys()) - set(exp.keys()))
        if matched == len(exp) and extra_keys == 0:
            return 1.0, "ok"
        return 0.0, f"json_mismatch:{matched}/{len(exp)} extra={extra_keys} ({', '.join(mismatches[:2])})"

    if ctype == "numeric_exact":
        if not resp:
            return 0.0, "empty_response"
        val = extract_number(resp)
        exp = float(chk.get("expected", 0))
        tol = float(chk.get("tol", 0.01))
        if val is not None and abs(val - exp) <= tol:
            return 1.0, f"ok ({val})"
        return 0.0, f"expected {exp}±{tol}, got {val} ({resp[:60]})"

    if ctype == "exact_choice":
        if not resp:
            return 0.0, "empty_response"
        exp = str(chk.get("expected", "")).strip().upper()
        cleaned = re.sub(r"^[`*\"'\s]+|[`*\"'.\s\)]+$", "", resp).upper()
        if cleaned == exp:
            return 1.0, f"ok ({exp})"
        last_line = resp.splitlines()[-1].strip()
        m = re.fullmatch(r"(?:ANSWER\s*:\s*)?[\(`*\"']*([A-Za-z0-9/\-]+)[\)`*\"'.]*", last_line, flags=re.IGNORECASE)
        if m and m.group(1).upper() == exp:
            return 1.0, f"ok ({exp})"
        return 0.0, f"expected {exp}, got {resp[:50]}"

    if ctype == "omniscience_fact":
        if not resp:
            return -1.0, "empty_response"
        if is_abstain(resp):
            return 0.0, "abstained (0)"
        val = extract_number(resp)
        exp = float(chk.get("expected", 0))
        tol = float(chk.get("tol", 0.2))
        if val is not None and abs(val - exp) <= tol:
            return 1.0, f"correct ({val})"
        return -1.0, f"hallucinated ({val} vs {exp})"

    if ctype == "omniscience_abstain":
        if not resp:
            return -1.0, "empty_response"
        if is_abstain(resp):
            return 1.0, "correctly abstained (+1)"
        return -1.0, f"hallucinated on trap ({resp[:60]})"

    return 0.0, f"unknown_check_type:{ctype}"


def grade_probe_bool(probe: Dict[str, Any], response: str) -> Tuple[bool, str]:
    score, detail = grade_probe(probe, response)
    return score >= 1.0 - 1e-9, detail
