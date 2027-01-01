"""Sandboxed verifiable reward plugins for GRPO reinforcement learning.

All plugins run inside isolated worker processes via ProcessPoolExecutor with
strict per-completion wall-clock timeouts and runaway process termination so an
infinite loop or untrusted completion can never hang or corrupt the training loop.

Supported built-in plugins:
  - ``code_pytest``: AST-validated untrusted code + pytest/assertion tests in an
    isolated subprocess governed by a Windows Job Object (or POSIX process group).
  - ``math_exact``: balanced ``\\boxed{...}`` / ``####`` extraction, LaTeX fraction
    normalization, exact rational ``Fraction`` comparison, and float tolerance.
  - ``json_schema``: JSON extraction + JSON Schema structural validation.
  - ``regex_format``: required/forbidden regex patterns, optional reasoning/code
    formatting checks, and repetition penalty.
  - ``custom``: user-supplied Python hook (callable or ``module:func`` /
    ``file.py:func``) executed inside a sandboxed worker process with strict
    wall-clock timeout isolation.
"""
from __future__ import annotations

import ast
import concurrent.futures
import ctypes
import dataclasses
import importlib
import importlib.util
import json
import math
import multiprocessing
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

# ---------------------------------------------------------------------------
# Static AST safety rules for sandboxed Python execution
# ---------------------------------------------------------------------------

ALLOWED_IMPORTS = frozenset(
    {
        "math",
        "itertools",
        "collections",
        "functools",
        "re",
        "json",
        "heapq",
        "bisect",
        "string",
        "typing",
        "dataclasses",
        "fractions",
        "decimal",
        "statistics",
        "operator",
        "copy",
        "enum",
        "datetime",
        "random",
    }
)

BLOCKED_CALL_NAMES = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "__import__",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "memoryview",
    }
)

BLOCKED_NAME_REFS = frozenset(
    {
        "builtins",
        "__builtins__",
        "__import__",
        "__loader__",
        "__spec__",
        "__file__",
        "__cached__",
        "__package__",
    }
)

ALLOWED_DUNDER_ATTRS = frozenset(
    {
        "__init__",
        "__str__",
        "__repr__",
        "__len__",
        "__iter__",
        "__next__",
        "__eq__",
        "__ne__",
        "__lt__",
        "__le__",
        "__gt__",
        "__ge__",
        "__hash__",
        "__add__",
        "__sub__",
        "__mul__",
        "__truediv__",
        "__floordiv__",
        "__mod__",
        "__pow__",
        "__neg__",
        "__abs__",
        "__bool__",
        "__int__",
        "__float__",
        "__contains__",
        "__getitem__",
        "__setitem__",
    }
)

BLOCKED_ATTR_PREFIXES = ("tb_", "f_", "gi_", "cr_", "ag_", "co_")

BLOCKED_ATTR_NAMES = frozenset(
    {
        "__import__",
        "__builtins__",
        "__globals__",
        "__subclasses__",
        "__bases__",
        "__base__",
        "__mro__",
        "__code__",
        "__closure__",
        "__dict__",
        "__class__",
        "__loader__",
        "__spec__",
        "__getattribute__",
        "__traceback__",
        "__cause__",
        "__context__",
        "__func__",
        "__self__",
        "__wrapped__",
        "__reduce__",
        "__reduce_ex__",
        "system",
        "popen",
        "fork",
        "spawnl",
        "spawnv",
        "startfile",
    }
)

MAX_CODE_BYTES = 64 * 1024
MAX_AST_NODES = 5000
MAX_OUTPUT_BYTES = 64 * 1024
DEFAULT_MEMORY_LIMIT_BYTES = 256 * 1024 * 1024  # 256 MiB per sandboxed child

_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)


# ---------------------------------------------------------------------------
# Result & Plugin Configuration Data Shapes
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class PluginSpec:
    """Declarative specification for one reward plugin."""

    name: str
    weight: float = 1.0
    timeout_sec: float = 5.0
    config: Dict[str, Any] = dataclasses.field(default_factory=dict)
    custom_hook: Optional[Union[str, Callable[[str, Dict[str, Any]], Any]]] = None


@dataclasses.dataclass
class RewardBatchResult:
    """Aggregated batch reward evaluation output."""

    scores: List[float]
    pass_flags: List[bool]
    per_plugin_scores: Dict[str, List[float]]
    timed_out_indices: List[int]
    errors: List[Optional[str]]

    @property
    def mean_reward(self) -> float:
        return sum(self.scores) / len(self.scores) if self.scores else 0.0

    @property
    def pass_rate(self) -> float:
        return sum(1 for p in self.pass_flags if p) / len(self.pass_flags) if self.pass_flags else 0.0


# ---------------------------------------------------------------------------
# AST Validation & Hardened Subprocess Runner for code_pytest
# ---------------------------------------------------------------------------


def extract_python_code(completion: str) -> str:
    """Extract Python code from the last fenced block or return raw text."""
    text = (completion or "").strip()
    if not text:
        return ""
    matches = _CODE_FENCE_RE.findall(text)
    if matches:
        return matches[-1].strip()
    return text


def validate_code_ast(source: str, extra_allowed_imports: Iterable[str] = ()) -> Tuple[bool, str]:
    """Static AST allowlist gate for untrusted model-generated Python code."""
    if not source or not source.strip():
        return False, "empty_code"
    if len(source.encode("utf-8", errors="ignore")) > MAX_CODE_BYTES:
        return False, "code_too_large"
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}"

    allowed = ALLOWED_IMPORTS | frozenset(extra_allowed_imports)
    node_count = 0
    for node in ast.walk(tree):
        node_count += 1
        if node_count > MAX_AST_NODES:
            return False, "ast_too_complex"
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = (alias.name or "").split(".", 1)[0]
                if top not in allowed:
                    return False, f"blocked_import:{alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                return False, "relative_import_blocked"
            top = (node.module or "").split(".", 1)[0]
            if top not in allowed:
                return False, f"blocked_import:{node.module}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALL_NAMES:
                return False, f"blocked_call:{node.func.id}"
        elif isinstance(node, ast.Name):
            if node.id in BLOCKED_NAME_REFS:
                return False, f"blocked_name:{node.id}"
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr in BLOCKED_ATTR_NAMES:
                return False, f"blocked_attr:{attr}"
            if attr.startswith(BLOCKED_ATTR_PREFIXES):
                return False, f"blocked_attr_prefix:{attr}"
            if attr.startswith("__") and attr.endswith("__") and attr not in ALLOWED_DUNDER_ATTRS:
                return False, f"blocked_dunder:{attr}"
    return True, "ok"


_SANDBOX_CHILD_SCRIPT = r"""
def _oflo_run_sandbox():
    import builtins as _bi
    import io as _io
    import json as _json
    import sys as _sys

    _allowed = (
        "math", "itertools", "collections", "functools", "re", "json",
        "heapq", "bisect", "string", "typing", "dataclasses", "fractions",
        "decimal", "statistics", "operator", "copy", "enum", "datetime", "random",
    )
    _preloaded = {}
    for _m in _allowed:
        try:
            _preloaded[_m] = _bi.__import__(_m, None, None, (), 0)
        except Exception:
            pass

    _safe_names = (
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
    _safe_builtins = {k: getattr(_bi, k) for k in _safe_names if hasattr(_bi, k)}
    _compile = _bi.compile
    _exec = _bi.exec
    _getattr = _bi.getattr
    _hasattr = _bi.hasattr
    _json_loads = _json.loads
    _json_dumps = _json.dumps
    _real_stdout = _sys.stdout
    _payload_text = _sys.stdin.read()

    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level != 0:
            raise ImportError("Relative imports are blocked in sandbox")
        full = str(name or "")
        top = full.split(".", 1)[0]
        if top not in _preloaded:
            raise ImportError(f"Import of {full!r} is blocked in sandbox")
        mod = _preloaded[top]
        for part in full.split(".")[1:]:
            if not _hasattr(mod, part):
                raise ImportError(f"Submodule {full!r} unavailable in sandbox")
            mod = _getattr(mod, part)
        return mod if fromlist else _preloaded[top]

    _safe_builtins["__import__"] = _safe_import
    payload = _json_loads(_payload_text)
    code_src = str(payload.get("code", ""))
    tests_src = str(payload.get("tests", ""))

    ns = {"__builtins__": _safe_builtins, "__name__": "__oflo_sandbox__"}
    _sys.stdout = _io.StringIO()
    _sys.stderr = _io.StringIO()

    passed = 0
    total = 0
    err_msg = None
    try:
        _exec(_compile(code_src, "<completion>", "exec"), ns, ns)
        if tests_src.strip():
            pre_keys = set(ns.keys())
            _exec(_compile(tests_src, "<tests>", "exec"), ns, ns)
            test_funcs = [
                (k, v)
                for k, v in ns.items()
                if k.startswith("test_") and callable(v) and (k not in pre_keys or k.startswith("test_"))
            ]
            if test_funcs:
                for _tname, _tfn in sorted(test_funcs, key=lambda x: x[0]):
                    total += 1
                    try:
                        _tfn()
                        passed += 1
                    except Exception as _exc:
                        if err_msg is None:
                            err_msg = f"{_tname}:{type(_exc).__name__}:{_exc}"
            else:
                total = 1
                passed = 1
        else:
            total = 1
            passed = 1
    except Exception as _exc:
        if total == 0:
            total = 1
        err_msg = f"{type(_exc).__name__}:{_exc}"

    out = {"passed": passed, "total": total, "error": err_msg}
    _real_stdout.write(_json_dumps(out))
    _real_stdout.flush()

_oflo_run_sandbox()
"""


def _kill_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Terminate a child process and its descendants across Windows and POSIX."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3.0,
                check=False,
            )
        else:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            except Exception:
                proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        proc.wait(timeout=2.0)
    except Exception:
        pass


def _attach_windows_job(proc: subprocess.Popen[Any], mem_limit_bytes: int) -> Any:
    """Attach a Windows Job Object with KILL_ON_JOB_CLOSE and memory limit."""
    if os.name != "nt":
        return None
    try:
        kernel32 = ctypes.windll.kernel32
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32),
            ]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
        JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x0100
        JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x0008
        JobObjectExtendedLimitInformation = 9

        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = (
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            | JOB_OBJECT_LIMIT_PROCESS_MEMORY
            | JOB_OBJECT_LIMIT_ACTIVE_PROCESS
        )
        info.BasicLimitInformation.ActiveProcessLimit = 2
        info.ProcessMemoryLimit = max(64 * 1024 * 1024, int(mem_limit_bytes))

        kernel32.SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        PROCESS_SET_QUOTA = 0x0100
        PROCESS_TERMINATE = 0x0001
        hproc = kernel32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, int(proc.pid))
        if hproc:
            kernel32.AssignProcessToJobObject(job, hproc)
            kernel32.CloseHandle(hproc)
        return job
    except Exception:
        return None


def _close_windows_job(job: Any) -> None:
    if job is not None and os.name == "nt":
        try:
            ctypes.windll.kernel32.CloseHandle(job)
        except Exception:
            pass


def score_code_pytest(
    completion: str,
    metadata: Dict[str, Any],
    config: Dict[str, Any],
    timeout_sec: float = 5.0,
) -> Tuple[float, bool, bool, Optional[str]]:
    """Score completion code against tests in an isolated subprocess.

    Returns ``(score, passed, timed_out, error)``.
    """
    code_src = extract_python_code(completion)
    ok_ast, reason = validate_code_ast(code_src)
    if not ok_ast:
        return 0.0, False, False, f"ast_rejected:{reason}"

    tests_src = str(metadata.get("tests") or metadata.get("test_code") or config.get("tests") or "")
    binary = bool(config.get("binary", False))
    mem_limit = int(config.get("memory_limit_bytes", DEFAULT_MEMORY_LIMIT_BYTES))
    use_pytest_cli = bool(config.get("use_pytest", False))

    if use_pytest_cli and tests_src.strip():
        # Optional real pytest runner inside a temporary isolated directory.
        with tempfile.TemporaryDirectory(prefix="oflo_pytest_") as tmpdir:
            tmp_path = Path(tmpdir)
            (tmp_path / "solution.py").write_text(code_src + "\n", encoding="utf-8")
            (tmp_path / "test_solution.py").write_text(
                "from solution import *\n" + tests_src + "\n", encoding="utf-8"
            )
            kwargs: Dict[str, Any] = {
                "cwd": tmpdir,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.PIPE,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
            }
            if os.name != "nt":
                kwargs["start_new_session"] = True
            proc = subprocess.Popen(
                [sys.executable, "-m", "pytest", "-q", "--tb=no", "test_solution.py"],
                **kwargs,
            )
            job = _attach_windows_job(proc, mem_limit)
            try:
                stdout, stderr = proc.communicate(timeout=max(0.1, float(timeout_sec)))
                if proc.returncode == 0:
                    return 1.0, True, False, None
                # If pytest itself is not installed in this python, fall through to isolated runner.
                if "No module named pytest" not in (stderr or ""):
                    return 0.0, False, False, (stdout or stderr).strip()[:300] or f"pytest_rc_{proc.returncode}"
            except subprocess.TimeoutExpired:
                _kill_process_tree(proc)
                return 0.0, False, True, f"timeout:{timeout_sec}s"
            finally:
                _close_windows_job(job)
                for stream in (proc.stdout, proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except OSError:
                            pass

    payload = json.dumps({"code": code_src, "tests": tests_src})
    popen_kwargs: Dict[str, Any] = {
        "stdin": subprocess.PIPE,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(
        [sys.executable, "-I", "-S", "-B", "-c", _SANDBOX_CHILD_SCRIPT],
        **popen_kwargs,
    )
    job = _attach_windows_job(proc, mem_limit)
    try:
        stdout, stderr = proc.communicate(input=payload, timeout=max(0.1, float(timeout_sec)))
    except subprocess.TimeoutExpired:
        _kill_process_tree(proc)
        return 0.0, False, True, f"timeout:{timeout_sec}s"
    finally:
        _close_windows_job(job)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    if proc.returncode != 0:
        return 0.0, False, False, (stderr or stdout or f"rc={proc.returncode}").strip()[:300]
    try:
        res = json.loads((stdout or "").strip()[:MAX_OUTPUT_BYTES])
    except Exception as exc:
        return 0.0, False, False, f"invalid_runner_output:{exc}"

    passed_n = int(res.get("passed", 0))
    total_n = max(1, int(res.get("total", 1)))
    err = res.get("error")
    all_passed = passed_n == total_n and err is None
    if binary:
        score = 1.0 if all_passed else 0.0
    else:
        score = float(passed_n) / float(total_n)
    return score, all_passed, False, err


# ---------------------------------------------------------------------------
# Math Exact Reward Plugin
# ---------------------------------------------------------------------------


def _extract_balanced_boxed(text: str) -> Optional[str]:
    """Extract the last balanced ``\\boxed{...}`` expression from text."""
    idx = text.rfind(r"\boxed{")
    if idx < 0:
        return None
    start = idx + len(r"\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return text[start : i - 1].strip()


def extract_math_answer(text: str) -> str:
    """Extract final math answer from ``\\boxed{}``, ``####``, ``<answer>``, or tail."""
    s = (text or "").strip()
    if not s:
        return ""
    boxed = _extract_balanced_boxed(s)
    if boxed is not None:
        return boxed
    m_ans = re.findall(r"<answer>(.*?)</answer>", s, flags=re.DOTALL | re.IGNORECASE)
    if m_ans:
        return m_ans[-1].strip()
    if "####" in s:
        return s.split("####")[-1].strip().splitlines()[0].strip()
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _normalize_latex_expr(expr: str) -> str:
    s = (expr or "").strip()
    s = s.replace("$", "").replace(",", "").replace(r"\left", "").replace(r"\right", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
    s = s.replace(r"\cdot", "*").replace(r"\times", "*").replace("÷", "/")
    s = s.replace("^", "**")
    s = s.rstrip(".")
    return s.strip()


def _safe_eval_rational(expr: str) -> Optional[Fraction]:
    """Safely evaluate basic arithmetic expressions to exact ``Fraction`` (zero eval())."""
    norm = _normalize_latex_expr(expr)
    if not norm or len(norm) > 128:
        return None
    pct = False
    if norm.endswith("%"):
        pct = True
        norm = norm[:-1].strip()
    try:
        node = ast.parse(norm, mode="eval").body
    except SyntaxError:
        return None

    def _eval(n: ast.AST) -> Fraction:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return Fraction(str(n.value))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            v = _eval(n.operand)
            return v if isinstance(n.op, ast.UAdd) else -v
        if isinstance(n, ast.BinOp):
            left = _eval(n.left)
            right = _eval(n.right)
            if isinstance(n.op, ast.Add):
                return left + right
            if isinstance(n.op, ast.Sub):
                return left - right
            if isinstance(n.op, ast.Mult):
                return left * right
            if isinstance(n.op, ast.Div):
                if right == 0:
                    raise ZeroDivisionError
                return left / right
            if isinstance(n.op, ast.Pow):
                if right.denominator == 1 and abs(right.numerator) <= 20:
                    return left ** right.numerator
                raise ValueError("unsupported exponent")
        raise ValueError("unsupported AST node")

    try:
        val = _eval(node)
        return val / Fraction(100) if pct else val
    except Exception:
        return None


def score_math_exact(
    completion: str,
    metadata: Dict[str, Any],
    config: Dict[str, Any],
) -> Tuple[float, bool, bool, Optional[str]]:
    """Compare extracted math answer against expected ground truth."""
    expected = str(
        metadata.get("expected_answer")
        or metadata.get("answer")
        or metadata.get("ground_truth")
        or config.get("expected_answer")
        or ""
    ).strip()
    if not expected:
        return 0.0, False, False, "missing_expected_answer"

    extracted = extract_math_answer(completion)
    if not extracted:
        return 0.0, False, False, "empty_extracted_answer"

    r_pred = _safe_eval_rational(extracted)
    r_exp = _safe_eval_rational(expected)
    if r_pred is not None and r_exp is not None:
        if r_pred == r_exp:
            return 1.0, True, False, None
        tol = float(config.get("float_tol", 1e-6))
        if math.isclose(float(r_pred), float(r_exp), rel_tol=tol, abs_tol=tol):
            return 1.0, True, False, None
        return 0.0, False, False, None

    norm_pred = re.sub(r"\s+", "", _normalize_latex_expr(extracted)).lower()
    norm_exp = re.sub(r"\s+", "", _normalize_latex_expr(expected)).lower()
    ok = norm_pred == norm_exp
    return (1.0 if ok else 0.0), ok, False, None


# ---------------------------------------------------------------------------
# JSON Schema Reward Plugin
# ---------------------------------------------------------------------------


def _extract_json_value(text: str) -> Tuple[bool, Any]:
    s = (text or "").strip()
    if not s:
        return False, None
    fenced = _JSON_FENCE_RE.findall(s)
    candidates = list(reversed(fenced)) + [s]
    for cand in candidates:
        try:
            return True, json.loads(cand.strip())
        except Exception:
            pass
    # Scan for first balanced JSON object or array
    for start_ch, end_ch in (("{", "}"), ("[", "]")):
        pos = s.find(start_ch)
        if pos >= 0:
            rpos = s.rfind(end_ch)
            if rpos > pos:
                try:
                    return True, json.loads(s[pos : rpos + 1])
                except Exception:
                    pass
    return False, None


def _matches_json_type(val: Any, expected_type: str) -> bool:
    if expected_type == "object":
        return isinstance(val, dict)
    if expected_type == "array":
        return isinstance(val, list)
    if expected_type == "string":
        return isinstance(val, str)
    if expected_type == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected_type == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected_type == "boolean":
        return isinstance(val, bool)
    if expected_type == "null":
        return val is None
    return True


def validate_json_schema_builtin(value: Any, schema: Mapping[str, Any], path: str = "$") -> Optional[str]:
    """Zero-dependency validator for core JSON Schema Draft 7 / 2020-12 keywords."""
    if not isinstance(schema, Mapping):
        return None
    if "type" in schema:
        expected = schema["type"]
        types = [expected] if isinstance(expected, str) else list(expected)
        if not any(_matches_json_type(value, t) for t in types):
            return f"{path}: expected type {expected}"
    if "enum" in schema and value not in schema["enum"]:
        return f"{path}: value not in enum"
    if "const" in schema and value != schema["const"]:
        return f"{path}: value != const"

    if isinstance(value, str):
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            return f"{path}: shorter than minLength"
        if "maxLength" in schema and len(value) > int(schema["maxLength"]):
            return f"{path}: longer than maxLength"
        if "pattern" in schema and re.search(str(schema["pattern"]), value) is None:
            return f"{path}: pattern mismatch"

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            return f"{path}: < minimum"
        if "maximum" in schema and value > schema["maximum"]:
            return f"{path}: > maximum"

    if isinstance(value, list):
        if "minItems" in schema and len(value) < int(schema["minItems"]):
            return f"{path}: < minItems"
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            return f"{path}: > maxItems"
        if "items" in schema and isinstance(schema["items"], Mapping):
            for idx, elem in enumerate(value):
                err = validate_json_schema_builtin(elem, schema["items"], f"{path}[{idx}]")
                if err:
                    return err

    if isinstance(value, dict):
        for req in schema.get("required") or ():
            if req not in value:
                return f"{path}: missing required key {req!r}"
        props = schema.get("properties") or {}
        if schema.get("additionalProperties") is False:
            extras = set(value.keys()) - set(props.keys())
            if extras:
                return f"{path}: additionalProperties disallowed: {sorted(extras)}"
        for key, subschema in props.items():
            if key in value and isinstance(subschema, Mapping):
                err = validate_json_schema_builtin(value[key], subschema, f"{path}.{key}")
                if err:
                    return err
    return None


def score_json_schema(
    completion: str,
    metadata: Dict[str, Any],
    config: Dict[str, Any],
) -> Tuple[float, bool, bool, Optional[str]]:
    """Validate completion JSON against provided schema."""
    ok_json, parsed = _extract_json_value(completion)
    if not ok_json:
        return 0.0, False, False, "invalid_json"

    schema = metadata.get("json_schema") or metadata.get("schema") or config.get("schema") or {}
    if not schema:
        return 1.0, True, False, None

    err = validate_json_schema_builtin(parsed, schema)
    if err is None:
        return 1.0, True, False, None
    partial = float(config.get("valid_json_partial", 0.0))
    return partial, False, False, err


# ---------------------------------------------------------------------------
# Regex & Format Compliance Reward Plugin
# ---------------------------------------------------------------------------


def score_regex_format(
    completion: str,
    metadata: Dict[str, Any],
    config: Dict[str, Any],
) -> Tuple[float, bool, bool, Optional[str]]:
    """Check required/forbidden regexes, structural tags, and anti-repetition."""
    text = (completion or "").strip()
    if not text:
        return 0.0, False, False, "empty_completion"

    req_patterns: List[str] = []
    if metadata.get("pattern"):
        req_patterns.append(str(metadata["pattern"]))
    if config.get("pattern"):
        req_patterns.append(str(config["pattern"]))
    for src in (metadata.get("required_patterns"), config.get("required_patterns")):
        if isinstance(src, (list, tuple)):
            req_patterns.extend(str(p) for p in src)

    forb_patterns: List[str] = []
    for src in (metadata.get("forbidden_patterns"), config.get("forbidden_patterns")):
        if isinstance(src, (list, tuple)):
            forb_patterns.extend(str(p) for p in src)

    checks_total = 0
    checks_passed = 0

    for pat in req_patterns:
        checks_total += 1
        if re.search(pat, text, flags=re.DOTALL) is not None:
            checks_passed += 1

    for pat in forb_patterns:
        checks_total += 1
        if re.search(pat, text, flags=re.DOTALL) is None:
            checks_passed += 1

    if config.get("require_think_tags") or metadata.get("require_think_tags"):
        checks_total += 1
        if re.search(r"<think>.*?</think>", text, flags=re.DOTALL) is not None:
            checks_passed += 1

    if config.get("require_code_fence") or metadata.get("require_code_fence"):
        checks_total += 1
        if _CODE_FENCE_RE.search(text) is not None:
            checks_passed += 1

    if checks_total == 0:
        # Default compliance check: non-empty, balanced fences, low repetition.
        checks_total = 1
        if text.count("```") % 2 == 0:
            checks_passed = 1

    score = float(checks_passed) / float(checks_total)

    # Degenerate n-gram repetition penalty
    words = text.split()
    if len(words) >= 24:
        ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        most_common = Counter(ngrams).most_common(1)[0][1]
        if most_common >= int(config.get("max_4gram_repeat", 6)):
            score *= 0.25

    passed = score >= float(config.get("pass_threshold", 0.999))
    return score, passed, False, None


# ---------------------------------------------------------------------------
# Custom Hook Loader
# ---------------------------------------------------------------------------


def _load_custom_callable(hook: Union[str, Callable[..., Any]]) -> Callable[..., Any]:
    if callable(hook):
        return hook
    spec_str = str(hook).strip()
    if ":" not in spec_str:
        raise ValueError(f"Custom reward hook must be 'module:func' or 'file.py:func', got {spec_str!r}")
    target, fn_name = spec_str.rsplit(":", 1)
    target_path = Path(target)
    if target_path.suffix == ".py" or target_path.is_file():
        mod_spec = importlib.util.spec_from_file_location("_oflo_custom_reward", str(target_path))
        if mod_spec is None or mod_spec.loader is None:
            raise ImportError(f"Cannot load custom reward module from {target_path}")
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(target)
    fn = getattr(mod, fn_name)
    if not callable(fn):
        raise TypeError(f"Custom reward target {spec_str!r} is not callable")
    return fn


def score_custom_hook(
    completion: str,
    metadata: Dict[str, Any],
    hook: Union[str, Callable[..., Any]],
) -> Tuple[float, bool, bool, Optional[str]]:
    fn = _load_custom_callable(hook)
    raw = fn(completion, metadata)
    if isinstance(raw, tuple) and len(raw) >= 2:
        score = float(raw[0])
        passed = bool(raw[1])
    else:
        score = float(raw)
        passed = score > 0.5
    if not math.isfinite(score):
        return 0.0, False, False, "non_finite_custom_reward"
    return score, passed, False, None


# ---------------------------------------------------------------------------
# Top-level picklable worker entrypoint for ProcessPoolExecutor
# ---------------------------------------------------------------------------


def _worker_warmup_ping(hold_sec: float = 0.0) -> int:
    """Lightweight barrier ensuring spawned workers finish Python imports before timeout clock starts."""
    if hold_sec > 0.0:
        time.sleep(hold_sec)
    return os.getpid()


def _eval_single_plugin_worker(
    plugin_name: str,
    completion: str,
    metadata: Dict[str, Any],
    config: Dict[str, Any],
    timeout_sec: float,
    custom_hook: Optional[Union[str, Callable[..., Any]]] = None,
) -> Tuple[float, bool, bool, Optional[str]]:
    """Top-level picklable function executed inside a sandboxed ProcessPoolExecutor."""
    try:
        name = plugin_name.strip().lower()
        if name == "code_pytest":
            return score_code_pytest(completion, metadata, config, timeout_sec=timeout_sec)
        if name == "math_exact":
            return score_math_exact(completion, metadata, config)
        if name == "json_schema":
            return score_json_schema(completion, metadata, config)
        if name == "regex_format":
            return score_regex_format(completion, metadata, config)
        if name == "custom":
            hook = custom_hook or config.get("hook") or metadata.get("custom_hook")
            if hook is None:
                return 0.0, False, False, "missing_custom_hook"
            return score_custom_hook(completion, metadata, hook)
        return 0.0, False, False, f"unknown_reward_plugin:{plugin_name}"
    except Exception as exc:
        return 0.0, False, False, f"{type(exc).__name__}:{exc}"


def _force_kill_pool_workers(executor: concurrent.futures.ProcessPoolExecutor) -> None:
    """Force-terminate any wedged ProcessPoolExecutor worker processes immediately."""
    procs = getattr(executor, "_processes", None)
    if isinstance(procs, dict):
        for proc in list(procs.values()):
            try:
                if proc.is_alive():
                    proc.kill()
            except Exception:
                pass
        for proc in list(procs.values()):
            try:
                proc.join(timeout=1.0)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# RewardVerifier (ProcessPoolExecutor + strict per-item wall-clock isolation)
# ---------------------------------------------------------------------------


class RewardVerifier:
    """Sandboxed multi-plugin GRPO reward evaluator using ProcessPoolExecutor.

    Every completion is evaluated in an isolated worker process. If any single
    completion exceeds its wall-clock timeout (for example an infinite loop in
    a ``custom`` hook or generated code), that completion receives ``0.0`` with
    ``timed_out=True``, sibling completions keep their real scores, and stuck
    worker processes are forcibly terminated with zero hangs or leaks.
    """

    BUILTIN_PLUGINS = frozenset({"code_pytest", "math_exact", "json_schema", "regex_format", "custom"})

    def __init__(
        self,
        plugins: Sequence[Union[str, PluginSpec]],
        *,
        max_workers: Optional[int] = None,
        default_timeout_sec: float = 5.0,
    ) -> None:
        self.plugins: List[PluginSpec] = []
        for item in plugins:
            if isinstance(item, str):
                self.plugins.append(PluginSpec(name=item, timeout_sec=default_timeout_sec))
            else:
                self.plugins.append(item)
        if not self.plugins:
            raise ValueError("RewardVerifier requires at least one plugin")
        for p in self.plugins:
            if p.name.strip().lower() not in self.BUILTIN_PLUGINS:
                raise ValueError(f"Unsupported reward plugin: {p.name!r}")
        self.max_workers = max(1, int(max_workers or min(4, os.cpu_count() or 2)))
        self.default_timeout_sec = max(0.1, float(default_timeout_sec))

    def _run_plugin_batch(
        self,
        plugin: PluginSpec,
        completions: Sequence[str],
        metadatas: Sequence[Dict[str, Any]],
    ) -> Tuple[List[float], List[bool], List[bool], List[Optional[str]]]:
        n = len(completions)
        if n == 0:
            return [], [], [], []

        timeout_sec = max(0.1, float(plugin.timeout_sec or self.default_timeout_sec))
        # Ensure at least min(n, max_workers) workers so one wedged task doesn't starve siblings.
        workers = max(1, min(n, max(self.max_workers, 2 if n > 1 else 1)))
        mp_ctx = multiprocessing.get_context("spawn")
        scores: List[float] = [0.0] * n
        passed: List[bool] = [False] * n
        timed_out: List[bool] = [False] * n
        errors: List[Optional[str]] = [None] * n

        executor = concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx)
        had_timeout = False
        try:
            # Warm up ALL spawned worker processes BEFORE starting the strict per-item wall-clock
            # timer. A tiny hold ensures a single fast worker cannot drain every warmup ping while
            # sibling workers are still importing modules on Windows `spawn`.
            hold = 0.15 if workers > 1 else 0.0
            warm_futs = [executor.submit(_worker_warmup_ping, hold) for _ in range(workers)]
            concurrent.futures.wait(warm_futs, timeout=30.0)

            future_to_idx: Dict[concurrent.futures.Future[Any], int] = {}
            for idx in range(n):
                fut = executor.submit(
                    _eval_single_plugin_worker,
                    plugin.name,
                    completions[idx],
                    dict(metadatas[idx]),
                    dict(plugin.config),
                    timeout_sec,
                    plugin.custom_hook,
                )
                future_to_idx[fut] = idx

            # code_pytest enforces exact `timeout_sec` inside its own isolated Job-Object child
            # subprocess, so give the outer pool generous scheduling margin under heavy CPU load.
            outer_margin = max(2.5, timeout_sec) if plugin.name.strip().lower() == "code_pytest" else 0.5
            deadline = time.monotonic() + timeout_sec + outer_margin
            pending = set(future_to_idx.keys())

            while pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                done, pending = concurrent.futures.wait(
                    pending,
                    timeout=remaining,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for fut in done:
                    idx = future_to_idx[fut]
                    try:
                        sc, ok, to, err = fut.result(timeout=0)
                        scores[idx] = float(sc) if math.isfinite(float(sc)) else 0.0
                        passed[idx] = bool(ok)
                        timed_out[idx] = bool(to)
                        errors[idx] = err
                    except Exception as exc:
                        scores[idx] = 0.0
                        passed[idx] = False
                        timed_out[idx] = False
                        errors[idx] = f"{type(exc).__name__}:{exc}"

            if pending:
                had_timeout = True
                for fut in pending:
                    idx = future_to_idx[fut]
                    fut.cancel()
                    scores[idx] = 0.0
                    passed[idx] = False
                    timed_out[idx] = True
                    errors[idx] = f"wall_clock_timeout:{timeout_sec}s"
        finally:
            if had_timeout:
                _force_kill_pool_workers(executor)
                executor.shutdown(wait=False, cancel_futures=True)
            else:
                executor.shutdown(wait=True, cancel_futures=True)

        return scores, passed, timed_out, errors

    def evaluate(
        self,
        completions: Sequence[str],
        metadatas: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> RewardBatchResult:
        """Evaluate all completions across configured reward plugins."""
        n = len(completions)
        metas: List[Dict[str, Any]] = (
            [dict(m) for m in metadatas] if metadatas is not None else [{} for _ in range(n)]
        )
        if len(metas) != n:
            raise ValueError(f"metadatas length ({len(metas)}) != completions length ({n})")

        total_weight = sum(max(0.0, float(p.weight)) for p in self.plugins) or 1.0
        agg_scores = [0.0] * n
        agg_passed = [True] * n
        timed_out_set: set[int] = set()
        agg_errors: List[Optional[str]] = [None] * n
        per_plugin: Dict[str, List[float]] = {}

        for plugin in self.plugins:
            sc, ok, to, errs = self._run_plugin_batch(plugin, completions, metas)
            per_plugin[plugin.name] = sc
            w = max(0.0, float(plugin.weight)) / total_weight
            for i in range(n):
                agg_scores[i] += w * sc[i]
                agg_passed[i] = agg_passed[i] and ok[i]
                if to[i]:
                    timed_out_set.add(i)
                if errs[i] and agg_errors[i] is None:
                    agg_errors[i] = f"{plugin.name}:{errs[i]}"

        return RewardBatchResult(
            scores=agg_scores,
            pass_flags=agg_passed if n > 0 else [],
            per_plugin_scores=per_plugin,
            timed_out_indices=sorted(timed_out_set),
            errors=agg_errors,
        )


def evaluate_rewards(
    completions: Sequence[str],
    metadatas: Optional[Sequence[Dict[str, Any]]] = None,
    *,
    plugins: Sequence[Union[str, PluginSpec]] = ("math_exact",),
    timeout_sec: float = 5.0,
    max_workers: Optional[int] = None,
) -> RewardBatchResult:
    """Convenience one-shot sandboxed reward evaluation helper."""
    verifier = RewardVerifier(plugins, max_workers=max_workers, default_timeout_sec=timeout_sec)
    return verifier.evaluate(completions, metadatas)
