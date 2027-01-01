#!/usr/bin/env python3
"""Verifiable RL Reward Functions for GRPO with Hardened Sandbox.

Provides three deterministic, zero-cloud-API reward functions compatible with
``trl.GRPOTrainer`` and direct offline unit tests:
  1. ``code_execution_reward(completions, tests, timeout_sec=3.0)``:
     Static AST import/call allowlist + restricted child builtins + isolated
     subprocess (`python -I -S -B`) governed by a Windows Job Object
     (``CreateJobObjectW`` / ``JOBOBJECT_EXTENDED_LIMIT_INFORMATION`` with
     ``KILL_ON_JOB_CLOSE``, memory cap, and active-process cap) killing the
     entire child tree on timeout, with graceful non-Windows fallback.
  2. ``math_exact_reward(completions, expected_answers)``:
     Balanced ``\\boxed{...}`` extraction, LaTeX ``\\frac`` normalization, exact
     rational ``Fraction`` equivalence, numeric float tolerance, and normalized
     string comparison.
  3. ``format_compliance_reward(completions, schema="reasoning_or_code")``:
     Rewards clean structured reasoning tags / code fences and penalizes
     degenerate repetition.

Stdlib-only.
"""
from __future__ import annotations

import ast
import ctypes
import dataclasses
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Strict AST import allowlist — explicitly blocks os, sys, subprocess, socket,
# pathlib, shutil, urllib, http, ctypes, importlib, builtins, etc.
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

# Explicitly harmless protocol dunders allowed as attribute calls (e.g. super().__init__()).
# All other __*__ dunder attributes (__traceback__, __globals__, __subclasses__, __class__,
# __func__, __self__, __wrapped__, __reduce__, __reduce_ex__, etc.) are strictly blocked.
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

# Frame, traceback, generator, coroutine, async-generator, and code-object reflection prefixes.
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
        "tb_frame",
        "tb_next",
        "f_back",
        "f_globals",
        "f_locals",
        "f_builtins",
        "f_code",
        "gi_frame",
        "gi_code",
        "cr_frame",
        "cr_code",
        "ag_frame",
        "ag_code",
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
DEFAULT_ACTIVE_PROCESS_LIMIT = 1

_SANDBOX_CHILD_RUNNER = r"""
def _run_isolated():
    import builtins as _bi
    import io as _io
    import json as _json
    import sys as _sys

    _allowed_names = (
        "math", "itertools", "collections", "functools", "re", "json",
        "heapq", "bisect", "string", "typing", "dataclasses", "fractions", "decimal",
    )
    # Preload ONLY allowlisted stdlib modules so no real __import__ reference
    # survives anywhere in globals or locals during untrusted code execution.
    _preloaded = {}
    for _mod_name in _allowed_names:
        _preloaded[_mod_name] = _bi.__import__(_mod_name, None, None, (), 0)
    try:
        _preloaded["collections.abc"] = _bi.__import__("collections.abc", None, None, ("abc",), 0)
    except Exception:
        pass

    _safe_builtin_names = (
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
    _safe_builtins = {k: getattr(_bi, k) for k in _safe_builtin_names if hasattr(_bi, k)}
    _compile = _bi.compile
    _exec = _bi.exec
    _getattr = _bi.getattr
    _hasattr = _bi.hasattr
    _json_loads = _json.loads
    _json_dumps = _json.dumps
    _string_io = _io.StringIO
    _real_stdout = _sys.stdout
    _real_stderr = _sys.stderr
    _payload_text = _sys.stdin.read()

    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level != 0:
            raise ImportError("Relative imports are blocked in sandbox")
        full = str(name or "")
        top = full.split(".", 1)[0]
        if top not in _preloaded:
            raise ImportError(f"Import of {full!r} is blocked in sandbox")
        if full in _preloaded:
            mod = _preloaded[full]
        else:
            mod = _preloaded[top]
            for part in full.split(".")[1:]:
                if not _hasattr(mod, part):
                    raise ImportError(f"Submodule {full!r} is not available in sandbox")
                mod = _getattr(mod, part)
        if not fromlist:
            return _preloaded[top]
        return mod

    _safe_builtins["__import__"] = _safe_import

    # Scrub module globals and local refs to builtins/import/io/json before exec
    payload = _json_loads(_payload_text)
    code = payload["code"]
    tests = payload["tests"]
    code_obj = _compile(code, "<completion>", "exec")
    test_objs = [_compile(t, f"<test_{idx}>", "exec") for idx, t in enumerate(tests)]

    del _bi, _io, _json, _payload_text, payload, code, tests
    globals().clear()

    ns = {"__builtins__": _safe_builtins, "__name__": "__sandbox__"}
    _sys.stdout = _string_io()
    _sys.stderr = _string_io()
    result = None
    try:
        try:
            _exec(code_obj, ns, ns)
        except Exception as exc:
            result = {
                "status": "exec_failed",
                "passed": 0,
                "total": len(test_objs),
                "detail": f"{type(exc).__name__}: {exc}",
            }
        if result is None:
            passed = 0
            first_err = ""
            for t_obj in test_objs:
                try:
                    _exec(t_obj, ns, ns)
                    passed += 1
                except Exception as exc:
                    if not first_err:
                        first_err = f"{type(exc).__name__}: {exc}"
            result = {
                "status": "ok" if passed == len(test_objs) else "test_failed",
                "passed": passed,
                "total": len(test_objs),
                "detail": "ok" if passed == len(test_objs) else f"{passed}/{len(test_objs)} ({first_err})",
            }
    finally:
        _sys.stdout = _real_stdout
        _sys.stderr = _real_stderr

    _real_stdout.write(_json_dumps(result))
    _real_stdout.flush()

_run_isolated()
"""


@dataclasses.dataclass(frozen=True)
class SandboxRunResult:
    ok: bool
    passed: int
    total: int
    reason: str
    timed_out: bool = False
    ast_rejected: bool = False
    sandbox_mode: str = "subprocess"


# ---------------------------------------------------------------------------
# Windows Job Object ctypes bindings (safe on 64-bit & 32-bit Windows)
# ---------------------------------------------------------------------------
if os.name == "nt":
    from ctypes import wintypes

    _JobObjectExtendedLimitInformation = 9
    _JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
    _JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
    _JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    _PROCESS_SET_QUOTA = 0x0100
    _PROCESS_TERMINATE = 0x0001
    _CREATE_NO_WINDOW = 0x08000000

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _kernel32.TerminateJobObject.restype = wintypes.BOOL
    _kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL


class _WindowsJobSandbox:
    """RAII wrapper around a Windows Job Object with memory & active-process limits."""

    def __init__(
        self,
        memory_limit_bytes: int = DEFAULT_MEMORY_LIMIT_BYTES,
        active_process_limit: int = DEFAULT_ACTIVE_PROCESS_LIMIT,
    ) -> None:
        self._handle: Optional[int] = None
        self.active: bool = False
        if os.name != "nt":
            return
        try:
            job = _kernel32.CreateJobObjectW(None, None)
            if not job:
                return
            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = (
                _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                | _JOB_OBJECT_LIMIT_ACTIVE_PROCESS
                | _JOB_OBJECT_LIMIT_PROCESS_MEMORY
                | _JOB_OBJECT_LIMIT_JOB_MEMORY
            )
            info.BasicLimitInformation.ActiveProcessLimit = max(1, int(active_process_limit))
            info.ProcessMemoryLimit = max(32 * 1024 * 1024, int(memory_limit_bytes))
            info.JobMemoryLimit = max(32 * 1024 * 1024, int(memory_limit_bytes))
            ok = _kernel32.SetInformationJobObject(
                job,
                _JobObjectExtendedLimitInformation,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if not ok:
                _kernel32.CloseHandle(job)
                return
            self._handle = int(job)
            self.active = True
        except Exception:
            self.close()

    def assign(self, proc: subprocess.Popen[bytes]) -> bool:
        if os.name != "nt" or not self._handle:
            return False
        proc_handle: Optional[int] = None
        need_close = False
        try:
            raw_h = getattr(proc, "_handle", None)
            if raw_h is not None:
                proc_handle = int(raw_h)
            else:
                opened = _kernel32.OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, int(proc.pid))
                if not opened:
                    return False
                proc_handle = int(opened)
                need_close = True
            return bool(_kernel32.AssignProcessToJobObject(self._handle, proc_handle))
        except Exception:
            return False
        finally:
            if need_close and proc_handle:
                try:
                    _kernel32.CloseHandle(proc_handle)
                except Exception:
                    pass

    def terminate(self) -> None:
        if os.name == "nt" and self._handle:
            try:
                _kernel32.TerminateJobObject(self._handle, 1)
            except Exception:
                pass

    def close(self) -> None:
        if os.name == "nt" and self._handle:
            h = self._handle
            self._handle = None
            self.active = False
            try:
                _kernel32.CloseHandle(h)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Completion extraction & AST safety validator
# ---------------------------------------------------------------------------
def _extract_completion_text(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        return str(item.get("content") or item.get("text") or "")
    if isinstance(item, list):
        parts = [
            str(m.get("content") or "")
            for m in item
            if isinstance(m, dict) and str(m.get("role") or "assistant").lower() == "assistant"
        ]
        if parts:
            return parts[-1]
        return "\n".join(str(m.get("content") or m) if isinstance(m, dict) else str(m) for m in item)
    return str(item or "")


def extract_code_block(text: str) -> str:
    """Extract Python code from the last fenced block, or fall back to raw text."""
    s = text or ""
    # Strip <think>...</think> reasoning preamble if present before searching for code
    s_clean = re.sub(r"<think>[\s\S]*?</think>", "", s, flags=re.IGNORECASE).strip() or s
    matches = re.findall(r"```(?:python3?|py)?\s*\n(.*?)```", s_clean, flags=re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()
    return s_clean.strip()


def _extract_any_fenced_block(text: str) -> str:
    s = text or ""
    matches = re.findall(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", s, flags=re.DOTALL)
    if matches:
        return matches[-1].strip()
    return s.strip()


def check_code_ast_safety(code: str) -> Tuple[bool, str]:
    """Validate Python source against the strict GRPO AST import/call allowlist."""
    if not code or not code.strip():
        return False, "empty_code"
    if len(code.encode("utf-8", errors="ignore")) > MAX_CODE_BYTES:
        return False, "code_too_large"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error: {exc.msg}"

    node_count = 0
    for node in ast.walk(tree):
        node_count += 1
        if node_count > MAX_AST_NODES:
            return False, "ast_too_complex"

        if isinstance(node, ast.Import):
            for alias in node.names:
                top = (alias.name or "").split(".", 1)[0]
                if top not in ALLOWED_IMPORTS:
                    return False, f"blocked_import: {alias.name}"

        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                return False, "blocked_relative_import"
            top = (node.module or "").split(".", 1)[0]
            if top not in ALLOWED_IMPORTS:
                return False, f"blocked_import: {node.module}"

        elif isinstance(node, ast.Name):
            if node.id in BLOCKED_NAME_REFS:
                return False, f"blocked_name: {node.id}"

        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr in BLOCKED_ATTR_NAMES:
                return False, f"blocked_attribute: {attr}"
            if attr.startswith("__") and attr.endswith("__") and attr not in ALLOWED_DUNDER_ATTRS:
                return False, f"blocked_dunder_attribute: {attr}"
            if attr.startswith(BLOCKED_ATTR_PREFIXES):
                return False, f"blocked_frame_attribute: {attr}"

        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in BLOCKED_CALL_NAMES:
                return False, f"blocked_call: {fn.id}"
            if isinstance(fn, ast.Attribute):
                attr = fn.attr
                if attr in BLOCKED_ATTR_NAMES or attr.startswith(BLOCKED_ATTR_PREFIXES):
                    return False, f"blocked_call_attr: {attr}"
                if attr.startswith("__") and attr.endswith("__") and attr not in ALLOWED_DUNDER_ATTRS:
                    return False, f"blocked_call_dunder: {attr}"

    return True, "ok"


def _kill_process_tree_fallback(proc: subprocess.Popen[bytes]) -> None:
    try:
        if proc.poll() is not None:
            return
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=3,
                check=False,
            )
        proc.kill()
    except Exception:
        pass


def run_python_sandboxed(
    code: str,
    tests: Sequence[str],
    timeout_sec: float = 3.0,
    memory_limit_bytes: int = DEFAULT_MEMORY_LIMIT_BYTES,
) -> SandboxRunResult:
    """Execute ``code`` + ``tests`` in an AST-checked, Job-Object-governed isolated subprocess."""
    test_list = [str(t) for t in tests if str(t).strip()]
    if not test_list:
        return SandboxRunResult(ok=False, passed=0, total=0, reason="no_tests")

    safe, reason = check_code_ast_safety(code)
    if not safe:
        return SandboxRunResult(
            ok=False,
            passed=0,
            total=len(test_list),
            reason=reason,
            ast_rejected=True,
            sandbox_mode="ast_blocked",
        )

    payload = json.dumps({"code": code, "tests": test_list}, ensure_ascii=False).encode("utf-8")
    clean_env: Dict[str, str] = {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    if os.name == "nt":
        for k in ("SystemRoot", "WINDIR"):
            if os.environ.get(k):
                clean_env[k] = os.environ[k]

    job: Optional[_WindowsJobSandbox] = None
    sandbox_mode = "subprocess"
    with tempfile.TemporaryDirectory(prefix="oflo_grpo_sbx_") as tmpdir:
        popen_kwargs: Dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "cwd": tmpdir,
            "env": clean_env,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = _CREATE_NO_WINDOW
        else:
            popen_kwargs["start_new_session"] = True

        # On Windows `uv` venvs, `sys.executable` is a trampoline that spawns `sys._base_executable`
        # as a second process, which violates `ActiveProcessLimit = 1` (os error 1816). Since we
        # run isolated (`-I -S -B`), invoke the real base interpreter directly when available.
        base_exe = getattr(sys, "_base_executable", None)
        sandbox_python = (
            base_exe
            if (isinstance(base_exe, str) and base_exe and os.path.isfile(base_exe))
            else sys.executable
        )
        proc = subprocess.Popen(
            [sandbox_python, "-I", "-S", "-B", "-c", _SANDBOX_CHILD_RUNNER],
            **popen_kwargs,
        )
        try:
            if os.name == "nt":
                job = _WindowsJobSandbox(
                    memory_limit_bytes=memory_limit_bytes,
                    active_process_limit=DEFAULT_ACTIVE_PROCESS_LIMIT,
                )
                if job.active and job.assign(proc):
                    sandbox_mode = "windows_job_object"
                else:
                    sandbox_mode = "windows_subprocess"

            try:
                stdout_b, stderr_b = proc.communicate(input=payload, timeout=max(0.1, float(timeout_sec)))
            except subprocess.TimeoutExpired:
                if job is not None:
                    job.terminate()
                _kill_process_tree_fallback(proc)
                try:
                    proc.communicate(timeout=1.0)
                except Exception:
                    pass
                return SandboxRunResult(
                    ok=False,
                    passed=0,
                    total=len(test_list),
                    reason=f"timeout:{timeout_sec}s",
                    timed_out=True,
                    sandbox_mode=sandbox_mode,
                )
        finally:
            if job is not None:
                job.terminate()
                job.close()
            _kill_process_tree_fallback(proc)
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass

    raw_out = (stdout_b or b"")[:MAX_OUTPUT_BYTES].decode("utf-8", errors="replace").strip()
    if not raw_out:
        err_txt = (stderr_b or b"")[:512].decode("utf-8", errors="replace").strip()
        return SandboxRunResult(
            ok=False,
            passed=0,
            total=len(test_list),
            reason=f"empty_output: {err_txt or f'rc={proc.returncode}'}",
            sandbox_mode=sandbox_mode,
        )
    try:
        res = json.loads(raw_out)
    except json.JSONDecodeError:
        return SandboxRunResult(
            ok=False,
            passed=0,
            total=len(test_list),
            reason="invalid_sandbox_json",
            sandbox_mode=sandbox_mode,
        )

    passed = int(res.get("passed", 0) or 0)
    total = int(res.get("total", len(test_list)) or len(test_list))
    ok = bool(res.get("status") == "ok" and passed == total and total > 0)
    return SandboxRunResult(
        ok=ok,
        passed=passed,
        total=total,
        reason=str(res.get("detail") or res.get("status") or "unknown"),
        sandbox_mode=sandbox_mode,
    )


def _normalize_test_batches(n_completions: int, tests: Any) -> List[List[str]]:
    if n_completions <= 0:
        return []
    if isinstance(tests, str):
        return [[tests] for _ in range(n_completions)]
    if isinstance(tests, Sequence):
        if len(tests) == 0:
            return [[] for _ in range(n_completions)]
        if n_completions == 1 and all(isinstance(x, str) for x in tests):
            return [[str(x) for x in tests]]
        if len(tests) == n_completions:
            out: List[List[str]] = []
            for item in tests:
                if isinstance(item, str):
                    out.append([item])
                elif isinstance(item, Sequence):
                    out.append([str(x) for x in item])
                else:
                    out.append([])
            return out
        # Broadcast single test list to all completions (common in GRPO generation groups)
        if all(isinstance(x, str) for x in tests):
            shared = [str(x) for x in tests]
            return [shared for _ in range(n_completions)]
        # Cycle/pad if lengths differ
        out = []
        for i in range(n_completions):
            item = tests[i % len(tests)]
            out.append([item] if isinstance(item, str) else [str(x) for x in item])
        return out
    return [[] for _ in range(n_completions)]


def code_execution_reward(
    completions: Sequence[Any],
    tests: Any,
    timeout_sec: float = 3.0,
    partial_credit: bool = False,
    **kwargs: Any,
) -> List[float]:
    """GRPO verifiable coding reward: 1.0 when all tests pass in sandbox, 0.0 on fail/AST block/timeout."""
    comp_texts = [_extract_completion_text(c) for c in completions]
    test_batches = _normalize_test_batches(len(comp_texts), tests)
    rewards: List[float] = []
    for text, t_list in zip(comp_texts, test_batches):
        code = extract_code_block(text)
        res = run_python_sandboxed(code, t_list, timeout_sec=timeout_sec)
        if res.ok:
            rewards.append(1.0)
        elif partial_credit and not res.ast_rejected and not res.timed_out and res.total > 0 and res.passed > 0:
            rewards.append(round(res.passed / res.total, 4))
        else:
            rewards.append(0.0)
    return rewards


# ---------------------------------------------------------------------------
# Math exact equivalence reward
# ---------------------------------------------------------------------------
def _extract_last_boxed(text: str) -> Optional[str]:
    """Extract content of the last balanced ``\\boxed{...}`` expression."""
    s = text or ""
    idx = s.rfind("\\boxed{")
    if idx < 0:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    pos = start
    while pos < len(s) and depth > 0:
        ch = s[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    return s[start : pos - 1].strip()


def _replace_latex_fracs(expr: str) -> str:
    """Replace balanced ``\\frac{num}{den}`` / ``\\dfrac`` / ``\\tfrac`` with ``(num)/(den)``."""
    out = expr
    pattern = re.compile(r"\\(?:d|t)?frac\s*\{")
    while True:
        m = pattern.search(out)
        if not m:
            break
        # Parse numerator
        i = m.end()
        depth = 1
        while i < len(out) and depth > 0:
            if out[i] == "{":
                depth += 1
            elif out[i] == "}":
                depth -= 1
            i += 1
        if depth != 0:
            break
        num = out[m.end() : i - 1].strip()
        # Skip whitespace before denominator '{'
        j = i
        while j < len(out) and out[j].isspace():
            j += 1
        if j >= len(out) or out[j] != "{":
            break
        k = j + 1
        depth = 1
        while k < len(out) and depth > 0:
            if out[k] == "{":
                depth += 1
            elif out[k] == "}":
                depth -= 1
            k += 1
        if depth != 0:
            break
        den = out[j + 1 : k - 1].strip()
        out = out[: m.start()] + f"({num})/({den})" + out[k:]
    return out


def extract_math_answer(text: str) -> str:
    s = (text or "").strip()
    if not s:
        return ""
    boxed = _extract_last_boxed(s)
    if boxed is not None:
        return boxed
    m_gsm = re.findall(r"####\s*([^\n]+)", s)
    if m_gsm:
        return m_gsm[-1].strip()
    m_final = re.findall(r"(?i)(?:final\s+answer|answer)\s*[:=]\s*([^\n]+)", s)
    if m_final:
        return m_final[-1].strip()
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _normalize_math_str(ans: str) -> str:
    s = (ans or "").strip()
    # Unwrap nested \boxed{} if present
    boxed = _extract_last_boxed(s)
    if boxed is not None:
        s = boxed
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\ ", "")
    s = s.replace("\u2212", "-").replace("\u2013", "-")
    s = _replace_latex_fracs(s)
    s = s.strip().strip("$").strip()
    s = s.rstrip(".,;:")
    # Remove thousands commas inside digits (e.g., 1,234 -> 1234)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    # Strip outer matching parentheses if whole expression is wrapped
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        depth = 0
        wraps_all = True
        for idx, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx != len(s) - 1:
                    wraps_all = False
                    break
        if wraps_all and depth == 0:
            s = s[1:-1].strip()
        else:
            break
    return re.sub(r"\s+", " ", s).strip()


def _parse_exact_fraction(norm: str) -> Optional[Fraction]:
    s = norm.replace(" ", "")
    if not s:
        return None
    is_pct = False
    if s.endswith("%"):
        is_pct = True
        s = s[:-1]
    # Remove redundant parens around numeric numerator/denominator: (-3)/(4) -> -3/4
    m_frac = re.fullmatch(r"\(?([-+]?\d+(?:\.\d+)?)\)?/\(?([-+]?\d+(?:\.\d+)?)\)?", s)
    try:
        if m_frac:
            num = Fraction(m_frac.group(1))
            den = Fraction(m_frac.group(2))
            if den == 0:
                return None
            val = num / den
        elif re.fullmatch(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)", s):
            val = Fraction(s)
        else:
            return None
        return (val / 100) if is_pct else val
    except (ValueError, ZeroDivisionError):
        return None


def _parse_float(norm: str) -> Optional[float]:
    s = norm.replace(" ", "")
    if not s:
        return None
    is_pct = False
    if s.endswith("%"):
        is_pct = True
        s = s[:-1]
    try:
        v = float(s)
        if not math.isfinite(v):
            return None
        return (v / 100.0) if is_pct else v
    except ValueError:
        return None


def math_answers_equivalent(predicted: str, expected: str) -> bool:
    p_norm = _normalize_math_str(predicted)
    e_norm = _normalize_math_str(expected)
    if not p_norm or not e_norm:
        return False
    if p_norm.lower() == e_norm.lower():
        return True
    fp = _parse_exact_fraction(p_norm)
    fe = _parse_exact_fraction(e_norm)
    if fp is not None and fe is not None:
        return fp == fe
    fl_p = float(fp) if fp is not None else _parse_float(p_norm)
    fl_e = float(fe) if fe is not None else _parse_float(e_norm)
    if fl_p is not None and fl_e is not None:
        return math.isclose(fl_p, fl_e, rel_tol=1e-6, abs_tol=1e-9)
    # Compact space-free fallback (e.g. "x + 1" vs "x+1")
    return p_norm.replace(" ", "").lower() == e_norm.replace(" ", "").lower()


def math_exact_reward(
    completions: Sequence[Any],
    expected_answers: Sequence[Any],
    **kwargs: Any,
) -> List[float]:
    """GRPO verifiable math reward: 1.0 for exact/numeric/fraction equivalence, else 0.0."""
    comp_texts = [_extract_completion_text(c) for c in completions]
    if isinstance(expected_answers, str):
        exp_list = [expected_answers] * len(comp_texts)
    else:
        exp_seq = list(expected_answers)
        exp_list = [str(exp_seq[i % len(exp_seq)]) for i in range(len(comp_texts))] if exp_seq else [""] * len(comp_texts)

    rewards: List[float] = []
    for text, exp in zip(comp_texts, exp_list):
        pred = extract_math_answer(text)
        exp_clean = extract_math_answer(exp) if ("\\boxed{" in exp or "####" in exp) else exp
        rewards.append(1.0 if math_answers_equivalent(pred, exp_clean) else 0.0)
    return rewards


# ---------------------------------------------------------------------------
# Format compliance & anti-repetition reward
# ---------------------------------------------------------------------------
def _repetition_penalty(text: str) -> float:
    """Return penalty in [0.0, 1.0] where 1.0 means severe degenerate repetition."""
    s = (text or "").strip()
    if not s:
        return 1.0
    # 1. Long identical character run (e.g. "aaaaaaaaaaaa...")
    if re.search(r"(.)\1{19,}", s):
        return 1.0
    # 2. Repeated lines
    lines = [ln.strip() for ln in s.splitlines() if len(ln.strip()) >= 8]
    if len(lines) >= 6:
        top_line_cnt = Counter(lines).most_common(1)[0][1]
        if top_line_cnt >= 4 and (top_line_cnt / len(lines)) >= 0.45:
            return 1.0
    # 3. Low 4-gram diversity on longer responses
    tokens = re.findall(r"\S+", s.lower())
    if len(tokens) >= 24:
        ngrams = [tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)]
        unique_ratio = len(set(ngrams)) / max(1, len(ngrams))
        if unique_ratio < 0.30:
            return 1.0
        if unique_ratio < 0.50:
            return round((0.50 - unique_ratio) / 0.20, 4)
    return 0.0


def format_compliance_reward(
    completions: Sequence[Any],
    schema: str = "reasoning_or_code",
    **kwargs: Any,
) -> List[float]:
    """Reward clean structured formatting (tags/code fences/boxed/json) & penalize repetition."""
    mode = (schema or "reasoning_or_code").strip().lower()
    rewards: List[float] = []

    for item in completions:
        text = _extract_completion_text(item).strip()
        if not text:
            rewards.append(0.0)
            continue

        rep_pen = _repetition_penalty(text)
        if rep_pen >= 0.99:
            rewards.append(0.0)
            continue

        fence_count = text.count("```")
        has_balanced_fence = fence_count >= 2 and (fence_count % 2 == 0)
        has_code_body = bool(re.search(r"```[a-zA-Z0-9_+-]*\s*\n.+?```", text, flags=re.DOTALL))
        has_think_open = "<think>" in text.lower()
        has_think_close = "</think>" in text.lower()
        balanced_think = (has_think_open == has_think_close) and (
            not has_think_open or text.lower().find("<think>") < text.lower().find("</think>")
        )
        has_boxed = _extract_last_boxed(text) is not None

        score = 0.0
        if mode == "code":
            if has_balanced_fence and has_code_body:
                score = 1.0
            elif fence_count % 2 == 1:
                score = 0.1
            else:
                score = 0.25
        elif mode in ("math", "reasoning"):
            if has_boxed and balanced_think:
                score = 1.0
            elif has_boxed:
                score = 0.8
            elif has_think_open and balanced_think:
                score = 0.7
            else:
                score = 0.2
        elif mode == "json":
            candidate = _extract_any_fenced_block(text) if has_balanced_fence else text
            try:
                json.loads(candidate)
                score = 1.0
            except json.JSONDecodeError:
                score = 0.0
        else:  # "reasoning_or_code"
            if not balanced_think or (fence_count % 2 == 1):
                score = 0.2
            elif (has_balanced_fence and has_code_body) or has_boxed or (has_think_open and balanced_think):
                score = 1.0
            elif len(text) >= 12:
                score = 0.5
            else:
                score = 0.2

        final_score = max(0.0, min(1.0, round(score * (1.0 - rep_pen), 4)))
        rewards.append(final_score)

    return rewards
