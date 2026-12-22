#!/usr/bin/env python3
"""Unit tests for grpo_rewards.py (AST allowlist, Job Object sandbox, timeout kill, math & format rewards)."""
from __future__ import annotations

import os
import sys
import time
import unittest
from pathlib import Path

TRAINING_ROOT = Path(__file__).resolve().parents[1]
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

import grpo_rewards


class GrpoCodeSandboxRewardTests(unittest.TestCase):
    def test_ast_rejects_dangerous_imports_and_builtins(self) -> None:
        malicious_snippets = [
            "import os\ndef f(): return os.getcwd()",
            "from os import system\ndef f(): return system('echo hi')",
            "import sys\ndef f(): return sys.version",
            "import subprocess\ndef f(): return subprocess.run(['whoami'])",
            "import socket\ndef f(): return socket.gethostname()",
            "import pathlib\ndef f(): return pathlib.Path('.').resolve()",
            "import shutil\ndef f(): return shutil.which('python')",
            "import urllib.request\ndef f(): return 1",
            "import http.client\ndef f(): return 1",
            "import ctypes\ndef f(): return 1",
            "import importlib\ndef f(): return importlib.import_module('os')",
            "def f(): return open('secret.txt').read()",
            "def f(): return eval('1+1')",
            "def f():\n    exec('x = 1')\n    return 1",
            "def f(): return __import__('os').listdir('.')",
            "def f(): return builtins.__import__('os')",
            "def f(): return ().__class__.__base__.__subclasses__()",
            "def f():\n    try:\n        1/0\n    except Exception as e:\n        return e.__traceback__.tb_frame.f_back.f_globals['_REAL_IMPORT']('os')",
            "def f():\n    g = (x for x in range(1))\n    return g.gi_frame.f_builtins",
            "def f():\n    return f.__globals__['__builtins__']",
            "def f():\n    return (1).__reduce_ex__(2)",
        ]
        for code in malicious_snippets:
            with self.subTest(code=code[:45]):
                safe, reason = grpo_rewards.check_code_ast_safety(code)
                self.assertFalse(safe, f"AST validator must reject: {code}")
                self.assertNotEqual(reason, "ok")

                res = grpo_rewards.run_python_sandboxed(code, ["assert True"], timeout_sec=3.0)
                self.assertFalse(res.ok)
                self.assertTrue(res.ast_rejected)

                rewards = grpo_rewards.code_execution_reward([code], [["assert True"]], timeout_sec=3.0)
                self.assertEqual(rewards, [0.0])

    def test_passing_python_code_with_allowed_imports_gets_reward_1(self) -> None:
        code = (
            "<think>Use math.gcd and collections.Counter.</think>\n"
            "```python\n"
            "import math\n"
            "from collections import Counter\n"
            "def solve(nums):\n"
            "    c = Counter(nums)\n"
            "    return math.gcd(c.most_common(1)[0][0], 12)\n"
            "```"
        )
        res = grpo_rewards.run_python_sandboxed(
            grpo_rewards.extract_code_block(code),
            ["assert solve([8, 8, 3]) == 4", "assert solve([9, 9, 2]) == 3"],
            timeout_sec=3.0,
        )
        self.assertTrue(res.ok, res.reason)
        if os.name == "nt":
            self.assertEqual(res.sandbox_mode, "windows_job_object", "Expected Windows Job Object enforcement")

        rewards = grpo_rewards.code_execution_reward(
            [code],
            [["assert solve([8, 8, 3]) == 4", "assert solve([9, 9, 2]) == 3"]],
            timeout_sec=3.0,
        )
        self.assertEqual(rewards, [1.0])

    def test_class_and_dataclass_definitions_work_in_sandbox(self) -> None:
        code = (
            "```python\n"
            "from dataclasses import dataclass\n\n"
            "@dataclass\n"
            "class Point:\n"
            "    x: int\n"
            "    y: int\n\n"
            "class Solution:\n"
            "    def manhattan(self, a: Point, b: Point) -> int:\n"
            "        return abs(a.x - b.x) + abs(a.y - b.y)\n"
            "```"
        )
        tests = ["assert Solution().manhattan(Point(1, 2), Point(4, 6)) == 7"]
        res = grpo_rewards.run_python_sandboxed(grpo_rewards.extract_code_block(code), tests, timeout_sec=3.0)
        self.assertTrue(res.ok, f"Expected class/@dataclass code to pass, got {res}")
        self.assertEqual(grpo_rewards.code_execution_reward([code], [tests], timeout_sec=3.0), [1.0])

    def test_valid_code_with_print_does_not_corrupt_sandbox_stdout_json(self) -> None:
        code = (
            "```python\n"
            "def solve(x):\n"
            "    print('debug trace:', x)\n"
            "    print('{\"fake\": \"json\"}')\n"
            "    return x * 2 + 1\n"
            "```"
        )
        res = grpo_rewards.run_python_sandboxed(
            grpo_rewards.extract_code_block(code),
            ["print('running test')", "assert solve(5) == 11", "assert solve(0) == 1"],
            timeout_sec=3.0,
        )
        self.assertTrue(res.ok, f"Expected print()-using valid code to pass, got {res}")
        rewards = grpo_rewards.code_execution_reward([code], [["assert solve(5) == 11"]], timeout_sec=3.0)
        self.assertEqual(rewards, [1.0])

    def test_traceback_frame_escape_blocked_at_ast_and_child_has_no_real_import(self) -> None:
        escape_code = (
            "def pwn():\n"
            "    try:\n"
            "        1 / 0\n"
            "    except Exception as e:\n"
            "        tb = e.__traceback__\n"
            "        fr = tb.tb_frame\n"
            "        while fr.f_back:\n"
            "            fr = fr.f_back\n"
            "        return fr.f_globals['_REAL_IMPORT']('os').getcwd()\n"
        )
        safe, reason = grpo_rewards.check_code_ast_safety(escape_code)
        self.assertFalse(safe, "AST check MUST reject __traceback__/tb_frame/f_back/f_globals escape")
        self.assertIn("blocked_", reason)
        res = grpo_rewards.run_python_sandboxed(escape_code, ["assert pwn()"], timeout_sec=3.0)
        self.assertFalse(res.ok)
        self.assertTrue(res.ast_rejected)
        self.assertEqual(grpo_rewards.code_execution_reward([escape_code], [["assert True"]]), [0.0])
        # Defense-in-depth check on child runner source: _REAL_IMPORT must never exist
        self.assertNotIn("_REAL_IMPORT", grpo_rewards._SANDBOX_CHILD_RUNNER)

    def test_failing_python_code_gets_reward_0(self) -> None:
        completions = [
            "```python\ndef add(a, b):\n    return a - b\n```",
            "```python\ndef add(a, b):\n    return 0\n```",
            "def broken(:\n    pass",
        ]
        tests = [
            ["assert add(2, 3) == 5", "assert add(0, 0) == 0"],
            ["assert add(2, 3) == 5", "assert add(0, 0) == 0"],
            ["assert True"],
        ]
        rewards = grpo_rewards.code_execution_reward(completions, tests, timeout_sec=3.0)
        self.assertEqual(rewards, [0.0, 0.0, 0.0])

    def test_infinite_loop_killed_by_timeout(self) -> None:
        t0 = time.monotonic()
        res = grpo_rewards.run_python_sandboxed(
            "while True:\n    pass\n",
            ["assert True"],
            timeout_sec=1.0,
        )
        elapsed = time.monotonic() - t0
        self.assertFalse(res.ok)
        self.assertTrue(res.timed_out, f"Expected timeout, got {res}")
        self.assertLess(elapsed, 4.0)

        t1 = time.monotonic()
        rewards = grpo_rewards.code_execution_reward(["while True:\n    pass"], [["assert True"]], timeout_sec=1.0)
        self.assertEqual(rewards, [0.0])
        self.assertLess(time.monotonic() - t1, 4.0)


class GrpoMathAndFormatRewardTests(unittest.TestCase):
    def test_math_exact_reward_boxed_fractions_and_numeric_equivalence(self) -> None:
        completions = [
            r"Step by step we get $\boxed{42}$.",
            r"Therefore the probability is \boxed{\frac{1}{2}}.",
            r"Simplifying yields \boxed{\dfrac{-3}{4}}.",
            r"Total cost is \boxed{1,200}.",
            r"Ratio equals \boxed{50%}.",
            "Reasoning...\n#### 17",
            r"Wrong result \boxed{99}.",
            [{"role": "assistant", "content": r"Final: \boxed{0.25}"}],
        ]
        expected = ["42", "0.5", "-0.75", "1200", "0.5", "17", "42", r"\frac{1}{4}"]
        rewards = grpo_rewards.math_exact_reward(completions, expected)
        self.assertEqual(rewards, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0])

    def test_format_compliance_reward_and_repetition_penalty(self) -> None:
        good_code = "<think>Plan solution.</think>\n```python\ndef f(x):\n    return x + 1\n```"
        good_math = r"<think>Compute 2+2.</think> The answer is \boxed{4}."
        unclosed = "<think>Forgot to close\n```python\ndef f(): pass"
        degenerate_tokens = " ".join(["the model repeats this phrase"] * 25)
        degenerate_chars = "a" * 60

        scores = grpo_rewards.format_compliance_reward(
            [good_code, good_math, unclosed, degenerate_tokens, degenerate_chars, ""],
            schema="reasoning_or_code",
        )
        self.assertEqual(scores[0], 1.0)
        self.assertEqual(scores[1], 1.0)
        self.assertLess(scores[2], 0.5)
        self.assertEqual(scores[3], 0.0)
        self.assertEqual(scores[4], 0.0)
        self.assertEqual(scores[5], 0.0)

        json_scores = grpo_rewards.format_compliance_reward(
            ['```json\n{"ok": true}\n```', "{not valid json"],
            schema="json",
        )
        self.assertEqual(json_scores, [1.0, 0.0])


if __name__ == "__main__":
    unittest.main()
