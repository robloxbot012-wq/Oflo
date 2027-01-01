#!/usr/bin/env python3
"""Sandbox and scoring regressions for the Local Aide / AA eval grader."""
from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import eval_and_promote as ep
import probe_grader as g


class ProbeGraderSandboxTests(unittest.TestCase):
    def test_from_os_import_system_is_blocked(self) -> None:
        code = "from os import system\ndef f():\n    system('true')\n    return 1\n"
        self.assertIsNotNone(g._validate_ast_safety(ast.parse(code)))
        score, detail = g.grade_probe(
            {"check": {"type": "python_exec", "tests": ["assert f()==1"]}},
            code,
        )
        self.assertEqual(score, 0.0, detail)
        self.assertIn("sandbox_blocked", detail)

    def test_os_alias_system_is_blocked(self) -> None:
        code = "import os as o\ndef f():\n    o.system('true')\n    return 1\n"
        self.assertIsNotNone(g._validate_ast_safety(ast.parse(code)))
        score, detail = g.grade_probe(
            {"check": {"type": "python_exec", "tests": ["assert f()==1"]}},
            code,
        )
        self.assertEqual(score, 0.0, detail)

    def test_builtins_and_getattr_are_blocked(self) -> None:
        self.assertIsNotNone(g._validate_ast_safety(ast.parse("def f():\n    return __builtins__\n")))
        self.assertIsNotNone(g._validate_ast_safety(ast.parse("def f():\n    return getattr(f, 'x')\n")))

    def test_allowed_python_exec_still_passes(self) -> None:
        code = "def add(a, b):\n    return a + b\n"
        score, detail = g.grade_probe(
            {"check": {"type": "python_exec", "tests": ["assert add(2, 3) == 5"]}},
            code,
        )
        self.assertEqual(score, 1.0, detail)

    def test_eval_score_percent_does_not_inflate_one_percent(self) -> None:
        self.assertEqual(ep._eval_score_percent({"score": 1.0}), 1.0)
        self.assertEqual(ep._eval_score_percent({"score": 0.0}), 0.0)
        self.assertEqual(ep._eval_score_percent({"score": 80.0}), 80.0)
        self.assertEqual(ep._eval_score_percent({"score": 0.8}), 80.0)


if __name__ == "__main__":
    unittest.main()
