/**
 * deterministic-parsers.mjs — Zero-LLM (<15ms) structured build/test/lint/git parsers,
 * deterministic UI labels (replaces blocking 2nd LLM call), and 9/9 stack-trace errors-first distiller.
 */

import { basename } from "node:path";

const ANSI_RE = /\x1b\[[0-9;?]*[ -/]*[@-~]/g;

export function stripAnsi(text) {
  return String(text ?? "").replace(ANSI_RE, "");
}

function trimLine(line, maxLen = 220) {
  const s = String(line || "").trimEnd();
  return s.length > maxLen ? s.slice(0, maxLen - 3) + "..." : s;
}

function dedupeKeepOrder(items, maxItems = 40) {
  const out = [];
  const seen = new Set();
  for (const item of items) {
    const key = item.trim();
    if (!key || seen.has(key)) continue;
    seen.add(key);
    out.push(item);
    if (out.length >= maxItems) break;
  }
  return out;
}

// ── 1. 0-LLM Structured Command Output Parsers ──────────────────────────────

function parseDotnet(lines, exitCode) {
  const errors = [];
  let warningCount = 0;
  const failedTests = [];
  const summaryLines = [];

  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    if (/\berror\s+(?:CS|MSB|NU|NETSDK|SYSLIB|IL|CA|IDE)\d+\b/i.test(l) || /:\s+error\s+[A-Z]+\d+:/i.test(l)) {
      errors.push(trimLine(l));
    } else if (/\bwarning\s+(?:CS|MSB|NU|CA)\d+\b/i.test(l)) {
      warningCount++;
    } else if (/^\s*Failed\s+\S+/i.test(l) && !/^\s*Failed!/i.test(l)) {
      failedTests.push(trimLine(l));
      for (let j = i + 1; j <= Math.min(lines.length - 1, i + 4); j++) {
        const sub = lines[j].trim();
        if (/^(?:Error Message:|Stack Trace:|Expected:|Actual:|Assert\.|at\s+)/i.test(sub)) {
          failedTests.push("  " + trimLine(sub, 180));
        }
      }
    } else if (/(?:Passed!|Failed!)\s+-\s+Failed:\s*\d+/i.test(l) || /^\s*(?:Build succeeded\.|Build FAILED\.|\d+\s+Error\(s\)|\d+\s+Warning\(s\)|Total tests:\s*\d+)/i.test(l)) {
      summaryLines.push(trimLine(l));
    }
  }

  if (summaryLines.length === 0 && errors.length === 0 && failedTests.length === 0) return null;
  const parts = [`[0-LLM dotnet exit=${exitCode}]`];
  if (summaryLines.length > 0) parts.push(...dedupeKeepOrder(summaryLines, 6));
  else if (warningCount > 0) parts.push(`Warnings: ${warningCount}`);
  if (errors.length > 0) {
    parts.push(`Errors (${errors.length}):`);
    parts.push(...dedupeKeepOrder(errors, 20));
  }
  if (failedTests.length > 0) {
    parts.push("Failed tests:");
    parts.push(...dedupeKeepOrder(failedTests, 25));
  }
  return { matched: true, parser: "dotnet", summary: parts.join("\n").slice(0, 2400) };
}

function parseCargo(lines, exitCode) {
  const errors = [];
  const failedTests = [];
  const summaryLines = [];
  let warnCount = 0;

  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    if (/^\s*error(?:\[E\d+\])?:/i.test(l)) {
      errors.push(trimLine(l));
      for (let j = i + 1; j <= Math.min(lines.length - 1, i + 3); j++) {
        if (/^\s*-->\s+\S+:\d+:\d+/.test(lines[j]) || /^\s*\|\s+\^/.test(lines[j])) {
          errors.push(trimLine(lines[j]));
        }
      }
    } else if (/^\s*warning(?:\[[^\]]+\])?:/i.test(l)) {
      warnCount++;
    } else if (/^test\s+\S+\s+\.\.\.\s+FAILED\b/.test(l) || /thread\s+'[^']+'\s+panicked\s+at/i.test(l)) {
      failedTests.push(trimLine(l));
      if (i + 1 < lines.length && /assertion|left:|right:|panicked/i.test(lines[i + 1])) {
        failedTests.push("  " + trimLine(lines[i + 1]));
      }
    } else if (/^test result:\s+(?:ok|FAILED)\./i.test(l) || /^\s*Finished\s+`?\w+`?\s+profile/i.test(l) || /^\s*error:\s+could not compile/i.test(l)) {
      summaryLines.push(trimLine(l));
    }
  }

  if (summaryLines.length === 0 && errors.length === 0 && failedTests.length === 0) return null;
  const parts = [`[0-LLM cargo exit=${exitCode}]`];
  if (summaryLines.length > 0) parts.push(...dedupeKeepOrder(summaryLines, 8));
  if (warnCount > 0 && exitCode === 0) parts.push(`Warnings: ${warnCount}`);
  if (errors.length > 0) {
    parts.push("Compiler errors:");
    parts.push(...dedupeKeepOrder(errors, 24));
  }
  if (failedTests.length > 0) {
    parts.push("Failures/panics:");
    parts.push(...dedupeKeepOrder(failedTests, 24));
  }
  return { matched: true, parser: "cargo", summary: parts.join("\n").slice(0, 2400) };
}

function parsePytest(lines, exitCode) {
  const failures = [];
  const summaryLines = [];
  let inShortSummary = false;

  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    if (/^=+\s*short test summary info\s*=+/i.test(l)) {
      inShortSummary = true;
      continue;
    }
    if (/^=+\s*\d+\s+(?:passed|failed|error|skipped)/i.test(l) || /^\d+\s+(?:passed|failed|error).*in\s+[\d.]+s/i.test(l)) {
      inShortSummary = false;
      summaryLines.push(trimLine(l));
      continue;
    }
    if (inShortSummary && /^(?:FAILED|ERROR)\s+/.test(l)) {
      failures.push(trimLine(l));
    } else if (/^(?:FAILED|ERROR)\s+\S+::/.test(l)) {
      failures.push(trimLine(l));
    } else if (/^E\s+(?:AssertionError|assert\b|[A-Za-z_]*Error:|[A-Za-z_]*Exception:)/.test(l)) {
      failures.push(trimLine(l));
    } else if (/^File\s+"[^"]+",\s+line\s+\d+/.test(l.trim())) {
      failures.push(trimLine(l));
    }
  }

  if (summaryLines.length === 0 && failures.length === 0) return null;
  const parts = [`[0-LLM pytest exit=${exitCode}]`];
  if (summaryLines.length > 0) parts.push(...dedupeKeepOrder(summaryLines, 4));
  if (failures.length > 0) {
    parts.push("Failures:");
    parts.push(...dedupeKeepOrder(failures, 24));
  }
  return { matched: true, parser: "pytest", summary: parts.join("\n").slice(0, 2400) };
}

function parseNodeTest(lines, exitCode) {
  const failures = [];
  const summaryLines = [];

  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    if (/^\s*(?:ℹ|#)\s*(?:tests|suites|pass|fail|cancelled|skipped|todo|duration_ms)\s+\d+/i.test(l)) {
      summaryLines.push(trimLine(l));
    } else if (/^\s*(?:not ok\s+\d+|✖\s+|✕\s+)/.test(l)) {
      failures.push(trimLine(l));
      for (let j = i + 1; j <= Math.min(lines.length - 1, i + 4); j++) {
        if (/AssertionError|ERR_ASSERTION|actual:|expected:|at\s+.*:\d+:\d+|error:/i.test(lines[j])) {
          failures.push("  " + trimLine(lines[j], 180));
        }
      }
    }
  }

  if (summaryLines.length === 0 && failures.length === 0) return null;
  const parts = [`[0-LLM node-test exit=${exitCode}]`];
  if (summaryLines.length > 0) parts.push(...summaryLines.slice(-8));
  if (failures.length > 0) {
    parts.push("Failures:");
    parts.push(...dedupeKeepOrder(failures, 24));
  }
  return { matched: true, parser: "node-test", summary: parts.join("\n").slice(0, 2400) };
}

function parseVitestJest(lines, exitCode) {
  const failures = [];
  const summaryLines = [];

  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    if (/^\s*(?:Test Files|Test Suites:|Tests:|Snapshots:|Time:|Duration)\s+/i.test(l)) {
      summaryLines.push(trimLine(l));
    } else if (/^\s*(?:FAIL\s+\S+|●\s+|×\s+|✕\s+|AssertionError:|Expected:|Received:)/.test(l)) {
      failures.push(trimLine(l));
    }
  }

  if (summaryLines.length === 0 && failures.length === 0) return null;
  const parts = [`[0-LLM vitest/jest exit=${exitCode}]`];
  if (summaryLines.length > 0) parts.push(...summaryLines.slice(-6));
  if (failures.length > 0) {
    parts.push("Failures:");
    parts.push(...dedupeKeepOrder(failures, 24));
  }
  return { matched: true, parser: "vitest-jest", summary: parts.join("\n").slice(0, 2400) };
}

function parseTsc(lines, exitCode) {
  const diags = [];
  for (const l of lines) {
    if (/\(\d+,\d+\):\s*error\s+TS\d+:/i.test(l) || /:\d+:\d+\s*-\s*error\s+TS\d+:/i.test(l)) {
      diags.push(trimLine(l));
    }
  }
  if (diags.length === 0 && exitCode === 0) {
    return { matched: true, parser: "tsc", summary: "[0-LLM tsc exit=0] 0 TypeScript errors." };
  }
  if (diags.length === 0) return null;
  return {
    matched: true,
    parser: "tsc",
    summary: `[0-LLM tsc exit=${exitCode}] ${diags.length} error(s):\n${dedupeKeepOrder(diags, 25).join("\n")}`.slice(0, 2400),
  };
}

function parseEslintRuff(lines, exitCode, tool) {
  const issues = [];
  const summaries = [];
  for (const l of lines) {
    if (/^\s*\S+:\d+:\d+:\s*[A-Z]\d+/.test(l) || /^\s*\d+:\d+\s+(?:error|warning)\s+/.test(l) || /^(?:[A-Za-z]:)?[^\s].*\.(?:[jt]sx?|mjs|cjs|py)$/.test(l.trim())) {
      issues.push(trimLine(l));
    } else if (/^Found\s+\d+\s+error/i.test(l) || /^\s*[✖✗]\s+\d+\s+problem/i.test(l) || /^All checks passed/i.test(l)) {
      summaries.push(trimLine(l));
    }
  }
  if (exitCode === 0 && issues.length === 0) {
    return { matched: true, parser: tool, summary: `[0-LLM ${tool} exit=0] ${summaries[0] || "All checks passed (0 errors)."}` };
  }
  if (issues.length === 0 && summaries.length === 0) return null;
  const parts = [`[0-LLM ${tool} exit=${exitCode}]`];
  if (summaries.length > 0) parts.push(...summaries.slice(-3));
  if (issues.length > 0) parts.push(...dedupeKeepOrder(issues, 25));
  return { matched: true, parser: tool, summary: parts.join("\n").slice(0, 2400) };
}

function parseGit(command, lines, exitCode) {
  if (exitCode !== 0) return null;
  const nonEmpty = lines.filter((l) => l.trim().length > 0);
  if (/\bgit\b.*\bstatus\b/i.test(command)) {
    const body = nonEmpty.length === 0 ? "(clean working tree)" : nonEmpty.slice(0, 40).join("\n");
    return { matched: true, parser: "git-status", summary: `[0-LLM git-status exit=0] (${nonEmpty.length} line(s))\n${body}`.slice(0, 2400) };
  }
  if (/\bgit\b.*\bdiff\b.*--(?:stat|shortstat|name-only|name-status)\b/i.test(command)) {
    const body = nonEmpty.length === 0 ? "(no diff)" : nonEmpty.slice(0, 40).join("\n");
    return { matched: true, parser: "git-diff-stat", summary: `[0-LLM git-diff-stat exit=0]\n${body}`.slice(0, 2400) };
  }
  return null;
}

/**
 * Attempt deterministic <15ms 0-LLM parsing for known build/test/lint/git commands.
 *
 * @param {string} command
 * @param {string} rawText
 * @param {number} [exitCode=0]
 * @returns {{ matched: boolean, parser?: string, summary?: string }}
 */
export function parseCommandOutput(command, rawText, exitCode = 0) {
  const cmd = String(command || "").trim();
  const clean = stripAnsi(rawText);
  const lines = clean.split(/\r?\n/);

  let res = null;
  if (/\b(?:dotnet\s+(?:build|test|publish)|msbuild)\b/i.test(cmd)) {
    res = parseDotnet(lines, exitCode);
  } else if (/\bcargo\s+(?:check|build|test|clippy)\b/i.test(cmd)) {
    res = parseCargo(lines, exitCode);
  } else if (/\bpytest\b/i.test(cmd)) {
    res = parsePytest(lines, exitCode);
  } else if (/\bnode(?:\.exe)?\s+.*--test\b/i.test(cmd)) {
    res = parseNodeTest(lines, exitCode);
  } else if (/\b(?:vitest|jest)\b/i.test(cmd)) {
    res = parseVitestJest(lines, exitCode);
  } else if (/\btsc\b/i.test(cmd)) {
    res = parseTsc(lines, exitCode);
  } else if (/\beslint\b/i.test(cmd)) {
    res = parseEslintRuff(lines, exitCode, "eslint");
  } else if (/\bruff\b/i.test(cmd)) {
    res = parseEslintRuff(lines, exitCode, "ruff");
  } else if (/\bgit\b/i.test(cmd)) {
    res = parseGit(cmd, lines, exitCode);
  }

  // Auto-detect by output signatures for `npm test` / `npm run build` / custom wrappers
  if (!res) {
    if (/(?:Passed!|Failed!)\s+-\s+Failed:\s*\d+/i.test(clean) || /\bBuild (?:succeeded|FAILED)\./.test(clean)) {
      res = parseDotnet(lines, exitCode);
    } else if (/^test result:\s+(?:ok|FAILED)\./m.test(clean) || /^\s*error\[E\d+\]:/m.test(clean)) {
      res = parseCargo(lines, exitCode);
    } else if (/^=+\s*\d+\s+(?:passed|failed)/m.test(clean) || /^FAILED\s+\S+::/m.test(clean)) {
      res = parsePytest(lines, exitCode);
    } else if (/^(?:ℹ|#)\s*tests\s+\d+/m.test(clean) && /^(?:ℹ|#)\s*pass\s+\d+/m.test(clean)) {
      res = parseNodeTest(lines, exitCode);
    } else if (/^\s*Test (?:Files|Suites):\s+/m.test(clean)) {
      res = parseVitestJest(lines, exitCode);
    } else if (/\(\d+,\d+\):\s*error\s+TS\d+:/i.test(clean)) {
      res = parseTsc(lines, exitCode);
    }
  }

  if (!res) return { matched: false };
  return res;
}

// ── 2. Deterministic UI Label Builder (replaces blocking 2nd LLM call) ──────

export function buildDeterministicLabel(mode, rawPrompt = "", opts = {}) {
  const clamp = (s) => {
    const clean = String(s || "").replace(/\s+/g, " ").trim();
    return clean.length > 90 ? clean.slice(0, 87) + "..." : clean;
  };
  if (opts?.summaryOverride) return clamp(opts.summaryOverride);

  const m = String(mode || "prompt").toLowerCase();
  if (m === "git") {
    const first = String(opts.replyFirstLine || "").replace(/^["'`]+|["'`]+$/g, "").trim();
    return clamp(first ? `Git commit & push: ${first}` : "Git commit & push");
  }
  if (m === "search" && opts.pattern) {
    const dirLabel = opts.searchDir ? basename(String(opts.searchDir)) || opts.searchDir : "";
    return clamp(`Search '${opts.pattern}'${dirLabel ? ` in ${dirLabel}` : ""}`);
  }
  if (m === "diff") {
    const repo = opts.repoDir ? basename(String(opts.repoDir)) || opts.repoDir : "";
    return clamp(`Git diff${opts.staged ? " (staged)" : ""}${repo ? ` in ${repo}` : ""}`);
  }
  if (m === "triage" && opts.command) {
    return clamp(`Run & triage: ${String(opts.command)}`);
  }
  if ((m === "files" || m === "read-smart") && Array.isArray(opts.files) && opts.files.length > 0) {
    const names = opts.files.slice(0, 3).map((f) => basename(String(f))).join(", ");
    const extra = opts.files.length > 3 ? ` +${opts.files.length - 3}` : "";
    return clamp(`Analyze ${names}${extra}`);
  }
  if ((m === "write" || m === "edit") && opts.path) {
    return clamp(`${m === "write" ? "Write" : "Edit"} ${basename(String(opts.path))}`);
  }

  const first = String(rawPrompt || "")
    .split(/\r?\n/)
    .map((l) => l.trim())
    .find((l) => l.length > 0 && !l.startsWith("===") && !l.startsWith("---")) || `${m} task`;
  return clamp(first);
}

// ── 3. Errors-First 9/9 Stack-Trace Distiller (55% err / 25% tail / 20% head)

/**
 * Matches all 9/9 real stack-trace & error formats:
 *  1. Python: File "...", line N / Traceback (most recent call last)
 *  2. V8/Node: at fn (C:\path\file.js:L:C) / at file:///...:L:C / at /path/file.ts:L:C
 *  3. Rust: thread '...' panicked at ... / error[E0308]: / --> file.rs:L:C
 *  4. pytest: FAILED path::test / E   AssertionError / === FAILURES ===
 *  5. PowerShell: At C:\path\script.ps1:L char:C / FullyQualifiedErrorId / CategoryInfo
 *  6. Compiler (tsc/C#/MSBuild/gcc/clang): file(L,C): error / file:L:C: error / error CS|TS|MSB
 *  7. Exceptions/Errors: TypeError:/ValueError:/NullReferenceException:/AssertionError:/SyntaxError:
 *  8. TAP/Node/Jest/Vitest: not ok N / ✖ / ✕ / ✗ / ● / FAIL file / Expected: / Received:
 *  9. Fatal/stderr/exit/errno: [stderr] / fatal / panic / segfault / ENOENT / ERR! / exit code N
 */
export const ERROR_STACK_PATTERNS = [
  // 1. Python traceback & frames
  /^\s*Traceback \(most recent call last\):/i,
  /^\s*File\s+"[^"]+",\s*line\s+\d+/i,
  // 2. V8 / Node.js stack frames (Windows paths, POSIX paths, file:// URLs)
  /^\s*at\s+(?:async\s+)?(?:[^\s(]+\s+\()?(?:file:\/\/\/|[A-Za-z]:[\\/]|\/|\.\.?[\\/]|node:)[^\s)]+:\d+(?::\d+)?\)?/,
  // 3. Rust panics & diagnostics
  /thread\s+'[^']+'\s+panicked\s+at/i,
  /\bpanicked\s+at\b/i,
  /^\s*error(?:\[E\d+\])?:/i,
  /^\s*-->\s+\S+:\d+:\d+/,
  // 4. pytest failures & assertion details
  /^\s*(?:FAILED|ERROR)\s+\S+::\S+/,
  /^\s*E\s+(?:AssertionError|assert\b|[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception)\b)/,
  /^=+\s*(?:FAILURES|ERRORS|short test summary info)\s*=+/i,
  // 5. PowerShell error frames & metadata
  /^\s*At\s+(?:[A-Za-z]:[\\/]|\/|line:)[^\n]+:\d+(?:\s+char:\d+)?/i,
  /\bFullyQualifiedErrorId\s*:/i,
  /\bCategoryInfo\s*:/i,
  // 6. Compiler diagnostics (tsc, C#/MSBuild, gcc/clang, Go)
  /\S+\.\w+\(\d+,\d+\)\s*:\s*(?:error|fatal error|warning)\b/i,
  /\S+\.\w+:\d+(?::\d+)?\s*[-:]\s*(?:error|fatal error|warning)\b/i,
  /\berror\s+(?:CS|TS|MSB|NU|NETSDK|E)\d+\b/i,
  // 7. Standard *Error / *Exception / *Panic class markers
  /\b[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Panic|Fault)\b(?:\s*\[[^\]]+\])?\s*:/,
  // 8. TAP / node --test / Jest / Vitest failure lines
  /^\s*not ok\s+\d+/i,
  /^\s*[✖✕✗✘●]\s+\S/,
  /^\s*FAIL\s+\S+/,
  /^\s*(?:Expected|Received|Actual)\s*[:=]/i,
  // 9. Generic fatal / errno / stderr / non-zero exit signals
  /\[stderr\]/i,
  /\b(?:fatal|segfault|abort(?:ed)?|ENOENT|EACCES|EPERM|ECONNREFUSED|ETIMEDOUT|EADDRINUSE|ERR_ASSERTION|ERR!|Build FAILED|Command failed)\b/i,
  /\b(?:exit(?:ed)?\s*(?:with\s*)?(?:code|status)?\s*[=:]?\s*[1-9]\d*|return\s+code\s*[=:]?\s*[1-9]\d*|status\s+code\s*[=:]?\s*[1-9]\d*)\b/i,
  /\b(?:error|exception|traceback|panic|failed|failure|timeout|timed out|refused|denied|crash)\b/i,
];

export function isErrorOrStackLine(line) {
  const s = String(line || "");
  if (!s.trim()) return false;
  for (const rx of ERROR_STACK_PATTERNS) {
    if (rx.test(s)) return true;
  }
  return false;
}

function fitLinesToBudget(lines, budget, { fromEnd = false, maxLineLen = 220 } = {}) {
  if (budget <= 0 || lines.length === 0) return [];
  const chosen = [];
  let used = 0;

  if (fromEnd) {
    for (let i = lines.length - 1; i >= 0; i--) {
      const l = trimLine(lines[i], Math.min(maxLineLen, Math.max(40, budget)));
      const add = l.length + (chosen.length > 0 ? 1 : 0);
      if (used + add > budget) {
        if (chosen.length === 0 && budget >= 20) {
          chosen.unshift("..." + l.slice(-(budget - 3)));
        }
        break;
      }
      chosen.unshift(l);
      used += add;
    }
    return chosen;
  }

  for (let i = 0; i < lines.length; i++) {
    const l = trimLine(lines[i], Math.min(maxLineLen, Math.max(40, budget)));
    const add = l.length + (chosen.length > 0 ? 1 : 0);
    if (used + add > budget) {
      if (chosen.length === 0 && budget >= 20) {
        chosen.push(l.slice(0, budget - 3) + "...");
      }
      break;
    }
    chosen.push(l);
    used += add;
  }
  return chosen;
}

/**
 * Errors-first deterministic distiller:
 *   - Tail-first scan for all 9/9 stack-trace & error patterns
 *   - Strict per-section char budgets BEFORE joining: 55% errors -> 25% tail -> 20% head
 *   - Places errors FIRST so root causes & stack traces are never truncated away
 */
export function distillErrorsFirst(
  rawText,
  { toolName = "tool", exitCode = null, maxChars = 1500 } = {}
) {
  const clean = stripAnsi(rawText).replace(/\r\n?/g, "\n");
  const lines = clean.split("\n");
  const totalLines = lines.length;
  const limit = Math.max(120, Number(maxChars) || 1500);

  const exitLabel = exitCode !== null && exitCode !== undefined ? `, exit=${exitCode}` : "";
  const header = `[Deterministic distill of ${toolName} output (${totalLines} lines${exitLabel})]`;

  // Tail-first match scan (captures bottom-most exceptions/traces first, dedupes identical noisy repeats)
  const matchedIndices = [];
  const seenNorm = new Set();
  for (let i = lines.length - 1; i >= 0; i--) {
    const line = lines[i];
    if (!isErrorOrStackLine(line)) continue;
    const norm = line.trim().replace(/\s+/g, " ");
    if (seenNorm.has(norm)) continue;
    seenNorm.add(norm);
    matchedIndices.push(i);
    if (matchedIndices.length >= 60) break;
  }

  // Reserve space for header + section banners (~130 chars)
  const overhead = header.length + 120;
  const contentBudget = Math.max(80, limit - overhead);

  let errBudget;
  let tailBudget;
  let headBudget;
  if (matchedIndices.length > 0) {
    errBudget = Math.floor(contentBudget * 0.55);
    tailBudget = Math.floor(contentBudget * 0.25);
    headBudget = Math.max(0, contentBudget - errBudget - tailBudget);
  } else {
    errBudget = 0;
    tailBudget = Math.floor(contentBudget * 0.60);
    headBudget = Math.max(0, contentBudget - tailBudget);
  }

  // Select error lines with tail-first priority, then present them in chronological order
  const selectedErrEntries = [];
  let errUsed = 0;
  const errLineCap = Math.min(220, Math.max(60, errBudget));
  for (const idx of matchedIndices) {
    const formatted = `L${idx + 1}: ${trimLine(lines[idx], errLineCap)}`;
    const add = formatted.length + (selectedErrEntries.length > 0 ? 1 : 0);
    if (errUsed + add > errBudget) {
      if (selectedErrEntries.length === 0 && errBudget >= 24) {
        selectedErrEntries.push({ idx, text: formatted.slice(0, errBudget - 3) + "..." });
        errUsed = errBudget;
      }
      continue;
    }
    selectedErrEntries.push({ idx, text: formatted });
    errUsed += add;
  }
  selectedErrEntries.sort((a, b) => a.idx - b.idx);
  const errorBlockLines = selectedErrEntries.map((e) => e.text);

  // Reclaim unused error budget into tail (60%) and head (40%)
  const unusedErr = Math.max(0, errBudget - errUsed);
  tailBudget += Math.floor(unusedErr * 0.6);
  headBudget += Math.max(0, unusedErr - Math.floor(unusedErr * 0.6));

  const tailWindow = lines.slice(-Math.min(30, totalLines));
  const tailPicked = fitLinesToBudget(tailWindow, tailBudget, { fromEnd: true });
  const tailUsed = tailPicked.join("\n").length;

  const headUnused = Math.max(0, tailBudget - tailUsed);
  const headWindow = lines.slice(0, Math.min(25, totalLines));
  const headPicked = fitLinesToBudget(headWindow, headBudget + headUnused, { fromEnd: false });

  const parts = [header];
  if (errorBlockLines.length > 0) {
    parts.push("", `--- Errors / Stack Traces (${errorBlockLines.length} of ${matchedIndices.length} matched) ---`, ...errorBlockLines);
  }
  if (tailPicked.length > 0) {
    parts.push("", `--- Tail (last ${tailPicked.length} lines) ---`, ...tailPicked);
  }
  if (headPicked.length > 0) {
    parts.push("", `--- Head (first ${headPicked.length} lines) ---`, ...headPicked);
  }

  let result = parts.join("\n");
  if (result.length > limit) {
    // Trim ONLY from the bottom (Head section is last!), preserving Errors & Tail intact
    result = result.slice(0, Math.max(32, limit - 3)) + "...";
  }
  return result;
}
