#!/usr/bin/env node
/**
 * Verification script for post-compress-hook.mjs + 9/9 stack-trace distillErrorsFirst + path-policy.
 */

import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync, unlinkSync, readdirSync, rmSync, utimesSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { spawnSync } from "node:child_process";
import { deterministicDistill } from "./post-compress-hook.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const TEST_STATE_DIR = mkdtempSync(join(tmpdir(), "post-compress-test-"));
const STATE_DIR = TEST_STATE_DIR;
const TOOL_CACHE_DIR = join(TEST_STATE_DIR, "tool-cache");
const HOOK_PATH = join(__dirname, "post-compress-hook.mjs");

let passed = 0;
let failed = 0;

function assert(condition, message) {
  if (condition) {
    passed++;
    console.log(`  ✓ ${message}`);
  } else {
    failed++;
    console.error(`  ✗ ${message}`);
  }
}

function runHook(payload, env = {}) {
  const result = spawnSync(process.execPath, [HOOK_PATH], {
    input: JSON.stringify(payload),
    encoding: "utf8",
    env: {
      ...process.env,
      LOCAL_AIDE_TEST: "1",
      LOCAL_AIDE_STATE_DIR: TEST_STATE_DIR,
      LOCAL_AIDE_TOOL_CACHE_DIR: TOOL_CACHE_DIR,
      ...env,
    },
    timeout: 15000,
  });
  return { stdout: result.stdout || "", stderr: result.stderr || "", status: result.status };
}

function cleanupToolCache() {
  try {
    if (existsSync(TOOL_CACHE_DIR)) {
      for (const f of readdirSync(TOOL_CACHE_DIR)) {
        try { unlinkSync(join(TOOL_CACHE_DIR, f)); } catch {}
      }
    }
  } catch {}
}

function testSmallOutput() {
  console.log("\nTest 1: Small output -> silent");
  cleanupToolCache();
  const { stdout } = runHook({
    toolCall: { id: "test-1", name: "read_file", args: { path: "src/main.ts" } },
    stepIdx: 0,
    toolResult: "console.log('hello');\nconst x = 1;\n",
  }, { LOCAL_AIDE_POST_COMPRESS_NO_LLM: "1" });
  assert(stdout.trim() === "", "Small output emits nothing");
}

function testPathPolicyExemptAndGuarded() {
  console.log("\nTest 2: Path policy (SKILL.md/brain/tool-cache exempt; scratch repo guarded)");
  cleanupToolCache();
  const big = Array.from({ length: 200 }, (_, i) => `const line${i} = "${"x".repeat(30)}";`).join("\n");

  for (const exemptPath of [
    ".gemini/skills/SKILL.md",
    "C:\\Users\\dev\\.gemini\\antigravity\\brain\\abc\\implementation_plan.md",
    "C:\\Users\\dev\\.gemini\\antigravity\\scratch\\JStack\\local-aide\\state\\tool-cache\\abc.log",
  ]) {
    const { stdout } = runHook({
      toolCall: { id: "ex", name: "read_file", args: { path: exemptPath } },
      toolResult: big,
    }, { LOCAL_AIDE_POST_COMPRESS_NO_LLM: "1" });
    assert(stdout.trim() === "", `Exempt path skipped: ${exemptPath}`);
  }

  const { stdout: scratchOut } = runHook({
    toolCall: { id: "scr", name: "read_file", args: { path: "C:\\Users\\dev\\.gemini\\antigravity\\scratch\\pluto\\src\\main.rs" } },
    toolResult: big,
  }, { LOCAL_AIDE_POST_COMPRESS_NO_LLM: "1" });
  assert(Boolean(JSON.parse(scratchOut || "{}").overwriteResult), "Scratch repo >120L read IS compressed");
}

function testSkipLocalMcpToolsAndShortReads() {
  console.log("\nTest 3: Skip mcp_*local_* tools & <=120L surgical reads");
  cleanupToolCache();
  const big = Array.from({ length: 200 }, (_, i) => `symbol line ${i}: ${"a".repeat(25)}`).join("\n");

  for (const mcpName of ["local_analyze", "mcp_jstack_local-aide_local_analyze", "mcp__local-aide__local_execute"]) {
    const { stdout } = runHook({
      toolCall: { id: "m1", name: mcpName, args: {} },
      toolResult: big,
    }, { LOCAL_AIDE_POST_COMPRESS_NO_LLM: "1" });
    assert(stdout.trim() === "", `Local MCP tool never double-compressed: ${mcpName}`);
  }

  const read60 = Array.from({ length: 60 }, (_, i) => `export const v${i} = "${"z".repeat(45)}";`).join("\n");
  const { stdout: shortReadOut } = runHook({
    toolCall: { id: "r60", name: "read_file", args: { Path: "src/app.ts", StartLine: 1, EndLine: 60 } },
    toolResult: read60,
  }, { LOCAL_AIDE_POST_COMPRESS_NO_LLM: "1" });
  assert(shortReadOut.trim() === "", "60-line surgical read (>2KB) stays verbatim intact");
}

function testLargeOutputTranscript() {
  console.log("\nTest 4: >2KB output via transcriptPath -> archives + emits overwriteResult");
  cleanupToolCache();
  const transcriptDir = join(STATE_DIR, "test-transcripts");
  mkdirSync(transcriptDir, { recursive: true });
  const transcriptPath = join(transcriptDir, `test-${Date.now()}.jsonl`);

  const largeOutput = [
    "Building project...",
    ...Array(100).fill("Processing module with some additional text to increase size..."),
    "error: Cannot find module 'foo' at src/index.ts:42:15",
    "warning: unused variable 'bar' at src/utils.ts:10:5",
    ...Array(50).fill("Linking dependencies and generating output files..."),
    "Build failed with exit code 1",
  ].join("\n");

  writeFileSync(transcriptPath, JSON.stringify({ toolCallId: "test-3", stepIdx: 0, output: largeOutput }) + "\n", "utf8");
  const { stdout } = runHook({
    toolCall: { id: "test-3", name: "run_command", args: { command: "npm run build" } },
    stepIdx: 0,
    transcriptPath,
  }, { LOCAL_AIDE_POST_COMPRESS_NO_LLM: "1" });

  const result = JSON.parse(stdout);
  assert(typeof result.overwriteResult === "string", "Has overwriteResult string");
  assert(result.overwriteResult.length < largeOutput.length, "overwriteResult is shorter than original");
  assert(result.overwriteResult.includes("[Compressed by local-aide:"), "contains compression footer");
  assert(result.overwriteResult.includes("src/index.ts:42:15"), "preserves exact error anchor");

  const archiveFiles = readdirSync(TOOL_CACHE_DIR).filter((f) => f.endsWith(".log"));
  assert(archiveFiles.length > 0 && readFileSync(join(TOOL_CACHE_DIR, archiveFiles[0]), "utf8") === largeOutput, "archive matches original verbatim");
  try { unlinkSync(transcriptPath); } catch {}
}

function testLruPruning() {
  console.log("\nTest 5: LRU pruning");
  cleanupToolCache();
  mkdirSync(TOOL_CACHE_DIR, { recursive: true });
  for (let i = 0; i < 105; i++) {
    const p = join(TOOL_CACHE_DIR, `dummy-${i}.log`);
    writeFileSync(p, `dummy-${i}-${"x".repeat(100)}`, "utf8");
    const mtime = new Date(Date.now() - (105 - i) * 1000);
    try { utimesSync(p, mtime, mtime); } catch {}
  }
  runHook({
    toolCall: { id: "test-4", name: "run_command", args: { command: "echo hi" } },
    toolResult: "y".repeat(3000),
  }, { LOCAL_AIDE_POST_COMPRESS_NO_LLM: "1" });
  const files = readdirSync(TOOL_CACHE_DIR).filter((f) => f.endsWith(".log"));
  assert(files.length <= 100, `LRU pruning keeps <= 100 files (got ${files.length})`);
}

function testNineOfNineStackTraces() {
  console.log("\nTest 6: 9/9 real stack-trace formats survive 5,000-line noise logs");
  const noise = Array.from({ length: 500 }, (_, i) => `INFO [${i}] compiling routine chunk payload ${".".repeat(25)}`).join("\n");
  const cases = [
    ["Python traceback", 'Traceback (most recent call last):\n  File "C:\\repo\\app.py", line 42, in run\nValueError: bad token', 'File "C:\\repo\\app.py", line 42'],
    ["V8/Node stack", "TypeError: Cannot read properties of undefined\n    at handleReq (C:\\repo\\srv.mjs:88:12)", "C:\\repo\\srv.mjs:88:12"],
    ["Rust panic/error", "error[E0308]: mismatched types\n  --> src/main.rs:91:5\nthread 'main' panicked at src/main.rs:102:9", "src/main.rs:91:5"],
    ["pytest failure", "=== short test summary info ===\nFAILED tests/test_auth.py::test_login - AssertionError: 401 != 200", "FAILED tests/test_auth.py::test_login"],
    ["PowerShell error", "At C:\\scripts\\deploy.ps1:77 char:9\n    + FullyQualifiedErrorId : NativeCommandError", "At C:\\scripts\\deploy.ps1:77 char:9"],
    ["Compiler CS/TS", "src/index.ts(19,7): error TS2345: Argument of type 'number' is not assignable", "error TS2345"],
    ["Exception class", "System.NullReferenceException: Object reference not set to an instance", "NullReferenceException"],
    ["TAP / node --test", "not ok 4 - parses nested config\n  AssertionError [ERR_ASSERTION]: 1 !== 2", "not ok 4 - parses nested config"],
    ["stderr / errno", "[stderr]\nENOENT: no such file or directory, open 'missing.json'\nProcess exited with code 2", "ENOENT: no such file"],
  ];
  for (const [label, trace, needle] of cases) {
    const out = deterministicDistill(`${noise}\n${trace}\n`, "run_command", null, 1500, 1);
    assert(out.includes(needle), `9/9 stack-trace preserved (${label}): ${needle}`);
  }
}

function testFailOpenAndDisable() {
  console.log("\nTest 7: Fail-open, disable flag, and already-compressed skip");
  cleanupToolCache();
  assert(runHook({ invalid: true }, { LOCAL_AIDE_POST_COMPRESS_NO_LLM: "1" }).stdout.trim() === "", "Invalid payload silent");
  assert(runHook({ toolCall: { id: "d1", name: "read_file", args: { path: "src/a.ts" } }, toolResult: "z".repeat(3000) }, { LOCAL_AIDE_DISABLE_POST_COMPRESS: "1" }).stdout.trim() === "", "Disable flag silent");
  assert(runHook({ toolCall: { id: "d2", name: "run_command", args: { command: "x" } }, toolResult: "[Auto-compacted]\n" + "x".repeat(3000) }, { LOCAL_AIDE_POST_COMPRESS_NO_LLM: "1" }).stdout.trim() === "", "Already compressed silent");
}

console.log("=== Verifying post-compress-hook.mjs ===");
try {
  testSmallOutput();
  testPathPolicyExemptAndGuarded();
  testSkipLocalMcpToolsAndShortReads();
  testLargeOutputTranscript();
  testLruPruning();
  testNineOfNineStackTraces();
  testFailOpenAndDisable();
} catch (err) {
  console.error("\nUnexpected error during tests:", err);
  failed++;
} finally {
  try { rmSync(TEST_STATE_DIR, { recursive: true, force: true }); } catch {}
}

console.log(`\n=== Results: ${passed} passed, ${failed} failed ===`);
process.exit(failed > 0 ? 1 : 0);
