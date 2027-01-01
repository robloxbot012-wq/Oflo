/**
 * verify-local-macros.mjs — Tests all exported functions from local-macros.mjs
 * including .auto_symbol_index.json + graph.json links/source_file boost,
 * 0-LLM exact-patch apply_patch + rollback, async JSON/JS/PS syntaxCheck,
 * async runLocalTestFixLoop, and async runLocalCodeReview.
 */

import { execFileSync } from "node:child_process";
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

process.env.LOCAL_AIDE_TEST = "1";
process.env.LOCAL_AIDE_OFFLINE = "1";

function assert(cond, msg) {
  if (!cond) {
    console.error("FAIL:", msg);
    process.exit(1);
  }
  console.log("PASS:", msg);
}

async function runTests() {
  const ws = mkdtempSync(join(tmpdir(), "local-macros-test-"));
  console.log("Test workspace:", ws);

  try {
    const {
      queryGraphifyIndex,
      runLocalApplyPatch,
      runLocalCodeReview,
      runLocalInvestigate,
      runLocalTestFixLoop,
      syntaxCheck,
    } = await import("./local-macros.mjs");

    // ── TEST 1: runLocalInvestigate (.auto_symbol_index.json + NetworkX links & source_file) ──
    console.log("\n=== TEST 1: runLocalInvestigate ===");
    const projDir = join(ws, "test-project");
    mkdirSync(join(projDir, "src"), { recursive: true });
    mkdirSync(join(projDir, "graphify-out"), { recursive: true });

    writeFileSync(
      join(projDir, "src", "auth.js"),
      `export function authenticate(user, pass) {\n  if (!user || !pass) throw new Error("missing creds");\n  return validateToken(user, pass);\n}\n\nfunction validateToken(u, p) {\n  return u === "admin" && p === "secret";\n}\n`,
      "utf8"
    );
    writeFileSync(
      join(projDir, "src", "session.js"),
      `export function rotateSecret(id) { return id + "-v2"; }\n`,
      "utf8"
    );
    // Real graphify NetworkX graph.json schema (source_file + links, NOT edges/file!)
    writeFileSync(
      join(projDir, "graphify-out", "graph.json"),
      JSON.stringify({
        nodes: [
          { id: "n_auth", label: "authenticate", source_file: "src/auth.js", source_location: "L1", file_type: "code" },
          { id: "n_sess", label: "rotateSecret", source_file: "src/session.js", source_location: "L1", file_type: "code" },
        ],
        links: [
          { source: "n_auth", target: "n_sess", relation: "calls" },
        ],
      }),
      "utf8"
    );
    // Compact .auto_symbol_index.json
    writeFileSync(
      join(projDir, "graphify-out", ".auto_symbol_index.json"),
      JSON.stringify({
        schema_version: 1,
        files: {
          "src/auth.js": {
            n_val: { label: "validateToken()", line: 6, kind: "callable", outs: ["calls:rotateSecret()"] },
          },
        },
      }),
      "utf8"
    );

    const gq = queryGraphifyIndex(projDir, "validateToken authenticate");
    assert(gq.usedGraphify === true && gq.hints.length >= 2, "queryGraphifyIndex reads .auto_symbol_index.json + graph.json links/source_file");
    assert(gq.hints.some((h) => h.file === "src/session.js"), "queryGraphifyIndex resolves linked target source_file");

    const invRes = await runLocalInvestigate({
      goal: "authentication validateToken",
      dir: projDir,
      maxFiles: 3,
      timeoutMs: 5000,
    });
    assert(Array.isArray(invRes.filesAnalyzed) && invRes.filesAnalyzed.length > 0, "runLocalInvestigate accepts goal alias & finds files");
    assert(invRes.usedGraphify === true && invRes.graphBoosts > 0, `runLocalInvestigate logs graphBoosts > 0 (got ${invRes.graphBoosts})`);
    assert(invRes.filesAnalyzed.some((f) => f.includes("auth.js")), "runLocalInvestigate found auth.js");

    // ── TEST 2: runLocalApplyPatch (0-LLM exact-patch mode + async syntaxCheck rollback) ──
    console.log("\n=== TEST 2: runLocalApplyPatch (0-LLM exact-patch) ===");
    const patchDir = join(ws, "patch-test");
    mkdirSync(patchDir, { recursive: true });
    const f1 = join(patchDir, "calc.js");
    const f2 = join(patchDir, "cfg.json");
    writeFileSync(f1, "export function add(a, b) {\r\n  return a - b;\r\n}\r\n", "utf8");
    writeFileSync(f2, '{"ok": false}\n', "utf8");

    assert((await runLocalApplyPatch({ edits: [{ instruction: "test" }] })).isError === true, "rejects edit without path");
    assert((await runLocalApplyPatch({ edits: [] })).isError === true, "rejects empty edits array");
    assert((await runLocalApplyPatch({ edits: Array(9).fill({ path: "test.js", instruction: "test" }) })).isError === true, "rejects >8 edits");

    // 0-LLM exact patch works even with LOCAL_AIDE_OFFLINE=1!
    const exactOk = await runLocalApplyPatch({
      edits: [
        { path: f1, target: "return a - b;", replacement: "return a + b;" },
        { path: f2, target: '"ok": false', replacement: '"ok": true' },
      ],
      syntaxCheck: true,
    });
    assert(exactOk.isError === false && exactOk.tier === "zero-llm" && exactOk.text.includes("0-LLM"), `0-LLM exact apply_patch succeeded: ${exactOk.text}`);
    assert(readFileSync(f1, "utf8") === "export function add(a, b) {\r\n  return a + b;\r\n}\r\n", "0-LLM exact patch preserved CRLF");
    assert(JSON.parse(readFileSync(f2, "utf8")).ok === true, "0-LLM exact patch updated JSON");

    // Broken JSON triggers async syntaxCheck rollback!
    const badJson = await runLocalApplyPatch({
      edits: [{ path: f2, target: '"ok": true', replacement: '"ok": tru,,,' }],
      syntaxCheck: true,
    });
    assert(badJson.isError === true && /rolled back/i.test(badJson.text), `Invalid JSON rolled back: ${badJson.text}`);
    assert(JSON.parse(readFileSync(f2, "utf8")).ok === true, "cfg.json intact after rollback");

    // Async syntaxCheck on PowerShell AST (Windows)
    if (process.platform === "win32") {
      const psOk = join(patchDir, "good.ps1");
      const psBad = join(patchDir, "bad.ps1");
      writeFileSync(psOk, "param([string]$X = 'ok')\nWrite-Output $X\n", "utf8");
      writeFileSync(psBad, "function broken { if ($true { }\n", "utf8");
      assert((await syntaxCheck(psOk)).ok === true, "async syntaxCheck passes valid .ps1");
      assert((await syntaxCheck(psBad)).ok === false, "async syntaxCheck rejects broken .ps1 AST");
    }

    // ── TEST 3: runLocalTestFixLoop (async) ──
    console.log("\n=== TEST 3: runLocalTestFixLoop ===");
    const testDir = join(ws, "test-fix-test");
    mkdirSync(testDir, { recursive: true });
    writeFileSync(join(testDir, "math.js"), "export function add(a, b) { return a - b; }\n", "utf8");
    writeFileSync(join(testDir, "test.js"), "import { add } from './math.js'; if (add(2,3)!==5) process.exit(1);\n", "utf8");
    writeFileSync(join(testDir, "package.json"), '{"type":"module"}\n', "utf8");

    assert((await runLocalTestFixLoop({})).isError === true, "runLocalTestFixLoop requires command and cwd");
    const passResult = await runLocalTestFixLoop({
      command: "node -e \"console.log('ok')\"",
      cwd: testDir,
      files: [],
      maxIters: 1,
    });
    assert(passResult.isError === false && passResult.text.includes("PASS on iter 1"), "runLocalTestFixLoop passes on iter 1");
    const failResult = await runLocalTestFixLoop({
      command: "node test.js",
      cwd: testDir,
      files: ["math.js"],
      maxIters: 2,
    });
    assert(failResult.isError === true && failResult.text.includes("FAIL"), "runLocalTestFixLoop handles offline LLM gracefully");

    // ── TEST 4: runLocalCodeReview (async) ──
    console.log("\n=== TEST 4: runLocalCodeReview ===");
    const repoDir = join(ws, "git-test-repo");
    mkdirSync(repoDir, { recursive: true });
    execFileSync("git", ["init"], { cwd: repoDir, stdio: "pipe" });
    execFileSync("git", ["config", "user.email", "test@test.com"], { cwd: repoDir, stdio: "pipe" });
    execFileSync("git", ["config", "user.name", "Test"], { cwd: repoDir, stdio: "pipe" });
    writeFileSync(join(repoDir, "app.js"), "const x = 1;\n", "utf8");
    execFileSync("git", ["add", "."], { cwd: repoDir, stdio: "pipe" });
    execFileSync("git", ["commit", "-m", "initial"], { cwd: repoDir, stdio: "pipe" });
    writeFileSync(join(repoDir, "app.js"), "const x = 2;\n", "utf8");

    assert((await runLocalCodeReview({})).isError === true, "runLocalCodeReview requires repoDir");
    assert((await runLocalCodeReview({ repoDir: join(ws, "nonexistent") })).isError === true, "handles non-existent repo");
    const noChange = await runLocalCodeReview({ repoDir, staged: true });
    assert(noChange.isError === false && noChange.text.includes("No"), "handles no staged changes");

    console.log("\n=== ALL TESTS PASSED ===");
  } finally {
    try { rmSync(ws, { recursive: true, force: true }); } catch {}
  }
}

runTests().catch((err) => {
  console.error("Test suite failed:", err);
  process.exit(1);
});
