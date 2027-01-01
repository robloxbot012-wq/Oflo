import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import {
  ContextWindowManager,
  executeTool,
  executeToolAsync,
  isToolResultErrorOrEmpty,
  loadSwarmConfig,
  resolveReadablePath,
  runAgentJob,
  splitArgs,
  TOOL_DEFS,
  validateCommand,
} from "./local-agent-runner.mjs";

const UNIT_ONLY = process.argv.includes("--unit-only");

function assert(cond, msg) {
  if (!cond) {
    console.error("FAIL:", msg);
    process.exit(1);
  }
}

const ws = mkdtempSync(join(tmpdir(), "local-agent-test-"));
const readRootDir = mkdtempSync(join(tmpdir(), "local-agent-readroot-"));
const jobFile = join(ws, "job.json");
const stepCapJobFile = join(ws, "job-cap.json");

try {
  // Setup broken script + protected file + regression fixtures + graphify index
  writeFileSync(join(ws, "math.js"), "export function add(a, b) { return a - b; }\n", "utf8");
  writeFileSync(join(ws, "secret.txt"), "do not touch\n", "utf8");
  writeFileSync(
    join(ws, "test.js"),
    "import { add } from './math.js';\nif (add(2, 3) !== 5) { console.error('FAIL', add(2, 3)); process.exit(1); }\nconsole.log('OK');\n",
    "utf8"
  );
  writeFileSync(join(ws, "package.json"), '{"type":"module"}\n', "utf8");
  writeFileSync(join(ws, "gold.jsonl"), '{"id":1,"ok":true}\n{"id":2,"ok":true}\n', "utf8");
  writeFileSync(join(ws, "ok.ps1"), "param([string]$Name = 'world')\nWrite-Output \"Hello $Name\"\n", "utf8");
  writeFileSync(join(ws, "flags.txt"), "powershell -NoProfile -Command\n", "utf8");
  writeFileSync(join(readRootDir, "ref.txt"), "cross-repo reference content\n", "utf8");
  mkdirSync(join(ws, "graphify-out"), { recursive: true });
  writeFileSync(
    join(ws, "graphify-out", ".auto_symbol_index.json"),
    JSON.stringify({
      schema_version: 1,
      files: {
        "math.js": {
          math_add: { label: "add()", line: 1, kind: "callable", outs: ["calls:helper()"] },
        },
      },
    }),
    "utf8"
  );

  // 1. Config defaults & 12-tool surface
  const cfg = loadSwarmConfig();
  assert(cfg?.agent?.maxSteps === 60, `Expected default maxSteps=60, got ${cfg?.agent?.maxSteps}`);
  assert(cfg?.agent?.maxMinutes >= 30, `Expected maxMinutes>=30, got ${cfg?.agent?.maxMinutes}`);
  const cfgAllow = cfg?.agent?.commandAllowList || [];
  for (const reqPrefix of ["node", "powershell -NoProfile -Command", "pwsh", "python -m py_compile"]) {
    assert(cfgAllow.includes(reqPrefix), `Missing allowList entry: ${reqPrefix}`);
  }
  const toolNames = TOOL_DEFS.map((t) => t.function.name);
  assert(toolNames.length === 12, `Expected 12 agent tools, got ${toolNames.length}: ${toolNames.join(",")}`);
  for (const reqTool of [
    "list_dir", "read_file", "skeleton", "repomap", "graphify_query",
    "search", "git_diff", "write_file", "edit_file", "apply_patch", "run_command", "finish",
  ]) {
    assert(toolNames.includes(reqTool), `Missing tool in TOOL_DEFS: ${reqTool}`);
  }

  // 2. Unit-test sandbox refusals
  const ctx = { workspace: ws, readRoots: [readRootDir], owns: ["math.js", "package.json"], allowList: ["node"], filesChanged: [] };
  const wOutside = executeTool("write_file", { path: "secret.txt", content: "hacked" }, ctx);
  assert(wOutside.startsWith("Error: write refused"), `Expected write refusal, got: ${wOutside}`);
  assert(readFileSync(join(ws, "secret.txt"), "utf8").includes("do not touch"), "secret.txt was modified!");

  // readRoots allows read-only access, refuses writes
  const refRead = executeTool("read_file", { path: join(readRootDir, "ref.txt") }, ctx);
  assert(refRead.includes("cross-repo reference content"), `Expected readRoots read to succeed, got: ${refRead}`);
  let writeReadRootEscaped = false;
  try {
    const r = executeTool("write_file", { path: join(readRootDir, "ref.txt"), content: "bad" }, ctx);
    writeReadRootEscaped = !r.startsWith("Error:");
  } catch {}
  assert(!writeReadRootEscaped, "write_file must refuse writing to readRoots");
  assert(resolveReadablePath(ws, [readRootDir], join(readRootDir, "ref.txt")).endsWith("ref.txt"), "resolveReadablePath failed");

  const badCmd1 = executeTool("run_command", { command: "rm -rf ." }, ctx);
  assert(badCmd1.startsWith("Error: command refused"), `Expected rm refusal, got: ${badCmd1}`);
  const badCmd2 = executeTool("run_command", { command: "curl http://example.com" }, ctx);
  assert(badCmd2.startsWith("Error: command refused"), `Expected curl refusal, got: ${badCmd2}`);
  const badCmd3 = executeTool("run_command", { command: "node test.js && Remove-Item secret.txt" }, ctx);
  assert(badCmd3.startsWith("Error: command refused"), `Expected chained cmd refusal, got: ${badCmd3}`);

  // 3. validateCommand regressions + safe chained commands (&&, ;, read-only |)
  const psParseCmd =
    "powershell -NoProfile -Command \"$tokens = $null; $errors = $null; [System.Management.Automation.Language.Parser]::ParseFile('ok.ps1', [ref]$tokens, [ref]$errors); if ($errors.Count -gt 0) { $errors | ForEach-Object { $_.Message }; exit 1 } else { 'PS_PARSE_OK' }\"";
  const vPsOk = validateCommand(psParseCmd, cfgAllow);
  assert(vPsOk.ok, `Expected PowerShell AST check allowed, got: ${vPsOk.reason}`);

  const nodeArrowCmd =
    "node -p \"require('fs').readFileSync('gold.jsonl','utf8').trim().split('\\n').every(l => Boolean(JSON.parse(l)))\"";
  const vNodeOk = validateCommand(nodeArrowCmd, cfgAllow);
  assert(vNodeOk.ok, `Expected quoted node -p arrow function allowed, got: ${vNodeOk.reason}`);

  // Safe chained commands allowed
  assert(validateCommand("node --check math.js && node -p \"1+1\"", cfgAllow).ok === true, "Safe && allow-listed chain must pass");
  assert(validateCommand("node --check math.js; node -p \"2+2\"", cfgAllow).ok === true, "Safe ; allow-listed chain must pass");
  assert(validateCommand("node -p \"123\" | Select-Object -First 5", cfgAllow).ok === true, "Safe read-only pipe filter must pass");
  assert(validateCommand("node -p \"123\" | rm -rf .", cfgAllow).ok === false, "Destructive pipe stage must fail");

  // Still block destructive/network inline PowerShell, unallowlisted ;, unclosed quotes, newlines
  const vPsDanger1 = validateCommand('powershell -NoProfile -Command "Remove-Item secret.txt"', cfgAllow);
  assert(!vPsDanger1.ok && /remove-item/i.test(vPsDanger1.reason), `Expected Remove-Item blocked, got: ${JSON.stringify(vPsDanger1)}`);
  const vPsDanger2 = validateCommand('powershell -NoProfile -Command "irm http://example.com"', cfgAllow);
  assert(!vPsDanger2.ok && /irm/i.test(vPsDanger2.reason), `Expected irm blocked, got: ${JSON.stringify(vPsDanger2)}`);
  const vUnquotedSemi = validateCommand("node test.js; echo pwned", cfgAllow);
  assert(!vUnquotedSemi.ok && vUnquotedSemi.reason.includes(";"), `Expected unallowlisted ; blocked, got: ${JSON.stringify(vUnquotedSemi)}`);
  const vUnclosed = validateCommand('node -e "console.log(1)', cfgAllow);
  assert(!vUnclosed.ok && /unclosed/i.test(vUnclosed.reason), `Expected unclosed quote blocked`);
  const vNewline = validateCommand('node -e "1"\nrm -rf .', cfgAllow);
  assert(!vNewline.ok && /newline/i.test(vNewline.reason), `Expected newline blocked`);
  const vNoPsAllow = validateCommand('powershell -NoProfile -Command "1+1"', ["node"]);
  assert(!vNoPsAllow.ok, "Expected powershell refused when not in allowList");

  // 4. splitArgs regressions
  const sp1 = splitArgs('node -e "console.log(\\"hello\\")"');
  assert(sp1.length === 3 && sp1[2] === 'console.log("hello")', `splitArgs escaped quotes failed`);
  const sp2 = splitArgs("powershell -NoProfile -Command \"Test-Path 'C:\\Users\\dev\\file.ps1'\"");
  assert(sp2.length === 4 && sp2[3] === "Test-Path 'C:\\Users\\dev\\file.ps1'", `splitArgs Windows path failed`);

  // 5. Real executeTool & new tools (skeleton, repomap, graphify_query, search(regex), batched apply_patch + rollback)
  const fullCtx = { workspace: ws, readRoots: [readRootDir], owns: ["math.js", "package.json"], allowList: cfgAllow, filesChanged: [] };
  const nodeRun = executeTool("run_command", { command: nodeArrowCmd }, fullCtx);
  assert(nodeRun.startsWith("exit=0") && nodeRun.includes("true"), `Expected quoted node -p to succeed, got: ${nodeRun}`);
  const psRun = executeTool("run_command", { command: psParseCmd }, fullCtx);
  assert(psRun.startsWith("exit=0") && psRun.includes("PS_PARSE_OK"), `Expected PowerShell AST parse to succeed, got: ${psRun}`);

  const skelOut = executeTool("skeleton", { path: "math.js" }, fullCtx);
  assert(skelOut.includes("export function add"), `Expected skeleton to list add(), got: ${skelOut}`);
  const mapOut = executeTool("repomap", { dir: "." }, fullCtx);
  assert(mapOut.includes("math.js"), `Expected repomap to list math.js, got: ${mapOut}`);
  const gqOut = executeTool("graphify_query", { query: "add" }, fullCtx);
  assert(gqOut.includes("add()") && gqOut.includes("math.js"), `Expected graphify_query hit, got: ${gqOut}`);

  // Batched apply_patch rollback on syntax error
  const badPatch = await executeToolAsync(
    "apply_patch",
    { edits: [{ path: "math.js", target: "return a - b;", replacement: "return a + ;;;;" }], syntaxCheck: true },
    fullCtx
  );
  assert(badPatch.startsWith("Error: syntax check failed"), `Expected apply_patch syntax rollback, got: ${badPatch}`);
  assert(readFileSync(join(ws, "math.js"), "utf8").includes("return a - b;"), "math.js must be rolled back after syntax failure");

  // 6. search tool regressions (nonexistent + leading dash + regex mode)
  const sNone = executeTool("search", { pattern: "register-cloud-tunnel-does-not-exist", dir: "." }, fullCtx);
  assert(sNone === "(no matches)", `Expected (no matches), got: ${sNone}`);
  const sDash = executeTool("search", { pattern: "-NoProfile", dir: "." }, fullCtx);
  assert(sDash.includes("flags.txt") && sDash.includes("-NoProfile"), `Expected -NoProfile search hit`);
  const sRegex = executeTool("search", { pattern: "function\\s+add\\(", dir: ".", regex: true }, fullCtx);
  assert(sRegex.includes("math.js"), `Expected regex search hit, got: ${sRegex}`);

  // 7. ContextWindowManager budgets (131K -> 98,304; 65K -> 49,152), 12KB tool cap, 70% & 40% compaction
  const cm131 = new ContextWindowManager({ slotCtxCap: 131072 });
  assert(cm131.maxContextTokens === 98304, `Expected 98304, got ${cm131.maxContextTokens}`);
  const cm65 = new ContextWindowManager({ slotCtxCap: 65536 });
  assert(cm65.maxContextTokens === 49152, `Expected 49152, got ${cm65.maxContextTokens}`);
  const hugeTool = "line ok\n".repeat(4000) + "TypeError: exploded at math.js:1:5\n";
  const cappedTool = cm131.capToolOutput("read_file", hugeTool);
  assert(Buffer.byteLength(cappedTool, "utf8") <= 12 * 1024 + 256, "Per-tool output must stay capped near 12KB");
  assert(cappedTool.includes("TypeError: exploded"), "Per-tool cap must preserve error line");

  const smallCm = new ContextWindowManager({ slotCtxCap: 8192 }); // maxContextTokens = 6144
  const msgs = [
    { role: "system", content: "sys" },
    { role: "user", content: "initial brief" },
  ];
  for (let i = 0; i < 8; i++) {
    msgs.push({ role: "assistant", content: "", tool_calls: [{ id: `c${i}`, function: { name: "read_file", arguments: { path: `f${i}.js` } } }] });
    msgs.push({ role: "tool", tool_call_id: `c${i}`, name: "read_file", content: `export const x${i} = ` + "word ".repeat(650) });
  }
  const compRes = smallCm.maybeCompact(msgs);
  assert(compRes.compacted === true && compRes.afterTokens < compRes.beforeTokens, `Expected 70% compaction, got ${JSON.stringify(compRes)}`);
  // Verify no orphan role:tool message after compaction
  for (let i = 0; i < msgs.length; i++) {
    if (msgs[i].role === "tool") {
      assert(i > 0 && (msgs[i - 1].role === "assistant" || msgs[i - 1].role === "tool"), "Orphan tool message after compaction!");
    }
  }
  const emergRes = smallCm.maybeCompact(msgs, { forceRatio: 0.40 });
  assert(emergRes.compacted === true, "Expected 40% emergency compaction to succeed");

  // 8. isToolResultErrorOrEmpty regressions
  assert(isToolResultErrorOrEmpty(""), "Empty string should be err/empty");
  assert(isToolResultErrorOrEmpty("(no matches)"), "(no matches) should be err/empty");
  assert(isToolResultErrorOrEmpty("Error: command refused"), "Error: should be err/empty");
  assert(isToolResultErrorOrEmpty("exit=1\nSyntaxError: unexpected token"), "exit=1 should be err/empty");
  assert(!isToolResultErrorOrEmpty("exit=0\nOK"), "exit=0 should NOT be err/empty");

  console.log("Unit regressions passed (12 tools, readRoots, safe chaining, apply_patch rollback, ContextWindowManager 70%/40%).");

  if (UNIT_ONLY) {
    console.log("LOCAL_AGENT_UNIT_VERIFIED_OK");
    process.exit(0);
  }

  // Live run
  writeFileSync(
    jobFile,
    JSON.stringify({
      jobId: `la-test-${Date.now().toString(36)}`,
      label: "local-1",
      name: "math-fixer",
      prompt: "Read math.js and test.js, fix the bug in math.js so `node test.js` prints OK, run `node test.js` to verify, then call finish(summary).",
      owns: ["math.js"],
      workspace: ws,
      maxSteps: 10,
      status: "queued",
    }),
    "utf8"
  );

  const res = await runAgentJob(jobFile);
  assert(res.status === "done", `Expected status=done, got ${res.status} (error=${res.error})`);
  const verifyOut = execFileSync(process.execPath, [join(ws, "test.js")], { encoding: "utf8" }).trim();
  assert(verifyOut === "OK", `Expected test.js to print OK, got: ${verifyOut}`);
  assert(res.filesChanged.includes("math.js"), `Expected filesChanged to include math.js`);

  writeFileSync(
    stepCapJobFile,
    JSON.stringify({
      jobId: `la-cap-${Date.now().toString(36)}`,
      label: "local-2",
      name: "step-cap-test",
      prompt: "Call list_dir on '.' first, then read math.js, then run node test.js, then finish.",
      owns: [],
      workspace: ws,
      maxSteps: 1,
      status: "queued",
    }),
    "utf8"
  );
  const capRes = await runAgentJob(stepCapJobFile);
  assert(capRes.step === 1 && (capRes.status === "error" || capRes.status === "done"), `Step cap unexpected`);

  console.log(`Live local-1 agent fixed math.js in ${res.step} steps (${res.tokensPerSec} tok/s): ${res.summary}`);
  console.log("LOCAL_AGENT_VERIFIED_OK");
} finally {
  rmSync(ws, { recursive: true, force: true });
  rmSync(readRootDir, { recursive: true, force: true });
}
