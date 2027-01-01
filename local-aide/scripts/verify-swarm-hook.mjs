import crypto from "node:crypto";
import { execFileSync, spawn } from "node:child_process";
import { existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { classifySwarmObjective, extractObjectiveZone, loadConfig, resolveLowerModel } from "./guard-swarm-hook.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const node = process.execPath;
const hook = join(__dirname, "guard-swarm-hook.mjs");
const tracker = join(__dirname, "track-local-call.mjs");
const testStateDir = mkdtempSync(join(tmpdir(), "verify-swarm-state-"));
const sessionsDir = join(testStateDir, "sessions");
const convId = `verify-swarm-${Date.now()}`;
const metaConvId = `${convId}-meta`;
const cursorConvId = `${convId}-cursor`;
const statusOnlyConvId = `${convId}-status`;
const tmpTranscript = join(testStateDir, `${convId}-transcript.jsonl`);

const sha20 = (sid) => crypto.createHash("sha256").update(String(sid), "utf8").digest("hex").slice(0, 20);

// Spin up out-of-process stub router (supports /api/tags, /router/health, /router/status with configurable freeSlots)
const stubCode = `
const http = require("http");
let freeSlots = 5;
const s = http.createServer((req, res) => {
  if (req.url && req.url.startsWith("/__set_slots?free=")) {
    freeSlots = Number(req.url.split("=")[1] || 0);
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ freeSlots }));
    return;
  }
  if (req.url && req.url.startsWith("/router/health")) {
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ ok: true, router: "rust", freeSlots, totalSlots: 5, locked: false }));
    return;
  }
  if (req.url && req.url.startsWith("/router/status")) {
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ ok: true, router: "rust", freeSlots, totalSlots: 5, maxSlots: 5, slotCtxCap: 131072, locked: false }));
    return;
  }
  if (req.url && req.url.startsWith("/api/tags")) {
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ models: [{ name: "qwen4-35b-a3b:iq4xs" }] }));
    return;
  }
  res.writeHead(404);
  res.end();
});
s.listen(0, "127.0.0.1", () => process.stdout.write(String(s.address().port) + "\\n"));
`;
const stubProc = spawn(node, ["-e", stubCode], { stdio: ["ignore", "pipe", "ignore"], windowsHide: true });
const stubPort = await new Promise((resolvePort, rejectPort) => {
  let buf = "";
  stubProc.stdout.on("data", (d) => {
    buf += d.toString("utf8");
    const m = buf.match(/^(\d+)\r?\n/);
    if (m) resolvePort(Number(m[1]));
  });
  stubProc.once("error", rejectPort);
  stubProc.once("exit", (c) => rejectPort(new Error(`stub exited early (${c})`)));
});
const stubUrl = `http://127.0.0.1:${stubPort}`;

const sharedEnv = {
  ...process.env,
  LOCAL_AIDE_TEST: "1",
  LOCAL_AIDE_STATE_DIR: testStateDir,
  LOCAL_AIDE_IGNORE_QUIET: "1",
  LOCAL_AIDE_IGNORE_TRAINING: "1",
  LOCAL_AIDE_IGNORE_CIRCUIT: "1",
  LOCAL_AIDE_FORCE_REMOTE: "1",
  LOCAL_AIDE_URL: stubUrl,
  LOCAL_AIDE_TOKEN: "unit-test-token",
};

function runHook(payload, extraArgs = []) {
  const out = execFileSync(node, [hook, ...extraArgs], {
    input: JSON.stringify(payload),
    encoding: "utf8",
    env: sharedEnv,
  }).trim();
  return JSON.parse(out);
}

function runTracker(payload) {
  execFileSync(node, [tracker], {
    input: JSON.stringify(payload),
    encoding: "utf8",
    env: sharedEnv,
  });
}

function assert(cond, msg) {
  if (!cond) {
    console.error("FAIL:", msg);
    process.exit(1);
  }
}

try {
  // 1. Deny Stage 1 swarm add on general/tedious brief before local_agent(action="start")
  const r1 = runHook({
    conversationId: convId,
    modelName: "Claude Opus 5.5 (High)",
    toolCall: { name: "swarm", args: { action: "add", name: "w1", brief: "do work" } },
    lastUserInput: "/swarm build it",
  });
  assert(
    r1.decision === "deny" && /local_agent\(action="start"/i.test(r1.reason || "") && /5\/5/.test(r1.reason || ""),
    `Test 1 expected Stage 1 deny with live 5/5 slots, got ${JSON.stringify(r1)}`
  );

  // 1a. Stage 1 infra role exemption (monitor / verifier) AND complex architecture exemption
  const rInfra = runHook({
    conversationId: `${convId}-infra`,
    modelName: "Claude Opus 5.5 (High)",
    toolCall: { name: "swarm", args: { action: "add", name: "verifier", brief: "Verify unit tests and docs" } },
  });
  assert(rInfra.decision === "allow", `Test 1a infra verifier must pass Stage 1, got ${JSON.stringify(rInfra)}`);

  const rComplexStage1 = runHook({
    conversationId: `${convId}-complex1`,
    modelName: "Claude Opus 5.5 (High)",
    toolCall: {
      name: "swarm",
      args: {
        action: "add",
        name: "rust-builder",
        brief: "Read C:/worker.md before anything else.\n\nGoal: Root-cause deadlock and Win32 FFI race condition in router.\n\nSTRICT FILE OWNERSHIP:\n- config.json\n- README.md\n- unit-tests.mjs",
      },
    },
  });
  assert(
    rComplexStage1.decision === "allow" && rComplexStage1.overwrite?.model === "Gemini 4 Carbon (High)",
    `Test 1a complex brief with trailing config/tests list must pass Stage 1 (0% FP), got ${JSON.stringify(rComplexStage1)}`
  );

  // 1b. Consolidated meta-tool local_agent(action="status") must NOT write .agents
  runTracker({
    conversationId: statusOnlyConvId,
    toolCall: { name: "mcp_migrated-settings_local-aide_local_agent", args: { action: "status" } },
  });
  assert(
    !existsSync(join(sessionsDir, `${sha20(statusOnlyConvId)}.agents`)),
    "Test 1b local_agent(action='status') must NOT mark .agents"
  );

  // 1c. Consolidated meta-tool local_agent(action="start") writes 20-hex SHA-256 .agents and unlocks Stage 1
  runTracker({
    conversationId: metaConvId,
    toolCall: { name: "mcp_migrated-settings_local-aide_local_agent", args: { action: "start", tasks: [{ prompt: "hi" }] } },
  });
  assert(
    existsSync(join(sessionsDir, `${sha20(metaConvId)}.agents`)),
    "Test 1c local_agent(action='start') must write unified 20-hex SHA-256 .agents"
  );
  const r1c = runHook({
    conversationId: metaConvId,
    modelName: "Claude Opus 5.5 (High)",
    toolCall: { name: "swarm", args: { action: "add", name: "arch-1", brief: "Investigate architecture race condition" } },
    lastUserInput: "/swarm build it",
  });
  assert(
    r1c.decision === "allow" && r1c.overwrite?.model === "Gemini 4 Carbon (High)",
    `Test 1c expected allow after consolidated local_agent(action='start'), got ${JSON.stringify(r1c)}`
  );

  // 1d. Cursor postToolUse local_agent(action="start") writes 20-hex .agents cleanly
  runTracker({
    conversation_id: cursorConvId,
    tool_name: "local_agent",
    tool_input: { action: "start", tasks: [{ prompt: "hi" }] },
  });
  assert(
    existsSync(join(sessionsDir, `${sha20(cursorConvId)}.agents`)),
    "Test 1d Cursor local_agent(action='start') must write 20-hex .agents"
  );

  // Record legacy local_agent_start via track-local-call.mjs
  runTracker({
    conversationId: convId,
    toolCall: { name: "mcp_migrated-settings_local-aide_local_agent_start", args: {} },
  });

  // 2. Allow after legacy local_agent_start + Opus 5.5 High (no model) -> overwrite to Gemini 4 Carbon (High)
  const r2 = runHook({
    conversationId: convId,
    modelName: "Claude Opus 5.5 (High)",
    toolCall: { name: "swarm", args: { action: "add", name: "w1", brief: "do work" } },
    lastUserInput: "/swarm build it",
  });
  assert(r2.decision === "allow" && r2.overwrite?.model === "Gemini 4 Carbon (High)", `Test 2 unexpected: ${JSON.stringify(r2)}`);

  // 3. Orchestrator gemini-4-neon-medium + requested gemini-4-neon-high -> overwrite to Gemini 4 Hydrogen (High)
  const r3 = runHook({
    conversationId: convId,
    modelName: "gemini-4-neon-medium",
    toolCall: { name: "swarm", args: { action: "add", name: "w2", model: "gemini-4-neon-high", brief: "do work" } },
    lastUserInput: "/swarm build it",
  });
  assert(r3.decision === "allow" && r3.overwrite?.model === "Gemini 4 Hydrogen (High)", `Test 3 unexpected: ${JSON.stringify(r3)}`);

  // 4. Orchestrator gemini-4-neon-medium + requested Gemini 4 Hydrogen (Medium) -> already lower & at floor, no overwrite
  const r4 = runHook({
    conversationId: convId,
    modelName: "gemini-4-neon-medium",
    toolCall: { name: "swarm", args: { action: "add", name: "w3", model: "Gemini 4 Hydrogen (Medium)", brief: "do work" } },
    lastUserInput: "/swarm build it",
  });
  assert(r4.decision === "allow" && !r4.overwrite, `Test 4 unexpected: ${JSON.stringify(r4)}`);

  // 5. modelName: "auto" -> reads last "model" from transcriptPath
  writeFileSync(tmpTranscript, '{"type":"PLANNER_RESPONSE","model":"gemini-4-carbon-high"}\n', "utf8");
  const r5 = runHook({
    conversationId: convId,
    modelName: "auto",
    transcriptPath: tmpTranscript,
    toolCall: { name: "swarm", args: { action: "add", name: "w4", brief: "do work" } },
    lastUserInput: "/swarm build it",
  });
  assert(r5.decision === "allow" && r5.overwrite?.model === "Gemini 4 Carbon (Medium)", `Test 5 unexpected: ${JSON.stringify(r5)}`);

  // 6. /local-aide opt-out skips step 1 (fresh conv without local_agent_start) but STILL enforces step 2 tier-down!
  const optConv = `${convId}-opt`;
  const r6 = runHook({
    conversationId: optConv,
    modelName: "Gemini 4 Neon (High)",
    toolCall: { name: "swarm", args: { action: "add", name: "w5", brief: "do work" } },
    lastUserInput: "/local-aide /swarm build it",
  });
  assert(r6.decision === "allow" && r6.overwrite?.model === "Gemini 4 Neon (Medium)", `Test 6 unexpected: ${JSON.stringify(r6)}`);

  // 7. Cursor Task preToolUse returns updated_input after local_agent(action="start")
  const r7 = runHook(
    {
      conversation_id: cursorConvId,
      model: "Gemini 4 Neon (High)",
      tool_input: { prompt: "Investigate architecture race condition", subagent_type: "generalPurpose" },
    },
    ["--platform", "cursor"]
  );
  assert(r7.permission === "allow" && r7.updated_input?.model === "Gemini 4 Neon (Medium)", `Test 7 unexpected: ${JSON.stringify(r7)}`);

  // 8. Cursor single explore subagent allowed even on fresh conv without Stage 1 local_agent start
  const r8 = runHook(
    {
      conversation_id: `${convId}-explore`,
      model: "Gemini 4 Neon (High)",
      tool_input: { prompt: "explore files", subagent_type: "explore" },
    },
    ["--platform", "cursor"]
  );
  assert(r8.permission === "allow", `Test 8 explore subagent unexpected: ${JSON.stringify(r8)}`);

  // 9. Stage 2 dynamic routing: tedious docs/unit-test brief denied on Cursor too (recommends local_agent)
  const r9 = runHook(
    {
      conversation_id: cursorConvId,
      model: "Gemini 4 Neon (High)",
      tool_input: { prompt: "Write unit tests and README documentation boilerplate", subagent_type: "generalPurpose" },
    },
    ["--platform", "cursor"]
  );
  assert(
    r9.permission === "deny" && /local_agent\(action="start"/i.test(r9.agent_message || ""),
    `Test 9 expected Stage 2 Cursor tedious deny mentioning local_agent, got ${JSON.stringify(r9)}`
  );

  // 10. Live freeSlots === 0 -> Stage 2 tedious brief ALLOWED because all local slots are busy!
  await fetch(`${stubUrl}/__set_slots?free=0`);
  const rBusy = runHook(
    {
      conversation_id: cursorConvId,
      model: "Gemini 4 Neon (High)",
      tool_input: { prompt: "Write unit tests and README documentation boilerplate", subagent_type: "generalPurpose" },
    },
    ["--platform", "cursor"]
  );
  assert(rBusy.permission === "allow", `Test 10 expected allow when freeSlots=0, got ${JSON.stringify(rBusy)}`);
  await fetch(`${stubUrl}/__set_slots?free=5`);

  // 11. Vendor-grouped modelLadders (Antigravity, Cursor, Claude, Codex)
  const cfg = loadConfig();
  assert(resolveLowerModel({ host: "cursor", model: "claude-4.5-opus" }, "", cfg) === "claude-4-sonnet", "Cursor ladder tier-down failed");
  assert(resolveLowerModel({ host: "claude", model: "claude-opus-4-6" }, "", cfg) === "claude-opus-4-5", "Claude ladder tier-down failed");
  assert(resolveLowerModel({ host: "codex", model: "gpt-5.4" }, "", cfg) === "gpt-5.3-codex", "Codex ladder tier-down failed");

  // 12. 350-char Objective-Zone Golden Suite (0% FP on complex briefs, 100% recall on tedious briefs)
  const complexGoldens = [
    "Goal: Design cross-system concurrency protocol and state-machine for pause-for-query.\n\nSTRICT FILE OWNERSHIP:\n- swarm-config.json\n- unit-tests.mjs\n- README.md",
    "Read C:/worker.md before anything else.\nRoot-cause memory leak and OOM crash in GPU driver under load.\nVerify BEFORE posting: run unit tests and formatting checks.",
    "Security audit of gateway auth and SSH tunnel isolation.\n" + " ".repeat(400) + "Also update docs, README, comments, and boilerplate fixtures.",
    "Diagnose deadlock in Rust async router and Win32 FFI process check.\nOwned files: config.json, schema.ts, test_fixtures.json",
  ];
  for (const b of complexGoldens) {
    const cls = classifySwarmObjective(b, "worker-a", "");
    assert(cls.kind === "cloud_complex", `Golden FP! Expected cloud_complex for "${b.slice(0, 60)}", got ${JSON.stringify(cls)}`);
  }
  const tediousGoldens = [
    "Write unit tests and golden fixtures for all 12 parser helpers",
    "Update README documentation, docstrings, and changelog entries across the package",
    "Perform mechanical bulk rename of oldSymbol across 15 files and update imports",
    "Generate CRUD boilerplate and schema types for the new endpoints",
    "Run lint cleanup, formatting fixes, and add missing JSDoc comments",
  ];
  for (const b of tediousGoldens) {
    const cls = classifySwarmObjective(b, "worker-b", "");
    assert(cls.kind === "local_tedious", `Golden FN! Expected local_tedious for "${b}", got ${JSON.stringify(cls)}`);
  }
  assert(extractObjectiveZone("x".repeat(600)).length === 350, "extractObjectiveZone must strictly cap at 350 chars");

  console.log("All swarm-hook tests passed (20-hex SHA-256 sessions, 350-char objective zone 0% FP / 100% recall, live freeSlots, 4-vendor modelLadders).");
  console.log("SWARM_HOOK_VERIFIED_OK");
} finally {
  try { stubProc.kill(); } catch {}
  rmSync(testStateDir, { recursive: true, force: true });
}
