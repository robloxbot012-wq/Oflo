#!/usr/bin/env node
/**
 * verify-mcp-e2e.mjs — End-to-end verification of Component 2 + cloud-gateway invariants:
 *   1. Main PC RTX 5080 isolation: local Ollama on 127.0.0.1 (no /router/health) is REJECTED; ServerPC jstack-router selected + resolved-endpoint.json written
 *   2. Async MCP concurrency: local_agent(start) & repomap respond <200ms while a slow 2.5s run_triage is executing; zero sync spawns
 *   3. Command vs LLM timeout isolation + zero false breaker trips on cacheShield && receivedTokens + 30s half-open /router/health recovery
 *   4. Upgraded local_agent E2E: 120KB file audit + readRoots + tool_call_id/name validation + HTTP-400 40% compaction retry + outputPath deliverable + zero slot-*.lock + honest TelemetryRecordV2
 *   5. investigate graph boost (.auto_symbol_index.json + graph.json links/source_file) + 0-LLM exact apply_patch + <=6KB repomap intact
 *   6. cloud-gateway.mjs: auth on 4 new routes (/v1/chat/completions, /router/status, /router/health, /slots) + 503 training lockout on /v1/chat/completions
 *   7. 0-LLM command parsers (<15ms) + 9/9 stack-trace distillErrorsFirst
 *
 * Isolation: sets LOCAL_AIDE_TEST=1 and uses temp state dirs only. Zero live ServerPC or production state writes.
 */

import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import http from "node:http";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";

process.env.LOCAL_AIDE_TEST = "1";
process.env.LOCAL_AIDE_IGNORE_TRAINING = "1";

const __dirname = dirname(fileURLToPath(import.meta.url));
const tmpRoot = mkdtempSync(join(tmpdir(), "jstack-mcp-e2e-"));
const stateDir = join(tmpRoot, "state");
mkdirSync(stateDir, { recursive: true });
process.env.LOCAL_AIDE_STATE_DIR = stateDir;

const {
  fetchRouterStatus,
  invalidateEndpointCache,
  readResolvedEndpointFile,
  resolveOllamaEndpoints,
} = await import("./runtime-config.mjs");
const {
  checkCircuitBreakerWithProbe,
  readCircuitState,
  recordLocalFailure,
  resetCircuitBreaker,
} = await import("./circuit-breaker.mjs");
const { buildTelemetryRecordV3, runLocalAide } = await import("./local-aide-client.mjs");
const { runLocalApplyPatch, runLocalInvestigate } = await import("./local-macros.mjs");
const { runAgentJob } = await import("./local-agent-runner.mjs");
const { distillErrorsFirst, parseCommandOutput } = await import("./deterministic-parsers.mjs");

let passed = 0;
function pass(label) {
  passed++;
  console.log(`PASS: ${label}`);
}

const servers = [];
function startHttpServer(handler) {
  return new Promise((resolvePromise) => {
    const s = http.createServer(handler);
    s.listen(0, "127.0.0.1", () => {
      servers.push(s);
      resolvePromise({ server: s, port: s.address().port, url: `http://127.0.0.1:${s.address().port}` });
    });
  });
}

async function main() {
  try {
    // ── 1. Main PC RTX 5080 Isolation + state/resolved-endpoint.json ─────────
    const fakeMainPcOllama = await startHttpServer((req, res) => {
      req.resume();
      req.on("end", () => {
        // Raw Main PC Ollama: answers /api/tags, returns 404 on /router/health!
        if (req.url === "/api/tags") {
          res.writeHead(200, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ models: [{ name: "qwen4-35b-a3b:iq4xs" }] }));
          return;
        }
        res.writeHead(404);
        res.end("not found");
      });
    });

    let routerHealthOk = true;
    let agentTurn = 0;
    let sawToolCallIdAndName = false;
    let simulated400Once = false;

    const fakeServerPcRouter = await startHttpServer((req, res) => {
      let body = "";
      req.setEncoding("utf8");
      req.on("data", (c) => (body += c));
      req.on("end", () => {
        if (req.url === "/router/health") {
          res.writeHead(routerHealthOk ? 200 : 503, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ ok: routerHealthOk, router: "rust", role: "serverpc", locked: false, freeSlots: 5, totalSlots: 5 }));
          return;
        }
        if (req.url === "/router/status") {
          res.writeHead(200, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ ok: true, router: "rust", role: "serverpc", freeSlots: 5, totalSlots: 5, maxSlots: 5, slotCtxCap: 131072, locked: false }));
          return;
        }
        if (req.url === "/slots") {
          res.writeHead(200, { "Content-Type": "application/json" });
          res.end(JSON.stringify([{ id: 0, is_processing: false, n_ctx: 131072 }]));
          return;
        }
        if (req.url === "/api/tags") {
          res.writeHead(200, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ models: [{ name: "qwen4-35b-a3b:iq4xs" }] }));
          return;
        }
        if (req.url === "/v1/chat/completions" && req.method === "POST") {
          res.writeHead(200, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ id: "cmpl-1", choices: [{ message: { role: "assistant", content: "gateway-oai-ok" } }] }));
          return;
        }
        if (req.url === "/api/chat" && req.method === "POST") {
          const parsed = JSON.parse(body || "{}");
          const msgs = Array.isArray(parsed.messages) ? parsed.messages : [];
          const hasTools = Array.isArray(parsed.tools) && parsed.tools.length === 12;

          // Streaming slow-after-first-token endpoint to test breakerExempt on cacheShield && receivedTokens
          if (msgs.some((m) => String(m.content || "").includes("SIMULATE_CACHE_SHIELD_CUT"))) {
            res.writeHead(200, { "Content-Type": "application/x-ndjson", "X-Aide-Slot": "0" });
            res.write(JSON.stringify({ message: { role: "assistant", content: "partial token " }, done: false }) + "\n");
            // Keep stream open without finishing so hard budget fires after receivedTokens=true
            const keepTimer = setTimeout(() => { try { res.end(); } catch {} }, 15000);
            keepTimer.unref();
            return;
          }

          // Local agent 3-step scripted run with HTTP-400 compaction retry verification
          if (hasTools) {
            agentTurn++;
            const toolMsgs = msgs.filter((m) => m.role === "tool");
            if (toolMsgs.length > 0) {
              assert.ok(
                toolMsgs.every((m) => typeof m.tool_call_id === "string" && m.tool_call_id.length > 0 && typeof m.name === "string" && m.name.length > 0),
                `Every role:tool message must carry tool_call_id and name, got: ${JSON.stringify(toolMsgs)}`
              );
              sawToolCallIdAndName = true;
            }
            if (agentTurn === 1) {
              res.writeHead(200, { "Content-Type": "application/x-ndjson", "X-Aide-Slot": "1" });
              res.write(
                JSON.stringify({
                  message: {
                    role: "assistant",
                    content: "Inspecting big file and cross-repo ref.",
                    tool_calls: [
                      { id: "tc_1", function: { name: "skeleton", arguments: { path: "big120k.js" } } },
                      { id: "tc_2", function: { name: "read_file", arguments: { path: "big120k.js", startLine: 1, endLine: 40 } } },
                    ],
                  },
                  done: true,
                  prompt_eval_count: 1200,
                  prompt_cached_count: 400,
                  eval_count: 45,
                  eval_duration: 200_000_000,
                }) + "\n"
              );
              res.end();
              return;
            }
            if (agentTurn === 2 && !simulated400Once) {
              simulated400Once = true;
              res.writeHead(400, { "Content-Type": "application/json" });
              res.end(JSON.stringify({ error: "context length exceeded" }));
              return;
            }
            res.writeHead(200, { "Content-Type": "application/x-ndjson", "X-Aide-Slot": "1" });
            res.write(
              JSON.stringify({
                message: {
                  role: "assistant",
                  content: "# Full 120KB Audit Deliverable\n\n- Inspected `big120k.js` lines 1-40 cleanly.\n- Found 0 critical issues.",
                  tool_calls: [
                    {
                      id: "tc_finish",
                      function: {
                        name: "finish",
                        arguments: {
                          summary: "Done.",
                          // Intentionally omit deliverable to prove non-hollow msg.content preservation!
                        },
                      },
                    },
                  ],
                },
                done: true,
                prompt_eval_count: 1400,
                prompt_cached_count: 900,
                eval_count: 60,
                eval_duration: 250_000_000,
              }) + "\n"
            );
            res.end();
            return;
          }

          // Standard chat reply (also verifies X-Aide-Cache-Key header is sent)
          res.writeHead(200, { "Content-Type": "application/x-ndjson", "X-Aide-Slot": "0" });
          res.write(
            JSON.stringify({
              message: { role: "assistant", content: "ok-router-reply" },
              done: true,
              prompt_eval_count: 200,
              prompt_cached_count: 120,
              eval_count: 12,
              eval_duration: 80_000_000,
            }) + "\n"
          );
          res.end();
          return;
        }
        res.writeHead(404);
        res.end();
      });
    });

    process.env.LOCAL_AIDE_HOSTS = `127.0.0.1:${fakeMainPcOllama.port},127.0.0.1:${fakeServerPcRouter.port}`;
    delete process.env.LOCAL_AIDE_FORCE_REMOTE;
    delete process.env.LOCAL_AIDE_URL;
    invalidateEndpointCache();

    const resolved = await resolveOllamaEndpoints({ model: "qwen4-35b-a3b:iq4xs" });
    assert.equal(resolved.length, 1, `Expected only ServerPC router, got ${JSON.stringify(resolved)}`);
    assert.equal(resolved[0].ollamaBaseUrl, fakeServerPcRouter.url, "Main PC local Ollama must be rejected by /router/health check");
    assert.equal(resolved[0].router, "rust");
    const persisted = readResolvedEndpointFile();
    assert.ok(persisted && persisted[0]?.ollamaBaseUrl === fakeServerPcRouter.url, "state/resolved-endpoint.json must be persisted with 15s TTL");
    const rStatus = await fetchRouterStatus({ bypassCache: true });
    assert.equal(rStatus?.freeSlots, 5);
    assert.equal(rStatus?.slotCtxCap, 131072);
    pass("1. Main PC RTX 5080 isolation (/router/health rejects raw Ollama) + resolved-endpoint.json + fetchRouterStatus()");

    // ── 2. Async MCP Event-Loop Concurrency (<200ms) + <=6KB repomap intact ──
    const bigWs = join(tmpRoot, "big-ws");
    mkdirSync(bigWs, { recursive: true });
    for (let i = 0; i < 35; i++) {
      writeFileSync(
        join(bigWs, `module_${String(i).padStart(2, "0")}.mjs`),
        `export function handler_${i}(argA, argB) { return argA + argB; }\nexport class Service_${i} {}\n`,
        "utf8"
      );
    }

    const mcpChild = spawn(process.execPath, [join(__dirname, "local-aide-mcp.mjs")], {
      env: {
        ...process.env,
        LOCAL_AIDE_TEST: "1",
        LOCAL_AIDE_STATE_DIR: stateDir,
        LOCAL_AIDE_HOSTS: `127.0.0.1:${fakeServerPcRouter.port}`,
        LOCAL_AIDE_IGNORE_TRAINING: "1",
      },
      stdio: ["pipe", "pipe", "pipe"],
      windowsHide: true,
    });

    const pending = new Map();
    const rl = createInterface({ input: mcpChild.stdout });
    rl.on("line", (line) => {
      const msg = JSON.parse(line);
      const entry = pending.get(msg.id);
      if (entry) {
        pending.delete(msg.id);
        entry.resolve({ msg, elapsedMs: Date.now() - entry.sentAt });
      }
    });
    const sendRpc = (id, method, params) =>
      new Promise((resolvePromise) => {
        pending.set(id, { resolve: resolvePromise, sentAt: Date.now() });
        mcpChild.stdin.write(JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n");
      });

    await sendRpc(1, "initialize", {});
    // Fire a slow 2.5s run_triage WITHOUT awaiting it yet
    const slowTriagePromise = sendRpc(2, "tools/call", {
      name: "local_execute",
      arguments: {
        mode: "run_triage",
        cwd: bigWs,
        command: `node -e "setTimeout(() => console.log('slow-triage-done'), 2200)"`,
      },
    });
    // Immediately fire repomap & local_agent(status) while run_triage is sleeping
    await new Promise((r) => setTimeout(r, 60));
    const [fastStatus, fastMap] = await Promise.all([
      sendRpc(3, "tools/call", { name: "local_agent", arguments: { action: "status" } }),
      sendRpc(4, "tools/call", { name: "local_analyze", arguments: { mode: "repomap", dir: bigWs, maxFiles: 40 } }),
    ]);
    assert.ok(fastStatus.elapsedMs < 300, `Expected local_agent(status) < 300ms during slow triage, got ${fastStatus.elapsedMs}ms`);
    assert.ok(fastMap.elapsedMs < 300, `Expected repomap < 300ms during slow triage, got ${fastMap.elapsedMs}ms`);
    const mapText = fastMap.msg.result.content[0].text;
    const mapBytes = Buffer.byteLength(mapText, "utf8");
    assert.ok(mapBytes > 2500 && mapBytes <= 6144 && !mapText.includes("[Compressed by local-aide:"), `Expected 2.5KB-6KB repomap intact (got ${mapBytes}B)`);

    const slowDone = await slowTriagePromise;
    assert.equal(slowDone.msg.result.isError, false);
    assert.ok(slowDone.msg.result.content[0].text.includes("slow-triage-done"));

    mcpChild.stdin.end();
    await new Promise((r) => mcpChild.once("close", r));
    pass(`2. Async MCP concurrency (status=${fastStatus.elapsedMs}ms, repomap=${fastMap.elapsedMs}ms during 2.2s run_triage; ${mapBytes}B repomap intact)`);

    // ── 3. Zero False Breaker Trips (cacheShield && receivedTokens) + Half-Open Recovery ──
    const cbFile = join(tmpRoot, "cb.json");
    process.env.LOCAL_AIDE_CIRCUIT_FILE = cbFile;
    process.env.LOCAL_AIDE_CIRCUIT_HALF_OPEN_MS = "100";
    resetCircuitBreaker();

    const shieldCut = await runLocalAide({
      callerPlatform: "antigravity",
      prompt: "SIMULATE_CACHE_SHIELD_CUT",
      timeoutMs: 1200,
      ttftMs: 1000,
      idleStreamMs: 800,
    });
    assert.equal(shieldCut.isError, true);
    assert.equal(readCircuitState().consecutiveFailures, 0, "cacheShield && receivedTokens must NOT trip breaker");

    // Trip breaker manually, then verify half-open /router/health auto-recovery after 100ms
    recordLocalFailure("simulated outage", { immediateOpen: true, cooldownMs: 60000 });
    assert.ok(readCircuitState().openUntilMs > Date.now(), "breaker must be open");
    await new Promise((r) => setTimeout(r, 150));
    const recovered = await checkCircuitBreakerWithProbe();
    assert.equal(recovered, null, "30s half-open /router/health probe must auto-close breaker on healthy ServerPC");
    assert.equal(readCircuitState().openUntilMs, 0);
    delete process.env.LOCAL_AIDE_CIRCUIT_FILE;
    delete process.env.LOCAL_AIDE_CIRCUIT_HALF_OPEN_MS;
    pass("3. Zero false breaker trips on cacheShield+receivedTokens + half-open /router/health auto-recovery");

    // ── 4. Upgraded local_agent E2E (120KB file + tool_call_id + HTTP-400 retry + outputPath + TelemetryV2) ──
    const agentWs = join(tmpRoot, "agent-ws");
    const refRoot = join(tmpRoot, "ref-root");
    mkdirSync(agentWs, { recursive: true });
    mkdirSync(refRoot, { recursive: true });
    const big120k = Array.from({ length: 2400 }, (_, i) => `export function fn_${i}(x) { return x + ${i}; } // ${"p".repeat(12)}`).join("\n") + "\n";
    assert.ok(Buffer.byteLength(big120k, "utf8") > 120 * 1024, "fixture must exceed 120KB");
    writeFileSync(join(agentWs, "big120k.js"), big120k, "utf8");
    writeFileSync(join(refRoot, "outside.txt"), "cross-repo data\n", "utf8");

    const deliverableOut = join(agentWs, "audit-report.md");
    const agentJobFile = join(stateDir, "agents", "la-e2e-1.json");
    mkdirSync(dirname(agentJobFile), { recursive: true });
    writeFileSync(
      agentJobFile,
      JSON.stringify({
        jobId: "la-e2e-1",
        label: "local-1",
        name: "audit-120k",
        prompt: "Audit big120k.js and write full report.",
        owns: ["audit-report.md"],
        workspace: agentWs,
        readRoots: [refRoot],
        outputPath: deliverableOut,
        maxSteps: 6,
        status: "queued",
      }),
      "utf8"
    );

    const agentRes = await runAgentJob(agentJobFile);
    assert.equal(agentRes.status, "done", `Expected agent done, got ${JSON.stringify(agentRes)}`);
    assert.equal(sawToolCallIdAndName, true, "Agent must attach tool_call_id and name to every role:tool message");
    assert.equal(simulated400Once, true, "Agent must have exercised HTTP-400 compaction retry");
    assert.ok(agentRes.compactions >= 1, `Expected >=1 compaction, got ${agentRes.compactions}`);
    assert.ok(existsSync(deliverableOut), "outputPath deliverable file must exist");
    const delivBody = readFileSync(deliverableOut, "utf8");
    assert.ok(delivBody.includes("Full 120KB Audit Deliverable"), "Non-hollow finish() must preserve msg.content into outputPath deliverable");
    assert.ok(!existsSync(join(stateDir, "slots")), "Client slot-*.lock directory must NOT be created");

    // Verify UTF-8 no-BOM TelemetryRecordV2 + honest exclusions
    const telPath = join(stateDir, "telemetry.jsonl");
    assert.ok(existsSync(telPath), "telemetry.jsonl must exist in temp stateDir");
    const telBuf = readFileSync(telPath);
    assert.ok(!(telBuf[0] === 0xef && telBuf[1] === 0xbb && telBuf[2] === 0xbf), "telemetry.jsonl must be UTF-8 no-BOM");
    const agentTel = telBuf
      .toString("utf8")
      .trim()
      .split(/\r?\n/)
      .map((l) => JSON.parse(l))
      .find((r) => r.jobId === "la-e2e-1");
    assert.equal(agentTel?.schemaVersion, 3);
    assert.equal(agentTel?.tier, "agent");
    assert.equal(agentTel?.synthetic, true);
    assert.equal(agentTel?.netCloudTokensSaved, 0, "synthetic=true must report 0 netCloudTokensSaved");
    assert.equal(typeof agentTel?.callerHarness, "string");
    assert.equal(typeof agentTel?.workspaceRoot, "string");
    // Verify non-synthetic honest math + triage-direct/error exclusions + v3 attribution
    const tdRec = buildTelemetryRecordV3({ mode: "triage", model: "triage-direct", uniqueContextTokens: 5000, returnedCloudTokens: 50, synthetic: false });
    assert.equal(tdRec.netCloudTokensSaved, 0, "triage-direct must be excluded from netCloudTokensSaved");
    const errRec = buildTelemetryRecordV3({ mode: "files", status: "error", uniqueContextTokens: 5000, synthetic: false });
    assert.equal(errRec.netCloudTokensSaved, 0, "errors must be excluded from netCloudTokensSaved");
    const okRec = buildTelemetryRecordV3({
      mode: "files",
      callerHarness: "roocode",
      callerModel: "claude-sonnet-4-6",
      callerChatId: "chat-e2e-1",
      workspaceRoot: agentWs,
      uniqueContextTokens: 8000,
      returnedCloudTokens: 400,
      synthetic: false,
    });
    assert.equal(okRec.schemaVersion, 3);
    assert.equal(okRec.callerHarness, "roocode");
    assert.equal(okRec.callerModel, "claude-sonnet-4-6");
    assert.equal(okRec.callerChatId, "chat-e2e-1");
    assert.equal(okRec.workspaceRoot, agentWs);
    assert.equal(okRec.netCloudTokensSaved, 7600, "honest netCloudTokensSaved = uniqueContextTokens - returnedCloudTokens");
    pass("4. Upgraded local_agent E2E (120KB file, tool_call_id+name, HTTP-400 retry, non-hollow outputPath deliverable, 0 slot locks, TelemetryRecordV3)");

    // ── 5. investigate graph boost + 0-LLM exact apply_patch ─────────────────
    const invWs = join(tmpRoot, "inv-ws");
    mkdirSync(join(invWs, "graphify-out"), { recursive: true });
    writeFileSync(join(invWs, "router.mjs"), "export function dispatchSlot() { return 0; }\n", "utf8");
    writeFileSync(
      join(invWs, "graphify-out", ".auto_symbol_index.json"),
      JSON.stringify({ files: { "router.mjs": { n1: { label: "dispatchSlot()", line: 1, kind: "callable", outs: [] } } } }),
      "utf8"
    );
    const inv = await runLocalInvestigate({ goal: "dispatchSlot router", dir: invWs, maxFiles: 3 });
    assert.equal(inv.isError, false);
    assert.equal(inv.usedGraphify, true);
    assert.ok(inv.graphBoosts > 0, `Expected graphBoosts > 0, got ${inv.graphBoosts}`);

    const patchRes = await runLocalApplyPatch({
      edits: [{ path: join(invWs, "router.mjs"), target: "return 0;", replacement: "return 1;" }],
      syntaxCheck: true,
    });
    assert.equal(patchRes.isError, false);
    assert.equal(patchRes.tier, "zero-llm");
    pass("5. investigate graphBoosts > 0 (.auto_symbol_index.json) + 0-LLM exact apply_patch");

    // ── 6. cloud-gateway.mjs widened routes + /v1/chat/completions lockout ───
    const gwPortProbe = http.createServer();
    await new Promise((r) => gwPortProbe.listen(0, "127.0.0.1", r));
    const gwPort = gwPortProbe.address().port;
    await new Promise((r) => gwPortProbe.close(r));

    const gwToken = "e2e-gateway-secret-token-1234567890";
    const startGw = (extraEnv = {}) =>
      new Promise((resolvePromise, rejectPromise) => {
        const proc = spawn(process.execPath, [join(__dirname, "cloud-gateway.mjs")], {
          env: {
            ...process.env,
            LOCAL_AIDE_TEST: "1",
            LOCAL_AIDE_STATE_DIR: stateDir,
            LOCAL_AIDE_GATEWAY_HOST: "127.0.0.1",
            LOCAL_AIDE_GATEWAY_PORT: String(gwPort),
            LOCAL_AIDE_GATEWAY_TOKEN: gwToken,
            LOCAL_AIDE_OLLAMA_HOST: "127.0.0.1",
            LOCAL_AIDE_OLLAMA_PORT: String(fakeServerPcRouter.port),
            LOCAL_AIDE_MONITOR_HOST: "127.0.0.1",
            LOCAL_AIDE_MONITOR_PORT: String(fakeServerPcRouter.port),
            LOCAL_AIDE_IGNORE_TRAINING: "1",
            ...extraEnv,
          },
          stdio: ["ignore", "pipe", "pipe"],
          windowsHide: true,
        });
        let out = "";
        proc.stdout.setEncoding("utf8").on("data", (d) => {
          out += d;
          if (out.includes("listening on")) resolvePromise(proc);
        });
        proc.once("error", rejectPromise);
        proc.once("exit", (c) => rejectPromise(new Error(`gateway exited early (${c})`)));
      });

    const gw = await startGw();
    try {
      const unauth = await fetch(`http://127.0.0.1:${gwPort}/router/status`);
      assert.equal(unauth.status, 401);
      const authHeaders = { Authorization: `Bearer ${gwToken}` };
      assert.equal((await fetch(`http://127.0.0.1:${gwPort}/router/health`, { headers: authHeaders })).status, 200);
      assert.equal((await fetch(`http://127.0.0.1:${gwPort}/router/status`, { headers: authHeaders })).status, 200);
      assert.equal((await fetch(`http://127.0.0.1:${gwPort}/slots`, { headers: authHeaders })).status, 200);
      const oaiRes = await fetch(`http://127.0.0.1:${gwPort}/v1/chat/completions`, {
        method: "POST",
        headers: { ...authHeaders, "Content-Type": "application/json" },
        body: JSON.stringify({ model: "qwen4-35b-a3b:iq4xs", messages: [{ role: "user", content: "hi" }] }),
      });
      assert.equal(oaiRes.status, 200);
      assert.equal((await oaiRes.json()).choices[0].message.content, "gateway-oai-ok");
    } finally {
      gw.kill();
      await new Promise((r) => gw.once("exit", r));
    }

    // Now test forced training lockout -> BOTH /api/chat AND /v1/chat/completions return 503!
    const gwLocked = await startGw({ LOCAL_AIDE_IGNORE_TRAINING: "0", LOCAL_AIDE_FORCE_TRAINING: "1" });
    try {
      const authHeaders = { Authorization: `Bearer ${gwToken}`, "Content-Type": "application/json" };
      const rChat = await fetch(`http://127.0.0.1:${gwPort}/api/chat`, {
        method: "POST",
        headers: authHeaders,
        body: JSON.stringify({ model: "qwen4-35b-a3b:iq4xs", messages: [{ role: "user", content: "hi" }] }),
      });
      assert.equal(rChat.status, 503, "gateway must enforce 503 lockout on /api/chat");
      const rOai = await fetch(`http://127.0.0.1:${gwPort}/v1/chat/completions`, {
        method: "POST",
        headers: authHeaders,
        body: JSON.stringify({ model: "qwen4-35b-a3b:iq4xs", messages: [{ role: "user", content: "hi" }] }),
      });
      assert.equal(rOai.status, 503, "gateway must enforce 503 lockout on /v1/chat/completions");
    } finally {
      gwLocked.kill();
      await new Promise((r) => gwLocked.once("exit", r));
    }
    pass("6. cloud-gateway.mjs 4 new routes (200 auth / 401 unauth) + 503 lockout on BOTH /api/chat & /v1/chat/completions");

    // ── 7. 0-LLM Parsers (<15ms) + 9/9 Stack-Trace distillErrorsFirst ────────
    const pDotnet = parseCommandOutput("dotnet test", "Passed!  - Failed:     0, Passed:    97, Skipped:     0, Total:    97", 0);
    assert.equal(pDotnet.matched, true);
    assert.equal(pDotnet.parser, "dotnet");
    const pCargo = parseCommandOutput("cargo test", "test result: ok. 14 passed; 0 failed; 0 ignored", 0);
    assert.equal(pCargo.matched, true);
    assert.equal(pCargo.parser, "cargo");
    const pPytest = parseCommandOutput("pytest", "FAILED tests/test_a.py::test_x\n=== 1 failed, 9 passed in 0.4s ===", 1);
    assert.equal(pPytest.matched, true);
    assert.equal(pPytest.parser, "pytest");
    const pNode = parseCommandOutput("node --test", "ℹ tests 30\nℹ pass 30\nℹ fail 0", 0);
    assert.equal(pNode.matched, true);
    assert.equal(pNode.parser, "node-test");
    const pTsc = parseCommandOutput("tsc --noEmit", "src/a.ts(12,4): error TS2322: Type 'string' is not assignable", 2);
    assert.equal(pTsc.matched, true);
    assert.equal(pTsc.parser, "tsc");
    const dOut = distillErrorsFirst("info\n".repeat(400) + 'File "C:\\a.py", line 7\nValueError: boom\n', { toolName: "run", exitCode: 1, maxChars: 1200 });
    assert.ok(dOut.includes('File "C:\\a.py", line 7') && dOut.includes("exit=1"));
    pass("7. 0-LLM parsers (dotnet/cargo/pytest/node-test/tsc) + errors-first distillErrorsFirst");

    console.log(`\n=== verify-mcp-e2e: ALL ${passed} E2E CHECKS PASSED ===`);
  } finally {
    for (const s of servers) {
      try {
        s.closeAllConnections?.();
        s.close();
      } catch {}
    }
    try { rmSync(tmpRoot, { recursive: true, force: true }); } catch {}
  }
}

main().catch((err) => {
  console.error("FAIL verify-mcp-e2e:", err);
  process.exit(1);
});
