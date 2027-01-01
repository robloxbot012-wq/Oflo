/**
 * verify-test-isolation.mjs — regression guard for the "[FAILED] Question: ..." monitor rows.
 *
 * Root cause (2026-12-16): verify-local-macros.mjs called the real ServerPC model with 5s
 * budgets. Every call timed out, wrote status:"error" rows to production telemetry/usage.log
 * (shown as [FAILED] in the monitor), and fed the shared circuit breaker, which can block
 * ALL local-aide calls for 120s.
 *
 * This script proves:
 *   1. Every verify-*.mjs that imports local-aide-client/local-macros is isolated
 *      (sets LOCAL_AIDE_TEST) or explicitly opts in with "local-aide-test: live-ok".
 *   2. LOCAL_AIDE_TEST=1 + LOCAL_AIDE_OFFLINE=1 => no network, no telemetry, no breaker writes.
 *   3. A timeout caused by the caller's own short budget does NOT trip the breaker.
 *   4. A genuine TTFT stall (watchdog shorter than budget) still DOES trip the breaker.
 *   5. bestEffort callers never trip the breaker.
 *
 * Run: node scripts/verify-test-isolation.mjs
 */

import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync } from "node:fs";
import http from "node:http";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const STATE_DIR = join(__dirname, "..", "state");
const PROD_TELEMETRY = join(STATE_DIR, "telemetry.jsonl");
const PROD_USAGE = join(STATE_DIR, "usage.log");
const PROD_CB = join(STATE_DIR, "circuit-breaker.json");

process.env.LOCAL_AIDE_TEST = "1";
process.env.LOCAL_AIDE_IGNORE_QUIET = "1";

let failed = 0;
function check(cond, msg) {
  if (cond) console.log("PASS:", msg);
  else {
    failed++;
    console.error("FAIL:", msg);
  }
}
const sizeOf = (p) => (existsSync(p) ? statSync(p).size : -1);
const readText = (p) => (existsSync(p) ? readFileSync(p, "utf8") : "");

// ── 1. Static: verify scripts that can reach the LLM must be isolated ──
for (const name of readdirSync(__dirname).filter((f) => /^verify-.*\.mjs$/.test(f))) {
  const src = readFileSync(join(__dirname, name), "utf8");
  const reachesLlm = /local-aide-client\.mjs|local-macros\.mjs/.test(src);
  if (!reachesLlm) continue;
  const ok = /LOCAL_AIDE_TEST/.test(src) || /local-aide-test:\s*live-ok/.test(src);
  check(ok, `${name} is isolated (LOCAL_AIDE_TEST) or marked live-ok`);
}

const probeNonce = `iso-nonce-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
const prodCbBefore = readText(PROD_CB);

const { runLocalAide } = await import("./local-aide-client.mjs");
const { readCircuitState, resetCircuitBreaker } = await import("./circuit-breaker.mjs");

// ── 2. Offline test mode: no network, no logs, no breaker ──
process.env.LOCAL_AIDE_OFFLINE = "1";
const t0 = Date.now();
const offline = await runLocalAide({ prompt: `${probeNonce} isolation offline probe` });
check(offline.isError === true && /offline/i.test(offline.text), "LOCAL_AIDE_OFFLINE returns an offline error");
check(Date.now() - t0 < 3000, "offline mode returns without waiting on the network");
delete process.env.LOCAL_AIDE_OFFLINE;

// ── 3-5. Breaker semantics against a hung fake Ollama ──
const tmp = mkdtempSync(join(tmpdir(), "la-isolation-"));
const hung = http.createServer((req, res) => {
  if (req.url?.startsWith("/api/tags")) {
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ models: [{ name: "qwen4-35b-a3b:iq4xs" }] }));
    return;
  }
  // /api/chat: accept but never answer (wedged / very slow model)
});
await new Promise((r) => hung.listen(0, "127.0.0.1", r));
const port = hung.address().port;

const saved = {
  LOCAL_AIDE_FORCE_REMOTE: process.env.LOCAL_AIDE_FORCE_REMOTE,
  LOCAL_AIDE_URL: process.env.LOCAL_AIDE_URL,
  LOCAL_AIDE_TOKEN: process.env.LOCAL_AIDE_TOKEN,
  LOCAL_AIDE_CIRCUIT_FILE: process.env.LOCAL_AIDE_CIRCUIT_FILE,
};
process.env.LOCAL_AIDE_FORCE_REMOTE = "1";
process.env.LOCAL_AIDE_URL = `http://127.0.0.1:${port}`;
process.env.LOCAL_AIDE_TOKEN = "test";
process.env.LOCAL_AIDE_CIRCUIT_FILE = join(tmp, "cb.json");

try {
  resetCircuitBreaker();
  const short = await runLocalAide({
    prompt: `${probeNonce} budget-limited probe`,
    timeoutMs: 5000,
    allowLongTimeout: true,
  });
  check(short.isError === true, "5s-budget call against slow model errors");
  check(readCircuitState().consecutiveFailures === 0, "caller-budget timeout does NOT count against the breaker");

  resetCircuitBreaker();
  const best = await runLocalAide({
    prompt: `${probeNonce} best-effort probe`,
    timeoutMs: 20000,
    ttftMs: 1500,
    idleStreamMs: 1500,
    bestEffort: true,
    allowLongTimeout: true,
  });
  check(best.isError === true, "bestEffort call errors on stall");
  check(readCircuitState().consecutiveFailures === 0, "bestEffort stall does NOT count against the breaker");

  resetCircuitBreaker();
  const stall = await runLocalAide({
    prompt: `${probeNonce} ttft stall probe`,
    timeoutMs: 20000,
    ttftMs: 1500,
    idleStreamMs: 1500,
    allowLongTimeout: true,
  });
  check(stall.isError === true, "genuine TTFT stall errors");
  check(readCircuitState().consecutiveFailures >= 1, "genuine TTFT stall DOES count against the breaker");
  resetCircuitBreaker();
} finally {
  await new Promise((r) => {
    hung.closeAllConnections?.();
    hung.close(() => r());
  });
  for (const [k, v] of Object.entries(saved)) {
    if (v === undefined) delete process.env[k];
    else process.env[k] = v;
  }
  try { rmSync(tmp, { recursive: true, force: true }); } catch {}
}

// ── Production state untouched by this test run (immune to concurrent live IDE hook writes) ──
check(!readText(PROD_TELEMETRY).includes(probeNonce), "production telemetry.jsonl has zero test probe entries");
check(!readText(PROD_USAGE).includes(probeNonce), "production usage.log has zero test probe entries");
check(readText(PROD_CB) === prodCbBefore, "production circuit-breaker.json untouched");

console.log(failed ? `\n=== ${failed} FAILED ===` : "\n=== ALL ISOLATION CHECKS PASSED ===");
process.exit(failed ? 1 : 0);
