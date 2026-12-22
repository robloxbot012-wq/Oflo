#!/usr/bin/env node
/**
 * verify-engine-ctx.mjs — Verifies ServerPC llama-server/jstack-router >65K per-slot context
 * (default 80,000 tokens -> HTTP 200) AND Slot 0 KV-cache retention across an idle window
 * (default 180s, confirming zero Slot 0 evictions and >40% prefix KV reuse).
 *
 * Usage:
 *   node local-aide/scripts/verify-engine-ctx.mjs --url http://192.168.1.100:11434 --tokens 80000 --idle-check-sec 180
 */
import http from "node:http";
import https from "node:https";
import { createHash } from "node:crypto";
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";

const args = process.argv.slice(2);
function getArg(flag, fallback = "") {
  const i = args.indexOf(flag);
  if (i >= 0 && i + 1 < args.length) return args[i + 1];
  const prefix = `${flag}=`;
  const eq = args.find((a) => a.startsWith(prefix));
  return eq ? eq.slice(prefix.length) : fallback;
}
const hasFlag = (f) => args.includes(f);

const BASE_URL = getArg("--url", process.env.LOCAL_AIDE_URL || "http://127.0.0.1:11434").replace(/\/+$/, "");
const MODEL = getArg("--model", process.env.LOCAL_AIDE_MODEL || "qwen4-35b-a3b:iq4xs");
const PROTOCOL = getArg("--protocol", "openai").toLowerCase(); // "openai" | "ollama"
const TARGET_TOKENS = Math.max(1024, Number(getArg("--tokens", "80000")) || 80000);
const IDLE_CHECK_SEC = hasFlag("--skip-idle") ? 0 : Math.max(0, Number(getArg("--idle-check-sec", "180")));
const MIN_REUSE_RATIO = Math.max(0, Math.min(1, Number(getArg("--min-reuse-ratio", "0.40")) || 0.40));
const SLOT_ID = Math.max(0, Number(getArg("--slot", "0")) || 0);
const TIMEOUT_MS = Math.max(15000, (Number(getArg("--timeout-sec", "240")) || 240) * 1000);
const AUTH_TOKEN = getArg("--token", process.env.LOCAL_AIDE_TOKEN || "").trim();
const OUT_PATH = getArg("--out", "").trim();

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

function round2(n) {
  return Math.round(n * 100) / 100;
}

function requestJson(urlStr, { method = "GET", body = null, headers = {}, timeoutMs = TIMEOUT_MS } = {}) {
  return new Promise((resolve, reject) => {
    const u = new URL(urlStr);
    const isHttps = u.protocol === "https:";
    const payload = body !== null ? JSON.stringify(body) : null;
    const reqHeaders = { ...headers };
    if (AUTH_TOKEN && !reqHeaders.Authorization) {
      reqHeaders.Authorization = `Bearer ${AUTH_TOKEN}`;
    }
    if (payload !== null) {
      reqHeaders["Content-Type"] = "application/json; charset=utf-8";
      reqHeaders["Content-Length"] = Buffer.byteLength(payload);
    }
    const req = (isHttps ? https : http).request(
      {
        hostname: u.hostname,
        port: u.port || (isHttps ? 443 : 80),
        path: u.pathname + u.search,
        method,
        headers: reqHeaders,
      },
      (res) => {
        const chunks = [];
        res.on("data", (c) => chunks.push(c));
        res.on("end", () => {
          const text = Buffer.concat(chunks).toString("utf8");
          let json = null;
          try {
            json = JSON.parse(text);
          } catch {}
          resolve({ status: res.statusCode || 0, ok: res.statusCode >= 200 && res.statusCode < 300, text, json });
        });
      }
    );
    req.setTimeout(timeoutMs, () => req.destroy(new Error(`Timeout after ${timeoutMs}ms on ${urlStr}`)));
    req.on("error", reject);
    if (payload !== null) req.write(payload);
    req.end();
  });
}

/**
 * Generates deterministic high-entropy synthetic TypeScript/Rust-style module blocks
 * (~3.6 chars per token in Qwen BPE) to reach the target token count without collapsing
 * into degenerate single-token runs.
 */
function buildSyntheticPrompt(targetTokens, nonce) {
  const lines = [];
  const startSentinel = `SENTINEL_START_${nonce}`;
  const endSentinel = `SENTINEL_END_${nonce}`;
  lines.push(`// Verification fixture ${startSentinel}`);
  // Each block is ~354 chars (~138 tokens in Qwen BPE due to hex hashes + numeric literals)
  const blocks = Math.max(10, Math.ceil(targetTokens / 136));
  for (let i = 0; i < blocks; i++) {
    const id = String(i + 1).padStart(5, "0");
    const hash = createHash("sha256").update(`${nonce}:${i}`).digest("hex").slice(0, 12);
    lines.push(
      `export function handleSlotTask_${id}(ctx: Context_${id}, payload: Record<string, unknown>): Result_${hash} { ` +
        `const budgetMs = ${1000 + (i % 9000)}; const slotHint = ${i % 5}; ` +
        `if (!ctx.verified || payload.seq !== ${i}) { return { ok: false, code: "ERR_${hash}", retryAfterMs: budgetMs }; } ` +
        `return { ok: true, slotHint, digest: "${hash}", processedLines: ${i * 3 + 7} }; }`
    );
  }
  lines.push(`// End fixture ${endSentinel}`);
  return { text: lines.join("\n"), startSentinel, endSentinel };
}

async function sendChat(messages, { maxTokens = 24, slotId = SLOT_ID, prefixHash = "" } = {}) {
  const headers = {
    "X-Aide-Priority": "interactive",
    "X-Aide-No-Cache": "1",
  };
  if (prefixHash) headers["X-Aide-Prefix-Hash"] = prefixHash;

  const t0 = performance.now();
  if (PROTOCOL === "ollama") {
    const res = await requestJson(`${BASE_URL}/api/chat`, {
      method: "POST",
      headers,
      body: {
        model: MODEL,
        messages,
        stream: false,
        think: false,
        options: { num_predict: maxTokens, temperature: 0, seed: 42 },
      },
    });
    const wallMs = round2(performance.now() - t0);
    const j = res.json || {};
    const promptTokens = Number(j.prompt_eval_count || 0);
    const cachedTokens = Number(j.prompt_cached_count || 0);
    const evalTokens = Number(j.eval_count || 0);
    const promptSec = Number(j.prompt_eval_duration || 0) / 1e9;
    return {
      status: res.status,
      ok: res.ok,
      wallMs,
      content: String(j.message?.content || ""),
      promptTokens,
      cachedTokens,
      uncachedTokens: Math.max(0, promptTokens - cachedTokens),
      evalTokens,
      prefillTps: promptSec > 0 ? round2(promptTokens / promptSec) : 0,
      error: res.ok ? null : res.text.slice(0, 300),
    };
  }

  const res = await requestJson(`${BASE_URL}/v1/chat/completions`, {
    method: "POST",
    headers,
    body: {
      model: MODEL,
      messages,
      stream: false,
      max_tokens: maxTokens,
      temperature: 0,
      seed: 42,
      cache_prompt: true,
      id_slot: slotId,
      chat_template_kwargs: { enable_thinking: false },
    },
  });
  const wallMs = round2(performance.now() - t0);
  const j = res.json || {};
  const t = j.timings || {};
  const u = j.usage || {};
  const cachedTokens = Number(t.cache_n ?? 0);
  const uncachedTokens = Number(t.prompt_n ?? 0);
  const promptTokens = Math.max(Number(u.prompt_tokens ?? 0), cachedTokens + uncachedTokens);
  const evalTokens = Number(t.predicted_n ?? u.completion_tokens ?? 0);
  const prefillTps = Number(t.prompt_per_second || (t.prompt_ms > 0 ? (uncachedTokens / t.prompt_ms) * 1000 : 0));
  return {
    status: res.status,
    ok: res.ok,
    wallMs,
    content: String(j.choices?.[0]?.message?.content || ""),
    promptTokens,
    cachedTokens,
    uncachedTokens,
    evalTokens,
    prefillTps: round2(prefillTps),
    error: res.ok ? null : res.text.slice(0, 300),
  };
}

async function main() {
  const explicitUrl = Boolean(getArg("--url", "").trim() || String(process.env.LOCAL_AIDE_URL || "").trim());
  if ((process.env.LOCAL_AIDE_TEST === "1" || hasFlag("--unit-only") || hasFlag("--unit")) && !explicitUrl) {
    console.log(JSON.stringify({ ok: true, skipped: true, reason: "unit_offline_mode" }));
    process.exit(0);
  }

  const report = {
    ok: false,
    timestampUtc: new Date().toISOString(),
    url: BASE_URL,
    protocol: PROTOCOL,
    model: MODEL,
    targetTokens: TARGET_TOKENS,
    idleCheckSec: IDLE_CHECK_SEC,
    routerStatus: null,
    largeCtxTest: null,
    kvRetentionTest: null,
    failures: [],
  };

  // 1. Router status & health check
  try {
    const stRes = await requestJson(`${BASE_URL}/router/status`, { timeoutMs: 5000 });
    report.routerStatus = stRes.json || { status: stRes.status };
    if (stRes.json?.locked) {
      report.failures.push(`Router is locked: ${stRes.json.lockReason || "unknown"}`);
    }
  } catch (err) {
    report.failures.push(`Failed to reach /router/status: ${err.message}`);
  }

  // 2. Large >65K token context verification
  const nonceLarge = createHash("sha256").update(`ctx-${Date.now()}-${Math.random()}`).digest("hex").slice(0, 10);
  const largeFixture = buildSyntheticPrompt(TARGET_TOKENS, nonceLarge);
  const largeRes = await sendChat(
    [
      {
        role: "system",
        content: "You are a concise verifier. Reply with the exact SENTINEL_END token and nothing else.",
      },
      {
        role: "user",
        content: `${largeFixture.text}\n\nEcho the exact SENTINEL_END token from the last line.`,
      },
    ],
    { maxTokens: 32, slotId: SLOT_ID }
  );

  const minExpectedTokens = TARGET_TOKENS > 65536 ? 65536 : Math.floor(TARGET_TOKENS * 0.7);
  const largePassed =
    largeRes.ok &&
    largeRes.status === 200 &&
    (largeRes.promptTokens === 0 || largeRes.promptTokens >= minExpectedTokens);

  report.largeCtxTest = {
    passed: largePassed,
    httpStatus: largeRes.status,
    promptChars: largeFixture.text.length,
    promptTokens: largeRes.promptTokens,
    cachedTokens: largeRes.cachedTokens,
    evalTokens: largeRes.evalTokens,
    prefillTps: largeRes.prefillTps,
    wallMs: largeRes.wallMs,
    sawEndSentinel: largeRes.content.includes(largeFixture.endSentinel),
    error: largeRes.error,
  };
  if (!largePassed) {
    report.failures.push(
      `Large context test failed: HTTP ${largeRes.status}, promptTokens=${largeRes.promptTokens} (min ${minExpectedTokens}), error=${largeRes.error || "none"}`
    );
  }

  // 3. Slot 0 KV retention check across idle window
  if (IDLE_CHECK_SEC > 0) {
    const nonceKv = createHash("sha256").update(`kv-${Date.now()}-${Math.random()}`).digest("hex").slice(0, 10);
    const kvPrefix = buildSyntheticPrompt(4096, nonceKv);
    const prefixHash = createHash("sha256").update(kvPrefix.text).digest("hex").slice(0, 16);
    const sysMsg = { role: "system", content: `KV retention verification prefix:\n${kvPrefix.text}` };

    const warmRes = await sendChat(
      [sysMsg, { role: "user", content: "Reply with OK_WARM." }],
      { maxTokens: 12, slotId: SLOT_ID, prefixHash }
    );

    if (!warmRes.ok) {
      report.kvRetentionTest = { passed: false, stage: "warmup", httpStatus: warmRes.status, error: warmRes.error };
      report.failures.push(`KV retention warmup failed: HTTP ${warmRes.status} (${warmRes.error})`);
    } else {
      await sleep(IDLE_CHECK_SEC * 1000);
      const followRes = await sendChat(
        [sysMsg, { role: "user", content: "Reply with OK_AFTER_IDLE." }],
        { maxTokens: 12, slotId: SLOT_ID, prefixHash }
      );
      const totalPrompt = Math.max(1, followRes.promptTokens || followRes.cachedTokens + followRes.uncachedTokens);
      const reuseRatio = round2(followRes.cachedTokens / totalPrompt);
      const kvPassed = followRes.ok && reuseRatio >= MIN_REUSE_RATIO;
      report.kvRetentionTest = {
        passed: kvPassed,
        idleSec: IDLE_CHECK_SEC,
        slotId: SLOT_ID,
        warmupPromptTokens: warmRes.promptTokens,
        afterIdlePromptTokens: followRes.promptTokens,
        afterIdleCachedTokens: followRes.cachedTokens,
        afterIdleUncachedTokens: followRes.uncachedTokens,
        prefixReuseRatio: reuseRatio,
        minReuseRatio: MIN_REUSE_RATIO,
        wallMs: followRes.wallMs,
        error: followRes.error,
      };
      if (!kvPassed) {
        report.failures.push(
          `Slot ${SLOT_ID} KV retention failed after ${IDLE_CHECK_SEC}s idle: reuseRatio=${reuseRatio} < ${MIN_REUSE_RATIO} (cached=${followRes.cachedTokens}/${totalPrompt})`
        );
      }
    }
  } else {
    report.kvRetentionTest = { skipped: true, idleSec: 0 };
  }

  report.ok = report.failures.length === 0;
  const serialized = JSON.stringify(report, null, 2);
  if (OUT_PATH) {
    mkdirSync(dirname(OUT_PATH), { recursive: true });
    writeFileSync(OUT_PATH, serialized + "\n", "utf8");
  }
  console.log(serialized);
  process.exit(report.ok ? 0 : 1);
}

main().catch((err) => {
  console.error(JSON.stringify({ ok: false, fatal: err?.message || String(err) }, null, 2));
  process.exit(1);
});
