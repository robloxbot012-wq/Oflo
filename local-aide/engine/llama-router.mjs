#!/usr/bin/env node
/**
 * [DEPRECATED LEGACY SHIM]
 * Primary runtime: compiled Rust `jstack-router.exe` (zero Node.js dependency).
 * Retained strictly for legacy script compatibility; do not add new runtime callers.
 *
 * llama-router.mjs — Thin persistent HTTP gateway on 0.0.0.0:11434 fronting native C++ llama-server.exe.
 * Provides:
 * - Zero-copy OpenAI /v1/* + /slots + /metrics + /health pass-through
 * - 100% Ollama-compatible /api/chat, /api/generate, /api/ps, /api/tags, /api/show, /api/version translation
 * - Priority Lane 0 (interactive with work-stealing) + sticky X-Aide-Prefix-Hash -> id_slot affinity
 * - Client-disconnect AbortController propagation (<50ms slot cancel for Antigravity Cache-Shield)
 * - Honest 503 during OS-verified active A:\qwen4-lora training (no static quiet-hours blackout)
 */
import http from "node:http";
import { createHash } from "node:crypto";
import { readFileSync, existsSync, statSync, renameSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const CONFIG_PATH = process.env.LOCAL_AIDE_ENGINE_CONFIG || join(__dirname, "engine-config.json");

function loadConfig() {
  const defaults = {
    mode: "oflo-engine",
    modelTag: "qwen4-35b-a3b:iq4xs",
    engineHost: "127.0.0.1",
    enginePort: 11436,
    routerHost: "0.0.0.0",
    routerPort: 11434,
    nParallel: 5,
    ctxTotal: 163840,
    kvUnifiedPerSlot: 131072,
    activeModelFile: "A:\\qwen4-lora\\state\\active-model.json",
  };
  if (existsSync(CONFIG_PATH)) {
    try {
      const parsed = JSON.parse(readFileSync(CONFIG_PATH, "utf8").replace(/^\uFEFF/, ""));
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        return { ...defaults, ...parsed };
      }
    } catch (err) {
      console.error(JSON.stringify({
        ok: false,
        errorCode: "CORRUPT_CONFIG",
        message: `Quarantining corrupt config '${CONFIG_PATH}': ${err?.message || err}`,
      }));
      try {
        renameSync(CONFIG_PATH, `${CONFIG_PATH}.corrupt-${Date.now()}`);
      } catch {}
    }
  }
  const bakPath = `${CONFIG_PATH}.bak`;
  if (existsSync(bakPath)) {
    try {
      const recovered = JSON.parse(readFileSync(bakPath, "utf8").replace(/^\uFEFF/, ""));
      if (recovered && typeof recovered === "object" && !Array.isArray(recovered)) {
        return { ...defaults, ...recovered };
      }
    } catch {}
  }
  return defaults;
}

const CFG = loadConfig();
const ENGINE_HOST = CFG.engineHost || "127.0.0.1";
const ENGINE_PORT = Number(process.env.LOCAL_AIDE_ENGINE_PORT || CFG.enginePort || 11436);
const ROUTER_HOST = CFG.routerHost || "0.0.0.0";
const ROUTER_PORT = Number(process.env.LOCAL_AIDE_ROUTER_PORT || CFG.routerPort || 11434);
const MAX_SLOTS = Math.max(1, Number(CFG.nParallel || 5));
const MODEL_TAG = CFG.modelTag || "qwen4-35b-a3b:iq4xs";
const SLOT_CTX_CAP = Number(CFG.kvUnifiedPerSlot ?? 131072);

const upstreamAgent = new http.Agent({ keepAlive: true, maxSockets: 32 });

// Slot affinity & priority scheduler (Slot 0 prefers interactive; work-stealable by swarm #5)
const slots = Array.from({ length: MAX_SLOTS }, (_, id) => ({
  id,
  busy: false,
  lane: null,
  lastPrefixHash: null,
  lastUsedMs: 0,
}));
const waitQueue = []; // { lane: "interactive" | "swarm", prefixHash, resolve }

function acquireSlot(lane, prefixHash, res = null) {
  const pickFree = () => {
    const free = slots.filter((s) => !s.busy);
    if (!free.length) return null;
    if (prefixHash) {
      const exact = free.find((s) => s.lastPrefixHash === prefixHash);
      if (exact) return exact;
    }
    if (lane === "interactive") {
      const s0 = free.find((s) => s.id === 0);
      if (s0) return s0;
    } else {
      // Swarm prefers slots 1..N-1 first, stealing Slot 0 when only Slot 0 is free
      const nonZero = free.filter((s) => s.id !== 0);
      if (nonZero.length) {
        nonZero.sort((a, b) => a.lastUsedMs - b.lastUsedMs);
        return nonZero[0];
      }
    }
    free.sort((a, b) => a.lastUsedMs - b.lastUsedMs);
    return free[0];
  };

  const s = pickFree();
  if (s) {
    s.busy = true;
    s.lane = lane;
    if (prefixHash) s.lastPrefixHash = prefixHash;
    s.lastUsedMs = Date.now();
    return Promise.resolve(s);
  }

  return new Promise((resolve) => {
    let settled = false;
    const entry = {
      lane,
      prefixHash,
      resolve: (acquired) => {
        if (settled) {
          releaseSlot(acquired);
          return;
        }
        settled = true;
        resolve(acquired);
      },
    };
    if (res) {
      const onClose = () => {
        if (settled || res.writableFinished) return;
        settled = true;
        const idx = waitQueue.indexOf(entry);
        if (idx !== -1) waitQueue.splice(idx, 1);
        resolve(null);
      };
      res.once("close", onClose);
    }
    if (lane === "interactive") {
      const firstSwarm = waitQueue.findIndex((q) => q.lane !== "interactive");
      if (firstSwarm === -1) waitQueue.push(entry);
      else waitQueue.splice(firstSwarm, 0, entry);
    } else {
      waitQueue.push(entry);
    }
  });
}

function releaseSlot(slot) {
  if (!slot) return;
  slot.busy = false;
  slot.lane = null;
  slot.lastUsedMs = Date.now();
  if (waitQueue.length > 0) {
    // Prefer matching prefix in queue if same priority, otherwise FIFO within priority
    let idx = 0;
    const topLane = waitQueue[0].lane;
    if (slot.lastPrefixHash) {
      const matchIdx = waitQueue.findIndex((q) => q.lane === topLane && q.prefixHash === slot.lastPrefixHash);
      if (matchIdx !== -1) idx = matchIdx;
    }
    const next = waitQueue.splice(idx, 1)[0];
    slot.busy = true;
    slot.lane = next.lane;
    if (next.prefixHash) slot.lastPrefixHash = next.prefixHash;
    slot.lastUsedMs = Date.now();
    next.resolve(slot);
  }
}

function isPidAlive(pid) {
  const n = Number(pid || 0);
  if (!Number.isInteger(n) || n <= 0) return false;
  try {
    process.kill(n, 0);
    return true;
  } catch (e) {
    return e?.code === "EPERM";
  }
}

function getQuietOrTrainingLock() {
  if (process.env.LOCAL_AIDE_FORCE_TRAINING === "1") {
    return { locked: true, reason: "forced_training_test", trainingPid: 0, trainingPidAlive: false };
  }
  if (process.env.LOCAL_AIDE_FORCE_QUIET === "1") {
    return { locked: true, reason: "forced_quiet_test", trainingPid: 0, trainingPidAlive: false };
  }

  const trainingFile = process.env.LOCAL_AIDE_TRAINING_STATUS_FILE || "A:\\qwen4-lora\\state\\training-status.json";
  const runLockFile =
    process.env.LOCAL_AIDE_RUN_LOCK_FILE ||
    (process.env.LOCAL_AIDE_TRAINING_STATUS_FILE
      ? join(dirname(trainingFile), "run-lock.json")
      : "A:\\qwen4-lora\\state\\run-lock.json");

  let observedPid = 0;
  try {
    if (existsSync(runLockFile)) {
      const lk = JSON.parse(readFileSync(runLockFile, "utf8").replace(/^\uFEFF/, ""));
      const pid = Number(lk?.pid || 0);
      if (pid > 0) {
        observedPid = pid;
        if (isPidAlive(pid)) {
          return { locked: true, reason: `lora_run_lock_pid_${pid}`, trainingPid: pid, trainingPidAlive: true };
        }
      }
    }
  } catch {}

  try {
    if (existsSync(trainingFile)) {
      const j = JSON.parse(readFileSync(trainingFile, "utf8").replace(/^\uFEFF/, ""));
      const st = String(j.state || j.status || "").toLowerCase();
      const pid = Number(j.pid || 0);
      const childPid = Number(j.childPid || 0);
      const effectivePid = pid > 0 ? pid : childPid;
      if (effectivePid > 0) observedPid = effectivePid;
      if (st === "running" || st === "evaluating" || st === "training") {
        const alive = (pid > 0 && isPidAlive(pid)) || (childPid > 0 && isPidAlive(childPid));
        if (alive) {
          return { locked: true, reason: `lora_training_${st}`, trainingPid: effectivePid, trainingPidAlive: true };
        }
      }
    }
  } catch {}

  return { locked: false, reason: null, trainingPid: observedPid, trainingPidAlive: false };
}

function readActiveModelInfo() {
  const manifestPath = join(__dirname, "active-shards.manifest.json");
  try {
    if (existsSync(manifestPath)) {
      const m = JSON.parse(readFileSync(manifestPath, "utf8"));
      const digest = String(m.digest || "").replace(/^sha256:/, "").trim();
      if (digest) {
        const sizeBytes = Number(m.totalBytes || 0) || 21474836480;
        return { model: m.model || MODEL_TAG, digest, version: m.version || "active", sizeBytes };
      }
    }
  } catch {}
  const userHome = process.env.USERPROFILE || homedir();
  for (const p of [CFG.activeModelFile, join(userHome, "local-aide", "state", "active-model.json")]) {
    try {
      if (!p || !existsSync(p)) continue;
      const j = JSON.parse(readFileSync(p, "utf8"));
      const digest = String(j.digest || "").replace(/^sha256:/, "").trim();
      if (!digest) continue;
      const blob = join(CFG.ollamaBlobsDir || join(userHome, ".ollama", "models", "blobs"), `sha256-${digest}`);
      const sizeBytes = existsSync(blob) ? statSync(blob).size : 21474836480;
      return { model: j.model || MODEL_TAG, digest, version: j.version || "active", sizeBytes };
    } catch {}
  }
  return { model: MODEL_TAG, digest: "", version: "unknown", sizeBytes: 0 };
}

function computePrefixHash(req, messages) {
  const hdr = req.headers["x-aide-prefix-hash"];
  if (typeof hdr === "string" && hdr.trim()) return hdr.trim().slice(0, 64);
  if (!Array.isArray(messages) || !messages.length) return null;
  const sys = messages.find((m) => m?.role === "system");
  const usr = messages.find((m) => m?.role === "user");
  let sysContent = "";
  let usrContent = "";
  if (sys && typeof sys.content === "string") sysContent = sys.content.slice(0, 4096);
  if (usr && typeof usr.content === "string") usrContent = usr.content.slice(0, 4096);
  const combined = sysContent + "\n---\n" + usrContent;
  if (combined.length >= 64) {
    return createHash("sha256").update(combined).digest("hex").slice(0, 16);
  }
  return null;
}

function resolveLane(req, maxTokens) {
  const hdr = String(req.headers["x-aide-priority"] || "").toLowerCase();
  if (hdr === "interactive" || hdr === "high" || hdr === "0") return "interactive";
  if (hdr === "swarm" || hdr === "batch") return "swarm";
  if (maxTokens > 0 && maxTokens <= 64) return "interactive";
  return "swarm";
}

function readBody(req, maxBytes = 16 * 1024 * 1024) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let len = 0;
    req.on("data", (c) => {
      len += c.length;
      if (len > maxBytes) {
        req.destroy();
        reject(new Error("Payload too large"));
        return;
      }
      chunks.push(c);
    });
    req.on("end", () => resolve(Buffer.concat(chunks).toString("utf8")));
    req.on("error", reject);
  });
}

function sendJson(res, status, obj) {
  const buf = Buffer.from(JSON.stringify(obj), "utf8");
  res.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Content-Length": buf.length,
    "Access-Control-Allow-Origin": "*",
  });
  res.end(buf);
}

function fetchEngineJson(path, timeoutMs = 4000) {
  return new Promise((resolve, reject) => {
    const req = http.request(
      { hostname: ENGINE_HOST, port: ENGINE_PORT, path, method: "GET", agent: upstreamAgent },
      (res) => {
        const chunks = [];
        res.on("data", (c) => chunks.push(c));
        res.on("end", () => {
          const text = Buffer.concat(chunks).toString("utf8");
          if (res.statusCode < 200 || res.statusCode >= 300) {
            return reject(new Error(`Engine HTTP ${res.statusCode}`));
          }
          try { resolve(JSON.parse(text)); } catch (e) { reject(e); }
        });
      }
    );
    req.setTimeout(timeoutMs, () => req.destroy(new Error("Engine timeout")));
    req.on("error", reject);
    req.end();
  });
}

function sampleVramBytes() {
  try {
    const out = execFileSync(
      "nvidia-smi",
      ["--query-gpu=memory.used", "--format=csv,noheader,nounits"],
      { encoding: "utf8", timeout: 2000 }
    ).trim();
    const mib = Number(out.split(/\r?\n/)[0]);
    if (Number.isFinite(mib) && mib > 0) return Math.round(mib * 1024 * 1024);
  } catch {}
  return 0;
}

function buildLlamaPayloadFromOllamaChat(oBody, slotId) {
  const opts = oBody?.options || {};
  const payload = {
    model: oBody?.model || MODEL_TAG,
    messages: Array.isArray(oBody?.messages) ? oBody.messages : [],
    stream: oBody?.stream !== false,
    cache_prompt: true,
    id_slot: slotId,
  };
  if (typeof opts.temperature === "number") {
    payload.temperature = opts.temperature;
    if (opts.temperature === 0) {
      payload.top_p = typeof opts.top_p === "number" ? opts.top_p : 1.0;
      payload.top_k = typeof opts.top_k === "number" ? opts.top_k : 0;
      payload.repeat_penalty = typeof opts.repeat_penalty === "number" ? opts.repeat_penalty : 1.0;
      payload.min_p = typeof opts.min_p === "number" ? opts.min_p : 0.0;
    }
  }
  if (typeof opts.top_p === "number") payload.top_p = opts.top_p;
  if (typeof opts.top_k === "number") payload.top_k = opts.top_k;
  if (typeof opts.repeat_penalty === "number") payload.repeat_penalty = opts.repeat_penalty;
  if (typeof opts.min_p === "number") payload.min_p = opts.min_p;
  if (typeof opts.seed === "number") payload.seed = opts.seed;
  if (typeof opts.num_predict === "number" && opts.num_predict > 0) {
    payload.max_tokens = Math.min(opts.num_predict, SLOT_CTX_CAP);
  }
  if (Array.isArray(opts.stop) && opts.stop.length) payload.stop = opts.stop;
  if (Array.isArray(oBody?.tools) && oBody.tools.length) payload.tools = oBody.tools;
  if (oBody?.format === "json") payload.response_format = { type: "json_object" };
  else if (oBody?.format && typeof oBody.format === "object") {
    payload.response_format = { type: "json_schema", json_schema: { name: "schema", schema: oBody.format } };
  }
  if (oBody?.think === false) {
    payload.chat_template_kwargs = { enable_thinking: false };
  } else if (oBody?.think === true) {
    payload.chat_template_kwargs = { enable_thinking: true };
  }
  if (payload.stream) {
    payload.stream_options = { include_usage: true };
  }
  return payload;
}

function ollamaTimingFields(timings, usage, totalNs) {
  const cachedPrompt = Number(timings?.cache_n ?? 0);
  const uncachedPrompt = Number(timings?.prompt_n ?? 0);
  const usagePrompt = Number(usage?.prompt_tokens ?? 0);
  const promptCount = Math.max(usagePrompt, cachedPrompt + uncachedPrompt);
  const evalCount = Number(timings?.predicted_n ?? usage?.completion_tokens ?? 0);
  const promptNs = Math.round(Number(timings?.prompt_ms || 0) * 1e6);
  const evalNs = Math.round(Number(timings?.predicted_ms || 0) * 1e6);
  return {
    total_duration: Math.max(totalNs, promptNs + evalNs),
    load_duration: 0,
    prompt_eval_count: promptCount,
    prompt_cached_count: cachedPrompt,
    prompt_eval_duration: promptNs,
    eval_count: evalCount,
    eval_duration: evalNs,
  };
}

function convertToolCallsToOllama(toolCalls) {
  if (!Array.isArray(toolCalls) || !toolCalls.length) return undefined;
  return toolCalls.map((tc) => {
    let args = tc?.function?.arguments ?? {};
    if (typeof args === "string") {
      try { args = JSON.parse(args); } catch { args = { raw: args }; }
    }
    return {
      id: tc.id,
      type: "function",
      function: { name: tc?.function?.name || "", arguments: args },
    };
  });
}

async function handleOllamaChatOrGenerate(req, res, isGenerate) {
  const lock = getQuietOrTrainingLock();
  if (lock.locked) {
    return sendJson(res, 503, { error: "lora_quiet_hours", reason: lock.reason });
  }

  let body;
  try {
    body = JSON.parse((await readBody(req)) || "{}");
  } catch {
    return sendJson(res, 400, { error: "invalid JSON body" });
  }

  // Handle Ollama keep_alive / empty prewarm request cleanly without consuming GPU decode
  if (isGenerate && (!body.prompt || String(body.prompt).length === 0)) {
    try {
      await fetchEngineJson("/health", 3000);
      return sendJson(res, 200, {
        model: body.model || MODEL_TAG,
        created_at: new Date().toISOString(),
        response: "",
        done: true,
        done_reason: "load",
      });
    } catch {
      return sendJson(res, 503, { error: "llama-server offline" });
    }
  }

  if (isGenerate) {
    const msgs = [];
    if (body.system) msgs.push({ role: "system", content: String(body.system) });
    msgs.push({ role: "user", content: String(body.prompt || "") });
    body.messages = msgs;
  }

  const maxTokens = Number(body?.options?.num_predict || 0);
  const lane = resolveLane(req, maxTokens);
  const prefixHash = computePrefixHash(req, body.messages);
  const slot = await acquireSlot(lane, prefixHash, res);
  if (!slot) return;
  const t0 = process.hrtime.bigint();
  const payload = buildLlamaPayloadFromOllamaChat(body, slot.id);
  const payloadStr = JSON.stringify(payload);
  const wantStream = payload.stream;

  let clientClosed = false;
  let released = false;
  const cleanup = () => {
    if (!released) {
      released = true;
      releaseSlot(slot);
    }
  };

  const upstreamReq = http.request(
    {
      hostname: ENGINE_HOST,
      port: ENGINE_PORT,
      path: "/v1/chat/completions",
      method: "POST",
      agent: upstreamAgent,
      headers: {
        "Content-Type": "application/json",
        "Content-Length": Buffer.byteLength(payloadStr),
      },
    },
    (upRes) => {
      if (upRes.statusCode < 200 || upRes.statusCode >= 300) {
        const errChunks = [];
        upRes.on("data", (c) => errChunks.push(c));
        upRes.on("end", () => {
          cleanup();
          if (!res.writableEnded) {
            sendJson(res, upRes.statusCode || 502, {
              error: Buffer.concat(errChunks).toString("utf8").slice(0, 500),
            });
          }
        });
        return;
      }

      if (!wantStream) {
        const chunks = [];
        upRes.on("data", (c) => chunks.push(c));
        upRes.on("end", () => {
          cleanup();
          if (clientClosed || res.writableEnded) return;
          try {
            const j = JSON.parse(Buffer.concat(chunks).toString("utf8"));
            const choice = j?.choices?.[0] || {};
            const msg = choice.message || {};
            const totalNs = Number(process.hrtime.bigint() - t0);
            const timing = ollamaTimingFields(j.timings, j.usage, totalNs);
            const base = {
              model: body.model || MODEL_TAG,
              created_at: new Date().toISOString(),
              done: true,
              done_reason: choice.finish_reason || "stop",
              ...timing,
            };
            if (isGenerate) {
              sendJson(res, 200, { ...base, response: msg.content || "" });
            } else {
              const outMsg = { role: msg.role || "assistant", content: msg.content || "" };
              if (msg.reasoning_content) outMsg.thinking = msg.reasoning_content;
              const tcs = convertToolCallsToOllama(msg.tool_calls);
              if (tcs) outMsg.tool_calls = tcs;
              sendJson(res, 200, { ...base, message: outMsg });
            }
          } catch (e) {
            sendJson(res, 502, { error: `Upstream parse error: ${e.message}` });
          }
        });
        return;
      }

      // Streaming SSE -> Ollama NDJSON
      res.writeHead(200, {
        "Content-Type": "application/x-ndjson; charset=utf-8",
        "Transfer-Encoding": "chunked",
        "Access-Control-Allow-Origin": "*",
      });

      let buf = "";
      let lastTimings = null;
      let lastUsage = null;
      let finishReason = "stop";
      let toolTokPending = 0;
      const accToolCalls = new Map();

      const flushDone = () => {
        if (res.writableEnded) return;
        const totalNs = Number(process.hrtime.bigint() - t0);
        const timing = ollamaTimingFields(lastTimings, lastUsage, totalNs);
        const doneObj = {
          model: body.model || MODEL_TAG,
          created_at: new Date().toISOString(),
          done: true,
          done_reason: finishReason,
          ...timing,
        };
        if (isGenerate) {
          doneObj.response = "";
        } else {
          const finalMsg = { role: "assistant", content: "" };
          if (accToolCalls.size > 0) {
            finalMsg.tool_calls = convertToolCallsToOllama([...accToolCalls.values()]);
          }
          doneObj.message = finalMsg;
        }
        res.write(JSON.stringify(doneObj) + "\n");
        res.end();
      };

      upRes.on("data", (chunk) => {
        if (clientClosed) return;
        buf += chunk.toString("utf8");
        const lines = buf.split(/\r?\n/);
        buf = lines.pop() || "";
        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line.startsWith("data:")) continue;
          const data = line.slice(5).trim();
          if (!data || data === "[DONE]") continue;
          let evt;
          try { evt = JSON.parse(data); } catch { continue; }
          if (evt.timings) lastTimings = evt.timings;
          if (evt.usage) lastUsage = evt.usage;
          const ch = evt.choices?.[0];
          if (!ch) continue;
          if (ch.finish_reason) finishReason = ch.finish_reason;
          const delta = ch.delta || {};
          if (Array.isArray(delta.tool_calls)) {
            for (const tc of delta.tool_calls) {
              const idx = tc.index ?? 0;
              const cur = accToolCalls.get(idx) || { id: tc.id || `call_${idx}`, function: { name: "", arguments: "" } };
              if (tc.id) cur.id = tc.id;
              if (tc.function?.name) cur.function.name += tc.function.name;
              if (tc.function?.arguments) cur.function.arguments += tc.function.arguments;
              accToolCalls.set(idx, cur);
            }
            toolTokPending++;
          }
          const textPiece = delta.content || "";
          const thinkPiece = delta.reasoning_content || "";
          if (textPiece || thinkPiece) {
            const out = isGenerate
              ? { model: body.model || MODEL_TAG, created_at: new Date().toISOString(), response: textPiece, done: false }
              : {
                  model: body.model || MODEL_TAG,
                  created_at: new Date().toISOString(),
                  message: { role: "assistant", content: textPiece, ...(thinkPiece ? { thinking: thinkPiece } : {}) },
                  done: false,
                };
            res.write(JSON.stringify(out) + "\n");
          } else if (!isGenerate && toolTokPending >= 4) {
            res.write(JSON.stringify({
              model: body.model || MODEL_TAG,
              created_at: new Date().toISOString(),
              message: { role: "assistant", content: "" },
              _tool_tokens: toolTokPending,
              done: false,
            }) + "\n");
            toolTokPending = 0;
          }
        }
      });

      upRes.on("end", () => {
        cleanup();
        flushDone();
      });
      upRes.on("error", () => {
        cleanup();
        if (!res.writableEnded) res.end();
      });
    }
  );

  // Instant slot cancellation on premature client disconnect (Antigravity Cache-Shield 17.5s).
  // Note: in Node 16+, req "close" fires as soon as request body finishes reading; use res "close" + !res.writableFinished.
  res.on("close", () => {
    if (!res.writableFinished) {
      clientClosed = true;
      upstreamReq.destroy();
      cleanup();
    }
  });

  upstreamReq.on("error", (err) => {
    cleanup();
    if (!clientClosed && !res.writableEnded) {
      sendJson(res, 502, { error: `llama-server connection failed: ${err.message}` });
    }
  });

  upstreamReq.write(payloadStr);
  upstreamReq.end();
}

async function handleOpenAIChat(req, res) {
  const lock = getQuietOrTrainingLock();
  if (lock.locked) {
    return sendJson(res, 503, { error: { message: `lora_quiet_hours: ${lock.reason}`, type: "service_unavailable" } });
  }

  let body;
  try {
    body = JSON.parse((await readBody(req)) || "{}");
  } catch {
    return sendJson(res, 400, { error: "invalid JSON body" });
  }

  const maxTokens = Number(body.max_tokens || body.max_completion_tokens || 0);
  const lane = resolveLane(req, maxTokens);
  const prefixHash = computePrefixHash(req, body.messages);
  const slot = await acquireSlot(lane, prefixHash, res);
  if (!slot) return;

  body.cache_prompt = true;
  if (typeof body.id_slot !== "number") body.id_slot = slot.id;
  if (maxTokens > SLOT_CTX_CAP) body.max_tokens = SLOT_CTX_CAP;

  const payloadStr = JSON.stringify(body);
  let released = false;
  const cleanup = () => {
    if (!released) {
      released = true;
      releaseSlot(slot);
    }
  };

  const upstreamReq = http.request(
    {
      hostname: ENGINE_HOST,
      port: ENGINE_PORT,
      path: req.url,
      method: "POST",
      agent: upstreamAgent,
      headers: {
        "Content-Type": "application/json",
        "Content-Length": Buffer.byteLength(payloadStr),
      },
    },
    (upRes) => {
      res.writeHead(upRes.statusCode || 200, {
        ...upRes.headers,
        "Access-Control-Allow-Origin": "*",
      });
      upRes.pipe(res);
      upRes.on("end", cleanup);
      upRes.on("error", cleanup);
    }
  );

  res.on("close", () => {
    if (!res.writableFinished) {
      upstreamReq.destroy();
      cleanup();
    }
  });
  upstreamReq.on("error", (err) => {
    cleanup();
    if (!res.writableEnded) sendJson(res, 502, { error: err.message });
  });
  upstreamReq.write(payloadStr);
  upstreamReq.end();
}

function proxyPassthrough(req, res) {
  const upReq = http.request(
    {
      hostname: ENGINE_HOST,
      port: ENGINE_PORT,
      path: req.url,
      method: req.method,
      agent: upstreamAgent,
      headers: { ...req.headers, host: `${ENGINE_HOST}:${ENGINE_PORT}` },
    },
    (upRes) => {
      res.writeHead(upRes.statusCode || 200, { ...upRes.headers, "Access-Control-Allow-Origin": "*" });
      upRes.pipe(res);
    }
  );
  req.pipe(upReq);
  upReq.on("error", (err) => {
    if (!res.writableEnded) sendJson(res, 502, { error: err.message });
  });
}

const server = http.createServer(async (req, res) => {
  const pathname = (req.url || "/").split("?")[0];

  if (req.method === "OPTIONS") {
    res.writeHead(204, {
      "Access-Control-Allow-Origin": "*",
      "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
      "Access-Control-Allow-Headers": "*",
    });
    return res.end();
  }

  if (pathname === "/api/version" && req.method === "GET") {
    return sendJson(res, 200, { version: "0.40.22-llama-router" });
  }

  if (pathname === "/api/tags" && req.method === "GET") {
    const info = readActiveModelInfo();
    return sendJson(res, 200, {
      models: [
        {
          name: MODEL_TAG,
          model: MODEL_TAG,
          modified_at: new Date().toISOString(),
          size: info.sizeBytes,
          digest: info.digest,
          details: {
            format: "gguf",
            family: "qwen4exp",
            parameter_size: "56.4B",
            quantization_level: "IQ4_XS",
          },
        },
      ],
    });
  }

  if (pathname === "/api/ps" && req.method === "GET") {
    const lock = getQuietOrTrainingLock();
    if (lock.locked) return sendJson(res, 200, { models: [] });
    try {
      const [health, liveSlots] = await Promise.all([
        fetchEngineJson("/health", 3000),
        fetchEngineJson("/slots", 3000).catch(() => []),
      ]);
      if (health?.status !== "ok") return sendJson(res, 200, { models: [] });
      const info = readActiveModelInfo();
      const vramBytes = sampleVramBytes() || info.sizeBytes;
      const ctxLen = Array.isArray(liveSlots) && liveSlots.length > 0
        ? Number(liveSlots[0]?.n_ctx || SLOT_CTX_CAP) * liveSlots.length
        : Number(CFG.ctxTotal || 163840);
      return sendJson(res, 200, {
        models: [
          {
            name: MODEL_TAG,
            model: MODEL_TAG,
            size: info.sizeBytes,
            digest: info.digest,
            size_vram: vramBytes,
            context_length: ctxLen,
            expires_at: new Date(Date.now() + 3600_000).toISOString(),
            details: {
              format: "gguf",
              family: "qwen4exp",
              parameter_size: "56.4B",
              quantization_level: "IQ4_XS",
            },
          },
        ],
      });
    } catch {
      return sendJson(res, 200, { models: [] });
    }
  }

  if (pathname === "/api/show" && req.method === "POST") {
    await readBody(req).catch(() => "");
    const info = readActiveModelInfo();
    return sendJson(res, 200, {
      details: {
        format: "gguf",
        family: "qwen4exp",
        parameter_size: "56.4B",
        quantization_level: "IQ4_XS",
      },
      parameters: `num_ctx ${CFG.ctxTotal || 163840}\nnum_parallel ${MAX_SLOTS}`,
      model_info: {
        "general.architecture": "qwen4exp",
        "qwen4exp.context_length": 1048576,
        "local_aide.engine": "llama-server",
        "local_aide.digest": info.digest,
      },
    });
  }

  if (pathname === "/api/chat" && req.method === "POST") {
    return handleOllamaChatOrGenerate(req, res, false);
  }
  if (pathname === "/api/generate" && req.method === "POST") {
    return handleOllamaChatOrGenerate(req, res, true);
  }
  if (pathname === "/v1/chat/completions" && req.method === "POST") {
    return handleOpenAIChat(req, res);
  }
  if (pathname === "/router/health" && req.method === "GET") {
    const lock = getQuietOrTrainingLock();
    const freeSlots = slots.filter((s) => !s.busy).length;
    try {
      const health = await fetchEngineJson("/health", 2500);
      const ok = health?.status === "ok";
      const info = readActiveModelInfo();
      return sendJson(res, ok ? 200 : 503, {
        ok,
        engine: "llama-server",
        router: "node",
        role: "serverpc",
        upstream: `${ENGINE_HOST}:${ENGINE_PORT}`,
        digest: info.digest,
        version: info.version,
        freeSlots,
        totalSlots: MAX_SLOTS,
        slotCtxCap: SLOT_CTX_CAP,
        locked: lock.locked,
        lockReason: lock.reason,
        trainingPid: lock.trainingPid,
        trainingPidAlive: lock.trainingPidAlive,
        cacheHits: 0,
        cacheMisses: 0,
      });
    } catch (err) {
      return sendJson(res, 503, {
        ok: false,
        engine: "llama-server",
        router: "node",
        role: "serverpc",
        freeSlots,
        totalSlots: MAX_SLOTS,
        slotCtxCap: SLOT_CTX_CAP,
        locked: lock.locked,
        lockReason: lock.reason,
        trainingPid: lock.trainingPid,
        trainingPidAlive: lock.trainingPidAlive,
        cacheHits: 0,
        cacheMisses: 0,
        error: String(err?.message || err),
      });
    }
  }
  if (pathname === "/router/status" && req.method === "GET") {
    const lock = getQuietOrTrainingLock();
    const freeSlots = slots.filter((s) => !s.busy).length;
    return sendJson(res, 200, {
      engine: "llama-server",
      router: "node",
      role: "serverpc",
      upstream: `${ENGINE_HOST}:${ENGINE_PORT}`,
      locked: lock.locked,
      lockReason: lock.reason,
      trainingPid: lock.trainingPid,
      trainingPidAlive: lock.trainingPidAlive,
      freeSlots,
      totalSlots: MAX_SLOTS,
      maxSlots: MAX_SLOTS,
      slotCtxCap: SLOT_CTX_CAP,
      queueDepth: waitQueue.length,
      slots: slots.map((s) => ({ id: s.id, busy: s.busy, lane: s.lane, hasPrefix: Boolean(s.lastPrefixHash) })),
      loadMode: CFG.loadMode || "none",
      cacheRamMiB: Number.isFinite(Number(CFG.cacheRamMiB)) ? Number(CFG.cacheRamMiB) : 0,
      cacheHits: 0,
      cacheMisses: 0,
    });
  }

  // Pass through /v1/models, /slots, /metrics, /health, /props directly to llama-server
  if (
    pathname.startsWith("/v1/") ||
    pathname === "/slots" ||
    pathname === "/metrics" ||
    pathname === "/health" ||
    pathname === "/props" ||
    pathname === "/lora-adapters"
  ) {
    return proxyPassthrough(req, res);
  }

  sendJson(res, 404, { error: "not found" });
});

server.keepAliveTimeout = 65000;
server.headersTimeout = 70000;
server.on("error", (err) => {
  const errorCode = err?.code === "EADDRINUSE" ? "PORT_CONFLICT" : "ROUTER_LISTEN_ERROR";
  console.error(JSON.stringify({
    ok: false,
    errorCode,
    message: `Failed to bind router on ${ROUTER_HOST}:${ROUTER_PORT}: ${err?.message || err}`,
    details: { host: ROUTER_HOST, port: ROUTER_PORT, code: err?.code || null },
  }));
  process.exit(1);
});

process.on("uncaughtException", (err) => {
  console.error(JSON.stringify({
    ok: false,
    errorCode: "ROUTER_UNCAUGHT_EXCEPTION",
    message: err?.message || String(err),
  }));
});

process.on("unhandledRejection", (reason) => {
  console.error(JSON.stringify({
    ok: false,
    errorCode: "ROUTER_UNHANDLED_REJECTION",
    message: reason instanceof Error ? reason.message : String(reason),
  }));
});

server.listen(ROUTER_PORT, ROUTER_HOST, () => {
  console.log(`[llama-router] listening on http://${ROUTER_HOST}:${ROUTER_PORT} -> http://${ENGINE_HOST}:${ENGINE_PORT} (slots=${MAX_SLOTS})`);
});
