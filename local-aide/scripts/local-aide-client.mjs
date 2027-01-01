import crypto from "node:crypto";
import {
  appendFileSync,
  closeSync,
  existsSync,
  mkdirSync,
  openSync,
  readdirSync,
  readFileSync,
  readSync,
  statSync,
  unlinkSync,
  utimesSync,
  writeFileSync,
} from "node:fs";
import http from "node:http";
import https from "node:https";
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { execFileAsync, runShellAsync, spawnAsync } from "./async-exec.mjs";
import {
  buildDeterministicLabel,
  distillErrorsFirst,
  parseCommandOutput,
} from "./deterministic-parsers.mjs";
import {
  detectCallerChatId,
  detectCallerModel,
  detectCallerPlatform,
  detectWorkspaceRoot,
  getCallerTag,
  getMachineName,
  getModelName,
  httpRequestJson,
  invalidateEndpointCache,
  isTestIsolated,
  resolveOllamaEndpoint,
  resolveOllamaEndpoints,
  resolveStateDir,
} from "./runtime-config.mjs";
import { getLocalAiDisabledReason } from "./training-guard.mjs";
import { checkCircuitBreakerWithProbe, recordLocalFailure, recordLocalSuccess } from "./circuit-breaker.mjs";
import { recordLocalAideFailureToJStack } from "./failure-bus.mjs";

function getStatePaths() {
  const stateDir = resolveStateDir();
  return {
    stateDir,
    cacheDir: join(stateDir, "cache"),
    outputsDir: join(stateDir, "outputs"),
    usageLog: join(stateDir, "usage.log"),
    telemetryLog: join(stateDir, "telemetry.jsonl"),
    lastCallFile: join(stateDir, "last-call.txt"),
    lastLlmCallFile: join(stateDir, "last-llm-call.txt"),
  };
}

const KEEP_ALIVE_HTTP_AGENT = new http.Agent({ keepAlive: true, maxSockets: 16 });
const KEEP_ALIVE_HTTPS_AGENT = new https.Agent({ keepAlive: true, maxSockets: 16 });
const MAX_FILES_CHARS = 80000;
const SHORT_CIRCUIT_MAX_CHARS = 1800;
const SHORT_CIRCUIT_MAX_LINES = 40;
const CACHE_TTL_MS = 7 * 24 * 60 * 60 * 1000;
const CACHE_MAX_BYTES = 250 * 1024 * 1024;
const CACHE_PRUNE_INTERVAL_MS = 5 * 60 * 1000;
export const COMPACT_THRESHOLD_BYTES = 2560;
export const OLLAMA_KEEP_ALIVE = "60m";
export const STATIC_SYSTEM_PREFIX =
  "You are Local Aide on ServerPC. Follow user instructions precisely and concisely. Cite exact file paths, line numbers, symbols, exit codes, and error lines when relevant. Output only what is requested with zero filler.";
const CACHE_SHIELD_DEFAULT_CAP_MS = 17500;
const CACHE_SHIELD_TTFT_MS = 12000;
const CACHE_SHIELD_IDLE_MS = 8000;
const CACHE_SHIELD_SECONDARY_MIN_MS = 5000;
const OUTPUTS_MAX_FILES = 100;
const OUTPUTS_MAX_BYTES = 50 * 1024 * 1024;
// Timeouts shorter than this cannot distinguish "slow model" from "dead server"
export const BREAKER_MIN_BUDGET_MS = 12000;
let _lastCachePruneMs = 0;

function getKeepAlive() {
  const raw = String(process.env.LOCAL_AIDE_KEEP_ALIVE || "").trim();
  return raw || OLLAMA_KEEP_ALIVE;
}

function buildSystemPrompt(extraSystemPrompt = "") {
  const extra = String(extraSystemPrompt || "").trim();
  if (!extra) return STATIC_SYSTEM_PREFIX;
  if (extra.startsWith(STATIC_SYSTEM_PREFIX)) return extra;
  return `${STATIC_SYSTEM_PREFIX}\n\n${extra}`;
}

export function estimateBpeTokens(text) {
  if (!text) return 0;
  const s = String(text);
  // Fast linear approximation for very large payloads, exact regex for normal payloads
  if (s.length > 200_000) return Math.ceil(s.length / 3.8);
  const parts = s.match(/[A-Za-z]+|\d{1,3}|[^\sA-Za-z0-9]|\r?\n/g);
  return parts ? parts.length : 0;
}

/**
 * Construct an honest TelemetryRecordV3 event (UTF-8 no-BOM) with 14-harness caller attribution.
 * Excludes errors, fallbacks, triage-direct, and synthetic tests from netCloudTokensSaved.
 */
export function buildTelemetryRecordV3({
  ts = new Date().toISOString(),
  jobId = crypto.randomBytes(6).toString("hex"),
  slot = 0,
  sourceHost = getMachineName(),
  caller = null,
  callerHarness = null,
  callerModel = null,
  callerChatId = null,
  workspaceRoot = null,
  targetHost = "unknown",
  model = getModelName(),
  mode = "prompt",
  tier = "local-llm",
  summary = "",
  promptTokens = 0,
  completionTokens = 0,
  rawPromptTokens = null,
  cachedKvTokens = 0,
  uniqueContextTokens = null,
  returnedCloudTokens = 0,
  writtenTokens = 0,
  tokensPerSec = 0,
  durationMs = 1,
  cacheHit = false,
  status = "done",
  synthetic = isLocalAideTestMode(),
} = {}) {
  const resolvedHarness = String(callerHarness || detectCallerPlatform() || "cli").trim() || "cli";
  const resolvedCaller = String(caller || getCallerTag(resolvedHarness) || "cli").trim() || "cli";
  const resolvedCallerModel = String(callerModel ?? detectCallerModel("", resolvedHarness)).trim();
  const resolvedCallerChatId = String(callerChatId ?? detectCallerChatId("", resolvedHarness)).trim();
  const resolvedWorkspaceRoot = String(workspaceRoot ?? detectWorkspaceRoot()).trim();
  const normMode = String(mode || "prompt").trim().toLowerCase();
  const normStatus = String(status || "done").trim().toLowerCase();
  const pTok = Math.max(0, Math.round(Number(promptTokens || 0)));
  const cTok = Math.max(0, Math.round(Number(completionTokens || 0)));
  const rawPTok = Math.max(0, Math.round(Number(rawPromptTokens ?? pTok)));
  const cachedKv = Math.max(0, Math.round(Number(cachedKvTokens || 0)));
  const uniqCtx = Math.max(0, Math.round(Number(uniqueContextTokens ?? rawPTok)));
  const retCloud = Math.max(0, Math.round(Number(returnedCloudTokens || 0)));
  const written = Math.max(0, Math.round(Number(writtenTokens || 0)));

  const excludedFromSavings =
    Boolean(synthetic) ||
    normStatus !== "done" ||
    String(model || "").toLowerCase() === "triage-direct";

  let netSaved = 0;
  if (!excludedFromSavings) {
    if (normMode === "write" || normMode === "edit" || normMode === "apply_patch") {
      netSaved = Math.max(0, uniqCtx + (written || cTok) - retCloud);
    } else if (tier === "agent" || normMode === "local-agent") {
      netSaved = Math.max(0, uniqCtx + written - retCloud);
    } else {
      netSaved = Math.max(0, uniqCtx - retCloud);
    }
  }

  return {
    schemaVersion: 3,
    ts,
    jobId,
    slot: Number(slot || 0),
    sourceHost,
    caller: resolvedCaller,
    callerHarness: resolvedHarness,
    callerModel: resolvedCallerModel,
    callerChatId: resolvedCallerChatId,
    workspaceRoot: resolvedWorkspaceRoot,
    targetHost,
    model,
    mode: normMode,
    tier,
    summary: String(summary || "").slice(0, 90),
    promptTokens: pTok,
    completionTokens: cTok,
    rawPromptTokens: rawPTok,
    cachedKvTokens: cachedKv,
    uniqueContextTokens: uniqCtx,
    returnedCloudTokens: retCloud,
    netCloudTokensSaved: netSaved,
    tokensPerSec: Number(tokensPerSec || 0),
    durationMs: Math.max(1, Math.round(Number(durationMs || 1))),
    cacheHit: Boolean(cacheHit),
    synthetic: Boolean(synthetic),
    status: normStatus,
  };
}

export const buildTelemetryRecordV2 = buildTelemetryRecordV3;

export function isCacheShieldActive(input = {}) {
  if (input?.allowLongTimeout === true) return false;
  return detectCallerPlatform(input?.callerPlatform) === "antigravity";
}

export function computeCallBudgets(input = {}, modeTag = "prompt", promptBytes = 0) {
  const cacheShield = isCacheShieldActive(input);
  const envBudgetMs = Number(process.env.LOCAL_AIDE_TIMEOUT_MS || 0);
  const rawDefaultBudgetMs = modeTag === "files" || modeTag === "write" || modeTag === "edit" ? 90000 : 60000;
  const rawSyncCap = Number(process.env.LOCAL_AIDE_SYNC_CAP_MS || 0);
  const syncCapMs =
    Number.isFinite(rawSyncCap) && rawSyncCap >= 1000
      ? Math.min(95000, Math.round(rawSyncCap))
      : CACHE_SHIELD_DEFAULT_CAP_MS;

  const defaultBudgetMs = cacheShield ? Math.min(syncCapMs, rawDefaultBudgetMs) : rawDefaultBudgetMs;
  const requestedBudgetMs = Number(input.timeoutMs || envBudgetMs || defaultBudgetMs);
  const minBudgetMs = cacheShield ? Math.min(5000, syncCapMs) : 5000;
  const maxBudgetMs = cacheShield ? syncCapMs : 95000;
  const totalBudgetMs = Math.max(minBudgetMs, Math.min(maxBudgetMs, requestedBudgetMs));

  const envTtftMs = Number(process.env.LOCAL_AIDE_TTFT_MS || 0);
  const envIdleMs = Number(process.env.LOCAL_AIDE_IDLE_MS || 0);
  const baseTtftMs = Number(input.ttftMs || envTtftMs || (promptBytes > 40000 ? 35000 : 25000));
  const baseIdleMs = Number(input.idleStreamMs || envIdleMs || 15000);
  const ttftMs = cacheShield ? Math.min(CACHE_SHIELD_TTFT_MS, baseTtftMs) : baseTtftMs;
  const idleStreamMs = cacheShield ? Math.min(CACHE_SHIELD_IDLE_MS, baseIdleMs) : baseIdleMs;

  return {
    cacheShield,
    syncCapMs,
    defaultBudgetMs,
    totalBudgetMs,
    ttftMs,
    idleStreamMs,
    secondaryMinMs: CACHE_SHIELD_SECONDARY_MIN_MS,
  };
}

const SKIP_DIRS = new Set([
  "node_modules", ".git", "dist", "build", "out", ".next", ".venv", "venv",
  "__pycache__", "target", "bin", "obj", ".idea", ".vscode", ".cursor", "coverage",
]);

export function normalizeForCache(text) {
  return String(text || "")
    .replace(/\r\n?/g, "\n")
    .split("\n")
    .map((line) => line.replace(/[ \t]+$/, ""))
    .join("\n")
    .replace(/\n{3,}/g, "\n\n")
    .replace(/\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})/g, "<ISO_TS>")
    .trim();
}

export function getActiveModelGeneration() {
  try {
    const amPath = join(resolveStateDir(), "active-model.json");
    if (existsSync(amPath)) {
      const am = JSON.parse(readFileSync(amPath, "utf8").replace(/^\uFEFF/, ""));
      const ver = String(am?.version || "base").trim() || "base";
      const dig = String(am?.digest || "").replace(/^sha256:/i, "").trim().slice(0, 12);
      return dig ? `${ver}@${dig}` : ver;
    }
  } catch {}
  return "base";
}

export function getPromptHash(model, sys, usr) {
  const normSys = normalizeForCache(sys);
  const normUsr = normalizeForCache(usr);
  const modelGen = getActiveModelGeneration();
  const raw = `v3|${model.length}:${model}@${modelGen}|${normSys.length}:${normSys}|${normUsr.length}:${normUsr}`;
  return crypto.createHash("sha256").update(raw, "utf8").digest("hex");
}

export function pruneCacheLru(cacheDir = getStatePaths().cacheDir, maxBytes = CACHE_MAX_BYTES, ttlMs = CACHE_TTL_MS) {
  let removedExpired = 0;
  let removedLru = 0;
  let remainingBytes = 0;
  try {
    if (!existsSync(cacheDir)) return { removedExpired, removedLru, remainingBytes };
    const now = Date.now();
    const groups = new Map();
    for (const name of readdirSync(cacheDir)) {
      let base = null;
      if (name.endsWith(".meta.json")) base = name.slice(0, -10);
      else if (name.endsWith(".txt")) base = name.slice(0, -4);
      else continue;
      const fullPath = join(cacheDir, name);
      try {
        const st = statSync(fullPath);
        if (!st.isFile()) continue;
        let g = groups.get(base);
        if (!g) {
          g = { files: [], totalBytes: 0, mtimeMs: 0 };
          groups.set(base, g);
        }
        g.files.push(fullPath);
        g.totalBytes += st.size;
        if (st.mtimeMs > g.mtimeMs) g.mtimeMs = st.mtimeMs;
      } catch {}
    }

    const active = [];
    for (const g of groups.values()) {
      if (now - g.mtimeMs > ttlMs) {
        for (const f of g.files) {
          try { unlinkSync(f); } catch {}
        }
        removedExpired++;
      } else {
        active.push(g);
        remainingBytes += g.totalBytes;
      }
    }

    if (remainingBytes > maxBytes) {
      active.sort((a, b) => a.mtimeMs - b.mtimeMs);
      for (const g of active) {
        if (remainingBytes <= maxBytes) break;
        for (const f of g.files) {
          try { unlinkSync(f); } catch {}
        }
        remainingBytes -= g.totalBytes;
        removedLru++;
      }
    }
  } catch {}
  return { removedExpired, removedLru, remainingBytes: Math.max(0, remainingBytes) };
}

export function pruneOutputsDir(outputsDir = getStatePaths().outputsDir, maxFiles = OUTPUTS_MAX_FILES, maxBytes = OUTPUTS_MAX_BYTES) {
  let removed = 0;
  try {
    if (!existsSync(outputsDir)) return { removed };
    const entries = [];
    let totalBytes = 0;
    for (const name of readdirSync(outputsDir)) {
      if (!name.endsWith(".txt")) continue;
      const fullPath = join(outputsDir, name);
      try {
        const st = statSync(fullPath);
        if (!st.isFile()) continue;
        entries.push({ fullPath, size: st.size, mtimeMs: st.mtimeMs });
        totalBytes += st.size;
      } catch {}
    }
    if (entries.length <= maxFiles && totalBytes <= maxBytes) return { removed };
    entries.sort((a, b) => a.mtimeMs - b.mtimeMs);
    let remainingCount = entries.length;
    for (const e of entries) {
      if (remainingCount <= maxFiles && totalBytes <= maxBytes) break;
      try { unlinkSync(e.fullPath); } catch {}
      remainingCount--;
      totalBytes -= e.size;
      removed++;
    }
  } catch {}
  return { removed };
}

export function compactTextDeterministic(text, maxChars = 1800) {
  const raw = String(text ?? "");
  const limit = Math.max(60, Math.floor(Number(maxChars) || 1800));
  if (raw.length <= limit) return raw;
  return distillErrorsFirst(raw, { toolName: "output", maxChars: limit });
}

function archiveRawOutput(outputsDir, jobId, text) {
  try {
    mkdirSync(outputsDir, { recursive: true });
    const rawPath = join(outputsDir, `${jobId}.txt`);
    writeFileSync(rawPath, text, "utf8");
    pruneOutputsDir(outputsDir);
    return rawPath;
  } catch {
    return null;
  }
}

export async function compactLargeOutput(
  endpoint,
  model,
  rawText,
  jobId,
  {
    mode = "prompt",
    thresholdBytes = COMPACT_THRESHOLD_BYTES,
    outputsDir = getStatePaths().outputsDir,
    streamFn = streamOllamaChat,
    timeoutMs = 45000,
    skipLlm = false,
    fallbackDeterministic = true,
    maxDeterministicChars = 1800,
  } = {}
) {
  const text = String(rawText || "");
  const rawBytes = Buffer.byteLength(text, "utf8");
  if (mode === "compact" || mode === "git" || rawBytes <= thresholdBytes) {
    return { compacted: false, text, rawPath: null, rawBytes, compactBytes: rawBytes };
  }

  const rawPath = isTestIsolated() ? null : archiveRawOutput(outputsDir, jobId, text);
  const savedRef = rawPath ? `; full verbatim output saved to ${rawPath}` : "";

  const buildDeterministicResult = () => {
    const detBody = compactTextDeterministic(text, maxDeterministicChars);
    const compactBytes = Buffer.byteLength(detBody, "utf8");
    const footer = `\n\n[Auto-compacted (deterministic) from ${(rawBytes / 1024).toFixed(1)}KB -> ${(compactBytes / 1024).toFixed(1)}KB${savedRef}]`;
    return { compacted: true, deterministic: true, text: `${detBody}${footer}`, rawPath, rawBytes, compactBytes };
  };

  if (skipLlm || timeoutMs < CACHE_SHIELD_SECONDARY_MIN_MS || (!endpoint && streamFn === streamOllamaChat)) {
    return buildDeterministicResult();
  }

  try {
    const compPayload = {
      model,
      keep_alive: getKeepAlive(),
      messages: [
        {
          role: "system",
          content: buildSystemPrompt(
            "You are a technical output compactor. Preserve all exact file paths, line numbers, symbol names, error messages, exit codes, and key facts. Strip repetitive noise, progress bars, and boilerplate. Keep the result concise and under 500 tokens. Output only the compacted summary."
          ),
        },
        { role: "user", content: text.slice(0, 48000) },
      ],
      stream: true,
      think: false,
      options: { temperature: 0, num_predict: 512 },
    };
    const compRes = await streamFn(endpoint, compPayload, {
      timeoutMs,
      ttftMs: Math.min(timeoutMs, 10000),
      idleStreamMs: Math.min(timeoutMs, 8000),
    });
    const compactedBody = String(compRes?.content || "").trim();
    const compactBytes = Buffer.byteLength(compactedBody, "utf8");
    if (!compRes?.ok || !compactedBody || compactBytes >= rawBytes) {
      return fallbackDeterministic
        ? buildDeterministicResult()
        : { compacted: false, text, rawPath, rawBytes, compactBytes: rawBytes };
    }
    const footer = `\n\n[Auto-compacted from ${(rawBytes / 1024).toFixed(1)}KB -> ${(compactBytes / 1024).toFixed(1)}KB${savedRef}]`;
    return { compacted: true, text: `${compactedBody}${footer}`, rawPath, rawBytes, compactBytes };
  } catch {
    return fallbackDeterministic
      ? buildDeterministicResult()
      : { compacted: false, text, rawPath, rawBytes, compactBytes: rawBytes };
  }
}

function redactTrainingText(text) {
  if (!text) return "";
  let s = String(text);
  s = s.replace(/-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----/g, "[REDACTED_PRIVATE_KEY]");
  s = s.replace(/\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp|mssql):\/\/[^\s"'<>]+/gi, "[REDACTED_DB_URI]");
  s = s.replace(/\bsk-ant-[A-Za-z0-9_-]{20,}/g, "[REDACTED_ANTHROPIC_KEY]");
  s = s.replace(/\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}/g, "[REDACTED_API_KEY]");
  s = s.replace(/\bAIza[0-9A-Za-z_-]{30,}/g, "[REDACTED_GOOGLE_KEY]");
  s = s.replace(/\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}/g, "[REDACTED_GH_TOKEN]");
  s = s.replace(/\b(?:AKIA|ASIA)[0-9A-Z]{16}\b/g, "[REDACTED_AWS_KEY]");
  s = s.replace(/\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b/g, "[REDACTED_JWT]");
  s = s.replace(/\bBearer\s+[A-Za-z0-9._~+/-]{16,}=*/gi, "Bearer [REDACTED_TOKEN]");
  s = s.replace(/\b(password|passwd|secret|api_?key|access_?token|auth_?token)\s*([=:])\s*["']?[^\s"',;]{6,}["']?/gi, "$1$2[REDACTED]");
  return s;
}

// LOCAL_AIDE_TEST=1 isolates verify-*/test runs: no production telemetry, usage.log,
// last-call stamps, or circuit-breaker writes.
export function isLocalAideTestMode() {
  return process.env.LOCAL_AIDE_TEST === "1";
}

function isModelNotFoundError(status, errText = "") {
  if (status !== 404) return false;
  const s = String(errText || "").trim();
  return !s || /model\b.*not\s+found|not\s+found/i.test(s);
}

function shouldFailoverChatResult(res) {
  if (!res || res.ok) return false;
  if (isModelNotFoundError(res.status, res.error)) return true;
  if (!res.status && !res.timedOut) return true;
  if (res.status >= 500) return true;
  return false;
}

function sendTelemetry(endpoint, pathSuffix, obj) {
  if (isLocalAideTestMode()) return Promise.resolve();
  if (!endpoint?.monitorBaseUrl) return Promise.resolve();
  return httpRequestJson(`${endpoint.monitorBaseUrl}${pathSuffix}`, {
    method: "POST",
    headers: endpoint.headers || {},
    body: obj,
    timeoutMs: 1500,
  }).catch(() => {});
}

function writeLocalLogs(mode, targetHost, promptBytes, replyBytes, rec) {
  if (isTestIsolated()) return;
  try {
    const p = getStatePaths();
    mkdirSync(p.stateDir, { recursive: true });
    const now = new Date().toISOString();
    appendFileSync(p.usageLog, `${now}\t${getMachineName()}\t${targetHost}\t${mode}\t${promptBytes}\t${replyBytes}\n`, "utf8");
    appendFileSync(p.telemetryLog, JSON.stringify(rec) + "\n", "utf8");
    if (process.env.LOCAL_AIDE_BACKGROUND !== "1") {
      writeFileSync(p.lastCallFile, now, "utf8");
      if (rec?.tier === "local-llm" || rec?.tier === "cache-hit") {
        writeFileSync(p.lastLlmCallFile, now, "utf8");
      }
    }
  } catch {}
}

function searchDirectoryFallback(dir, pattern, maxMatches = 100) {
  const matches = [];
  let rx = null;
  try { rx = new RegExp(pattern, "i"); } catch {}
  const walk = (d, depth) => {
    if (depth > 8 || matches.length >= maxMatches) return;
    let entries = [];
    try { entries = readdirSync(d, { withFileTypes: true }); } catch { return; }
    for (const ent of entries) {
      if (matches.length >= maxMatches) break;
      const full = join(d, ent.name);
      if (ent.isDirectory()) {
        if (!SKIP_DIRS.has(ent.name)) walk(full, depth + 1);
      } else if (ent.isFile()) {
        try {
          if (statSync(full).size > 512 * 1024) continue;
          const lines = readFileSync(full, "utf8").split(/\r?\n/);
          for (let i = 0; i < lines.length && matches.length < maxMatches; i++) {
            const hit = rx ? rx.test(lines[i]) : lines[i].toLowerCase().includes(pattern.toLowerCase());
            if (hit) matches.push(`${full}:${i + 1}:${lines[i]}`);
          }
        } catch {}
      }
    }
  };
  walk(resolve(dir), 0);
  return matches.join("\n");
}

let _cachedRustFastSearchBin = undefined;
function resolveRustFastSearchBin() {
  if (_cachedRustFastSearchBin !== undefined) return _cachedRustFastSearchBin;
  if (process.env.JSTACK_NO_RUST_MACROS === "1") {
    _cachedRustFastSearchBin = null;
    return null;
  }
  const binName = process.platform === "win32" ? "jstack-fast.exe" : "jstack-fast";
  const here = dirname(fileURLToPath(import.meta.url));
  const candidates = [
    process.env.JSTACK_FAST_BIN || "",
    join(here, "..", "..", "rust", "bin", binName),
    join(here, "..", "bin", binName),
    join(homedir(), "local-aide", "bin", binName),
  ].filter(Boolean);
  for (const p of candidates) {
    if (existsSync(p)) {
      _cachedRustFastSearchBin = p;
      return p;
    }
  }
  _cachedRustFastSearchBin = null;
  return null;
}

async function runLocalSearch(searchDir, pattern, timeoutMs = 20000) {
  try {
    const rg = await execFileAsync("rg", ["-n", "--max-count", "50", "--no-heading", pattern, searchDir], {
      timeoutMs,
      maxBytes: 2 * 1024 * 1024,
    });
    if (!rg.error && (rg.code === 0 || rg.code === 1)) {
      return (rg.stdout || "").trim();
    }
  } catch {}
  const rustBin = resolveRustFastSearchBin();
  if (rustBin) {
    try {
      const rs = await execFileAsync(
        rustBin,
        ["macro", "search", "--dir", searchDir, "--pattern", pattern, "--max-matches", "100"],
        { timeoutMs, maxBytes: 2 * 1024 * 1024 }
      );
      if (!rs.error && rs.code === 0) {
        return (rs.stdout || "").trim();
      }
    } catch {}
  }
  return searchDirectoryFallback(searchDir, pattern, 100);
}

async function runLocalGitDiff(repoDir, staged, timeoutMs = 20000) {
  const args = ["-C", repoDir, "diff"];
  if (staged) args.push("--staged");
  const res = await execFileAsync("git", args, { timeoutMs, maxBytes: 4 * 1024 * 1024 });
  if (res.ok || res.code === 1) {
    return (res.stdout || "").trim();
  }
  return String(res.stdout || res.stderr || res.error?.message || "").trim();
}

const DIRECT_BIN_ALLOW = new Set(["git", "node", "python", "dotnet", "rg", "npm", "npx", "pytest", "cargo", "go"]);

function trySplitSimpleCommand(command) {
  const trimmed = String(command || "").trim();
  if (!trimmed || /[|&;><$`()\r\n]/.test(trimmed)) return null;
  const parts = [];
  let cur = "";
  let quote = null;
  for (let i = 0; i < trimmed.length; i++) {
    const ch = trimmed[i];
    if (quote) {
      if (ch === quote) quote = null;
      else cur += ch;
    } else if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (/\s/.test(ch)) {
      if (cur) { parts.push(cur); cur = ""; }
    } else {
      cur += ch;
    }
  }
  if (quote) return null;
  if (cur) parts.push(cur);
  if (parts.length === 0) return null;
  const exe = parts[0].toLowerCase().replace(/\.exe$/, "");
  if (!DIRECT_BIN_ALLOW.has(exe)) return null;
  return { exe: parts[0], args: parts.slice(1) };
}

async function runLocalCommand(command, cwd, timeoutMs = 60000) {
  const direct = trySplitSimpleCommand(command);
  if (direct) {
    const res = await spawnAsync(direct.exe, direct.args, {
      cwd: cwd || process.cwd(),
      timeoutMs,
      maxBytes: 4 * 1024 * 1024,
    });
    if (!res.error || res.timedOut) {
      return { code: res.code, out: res.combined.trim() };
    }
  }
  const res = await runShellAsync(command, {
    cwd: cwd || process.cwd(),
    timeoutMs,
    maxBytes: 4 * 1024 * 1024,
  });
  return { code: res.code, out: res.combined.trim() };
}

function readFileBounded(filePath, maxBytes = MAX_FILES_CHARS) {
  const st = statSync(filePath);
  if (st.size <= maxBytes) return readFileSync(filePath, "utf8");
  const fd = openSync(filePath, "r");
  try {
    const buf = Buffer.alloc(maxBytes);
    const bytesRead = readSync(fd, buf, 0, maxBytes, 0);
    return buf.toString("utf8", 0, bytesRead) + `\n...(truncated from ${Math.round(st.size / 1024)}KB to ${Math.round(maxBytes / 1024)}KB)`;
  } finally {
    closeSync(fd);
  }
}

function streamOllamaChat(
  endpoint,
  payloadObj,
  { timeoutMs = 60000, ttftMs = 25000, idleStreamMs = 15000, cacheKey = "", onTick = null } = {}
) {
  return new Promise((resolvePromise) => {
    const urlStr = `${endpoint.ollamaBaseUrl}/api/chat`;
    let parsed;
    try {
      parsed = new URL(urlStr);
    } catch {
      return resolvePromise({ ok: false, status: 0, error: "invalid ollama url" });
    }
    const mod = parsed.protocol === "https:" ? https : http;
    const bodyBuf = Buffer.from(JSON.stringify(payloadObj), "utf8");
    const sysMsg = Array.isArray(payloadObj?.messages) ? payloadObj.messages.find((m) => m?.role === "system") : null;
    const prefixHash = sysMsg && typeof sysMsg.content === "string" && sysMsg.content.length >= 64
      ? crypto.createHash("sha256").update(sysMsg.content.slice(0, 8192)).digest("hex").slice(0, 16)
      : "";
    const headers = {
      ...(endpoint.headers || {}),
      "Content-Type": "application/json; charset=utf-8",
      Accept: "application/x-ndjson",
      "Content-Length": bodyBuf.length,
      "X-Aide-Priority": "interactive",
      ...(prefixHash ? { "X-Aide-Prefix-Hash": prefixHash } : {}),
      ...(cacheKey ? { "X-Aide-Cache-Key": cacheKey } : {}),
    };

    const effectiveTtftMs = Math.max(1000, Math.min(timeoutMs, ttftMs));
    const effectiveIdleMs = Math.max(1000, Math.min(timeoutMs, idleStreamMs));
    let done = false;
    let hardTimer = null;
    let stallTimer = null;
    let req = null;
    let receivedTokens = false;

    const finish = (val) => {
      if (!done) {
        done = true;
        if (hardTimer) clearTimeout(hardTimer);
        if (stallTimer) clearTimeout(stallTimer);
        resolvePromise(val);
      }
    };

    const abortRequest = (reason, stalled = false) => {
      if (done) return;
      if (req) {
        req.removeAllListeners("error");
        req.on("error", () => {});
        try { req.destroy(); } catch {}
      }
      finish({ ok: false, status: 0, timedOut: true, stalled, receivedTokens, error: reason });
    };

    const resetStallTimer = (ms, label) => {
      if (stallTimer) clearTimeout(stallTimer);
      stallTimer = setTimeout(() => abortRequest(label, true), ms);
      if (typeof stallTimer.unref === "function") stallTimer.unref();
    };

    req = mod.request(
      {
        protocol: parsed.protocol,
        hostname: parsed.hostname,
        port: parsed.port || (parsed.protocol === "https:" ? 443 : 80),
        path: parsed.pathname + parsed.search,
        method: "POST",
        agent: parsed.protocol === "https:" ? KEEP_ALIVE_HTTPS_AGENT : KEEP_ALIVE_HTTP_AGENT,
        timeout: Math.min(timeoutMs, Math.max(effectiveTtftMs, effectiveIdleMs) + 2000),
        headers,
      },
      (res) => {
        res.setEncoding("utf8");
        const slotHeader = Number(res.headers?.["x-aide-slot"] || 0);
        const routerCacheHit = String(res.headers?.["x-aide-cache"] || "").toLowerCase() === "hit";
        let rawErr = "";
        let buf = "";
        let content = "";
        let promptTokens = 0;
        let cachedKvTokens = 0;
        let completionTokens = 0;
        let evalDuration = 0;
        let tokChunks = 0;
        let firstTokMs = -1;
        let lastTickMs = 0;
        let prevTickChunks = 0;

        const processLine = (line) => {
          const trimmed = line.trim();
          if (!trimmed) return;
          let chunk;
          try { chunk = JSON.parse(trimmed); } catch { return; }
          const m = chunk?.message;
          if (m) {
            let hasTok = false;
            if (typeof m.content === "string" && m.content.length > 0) {
              content += m.content;
              hasTok = true;
            } else if (typeof m.thinking === "string" && m.thinking.length > 0) {
              hasTok = true;
            }
            if (hasTok) {
              receivedTokens = true;
              const now = Date.now();
              if (firstTokMs < 0) {
                firstTokMs = now;
                lastTickMs = now;
              }
              tokChunks++;
              resetStallTimer(effectiveIdleMs, `stream stalled (${Math.round(effectiveIdleMs / 1000)}s idle)`);
            }
          }
          const now = Date.now();
          if (onTick && firstTokMs >= 0 && now - lastTickMs >= 500 && tokChunks > prevTickChunks) {
            const dtSec = (now - lastTickMs) / 1000;
            const delta = tokChunks - prevTickChunks;
            const liveTps =
              delta >= 3 && dtSec >= 0.25
                ? Math.round((delta / dtSec) * 10) / 10
                : Math.round((tokChunks / Math.max(0.1, (now - firstTokMs) / 1000)) * 10) / 10;
            lastTickMs = now;
            prevTickChunks = tokChunks;
            try { onTick(liveTps); } catch {}
          }
          if (chunk?.done === true) {
            if (chunk.prompt_eval_count) promptTokens = Number(chunk.prompt_eval_count);
            if (chunk.prompt_cached_count) cachedKvTokens = Number(chunk.prompt_cached_count);
            if (chunk.eval_count) completionTokens = Number(chunk.eval_count);
            if (chunk.eval_duration) evalDuration = Number(chunk.eval_duration);
          }
        };

        res.on("data", (chunk) => {
          if ((res.statusCode || 0) < 200 || (res.statusCode || 0) >= 300) {
            rawErr += chunk;
            return;
          }
          buf += chunk;
          let nl;
          while ((nl = buf.indexOf("\n")) >= 0) {
            processLine(buf.slice(0, nl));
            buf = buf.slice(nl + 1);
          }
        });
        res.on("end", () => {
          if ((res.statusCode || 0) < 200 || (res.statusCode || 0) >= 300) {
            return finish({ ok: false, status: res.statusCode || 0, receivedTokens, error: rawErr.slice(0, 300) || `HTTP ${res.statusCode}` });
          }
          if (buf.trim()) processLine(buf);
          finish({
            ok: true,
            status: 200,
            content: content.trim(),
            promptTokens,
            cachedKvTokens,
            completionTokens,
            evalDuration,
            slot: Number.isFinite(slotHeader) ? slotHeader : 0,
            routerCacheHit,
          });
        });
        res.on("error", (err) => finish({ ok: false, status: 0, receivedTokens, error: err?.message || "response stream error" }));
      }
    );

    hardTimer = setTimeout(() => {
      abortRequest(`timed out after ${Math.round(timeoutMs / 1000)}s`, false);
    }, timeoutMs);
    if (typeof hardTimer.unref === "function") hardTimer.unref();
    resetStallTimer(effectiveTtftMs, `first-token timeout after ${Math.round(effectiveTtftMs / 1000)}s`);

    req.on("timeout", () => {
      abortRequest("stream stalled (socket timeout)", true);
    });
    req.on("error", (err) => finish({ ok: false, status: 0, receivedTokens, error: err?.message || "network error" }));
    req.write(bodyBuf);
    req.end();
  });
}

export async function runLocalAide(input = {}) {
  const overallStartedMs = Date.now();
  const callerHarness = detectCallerPlatform(input?.callerHarness || input?.callerPlatform);
  const callerTag = getCallerTag(callerHarness);
  const callerModel = detectCallerModel(input?.callerModel, callerHarness);
  const callerChatId = detectCallerChatId(input?.callerChatId, callerHarness);
  const workspaceRoot = detectWorkspaceRoot(input?.workspaceRoot || input?.cwd || input?.repoDir || input?.searchDir);
  const disabled = await getLocalAiDisabledReason();
  if (disabled) {
    recordLocalAideFailureToJStack({
      source: "local-aide",
      category: "lockout",
      code: "locked_out_lora_training",
      reason: disabled,
      editor: callerHarness,
      model: getModelName(),
    });
    return {
      isError: true,
      text: `Local AI disabled (${disabled}). Local models cannot be used and are not required right now—proceed directly on the cloud model.`,
    };
  }

  const initialBudgets = computeCallBudgets(input, "prompt", 0);
  const localCmdTimeoutMs = Number.isFinite(Number(input.commandTimeoutMs)) && Number(input.commandTimeoutMs) > 0
    ? Number(input.commandTimeoutMs)
    : 60000;
  const localFastOpTimeoutMs = initialBudgets.cacheShield
    ? Math.max(3000, Math.min(10000, initialBudgets.syncCapMs - 3000))
    : 20000;

  let rawCmdOut = "";
  let rawCmdCode = 0;
  let modeTag = "prompt";
  let prompt = String(input.prompt || "");
  const systemPrompt = String(input.systemPrompt || "");

  const rawUserPrompt = String(input.prompt || "").trim();
  const wantsDeepAnalysis = /\b(explain|analyze|why|fix|diagnose|compare|bugs?|review|audit|refactor|root\s+cause)\b/i.test(rawUserPrompt);
  const isCompactText = (txt) =>
    txt.length <= SHORT_CIRCUIT_MAX_CHARS && txt.split(/\r?\n/).length <= SHORT_CIRCUIT_MAX_LINES;

  const returnZeroLlm = (mode, header, bodyText, summary, rawInputText = bodyText) => {
    const outText = header ? `${header}\n${bodyText}` : bodyText;
    const rawBytes = Buffer.byteLength(String(rawInputText || ""), "utf8");
    const outBytes = Buffer.byteLength(outText, "utf8");
    const rawTokens = estimateBpeTokens(rawInputText);
    const returnedTokens = estimateBpeTokens(outText);
    const rec = buildTelemetryRecordV3({
      slot: 0,
      caller: callerTag,
      callerHarness,
      callerModel,
      callerChatId,
      workspaceRoot,
      targetHost: "zero-llm",
      model: "zero-llm-parser",
      mode,
      tier: "zero-llm",
      summary,
      promptTokens: rawTokens,
      completionTokens: 0,
      rawPromptTokens: rawTokens,
      cachedKvTokens: 0,
      uniqueContextTokens: rawTokens,
      returnedCloudTokens: returnedTokens,
      tokensPerSec: 0,
      durationMs: Math.max(1, Date.now() - overallStartedMs),
      cacheHit: false,
      status: "done",
    });
    writeLocalLogs(`zero-llm:${mode}`, "zero-llm", rawBytes, outBytes, rec);
    return { isError: false, text: outText, tier: "zero-llm" };
  };

  if (input.searchDir && input.pattern) {
    modeTag = "search";
    let searchOut = await runLocalSearch(String(input.searchDir), String(input.pattern), localFastOpTimeoutMs);
    if (!searchOut) searchOut = "(no matches)";
    if (searchOut === "(no matches)" || (!wantsDeepAnalysis && isCompactText(searchOut))) {
      return returnZeroLlm(
        "search",
        `[fast-direct search: "${input.pattern}" in ${input.searchDir}]`,
        searchOut,
        buildDeterministicLabel("search", "", { pattern: input.pattern, searchDir: input.searchDir }),
        searchOut
      );
    }
    if (searchOut.length > 24000) searchOut = searchOut.slice(0, 24000) + "\n...(truncated)";
    if (!prompt.trim()) prompt = `Summarize matches for pattern '${input.pattern}' concisely.`;
    prompt = `${prompt}\n\n=== SEARCH MATCHES (${input.pattern} in ${input.searchDir}) ===\n${searchOut}`;
  } else if (input.gitDiff) {
    modeTag = "diff";
    let diffOut = await runLocalGitDiff(String(input.repoDir || "."), Boolean(input.staged), localFastOpTimeoutMs);
    if (!diffOut) diffOut = "(no diff)";
    if (diffOut === "(no diff)" || (!wantsDeepAnalysis && !rawUserPrompt && isCompactText(diffOut))) {
      return returnZeroLlm(
        "diff",
        `[fast-direct git diff${input.staged ? " --staged" : ""}]`,
        diffOut,
        buildDeterministicLabel("diff", "", { repoDir: input.repoDir, staged: input.staged }),
        diffOut
      );
    }
    if (diffOut.length > 24000) diffOut = diffOut.slice(0, 24000) + "\n...(truncated)";
    if (!prompt.trim()) prompt = "Summarize and review this git diff concisely.";
    prompt = `${prompt}\n\n=== GIT DIFF ===\n${diffOut}`;
  } else if (input.command) {
    modeTag = "triage";
    const { code, out } = await runLocalCommand(String(input.command), String(input.cwd || "."), localCmdTimeoutMs);
    rawCmdCode = code;
    rawCmdOut = out;

    // Tier 0: 0-LLM structured parsers (<15ms) for dotnet/cargo/pytest/node/vitest/jest/tsc/eslint/ruff/git
    if (!wantsDeepAnalysis) {
      const parsed = parseCommandOutput(String(input.command), out, code);
      if (parsed.matched && parsed.summary) {
        return returnZeroLlm(
          "triage",
          "",
          parsed.summary,
          buildDeterministicLabel("triage", "", { command: input.command }),
          out || parsed.summary
        );
      }
      if (code === 0 && isCompactText(out)) {
        return returnZeroLlm(
          "triage",
          `[fast-direct exit=0]`,
          out || "(no output)",
          buildDeterministicLabel("triage", "", { command: input.command }),
          out
        );
      }
    }

    let cmdOut = out;
    if (cmdOut.length > 24000) cmdOut = cmdOut.slice(0, 24000) + "\n...(truncated)";
    if (!prompt.trim()) prompt = `Triage this command output (exit code ${code}) concisely.`;
    prompt = `${prompt}\n\n=== COMMAND (${input.command}, exit=${code}) ===\n${cmdOut}`;
  }

  if (Array.isArray(input.files) && input.files.length > 0) {
    modeTag = "files";
    const blocks = [];
    let remainingChars = MAX_FILES_CHARS;
    for (const f of input.files) {
      const p = String(f || "").trim();
      if (!p) continue;
      if (!existsSync(p)) return { isError: true, text: `local-aide: file not found: ${p}` };
      if (remainingChars <= 500) {
        blocks.push(`=== FILE: ${p} ===\n...(omitted: combined ${Math.round(MAX_FILES_CHARS / 1024)}KB budget reached)`);
        continue;
      }
      const chunk = readFileBounded(p, remainingChars);
      remainingChars -= chunk.length;
      blocks.push(`=== FILE: ${p} ===\n${chunk}`);
    }
    if (blocks.length > 0) {
      let joined = blocks.join("\n\n");
      if (joined.length > MAX_FILES_CHARS + 2000) {
        joined = joined.slice(0, MAX_FILES_CHARS) + `\n...(truncated at ${Math.round(MAX_FILES_CHARS / 1024)}KB to keep latency bounded)`;
      }
      prompt = prompt.trim() ? `${prompt}\n\n${joined}` : joined;
    }
  }

  if (!prompt.trim()) return { isError: true, text: "local-aide: empty prompt" };

  if (input.modeOverride) modeTag = String(input.modeOverride);
  const model = getModelName();
  const effectiveSystemPrompt = buildSystemPrompt(systemPrompt);
  const promptBytes = Buffer.byteLength(prompt, "utf8");
  const estPromptTokens = estimateBpeTokens(prompt);
  const jobId = crypto.randomBytes(6).toString("hex");
  // Capture llmStartedMs strictly AFTER local commands/search/diff/file-reads finish!
  const llmStartedMs = Date.now();
  const taskSummary = buildDeterministicLabel(modeTag, prompt, {
    summaryOverride: input.summaryOverride,
    command: input.command,
    pattern: input.pattern,
    searchDir: input.searchDir,
    repoDir: input.repoDir,
    staged: input.staged,
    files: input.files,
  });

  // Normalized SHA256 cache check (with 7-day TTL & LRU touch)
  const paths = getStatePaths();
  const cacheHash = getPromptHash(model, effectiveSystemPrompt, prompt);
  const cacheFile = join(paths.cacheDir, `${cacheHash}.txt`);
  const cacheMetaFile = join(paths.cacheDir, `${cacheHash}.meta.json`);
  if (existsSync(cacheFile)) {
    try {
      const st = statSync(cacheFile);
      if (Date.now() - st.mtimeMs > CACHE_TTL_MS) {
        try { unlinkSync(cacheFile); } catch {}
        try { if (existsSync(cacheMetaFile)) unlinkSync(cacheMetaFile); } catch {}
      } else {
        const cached = readFileSync(cacheFile, "utf8").trimEnd();
        if (cached) {
          try {
            const now = new Date();
            utimesSync(cacheFile, now, now);
            if (existsSync(cacheMetaFile)) utimesSync(cacheMetaFile, now, now);
          } catch {}
          let pTok = estPromptTokens;
          let cTok = 0;
          let summary = taskSummary;
          if (existsSync(cacheMetaFile)) {
            try {
              const meta = JSON.parse(readFileSync(cacheMetaFile, "utf8").replace(/^\uFEFF/, ""));
              if (meta?.promptTokens) pTok = Number(meta.promptTokens);
              cTok = Number(meta?.completionTokens || 0);
              if (meta?.summary) summary = String(meta.summary);
            } catch {}
          }
          const replyBytes = Buffer.byteLength(cached, "utf8");
          const rec = buildTelemetryRecordV3({
            jobId,
            slot: 0,
            caller: callerTag,
            callerHarness,
            callerModel,
            callerChatId,
            workspaceRoot,
            targetHost: "cache",
            model,
            mode: modeTag,
            tier: "cache-hit",
            summary,
            promptTokens: pTok,
            completionTokens: cTok,
            rawPromptTokens: pTok,
            cachedKvTokens: pTok,
            uniqueContextTokens: pTok,
            returnedCloudTokens: estimateBpeTokens(cached),
            tokensPerSec: 0,
            durationMs: Math.max(1, Date.now() - llmStartedMs),
            cacheHit: true,
            status: "done",
          });
          writeLocalLogs(`cache-hit:${modeTag}`, "cache", promptBytes, replyBytes, rec);
          const ep = await resolveOllamaEndpoint();
          if (ep) sendTelemetry(ep, "/ingest/finish", rec);
          return { isError: false, text: cached, tier: "cache-hit" };
        }
      }
    } catch {}
  }

  if (process.env.LOCAL_AIDE_OFFLINE === "1") {
    return {
      isError: true,
      text: "local-aide: offline (LOCAL_AIDE_OFFLINE=1) — no LLM call made. Proceed directly on the cloud model.",
    };
  }

  const formatTriageDirect = (reasonLabel) => {
    const rawCmdBytes = Buffer.byteLength(rawCmdOut, "utf8");
    let directOut = rawCmdOut;
    if (rawCmdBytes > COMPACT_THRESHOLD_BYTES) {
      const savedPath = isTestIsolated() ? "" : archiveRawOutput(paths.outputsDir, jobId, rawCmdOut);
      const det = distillErrorsFirst(rawCmdOut, { toolName: "run_triage", exitCode: rawCmdCode, maxChars: 2400 });
      const savedRef = savedPath ? `; full verbatim output saved to ${savedPath}` : "";
      directOut = `${det}\n\n[Auto-compacted (deterministic) from ${(rawCmdBytes / 1024).toFixed(1)}KB -> ${(Buffer.byteLength(det, "utf8") / 1024).toFixed(1)}KB${savedRef}]`;
    } else {
      directOut = distillErrorsFirst(rawCmdOut, { toolName: "run_triage", exitCode: rawCmdCode, maxChars: 2400 });
    }
    return {
      isError: false,
      text: `[triage-direct: ${reasonLabel}; returning compacted output, exit=${rawCmdCode}]\n${directOut}`,
    };
  };

  const breakerReason = await checkCircuitBreakerWithProbe();
  if (breakerReason) {
    recordLocalAideFailureToJStack({
      source: "local-aide",
      category: "lockout",
      code: "circuit_breaker_open",
      reason: breakerReason,
      editor: detectCallerPlatform(input?.callerPlatform),
      model: getModelName(),
    });
    if (modeTag === "triage") {
      return formatTriageDirect(breakerReason);
    }
    return {
      isError: true,
      text: `local-aide: ${breakerReason}. Proceed directly on the cloud model.`,
    };
  }

  const candidates = await resolveOllamaEndpoints({ model });
  if (candidates.length === 0) {
    const msg = `ServerPC Ollama unreachable or model '${model}' not found`;
    if (!input.bestEffort) {
      recordLocalFailure(msg, { immediateOpen: false });
    }
    if (modeTag === "triage") {
      return formatTriageDirect(msg);
    }
    return {
      isError: true,
      text: `local-aide: ${msg} (checked configured LAN hosts, Tailscale, and LOCAL_AIDE_URL). Proceed directly on the cloud model.`,
    };
  }
  let endpoint = candidates[0];

  const budgets = computeCallBudgets(input, modeTag, promptBytes);
  const { cacheShield, totalBudgetMs, ttftMs, idleStreamMs } = budgets;
  // Isolate LLM deadline strictly from local command execution time!
  const callDeadlineMs = llmStartedMs + totalBudgetMs;

  const messages = [
    { role: "system", content: effectiveSystemPrompt },
    { role: "user", content: prompt },
  ];
  const payload = {
    model,
    keep_alive: getKeepAlive(),
    messages,
    stream: true,
    think: false,
    options: { temperature: 0, num_predict: Number(input.numPredict || 4096) },
  };

  const isBestEffort = input.bestEffort === true;
  if (!isBestEffort) {
    sendTelemetry(endpoint, "/ingest/start", {
      schemaVersion: 3,
      ts: new Date().toISOString(),
      jobId,
      slot: 0,
      sourceHost: getMachineName(),
      caller: callerTag,
      callerHarness,
      callerModel,
      callerChatId,
      workspaceRoot,
      targetHost: endpoint.host,
      model,
      mode: modeTag,
      summary: taskSummary,
      status: "running",
    });
  }

  const remainingMs = cacheShield
    ? Math.max(1000, callDeadlineMs - Date.now())
    : Math.max(4000, callDeadlineMs - Date.now());
  const genStart = Date.now();
  let res;

  const queue = candidates.slice(0, 3);
  const triedUrls = [];
  let reprobed = false;
  for (let idx = 0; idx < queue.length; idx++) {
    endpoint = queue[idx];
    triedUrls.push(endpoint.ollamaBaseUrl);
    const attemptRemainingMs = cacheShield
      ? Math.max(1000, callDeadlineMs - Date.now())
      : Math.max(4000, callDeadlineMs - Date.now());
    res = await streamOllamaChat(endpoint, payload, {
      timeoutMs: attemptRemainingMs,
      ttftMs,
      idleStreamMs,
      cacheKey: cacheHash,
      onTick: isBestEffort
        ? undefined
        : (liveTps) => {
            sendTelemetry(endpoint, "/ingest/tick", {
              schemaVersion: 3,
              jobId,
              slot: 0,
              sourceHost: getMachineName(),
              caller: callerTag,
              callerHarness,
              callerModel,
              callerChatId,
              workspaceRoot,
              mode: modeTag,
              summary: taskSummary,
              tokensPerSec: liveTps,
            });
          },
    });
    if (res.ok && res.content) break;
    if (!shouldFailoverChatResult(res)) break;
    invalidateEndpointCache();
    if (idx + 1 >= queue.length && !reprobed && callDeadlineMs - Date.now() >= 1500) {
      reprobed = true;
      const fresh = await resolveOllamaEndpoints({
        bypassCache: true,
        model,
        excludeBaseUrls: triedUrls,
        includeRemote: true,
      });
      for (const ep of fresh) {
        if (queue.length < 3) queue.push(ep);
      }
    }
    if (idx + 1 < queue.length && callDeadlineMs - Date.now() < 1500) break;
  }

  const durationMs = Date.now() - genStart;
  if (!res.ok || !res.content) {
    if (!res.status || isModelNotFoundError(res.status, res.error)) invalidateEndpointCache();
    // Never trip breaker if budget/remaining budget was too small, if a large prompt exceeded
    // Cache-Shield's tight 12s TTFT cap, or if Cache-Shield cut off a healthy streaming response.
    const cacheShieldLargeTtft = Boolean(
      cacheShield && res.timedOut && ttftMs <= CACHE_SHIELD_TTFT_MS && promptBytes > 24000
    );
    const budgetLimited = Boolean(
      cacheShieldLargeTtft ||
        (res.timedOut &&
          (totalBudgetMs < BREAKER_MIN_BUDGET_MS || remainingMs < BREAKER_MIN_BUDGET_MS) &&
          (!res.stalled || ttftMs >= remainingMs))
    );
    const breakerExempt = Boolean(cacheShield && res.receivedTokens);
    const bestEffort = input.bestEffort === true;
    if (!budgetLimited && !breakerExempt && !bestEffort) {
      const immediateOpen = Boolean(res.timedOut && !cacheShield && (!res.receivedTokens || res.stalled));
      recordLocalFailure(res.error || "empty completion", { immediateOpen });
    }
    if (bestEffort && modeTag !== "triage") {
      return { isError: true, text: `local-aide: ${res.error || "empty completion"} (best-effort; caller falls back)` };
    }
    if (modeTag === "triage") {
      const rawCmdBytes = Buffer.byteLength(rawCmdOut, "utf8");
      let directOut = rawCmdOut;
      if (rawCmdBytes > COMPACT_THRESHOLD_BYTES) {
        const savedPath = isTestIsolated() ? "" : archiveRawOutput(paths.outputsDir, jobId, rawCmdOut);
        const det = distillErrorsFirst(rawCmdOut, { toolName: "run_triage", exitCode: rawCmdCode, maxChars: 1800 });
        const savedRef = savedPath ? `; full verbatim output saved to ${savedPath}` : "";
        directOut = `${det}\n\n[Auto-compacted (deterministic) from ${(rawCmdBytes / 1024).toFixed(1)}KB -> ${(Buffer.byteLength(det, "utf8") / 1024).toFixed(1)}KB${savedRef}]`;
      }
      const fallbackRec = buildTelemetryRecordV3({
        jobId,
        slot: 0,
        caller: callerTag,
        callerHarness,
        callerModel,
        callerChatId,
        workspaceRoot,
        targetHost: endpoint.host,
        model: "triage-direct",
        mode: modeTag,
        tier: "zero-llm",
        summary: `${taskSummary} (direct fallback: ${res.error || "ollama unavailable"})`,
        promptTokens: 0,
        completionTokens: 0,
        rawPromptTokens: 0,
        uniqueContextTokens: 0,
        returnedCloudTokens: estimateBpeTokens(directOut),
        tokensPerSec: 0,
        durationMs,
        cacheHit: false,
        status: "fallback",
      });
      writeLocalLogs(modeTag, endpoint.host, promptBytes, Buffer.byteLength(directOut, "utf8"), fallbackRec);
      sendTelemetry(endpoint, "/ingest/finish", fallbackRec);
      recordLocalAideFailureToJStack({
        source: "local-aide",
        category: "fallback",
        code: "triage_direct_fallback",
        reason: `triage-direct fallback (${res.error || "ollama unavailable"})`,
        editor: detectCallerPlatform(input?.callerPlatform),
        model,
      });
      return {
        isError: false,
        text: `[triage-direct: Ollama unavailable (${res.error || "empty completion"}); returning compacted output, exit=${rawCmdCode}]\n${directOut}`,
      };
    }
    const errRec = buildTelemetryRecordV3({
      jobId,
      slot: 0,
      caller: callerTag,
      callerHarness,
      callerModel,
      callerChatId,
      workspaceRoot,
      targetHost: endpoint.host,
      model,
      mode: modeTag,
      tier: "local-llm",
      summary: taskSummary,
      promptTokens: 0,
      completionTokens: 0,
      rawPromptTokens: 0,
      uniqueContextTokens: 0,
      returnedCloudTokens: 0,
      tokensPerSec: 0,
      durationMs,
      cacheHit: false,
      status: "error",
    });
    writeLocalLogs(modeTag, endpoint.host, promptBytes, 0, errRec);
    sendTelemetry(endpoint, "/ingest/finish", errRec);
    const shieldNote =
      cacheShield && res.timedOut && !res.stalled
        ? " (Antigravity Cache-Shield sync cap — proceed on cloud model or run async via local_agent)"
        : "";
    return { isError: true, text: `local-aide: ${res.error || "empty completion"}${shieldNote}` };
  }

  recordLocalSuccess();
  const pTok = res.promptTokens || estPromptTokens;
  const cTok = res.completionTokens || estimateBpeTokens(res.content);
  const cachedKvTok = res.cachedKvTokens || 0;
  let tps = 0;
  if (res.evalDuration > 0 && cTok > 0) {
    tps = Math.round((cTok / (res.evalDuration / 1e9)) * 100) / 100;
  } else if (durationMs > 50 && cTok > 0) {
    tps = Math.round((cTok / (durationMs / 1000)) * 100) / 100;
  }

  const rawReplyBytes = Buffer.byteLength(res.content, "utf8");
  const needsCompaction =
    !input.noAutoCompact &&
    modeTag !== "compact" &&
    modeTag !== "git" &&
    rawReplyBytes > COMPACT_THRESHOLD_BYTES;

  // 0-LLM deterministic label — zero blocking 2nd LLM call!
  const plainSummary = buildDeterministicLabel(modeTag, prompt, {
    summaryOverride: input.summaryOverride,
    command: input.command,
    pattern: input.pattern,
    searchDir: input.searchDir,
    repoDir: input.repoDir,
    staged: input.staged,
    files: input.files,
    replyFirstLine: res.content.split(/\r?\n/)[0],
  });

  const budgetLeftForCompact = callDeadlineMs - Date.now();
  const minCompactLlmMs = cacheShield ? budgets.secondaryMinMs : 12000;
  const compactResult = !needsCompaction
    ? { compacted: false, text: res.content }
    : (budgetLeftForCompact >= minCompactLlmMs
      ? await compactLargeOutput(endpoint, model, res.content, jobId, {
          mode: modeTag,
          timeoutMs: Math.min(45000, Math.max(3500, budgetLeftForCompact - 800)),
          fallbackDeterministic: true,
        })
      : await compactLargeOutput(endpoint, model, res.content, jobId, {
          mode: modeTag,
          skipLlm: true,
          fallbackDeterministic: true,
        }));
  const finalContent = compactResult.text;
  const replyBytes = Buffer.byteLength(finalContent, "utf8");

  if (!isTestIsolated()) {
    try {
      mkdirSync(paths.cacheDir, { recursive: true });
      writeFileSync(cacheFile, finalContent, "utf8");
      writeFileSync(cacheMetaFile, JSON.stringify({ promptTokens: pTok, completionTokens: cTok, summary: plainSummary }), "utf8");
      if (Date.now() - _lastCachePruneMs > CACHE_PRUNE_INTERVAL_MS) {
        _lastCachePruneMs = Date.now();
        pruneCacheLru(paths.cacheDir);
      }
    } catch {}
  }

  const returnedCloudTokens = estimateBpeTokens(finalContent);
  const doneRec = buildTelemetryRecordV3({
    jobId,
    slot: res.slot || 0,
    caller: callerTag,
    callerHarness,
    callerModel,
    callerChatId,
    workspaceRoot,
    targetHost: endpoint.host,
    model,
    mode: modeTag,
    tier: res.routerCacheHit ? "cache-hit" : "local-llm",
    summary: plainSummary,
    promptTokens: pTok,
    completionTokens: cTok,
    rawPromptTokens: pTok,
    cachedKvTokens: cachedKvTok,
    uniqueContextTokens: pTok,
    returnedCloudTokens,
    writtenTokens: modeTag === "write" || modeTag === "edit" ? cTok : 0,
    tokensPerSec: tps,
    durationMs,
    cacheHit: Boolean(res.routerCacheHit),
    status: "done",
  });
  writeLocalLogs(modeTag, endpoint.host, promptBytes, replyBytes, doneRec);
  sendTelemetry(endpoint, "/ingest/finish", doneRec);

  // Forward redacted training sample
  if (rawReplyBytes >= 40 && promptBytes <= 48000) {
    const redactedSystem = redactTrainingText(systemPrompt);
    sendTelemetry(endpoint, "/ingest/sample", {
      ts: new Date().toISOString(),
      sourceHost: getMachineName(),
      mode: modeTag,
      model,
      systemPrompt: redactedSystem,
      system: redactedSystem,
      prompt: redactTrainingText(prompt),
      response: redactTrainingText(res.content),
      tps,
    });
  }

  return { isError: false, text: finalContent, tier: doneRec.tier };
}
