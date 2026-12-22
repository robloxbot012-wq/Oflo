import { existsSync, readFileSync, unlinkSync } from "node:fs";
import { join } from "node:path";
import {
  httpRequestJson,
  isTestIsolated,
  resolveOllamaEndpoint,
  resolveStateDir,
  writeFileAtomic,
} from "./runtime-config.mjs";
import { recordLocalAideFailureToJStack } from "./failure-bus.mjs";

const FAILURE_WINDOW_MS = 3 * 60 * 1000;
const DEFAULT_COOLDOWN_MS = 120 * 1000;
export const DEFAULT_HALF_OPEN_PROBE_MS = 30 * 1000;

function circuitFilePath() {
  return process.env.LOCAL_AIDE_CIRCUIT_FILE || join(resolveStateDir(), "circuit-breaker.json");
}

function cooldownMsDefault() {
  const envVal = Number(process.env.LOCAL_AIDE_CIRCUIT_COOLDOWN_MS || 0);
  return Number.isFinite(envVal) && envVal >= 1000 ? envVal : DEFAULT_COOLDOWN_MS;
}

function halfOpenProbeIntervalMs() {
  const envVal = Number(process.env.LOCAL_AIDE_CIRCUIT_HALF_OPEN_MS || 0);
  return Number.isFinite(envVal) && envVal >= 50 ? envVal : DEFAULT_HALF_OPEN_PROBE_MS;
}

export function readCircuitState() {
  const p = circuitFilePath();
  try {
    if (!existsSync(p)) {
      return { consecutiveFailures: 0, openUntilMs: 0, lastFailureMs: 0, lastProbeMs: 0, lastError: "" };
    }
    const parsed = JSON.parse(readFileSync(p, "utf8").replace(/^\uFEFF/, ""));
    return {
      consecutiveFailures: Number(parsed?.consecutiveFailures || 0),
      openUntilMs: Number(parsed?.openUntilMs || 0),
      lastFailureMs: Number(parsed?.lastFailureMs || 0),
      lastProbeMs: Number(parsed?.lastProbeMs || 0),
      lastError: String(parsed?.lastError || ""),
    };
  } catch {
    return { consecutiveFailures: 0, openUntilMs: 0, lastFailureMs: 0, lastProbeMs: 0, lastError: "" };
  }
}

function writeCircuitState(st) {
  try {
    const p = circuitFilePath();
    writeFileAtomic(p, JSON.stringify({ ...st, updatedUtc: new Date().toISOString() }, null, 2) + "\n");
  } catch {}
}

function formatOpenReason(st, remMs) {
  const remSec = Math.max(1, Math.ceil(remMs / 1000));
  const detail = st.lastError ? `: ${st.lastError.slice(0, 80)}` : "";
  return `circuit-breaker open (${remSec}s remaining${detail})`;
}

export function getCircuitBreakerReason() {
  if (process.env.LOCAL_AIDE_IGNORE_CIRCUIT === "1") return null;
  if (process.env.LOCAL_AIDE_FORCE_CIRCUIT === "1") return "circuit-breaker open (forced test)";
  const st = readCircuitState();
  const remMs = st.openUntilMs - Date.now();
  if (remMs > 0) {
    return formatOpenReason(st, remMs);
  }
  return null;
}

// Test runs (LOCAL_AIDE_TEST=1) must never touch the production breaker file;
// tests that exercise the breaker set LOCAL_AIDE_CIRCUIT_FILE to a temp path.
function isIsolatedTestRun() {
  return isTestIsolated(process.env.LOCAL_AIDE_CIRCUIT_FILE);
}

export function recordLocalSuccess() {
  if (isIsolatedTestRun()) return;
  const st = readCircuitState();
  if (st.consecutiveFailures > 0 || st.openUntilMs > 0 || st.lastProbeMs > 0) {
    writeCircuitState({ consecutiveFailures: 0, openUntilMs: 0, lastFailureMs: 0, lastProbeMs: 0, lastError: "" });
  }
}

export function recordLocalFailure(reason = "timeout", { immediateOpen = false, cooldownMs = 0 } = {}) {
  if (isIsolatedTestRun()) return readCircuitState();
  const now = Date.now();
  const prev = readCircuitState();
  const withinWindow = prev.lastFailureMs > 0 && now - prev.lastFailureMs <= FAILURE_WINDOW_MS;
  const failures = withinWindow ? prev.consecutiveFailures + 1 : 1;
  const shouldOpen = immediateOpen || failures >= 2;
  const cd = cooldownMs > 0 ? cooldownMs : cooldownMsDefault();
  const next = {
    consecutiveFailures: failures,
    openUntilMs: shouldOpen ? now + cd : prev.openUntilMs,
    lastFailureMs: now,
    lastProbeMs: prev.lastProbeMs || 0,
    lastError: String(reason || "local failure").replace(/\s+/g, " ").trim().slice(0, 140),
  };
  writeCircuitState(next);
  recordLocalAideFailureToJStack({
    source: "local-aide",
    category: shouldOpen ? "lockout" : "fallback",
    code: shouldOpen ? "circuit_breaker_open" : "local_aide_failure",
    reason: next.lastError,
  });
  return next;
}

async function defaultRouterHealthProbe() {
  const ep = await resolveOllamaEndpoint({ bypassCache: true });
  if (!ep?.ollamaBaseUrl) return false;
  const health = await httpRequestJson(`${ep.ollamaBaseUrl}/router/health`, {
    headers: ep.headers || {},
    timeoutMs: 800,
  });
  if (health.ok && health.json && typeof health.json === "object") {
    return health.json.ok !== false && health.json.locked !== true;
  }
  return false;
}

/**
 * Half-open circuit breaker check: while open, probes GET /router/health every 30s
 * and closes the breaker immediately as soon as ServerPC recovers.
 */
export async function checkCircuitBreakerWithProbe({ probeFn = null } = {}) {
  if (process.env.LOCAL_AIDE_IGNORE_CIRCUIT === "1") return null;
  if (process.env.LOCAL_AIDE_FORCE_CIRCUIT === "1") return "circuit-breaker open (forced test)";

  const st = readCircuitState();
  const now = Date.now();
  const remMs = st.openUntilMs - now;
  if (remMs <= 0) return null;

  const intervalMs = halfOpenProbeIntervalMs();
  const lastCheckMs = Math.max(st.lastFailureMs || 0, st.lastProbeMs || 0);
  if (now - lastCheckMs >= intervalMs) {
    if (!isIsolatedTestRun()) {
      writeCircuitState({ ...st, lastProbeMs: now });
    }
    try {
      const healthy = await (probeFn ? probeFn() : defaultRouterHealthProbe());
      if (healthy) {
        recordLocalSuccess();
        return null;
      }
    } catch {}
  }

  return formatOpenReason(st, remMs);
}

export function resetCircuitBreaker() {
  try {
    const p = circuitFilePath();
    if (existsSync(p)) unlinkSync(p);
  } catch {}
}
