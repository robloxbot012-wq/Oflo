import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import {
  fetchRouterStatus,
  getModelName,
  isPidAlive,
  isTestIsolated,
  resolveMonitorEndpoint,
  resolveStateDir,
  writeFileAtomic,
} from "./runtime-config.mjs";
import { checkCircuitBreakerWithProbe } from "./circuit-breaker.mjs";

function getTrainingRootDir() {
  return process.env.LOCAL_AIDE_TRAINING_DIR || "A:\\qwen4-lora";
}

function getLocalTrainingStatusPath() {
  return join(getTrainingRootDir(), "state", "training-status.json");
}

function getLocalRunLockPath() {
  return join(getTrainingRootDir(), "state", "run-lock.json");
}

function getLocalPauseForQueryPath() {
  return join(getTrainingRootDir(), "state", "pause-for-query.json");
}

function readJsonSafe(filePath) {
  try {
    if (!existsSync(filePath)) return null;
    const raw = readFileSync(filePath, "utf8").replace(/^\uFEFF/, "");
    return JSON.parse(raw);
  } catch {
    return null;
  }
}

/**
 * Sync active-model.json from ServerPC status without destructively wiping state/cache/.
 * Cache entries are already versioned by activeModelGeneration (version@digest) in getPromptHash().
 */
export function syncActiveModelFromStatus(ts) {
  if (isTestIsolated()) return;
  try {
    const stateDir = resolveStateDir();
    const activeModelPath = join(stateDir, "active-model.json");
    const digest = String(ts?.activeModelDigest || "").trim();
    const version = String(ts?.activeVersion || "base").trim() || "base";
    if (!digest) return;
    let curDigest = "";
    const cur = readJsonSafe(activeModelPath);
    if (cur) curDigest = String(cur?.digest || "").trim();
    if (curDigest !== digest) {
      writeFileAtomic(
        activeModelPath,
        JSON.stringify({ model: getModelName(), version, digest, syncedUtc: new Date().toISOString() }, null, 2) + "\n"
      );
    }
  } catch {}
}

/**
 * Static clock-based quiet hours are retired — lockouts are driven strictly by OS-verified
 * live training PID locally and GET /router/status remotely.
 * Retained as a false-returning no-op shim solely for backward ESM import compatibility (doctor.mjs).
 */
export function inQuietHours() {
  return false;
}

export async function getTrainingStatus() {
  if (process.env.LOCAL_AIDE_FORCE_TRAINING === "1") {
    return { active: true, state: "running", stage: "forced_test", pidAlive: true };
  }
  if (process.env.LOCAL_AIDE_IGNORE_TRAINING === "1") {
    return { active: false, state: "idle", stage: "", pidAlive: false };
  }

  // Fast local path on ServerPC: OS-verified live PID on run-lock.json & training-status.json
  const statusPath = getLocalTrainingStatusPath();
  const runLockPath = getLocalRunLockPath();
  const pausePath = getLocalPauseForQueryPath();
  const hasLocalTrainingState = existsSync(statusPath) || existsSync(runLockPath);

  if (hasLocalTrainingState) {
    const ts = readJsonSafe(statusPath);
    if (ts) syncActiveModelFromStatus(ts);

    // If explicitly paused for interactive query (Pluto/client handshake) and trainer PID is not alive, stay unlocked
    const pauseFlag = existsSync(pausePath);
    const state = String(ts?.state || "idle").trim().toLowerCase();
    const stage = String(ts?.stage || "").trim();
    const statusPid = Number(ts?.pid || 0);
    const statusPidAlive = statusPid > 0 && isPidAlive(statusPid);

    const runLock = readJsonSafe(runLockPath);
    const lockPid = Number(runLock?.pid || 0);
    const lockPidAlive = lockPid > 0 && isPidAlive(lockPid);

    if (state === "paused_for_query" && !statusPidAlive && !lockPidAlive) {
      return { active: false, state: "paused_for_query", stage: "", pidAlive: false };
    }
    if (pauseFlag && !statusPidAlive && !lockPidAlive) {
      return { active: false, state: "paused_for_query", stage: "", pidAlive: false };
    }
    if (lockPidAlive) {
      return {
        active: true,
        state: state === "evaluating" ? "evaluating" : "running",
        stage: stage || String(runLock?.stage || "training"),
        pid: lockPid,
        pidAlive: true,
      };
    }
    if ((state === "running" || state === "evaluating") && statusPidAlive) {
      return { active: true, state, stage, pid: statusPid, pidAlive: true };
    }
    return { active: false, state: state === "running" || state === "evaluating" ? "idle" : state, stage: "", pidAlive: false };
  }

  // Remote / LAN / Tailscale path: prefer live GET /router/status (1.5s cached)
  const routerStatus = await fetchRouterStatus({ timeoutMs: 400 });
  if (routerStatus) {
    if (routerStatus.locked) {
      return {
        active: true,
        state: "running",
        stage: routerStatus.lockReason || "lora_training",
        pid: routerStatus.trainingPid || 0,
        pidAlive: Boolean(routerStatus.trainingPidAlive),
      };
    }
    return { active: false, state: "idle", stage: "", pidAlive: false };
  }

  // Fallback: LocalAideMonitor /stats when router /router/status is unavailable
  const mon = await resolveMonitorEndpoint();
  const snap = mon?.snapshot;
  if (snap && (snap.trainingStatus || typeof snap.activeLocked === "boolean" || typeof snap.pausedForQuery === "boolean")) {
    const ts = snap.trainingStatus || {};
    if (snap.trainingStatus) syncActiveModelFromStatus(ts);
    const state = String(ts.state || "idle").trim().toLowerCase();
    const stage = String(ts.stage || "").trim();
    const pausedForQuery = snap.pausedForQuery === true || ts.pausedForQuery === true || state === "paused_for_query";
    const pidAliveVal = typeof snap.pidAlive === "boolean" ? snap.pidAlive : (typeof ts.pidAlive === "boolean" ? ts.pidAlive : undefined);
    const activeLockedVal = typeof snap.activeLocked === "boolean" ? snap.activeLocked : (typeof ts.activeLocked === "boolean" ? ts.activeLocked : undefined);

    if (pausedForQuery && pidAliveVal !== true) {
      return { active: false, state: "paused_for_query", stage: "", pidAlive: false };
    }
    if (typeof activeLockedVal === "boolean") {
      return {
        active: activeLockedVal,
        state: activeLockedVal ? (state || "running") : "idle",
        stage: activeLockedVal ? stage : "",
        pidAlive: Boolean(pidAliveVal),
      };
    }
    const active = (state === "running" || state === "evaluating" || state === "training") && pidAliveVal !== false;
    return { active, state: active ? state : "idle", stage: active ? stage : "", pidAlive: Boolean(pidAliveVal) };
  }

  return { active: false, state: "idle", stage: "", pidAlive: false };
}

export async function getLocalAiDisabledReason() {
  const ts = await getTrainingStatus();
  if (ts.active) {
    const detail = ts.stage ? `${ts.state}: ${ts.stage}` : ts.state;
    return `LoRA training is currently active on ServerPC (${detail})`;
  }
  return null;
}

export async function getGuardBypassReason() {
  const disabled = await getLocalAiDisabledReason();
  if (disabled) return disabled;
  return checkCircuitBreakerWithProbe();
}
