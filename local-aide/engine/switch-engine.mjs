#!/usr/bin/env node
/**
 * [DEPRECATED LEGACY SHIM]
 * Primary runtime: compiled Rust binaries `oflo-mcp.exe switch-engine` and `jstack-router.exe`
 * (zero Node.js dependency). Oflo Monitor / LanStatsServer invoke Rust directly.
 * Retained strictly for legacy CLI script compatibility.
 *
 * switch-engine.mjs — Atomic 1-command switch & instant rollback.
 * Modes:
 *   --engine oflo-engine   : (Default) Stop Ollama, launch oflo-engine.exe (:11436) + jstack-router.exe (:11434)
 *   --engine canary        : Stop Ollama, launch bundled engine on :11438 (mode="canary")
 *   --engine llama-server  : Legacy alias for native engine launch (:11436) + jstack-router.exe (:11434)
 *   --engine ollama        : Instant rollback — stop router + engine, restore ollama.exe serve (:11434)
 *   --ensure               : Idempotently reconcile running processes to match engine-config.json mode
 *   --drain-for-lora       : Stop engine cleanly so training gets 100% free VRAM
 */
import http from "node:http";
import net from "node:net";
import { randomBytes } from "node:crypto";
import {
  closeSync,
  copyFileSync,
  existsSync,
  fsyncSync,
  linkSync,
  mkdirSync,
  openSync,
  readdirSync,
  readFileSync,
  readSync,
  renameSync,
  rmSync,
  statSync,
  symlinkSync,
  unlinkSync,
  writeSync,
} from "node:fs";
import { execFileSync, spawn } from "node:child_process";
import { constants as osConstants, homedir, setPriority } from "node:os";
import { basename, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const CONFIG_PATH = join(__dirname, "engine-config.json");
const SHARDS_MANIFEST_PATH = join(__dirname, "active-shards.manifest.json");
const ROUTER_SCRIPT = join(__dirname, "llama-router.mjs");
const LOG_DIR = join(dirname(__dirname), "state");

export class SwitchEngineError extends Error {
  constructor(errorCode, message, details = {}) {
    super(message);
    this.name = "SwitchEngineError";
    this.errorCode = errorCode || "SWITCH_ENGINE_ERROR";
    this.details = details || {};
  }

  toStructuredJson() {
    return {
      ok: false,
      errorCode: this.errorCode,
      message: this.message,
      details: this.details,
    };
  }
}

export function resolveEngineBinary(cfg, baseDir = __dirname) {
  if (cfg?.engineExe && existsSync(cfg.engineExe)) {
    return cfg.engineExe;
  }
  const primaryNames = process.platform === "win32"
    ? ["oflo-engine.exe", "llama-server.exe"]
    : ["oflo-engine", "llama-server"];
  const dirs = [
    baseDir,
    join(dirname(baseDir), "bin"),
    join(dirname(dirname(baseDir)), "rust", "bin"),
  ];
  for (const name of primaryNames) {
    for (const d of dirs) {
      const candidate = join(d, name);
      if (existsSync(candidate)) return candidate;
    }
  }
  return null;
}

export function checkPortAvailable(port, host = "127.0.0.1") {
  return new Promise((resolve) => {
    const bindHost = host === "0.0.0.0" ? "127.0.0.1" : (host || "127.0.0.1");
    const tester = net.createServer();
    tester.unref();
    tester.once("error", (err) => {
      resolve({ available: false, code: err?.code || "EADDRINUSE", message: err?.message || "port in use" });
    });
    tester.once("listening", () => {
      tester.close(() => resolve({ available: true, code: null, message: null }));
    });
    try {
      tester.listen(Number(port), bindHost);
    } catch (err) {
      resolve({ available: false, code: err?.code || "EADDRINUSE", message: err?.message || "port in use" });
    }
  });
}

function resolveRustRouterBin() {
  const binName = process.platform === "win32" ? "jstack-router.exe" : "jstack-router";
  const candidates = [
    process.env.JSTACK_ROUTER_BIN || "",
    join(__dirname, binName),
    join(dirname(__dirname), "bin", binName),
    join(dirname(dirname(__dirname)), "rust", "bin", binName),
  ].filter(Boolean);
  for (const p of candidates) {
    if (existsSync(p)) return p;
  }
  return null;
}

const args = process.argv.slice(2);
function getArg(flag, fallback = "") {
  const i = args.indexOf(flag);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : fallback;
}
const hasFlag = (f) => args.includes(f);

const RETRYABLE_FS_CODES = new Set(["EPERM", "EBUSY", "EACCES"]);
const LINK_FALLBACK_CODES = new Set(["EXDEV", "EPERM", "ENOTSUP", "EACCES"]);
const _syncSleepBuf = new Int32Array(new SharedArrayBuffer(4));
let _quarantineSeq = 0;

function sleepSync(ms) {
  const clamped = Math.max(0, Number(ms) || 0);
  if (clamped <= 0) return;
  try {
    Atomics.wait(_syncSleepBuf, 0, 0, clamped);
  } catch {
    const until = Date.now() + clamped;
    while (Date.now() < until) { /* bounded fallback */ }
  }
}

function renameSyncWithRetry(src, dest, maxAttempts = 6) {
  let delayMs = 25;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      renameSync(src, dest);
      return;
    } catch (err) {
      if (!RETRYABLE_FS_CODES.has(err?.code) || attempt === maxAttempts) {
        throw err;
      }
      sleepSync(delayMs);
      delayMs = Math.min(delayMs * 2, 400);
    }
  }
}

function rmDirWithRetry(dirPath, maxAttempts = 5) {
  let delayMs = 40;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      rmSync(dirPath, { recursive: true, force: true });
      return;
    } catch (err) {
      if (!RETRYABLE_FS_CODES.has(err?.code) || attempt === maxAttempts) {
        throw err;
      }
      sleepSync(delayMs);
      delayMs = Math.min(delayMs * 2, 400);
    }
  }
}

function writeFileDurableTemp(tmpPath, buf) {
  const fd = openSync(tmpPath, "wx");
  try {
    let offset = 0;
    while (offset < buf.length) {
      offset += writeSync(fd, buf, offset, buf.length - offset);
    }
    fsyncSync(fd);
  } finally {
    closeSync(fd);
  }
}

function tryParseJsonFile(filePath, { requireObject = false } = {}) {
  const raw = readFileSync(filePath, "utf8").replace(/^\uFEFF/, "");
  const parsed = JSON.parse(raw);
  if (requireObject && (!parsed || typeof parsed !== "object" || Array.isArray(parsed))) {
    throw new Error(`Expected JSON object in ${filePath}`);
  }
  return parsed;
}

function quarantineCorruptFile(p, maxQuarantined = 3) {
  if (!p || !existsSync(p)) return null;
  const dir = dirname(p);
  const base = basename(p);
  const seq = String(++_quarantineSeq).padStart(4, "0");
  const qPath = join(dir, `${base}.corrupt-${Date.now()}-${seq}-${randomBytes(2).toString("hex")}`);
  try {
    renameSyncWithRetry(p, qPath);
  } catch {
    try {
      copyFileSync(p, qPath);
      try { unlinkSync(p); } catch {}
    } catch {
      return null;
    }
  }
  try {
    const prefix = `${base}.corrupt-`;
    const entries = readdirSync(dir)
      .filter((name) => name.startsWith(prefix))
      .map((name) => {
        const full = join(dir, name);
        let mtimeMs = 0;
        try { mtimeMs = statSync(full).mtimeMs; } catch {}
        return { name, full, mtimeMs };
      })
      .sort((a, b) => (b.mtimeMs - a.mtimeMs) || b.name.localeCompare(a.name));
    for (const stale of entries.slice(maxQuarantined)) {
      try { unlinkSync(stale.full); } catch {}
    }
  } catch {}
  return qPath;
}

export function writeJsonAtomic(p, obj, { skipBak = false } = {}) {
  mkdirSync(dirname(p), { recursive: true });
  const payload = Buffer.from(JSON.stringify(obj, null, 2) + "\n", "utf8");
  const tmp = `${p}.tmp-${process.pid}-${randomBytes(6).toString("hex")}`;
  try {
    writeFileDurableTemp(tmp, payload);
    if (!skipBak && existsSync(p)) {
      try {
        tryParseJsonFile(p);
        const bakTmp = `${p}.bak.tmp-${process.pid}-${randomBytes(4).toString("hex")}`;
        try {
          copyFileSync(p, bakTmp);
          renameSyncWithRetry(bakTmp, `${p}.bak`);
        } finally {
          if (existsSync(bakTmp)) {
            try { unlinkSync(bakTmp); } catch {}
          }
        }
      } catch {
        // Existing target is corrupt or unreadable; preserve any prior valid .bak
      }
    }
    renameSyncWithRetry(tmp, p);
  } finally {
    if (existsSync(tmp)) {
      try { unlinkSync(tmp); } catch {}
    }
  }
}

export function readConfig(configPath = CONFIG_PATH) {
  let primaryErr = null;
  if (existsSync(configPath)) {
    try {
      return tryParseJsonFile(configPath, { requireObject: true });
    } catch (err) {
      primaryErr = err;
      quarantineCorruptFile(configPath, 3);
    }
  }
  const bakPath = `${configPath}.bak`;
  if (existsSync(bakPath)) {
    try {
      const recovered = tryParseJsonFile(bakPath, { requireObject: true });
      try { writeJsonAtomic(configPath, recovered, { skipBak: true }); } catch {}
      return recovered;
    } catch (bakErr) {
      throw new Error(
        `Failed to parse config '${configPath}' (${primaryErr?.message || "missing"}) and backup '${bakPath}' (${bakErr?.message || bakErr})`
      );
    }
  }
  if (primaryErr) throw primaryErr;
  throw new Error(`Config file not found: ${configPath}`);
}

function saveConfigIfModeChanged(cfg, prevMode, configPath = CONFIG_PATH) {
  if (cfg.mode !== prevMode) {
    writeJsonAtomic(configPath, cfg);
  }
}

export function readJsonSafe(p) {
  if (!p) return null;
  if (existsSync(p)) {
    try {
      return tryParseJsonFile(p);
    } catch {
      quarantineCorruptFile(p, 3);
    }
  }
  const bakPath = `${p}.bak`;
  if (existsSync(bakPath)) {
    try {
      const recovered = tryParseJsonFile(bakPath);
      try { writeJsonAtomic(p, recovered, { skipBak: true }); } catch {}
      return recovered;
    } catch {
      return null;
    }
  }
  return null;
}

function readActiveDigestAndVersion(cfg) {
  const userHome = process.env.USERPROFILE || homedir();
  for (const p of [cfg.activeModelFile, join(userHome, "local-aide", "state", "active-model.json")]) {
    const j = readJsonSafe(p);
    const digest = String(j?.digest || "").replace(/^sha256:/, "").trim();
    if (digest) return { digest, version: String(j?.version || "active"), model: String(j?.model || cfg.modelTag || "qwen4-35b-a3b:iq4xs") };
  }
  return { digest: "", version: "unknown", model: String(cfg.modelTag || "qwen4-35b-a3b:iq4xs") };
}

function restorePrevShardsIfMissing(baseDir = __dirname, forceSwap = false) {
  const cur = join(baseDir, "active-shards");
  const prev = join(baseDir, "active-shards.prev");
  if (!existsSync(prev)) return false;
  if (!existsSync(cur)) {
    renameSyncWithRetry(prev, cur);
    return true;
  }
  if (forceSwap) {
    rmDirWithRetry(cur);
    renameSyncWithRetry(prev, cur);
    const manifestPath = join(baseDir, "active-shards.manifest.json");
    const manifestBak = `${manifestPath}.bak`;
    if (existsSync(manifestBak)) {
      try {
        const prevManifest = tryParseJsonFile(manifestBak, { requireObject: true });
        writeJsonAtomic(manifestPath, prevManifest, { skipBak: true });
      } catch {}
    }
    return true;
  }
  return false;
}

function stageShardFile(srcBlob, destPath) {
  try {
    linkSync(srcBlob, destPath);
    return "hardlink";
  } catch (linkErr) {
    if (!LINK_FALLBACK_CODES.has(linkErr?.code)) {
      throw linkErr;
    }
    try {
      symlinkSync(srcBlob, destPath, "file");
      return "symlink";
    } catch {
      copyFileSync(srcBlob, destPath);
      return "copy";
    }
  }
}

export function stageShardsFromManifest(blobsDir, modelLayers, baseDir = __dirname, meta = {}) {
  restorePrevShardsIfMissing(baseDir);
  const tmpDir = join(baseDir, `active-shards.tmp-${process.pid}-${randomBytes(4).toString("hex")}`);
  const curDir = join(baseDir, "active-shards");
  const prevDir = join(baseDir, "active-shards.prev");
  rmDirWithRetry(tmpDir);
  mkdirSync(tmpDir, { recursive: true });
  const totalPad = String(modelLayers.length).padStart(5, "0");
  const staged = [];
  let totalBytes = 0;
  try {
    for (let i = 0; i < modelLayers.length; i++) {
      const layer = modelLayers[i];
      const srcBlob = join(blobsDir, String(layer.digest).replace(":", "-"));
      if (!existsSync(srcBlob)) throw new Error(`Missing GGUF shard blob: ${srcBlob}`);
      const st = statSync(srcBlob);
      if (Number(layer.size || 0) > 0 && st.size !== Number(layer.size)) throw new Error(`Shard size mismatch for ${srcBlob}`);
      const name = `model-${String(i + 1).padStart(5, "0")}-of-${totalPad}.gguf`;
      stageShardFile(srcBlob, join(tmpDir, name));
      totalBytes += st.size;
      staged.push({ name, size: st.size, digest: layer.digest });
    }
    rmDirWithRetry(prevDir);
    if (existsSync(curDir)) renameSyncWithRetry(curDir, prevDir);
    try {
      renameSyncWithRetry(tmpDir, curDir);
    } catch (err) {
      if (existsSync(prevDir) && !existsSync(curDir)) {
        try { renameSyncWithRetry(prevDir, curDir); } catch {}
      }
      throw err;
    }
    if (!meta?.keepPrev) {
      rmDirWithRetry(prevDir);
    }
    const firstShard = join(curDir, staged[0].name);
    writeJsonAtomic(join(baseDir, "active-shards.manifest.json"), {
      model: meta.model || "", version: meta.version || "", digest: meta.digest || "",
      modelPath: firstShard, shardCount: staged.length, totalBytes, shards: staged,
      updatedUtc: new Date().toISOString(),
    });
    return firstShard;
  } catch (err) {
    try { rmDirWithRetry(tmpDir); } catch {}
    throw err;
  }
}

function resolveOllamaManifestFile(modelsDir, modelTag) {
  const raw = String(modelTag || "").trim();
  if (!raw) return null;
  const [namePart, tagPartRaw] = raw.includes(":") ? raw.split(/:(?=[^:]+$)/) : [raw, "latest"];
  const tagPart = tagPartRaw || "latest";
  const segs = namePart.split("/").filter(Boolean);
  const candidates = [];
  if (segs.length === 1) {
    candidates.push(join(modelsDir, "manifests", "registry.ollama.ai", "library", segs[0], tagPart));
  } else if (segs.length === 2) {
    candidates.push(join(modelsDir, "manifests", "registry.ollama.ai", segs[0], segs[1], tagPart));
  } else if (segs.length >= 3) {
    candidates.push(join(modelsDir, "manifests", ...segs, tagPart));
  }
  return candidates.find((p) => existsSync(p)) || null;
}

function readFileHeadAscii(filePath, numBytes = 4) {
  const fd = openSync(filePath, "r");
  try {
    const buf = Buffer.alloc(numBytes);
    const n = readSync(fd, buf, 0, numBytes, 0);
    return buf.subarray(0, n).toString("ascii");
  } finally {
    closeSync(fd);
  }
}

export function resolveModelBlobPath(cfg, allowFallback = hasFlag("--allow-fallback"), baseDir = __dirname, opts = {}) {
  restorePrevShardsIfMissing(baseDir);
  const keepPrev = Boolean(opts?.keepPrev);
  const home = homedir();
  const modelsDir = cfg.ollamaModelsDir || process.env.OLLAMA_MODELS || join(home, ".ollama", "models");
  const blobsDir = cfg.ollamaBlobsDir || join(modelsDir, "blobs");
  const baseMeta = {
    model: cfg.modelTag || "qwen4-35b-a3b:iq4xs",
    family: cfg.modelFamily || "",
    paramSize: cfg.modelParamSize || "",
    quant: cfg.modelQuant || "",
    version: "active",
    digest: String(cfg.modelDigest || "").replace(/^sha256:/, "").trim(),
  };

  // 1. Explicit shard paths projected by OfloConfigStore
  if (Array.isArray(cfg.modelShardPaths) && cfg.modelShardPaths.length > 0 && cfg.modelShardPaths.every((p) => p && existsSync(p))) {
    if (cfg.modelShardPaths.length === 1) {
      const p0 = cfg.modelShardPaths[0];
      const st = statSync(p0);
      writeJsonAtomic(join(baseDir, "active-shards.manifest.json"), {
        ...baseMeta,
        modelPath: p0,
        shardCount: 1,
        totalBytes: st.size,
        shards: [{ name: p0.split(/[\\/]/).pop(), size: st.size, digest: baseMeta.digest ? `sha256:${baseMeta.digest}` : "" }],
        updatedUtc: new Date().toISOString(),
      });
      return p0;
    }
    const layers = cfg.modelShardPaths.map((p) => {
      const bn = p.split(/[\\/]/).pop() || "";
      return { digest: bn.replace(/^sha256-/, "sha256:"), size: statSync(p).size };
    });
    return stageShardsFromManifest(blobsDir, layers, baseDir, { ...baseMeta, keepPrev });
  }

  // 2. Direct Ollama disk manifest resolution by cfg.modelTag (works for ANY installed Ollama model!)
  if (cfg.modelTag) {
    const manifestFile = resolveOllamaManifestFile(modelsDir, cfg.modelTag);
    if (manifestFile) {
      try {
        const manifest = JSON.parse(readFileSync(manifestFile, "utf8"));
        const modelLayers = (manifest.layers || []).filter((l) => l.mediaType === "application/vnd.ollama.image.model" && l.digest);
        const digest = String(manifest?.config?.digest || modelLayers[0]?.digest || "").replace(/^sha256:/, "").trim();
        const meta = { ...baseMeta, digest };
        if (modelLayers.length === 1) {
          const singlePath = join(blobsDir, String(modelLayers[0].digest).replace(":", "-"));
          if (existsSync(singlePath)) {
            const st = statSync(singlePath);
            writeJsonAtomic(join(baseDir, "active-shards.manifest.json"), {
              ...meta,
              modelPath: singlePath,
              shardCount: 1,
              totalBytes: st.size,
              shards: [{ name: `sha256-${digest}`, size: st.size, digest: modelLayers[0].digest }],
              updatedUtc: new Date().toISOString(),
            });
            return singlePath;
          }
        }
        if (modelLayers.length >= 1) return stageShardsFromManifest(blobsDir, modelLayers, baseDir, { ...meta, keepPrev });
      } catch (err) {
        console.error(`[switch-engine] manifest lookup error (${manifestFile}): ${err.message}`);
      }
    }
  }

  // 3. Legacy active-model.json digest fallback
  for (const p of [cfg.activeModelFile, join(home, "local-aide", "state", "active-model.json")]) {
    try {
      const j = readJsonSafe(p);
      const digest = String(j?.digest || "").replace(/^sha256:/, "").trim();
      if (!digest) continue;
      const manifestPath = join(blobsDir, `sha256-${digest}`);
      if (!existsSync(manifestPath)) continue;
      const head = readFileHeadAscii(manifestPath, 4);
      const meta = { ...baseMeta, model: j?.model || cfg.modelTag || "qwen4-35b-a3b:iq4xs", version: j?.version || "active", digest };
      if (head === "GGUF") {
        const st = statSync(manifestPath);
        writeJsonAtomic(join(baseDir, "active-shards.manifest.json"), { ...meta, modelPath: manifestPath, shardCount: 1, totalBytes: st.size, shards: [{ name: `sha256-${digest}`, size: st.size, digest: `sha256:${digest}` }], updatedUtc: new Date().toISOString() });
        return manifestPath;
      }
      const manifest = JSON.parse(readFileSync(manifestPath, "utf8"));
      const modelLayers = (manifest.layers || []).filter((l) => l.mediaType === "application/vnd.ollama.image.model" && l.digest);
      if (modelLayers.length >= 1) return stageShardsFromManifest(blobsDir, modelLayers, baseDir, { ...meta, keepPrev });
    } catch (err) {
      console.error(`[switch-engine] resolveModelBlobPath error (${p}): ${err.message}`);
    }
  }
  if (allowFallback && cfg.fallbackModelPath && existsSync(cfg.fallbackModelPath)) return cfg.fallbackModelPath;
  throw new Error(`Could not locate GGUF blob on disk for model '${cfg.modelTag || "default"}'`);
}

function sleep(ms) { return new Promise((r) => setTimeout(r, ms)); }

function httpOk(urlStr, timeoutMs = 2500) {
  return new Promise((resolve) => {
    const u = new URL(urlStr);
    const req = http.request(
      { hostname: u.hostname, port: u.port, path: u.pathname, method: "GET" },
      (res) => {
        res.resume();
        resolve(res.statusCode >= 200 && res.statusCode < 300);
      }
    );
    req.setTimeout(timeoutMs, () => { req.destroy(); resolve(false); });
    req.on("error", () => resolve(false));
    req.end();
  });
}

export async function waitForUrl(urlStr, maxSec = 60) {
  const deadline = Date.now() + maxSec * 1000;
  while (Date.now() < deadline) {
    if (await httpOk(urlStr)) return true;
    await sleep(500);
  }
  return false;
}

export async function waitForUrlOrProcessExit(urlStr, pid, maxSec = 60, logName = "llama-server-prod.log") {
  const deadline = Date.now() + maxSec * 1000;
  while (Date.now() < deadline) {
    if (await httpOk(urlStr)) return true;
    if (!isPidAlive(pid)) {
      const logPath = join(LOG_DIR, logName);
      let stderrTail = "";
      try {
        if (existsSync(logPath)) {
          const content = readFileSync(logPath, "utf8");
          stderrTail = content.split("\n").slice(-10).join("\n");
        }
      } catch {}
      throw new Error(`Process ${pid} exited prematurely. Last 10 lines of log:\n${stderrTail}`);
    }
    await sleep(500);
  }
  return false;
}

function stopProcessByMatch(psFilter) {
  try {
    execFileSync(
      "powershell.exe",
      ["-NoProfile", "-Command", psFilter],
      { stdio: "ignore", timeout: 15000 }
    );
  } catch {}
}

function stopOllama(modelTag = "") {
  if (modelTag) {
    try {
      execFileSync("ollama", ["stop", modelTag], { stdio: "ignore", timeout: 10000 });
    } catch {}
  }
  for (const img of ["ollama app.exe", "ollama.exe", "oflo-engine.exe", "llama-server.exe"]) {
    try { execFileSync("taskkill", ["/F", "/T", "/IM", img], { stdio: "ignore", timeout: 8000 }); } catch {}
  }
}

function stopRouterAndLlama() {
  stopProcessByMatch(
    "Get-CimInstance Win32_Process -Filter \"Name='node.exe'\" | Where-Object { $_.CommandLine -match 'llama-router\\.mjs' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }; " +
    "Get-Process -Name 'jstack-router' -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue; " +
    "Get-Process -Name 'oflo-engine' -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue; " +
    "Get-Process -Name 'llama-server' -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue"
  );
}

export function spawnDetached(exe, spawnArgs, envExtra, logName, cwdOverride = undefined) {
  mkdirSync(LOG_DIR, { recursive: true });
  const outFd = openSync(join(LOG_DIR, logName), "a");
  try {
    const child = spawn(exe, spawnArgs, {
      cwd: cwdOverride,
      detached: true,
      stdio: ["ignore", outFd, outFd],
      windowsHide: true,
      env: { ...process.env, ...envExtra },
    });
    child.unref();
    return { pid: child.pid, child };
  } finally {
    try { closeSync(outFd); } catch {}
  }
}

function resolveCudaRuntimeEnv(cfg) {
  const libDir = dirname(cfg.engineExe);
  const cuda13 = join(libDir, "cuda_v13");
  const cuda12 = join(libDir, "cuda_v12");
  const useDir = existsSync(cuda13) ? cuda13 : (existsSync(cuda12) ? cuda12 : libDir);
  const pathKey = Object.keys(process.env).find((k) => k.toLowerCase() === "path") || "PATH";
  const curPath = process.env[pathKey] || "";
  return {
    cwd: useDir,
    env: {
      [pathKey]: `${useDir};${libDir};${curPath}`,
      GGML_CUDA_ENABLE_UNIFIED_MEMORY: "0",
    },
  };
}

export function buildLlamaServerArgs(cfg, host, port, modelPathOverride = "") {
  const modelPath = modelPathOverride || resolveModelBlobPath(cfg);
  // Canonical path: consume Rust-solved Strata argv directly from engine-config.json.
  if (Array.isArray(cfg.resolvedLlamaServerArgs) && cfg.resolvedLlamaServerArgs.length > 0) {
    const out = cfg.resolvedLlamaServerArgs.map(String);
    const replaceFlag = (flag, val) => {
      const idx = out.indexOf(flag);
      if (idx >= 0 && idx + 1 < out.length) out[idx + 1] = String(val);
    };
    if (host) replaceFlag("--host", host);
    if (port) replaceFlag("--port", String(port));
    if (modelPath) replaceFlag("--model", modelPath);
    return out;
  }
  const logVerbosity = Number.isFinite(Number(cfg.logVerbosity)) ? Number(cfg.logVerbosity) : 1;
  const nGpuLayers = Number.isFinite(Number(cfg.nGpuLayers ?? cfg.gpuLayers)) ? Number(cfg.nGpuLayers ?? cfg.gpuLayers) : 999;
  const loadMode = cfg.loadMode || cfg.strataLoadMode || "none";
  const a = [
    "--host", host,
    "--port", String(port),
    "--model", modelPath,
    "--no-webui",
    "--offline",
    "--load-mode", loadMode,
    "--log-verbosity", String(logVerbosity),
    "-ngl", String(nGpuLayers),
    "-np", String(cfg.nParallel || 5),
    "-c", String(cfg.ctxTotal || 163840),
    "-b", String(cfg.batchSize || 2048),
    "-ub", String(cfg.ubatchSize || 768),
    "--flash-attn", cfg.flashAttn !== false ? "on" : "off",
    "--cache-type-k", cfg.kvType || "q8_0",
    "--cache-type-v", cfg.flashAttn !== false ? (cfg.kvType || "q8_0") : "f16",
    "--context-shift",
    "--keep", String(cfg.keepTokens ?? 512),
    "--slot-prompt-similarity", String(cfg.slotPromptSimilarity ?? 0.10),
    "--slots",
    "--metrics",
  ];
  const allCpuMoe = Boolean(cfg.allCpuMoe ?? cfg.strataAllCpuMoe);
  const nCpuMoe = Number(cfg.nCpuMoe ?? cfg.strataNCpuMoe ?? 0);
  const nCpuFfn = Number(cfg.nCpuFfn ?? cfg.strataNCpuFfn ?? 0);
  let strataOffloadActive = false;
  if (allCpuMoe) {
    a.push("-cmoe");
    strataOffloadActive = true;
  } else if (nCpuMoe > 0) {
    a.push("-ncmoe", String(nCpuMoe));
    strataOffloadActive = true;
  } else if (nCpuFfn > 0) {
    a.push("-ncffn", String(nCpuFfn));
    strataOffloadActive = true;
  }
  const perDevCache = Array.isArray(cfg.perDeviceMoeCacheMiB)
    ? cfg.perDeviceMoeCacheMiB
    : (Array.isArray(cfg.moeCachePerDeviceMiB) ? cfg.moeCachePerDeviceMiB : null);
  const moeCacheMib = Number(cfg.moeCacheMiB ?? cfg.strataMoeCacheMib ?? 0);
  if (perDevCache && perDevCache.length > 0) {
    a.push("--moe-cache-mib", perDevCache.map(v => String(Number(v))).join(","));
    strataOffloadActive = true;
  } else if (moeCacheMib > 0) {
    a.push("--moe-cache-mib", String(moeCacheMib));
    strataOffloadActive = true;
  }
  const moeShare = cfg.moeCacheCpuShare ?? cfg.strataMoeCacheCpuShare;
  if (Number.isFinite(Number(moeShare)) && Number(moeShare) > 0) {
    a.push("--moe-cache-cpu-share", String(Number(moeShare)));
  }
  if (cfg.useCudaMailbox === true || cfg.strataMailbox === true) {
    a.push("--strata-mailbox");
  }
  if (cfg.fitEnabled === false || (cfg.fitEnabled === undefined && strataOffloadActive)) {
    a.push("--fit", "off");
  }
  const lazyMode = cfg.lazyMode || cfg.strataLazyMode;
  if (
    lazyMode &&
    String(lazyMode) !== "auto" &&
    !(String(lazyMode) === "on" && !["mmap", "mmap+mlock", "auto"].includes(String(loadMode)))
  ) {
    a.push("--lazy-mode", String(lazyMode));
  }
  const rpcEndpointsList = Array.isArray(cfg.rpcEndpoints)
    ? cfg.rpcEndpoints.map((s) => String(s || "").trim()).filter(Boolean)
    : (typeof cfg.rpcEndpoints === "string"
        ? cfg.rpcEndpoints.split(",").map((s) => s.trim()).filter(Boolean)
        : []);
  const tensorOverrides = Array.isArray(cfg.tensorOverrides)
    ? cfg.tensorOverrides
    : (Array.isArray(cfg.strataTensorOverrides) ? cfg.strataTensorOverrides : null);
  if (tensorOverrides) {
    for (const rule of tensorOverrides) {
      const raw = rule ? String(rule).trim() : "";
      if (!raw) continue;
      const eqIdx = raw.lastIndexOf("=");
      if (eqIdx > 0) {
        const pat = raw.slice(0, eqIdx).trim();
        const dev = raw.slice(eqIdx + 1).trim();
        const bareRpc = /^RPC(\d+)$/.exec(dev);
        const bracketRpc = /^RPC(\d+)\[(.*)\]$/.exec(dev);
        if (bareRpc) {
          const ep = rpcEndpointsList[Number(bareRpc[1])];
          if (ep) a.push("-ot", `${pat}=RPC${bareRpc[1]}[${ep}]`);
          continue;
        }
        if (bracketRpc) {
          if (Number(bracketRpc[1]) >= rpcEndpointsList.length) continue;
        }
      }
      a.push("-ot", raw);
    }
  }
  if (cfg.contBatching !== false) a.push("-cb");
  if (cfg.kvUnified) {
    a.push("-kvu");
    const perSlot = Number(cfg.kvUnifiedPerSlot || 131072);
    if (perSlot > 0) a.push("--kv-unified-per-slot", String(perSlot));
  }
  if (Number(cfg.threads || 0) > 0) a.push("-t", String(Number(cfg.threads)));
  if (Number(cfg.threadsBatch || 0) > 0) a.push("-tb", String(Number(cfg.threadsBatch)));
  if (Number.isFinite(Number(cfg.prio))) a.push("--prio", String(Number(cfg.prio)));
  if (Number.isFinite(Number(cfg.poll))) a.push("--poll", String(Number(cfg.poll)));
  if (cfg.specType && String(cfg.specType) !== "none") {
    const specStr = String(cfg.specType);
    const wantsDraftMtp = specStr.includes("draft-mtp");
    if (!wantsDraftMtp || cfg.capabilities?.supportsDraftMtp !== false) {
      a.push("--spec-type", specStr);
      const draftMax = Number(cfg.specDraftNMax ?? cfg.specDraftMax ?? (wantsDraftMtp ? 3 : 0));
      if (draftMax > 0) a.push("--spec-draft-n-max", String(draftMax));
    }
  }
  if (Number(cfg.cacheReuse || 0) > 0) a.push("--cache-reuse", String(cfg.cacheReuse));
  const cacheRamMiB = Number.isFinite(Number(cfg.cacheRamMiB)) ? Number(cfg.cacheRamMiB) : 0;
  a.push("-cram", String(Math.max(0, cacheRamMiB)));
  if (!(cfg.cacheIdleSlots === true && cacheRamMiB > 0)) a.push("--no-cache-idle-slots");
  const loraDigestMatch = !cfg.loraBaseDigest || !cfg.modelDigest || String(cfg.loraBaseDigest).replace(/^sha256:/, "") === String(cfg.modelDigest).replace(/^sha256:/, "");
  if (cfg.loraPath && loraDigestMatch && existsSync(cfg.loraPath)) {
    const scale = Number(cfg.loraScale ?? 1.0);
    a.push("--lora-scaled", `${cfg.loraPath}:${scale}`);
  }
  return a;
}

function boostLlamaPriority(pid) {
  if (Number.isInteger(pid) && pid > 0) {
    try {
      setPriority(pid, osConstants.priority.PRIORITY_HIGH);
      return;
    } catch {}
  }
  stopProcessByMatch(
    "Get-Process -Name 'oflo-engine','llama-server' -ErrorAction SilentlyContinue | ForEach-Object { try { $_.PriorityClass = 'High' } catch {} }"
  );
}

function getFreeVramMiB() {
  try {
    const out = execFileSync(
      "nvidia-smi",
      ["--query-gpu=memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"],
      { encoding: "utf8", timeout: 4000 }
    ).trim();
    const [used, free, total] = out.split(",").map((x) => Number(x.trim()));
    return { used, free, total };
  } catch {
    return null;
  }
}

async function waitForVramSettle(maxMs = 500) {
  await sleep(Math.min(500, Math.max(0, maxMs)));
  return getFreeVramMiB();
}

function killPidBestEffort(pid) {
  const n = Number(pid || 0);
  if (!Number.isInteger(n) || n <= 0 || !isPidAlive(n)) return;
  try {
    process.kill(n, "SIGKILL");
  } catch {}
  if (process.platform === "win32" && isPidAlive(n)) {
    try {
      execFileSync("taskkill", ["/F", "/T", "/PID", String(n)], { stdio: "ignore", timeout: 5000 });
    } catch {}
  }
}

async function startCanary(cfg, { allowRollback = true } = {}) {
  const prevMode = cfg.mode;
  const host = cfg.canaryHost || "0.0.0.0";
  const port = Number(cfg.canaryPort || 11438);
  const resolvedBin = resolveEngineBinary(cfg);
  if (!resolvedBin) {
    throw new SwitchEngineError(
      "BINARY_NOT_FOUND",
      `Engine binary (oflo-engine / llama-server) not found: ${cfg.engineExe || "(unset)"}`,
      { configuredEngineExe: cfg.engineExe || null, action: "canary" }
    );
  }
  cfg.engineExe = resolvedBin;
  // Pre-resolve model blobs & CLI args BEFORE stopping the current engine
  let modelPath;
  try {
    modelPath = resolveModelBlobPath(cfg, hasFlag("--allow-fallback"), __dirname, { keepPrev: true });
  } catch (modelErr) {
    throw new SwitchEngineError("MODEL_NOT_FOUND", modelErr?.message || String(modelErr), {
      modelTag: cfg.modelTag || null,
      action: "canary",
    });
  }
  let lsArgs;
  let cuda;
  try {
    lsArgs = buildLlamaServerArgs(cfg, host, port, modelPath);
    cuda = resolveCudaRuntimeEnv(cfg);
  } catch (prepErr) {
    try { restorePrevShardsIfMissing(__dirname, true); } catch {}
    throw prepErr;
  }

  let spawnedPid = 0;
  try {
    stopRouterAndLlama();
    stopOllama(cfg.modelTag);
    await waitForVramSettle(500);
    const portCheck = await checkPortAvailable(port, host);
    if (!portCheck.available) {
      throw new SwitchEngineError(
        "PORT_CONFLICT",
        `Canary port ${port} is already occupied (${portCheck.code}: ${portCheck.message})`,
        { port, host, code: portCheck.code, action: "canary" }
      );
    }
    const { pid } = spawnDetached(cfg.engineExe, lsArgs, cuda.env, "llama-server-canary.log", cuda.cwd);
    spawnedPid = pid || 0;
    if (!(await waitForUrlOrProcessExit(`http://127.0.0.1:${port}/health`, spawnedPid, 90, "llama-server-canary.log"))) {
      throw new SwitchEngineError(
        "ENGINE_START_FAILED",
        `Canary engine failed to become healthy on :${port}`,
        { port, pid: spawnedPid, action: "canary" }
      );
    }
    boostLlamaPriority(spawnedPid);
    cfg.mode = "canary";
    saveConfigIfModeChanged(cfg, prevMode);
    try { rmDirWithRetry(join(__dirname, "active-shards.prev")); } catch {}
    console.log(JSON.stringify({ action: "canary", ok: true, pid: spawnedPid, port, vram: getFreeVramMiB() }));
  } catch (err) {
    killPidBestEffort(spawnedPid);
    cfg.mode = prevMode;
    try { restorePrevShardsIfMissing(__dirname, true); } catch {}
    if (allowRollback && prevMode === "ollama") {
      try {
        await rollbackToOllama(cfg, { allowRollback: false });
      } catch (rbErr) {
        console.error(`[switch-engine] Bounded rollback to ollama after canary failure also failed: ${rbErr?.message || rbErr}`);
      }
    }
    throw err;
  }
}

async function startLlamaProd(cfg, { allowRollback = true, requestedMode = "oflo-engine" } = {}) {
  const prevMode = cfg.mode;
  const eHost = cfg.engineHost || "127.0.0.1";
  const ePort = Number(cfg.enginePort || 11436);
  const rPort = Number(cfg.routerPort || 11434);
  const resolvedBin = resolveEngineBinary(cfg);
  if (!resolvedBin) {
    throw new SwitchEngineError(
      "BINARY_NOT_FOUND",
      `Engine binary (oflo-engine / llama-server) not found: ${cfg.engineExe || "(unset)"}`,
      { configuredEngineExe: cfg.engineExe || null, action: requestedMode }
    );
  }
  cfg.engineExe = resolvedBin;
  const routerPref = String(getArg("--router", cfg.routerImpl || "rust")).toLowerCase();
  const rustRouterBin = routerPref !== "node" ? resolveRustRouterBin() : null;
  if (!rustRouterBin && !existsSync(ROUTER_SCRIPT)) {
    throw new SwitchEngineError(
      "BINARY_NOT_FOUND",
      `Router binary (jstack-router) and fallback script not found: ${ROUTER_SCRIPT}`,
      { routerScript: ROUTER_SCRIPT, action: requestedMode }
    );
  }
  // Pre-resolve model blobs & CLI args BEFORE stopping the current engine
  let modelPath;
  try {
    modelPath = resolveModelBlobPath(cfg, hasFlag("--allow-fallback"), __dirname, { keepPrev: true });
  } catch (modelErr) {
    throw new SwitchEngineError("MODEL_NOT_FOUND", modelErr?.message || String(modelErr), {
      modelTag: cfg.modelTag || null,
      action: requestedMode,
    });
  }
  let lsArgs;
  let cuda;
  try {
    lsArgs = buildLlamaServerArgs(cfg, eHost, ePort, modelPath);
    cuda = resolveCudaRuntimeEnv(cfg);
  } catch (prepErr) {
    try { restorePrevShardsIfMissing(__dirname, true); } catch {}
    throw prepErr;
  }

  let lsPid = 0;
  let routerPid = 0;
  const isOfloEngineBin = basename(cfg.engineExe).toLowerCase().includes("oflo-engine");
  const targetMode = (requestedMode === "llama-server" && !isOfloEngineBin) ? "llama-server" : "oflo-engine";
  try {
    stopRouterAndLlama();
    stopOllama(cfg.modelTag);
    await waitForVramSettle(500);

    const ePortCheck = await checkPortAvailable(ePort, eHost);
    if (!ePortCheck.available) {
      throw new SwitchEngineError(
        "PORT_CONFLICT",
        `Engine port ${ePort} is already occupied (${ePortCheck.code}: ${ePortCheck.message})`,
        { port: ePort, host: eHost, code: ePortCheck.code, component: "engine" }
      );
    }
    const rPortCheck = await checkPortAvailable(rPort, cfg.routerHost || "0.0.0.0");
    if (!rPortCheck.available) {
      throw new SwitchEngineError(
        "PORT_CONFLICT",
        `Router port ${rPort} is already occupied (${rPortCheck.code}: ${rPortCheck.message})`,
        { port: rPort, host: cfg.routerHost || "0.0.0.0", code: rPortCheck.code, component: "router" }
      );
    }

    const lsProc = spawnDetached(cfg.engineExe, lsArgs, cuda.env, "llama-server-prod.log", cuda.cwd);
    lsPid = lsProc.pid || 0;
    if (!(await waitForUrlOrProcessExit(`http://127.0.0.1:${ePort}/health`, lsPid, 90, "llama-server-prod.log"))) {
      throw new SwitchEngineError(
        "ENGINE_START_FAILED",
        `Prod engine (${basename(cfg.engineExe)}) failed to become healthy on :${ePort}`,
        { port: ePort, pid: lsPid, binary: cfg.engineExe }
      );
    }
    boostLlamaPriority(lsPid);
    const routerProc = rustRouterBin
      ? spawnDetached(rustRouterBin, [], { LOCAL_AIDE_ENGINE_CONFIG: CONFIG_PATH }, "llama-router.log")
      : spawnDetached(process.execPath, [ROUTER_SCRIPT], { LOCAL_AIDE_ENGINE_CONFIG: CONFIG_PATH }, "llama-router.log");
    routerPid = routerProc.pid || 0;
    if (!(await waitForUrlOrProcessExit(`http://127.0.0.1:${rPort}/router/health`, routerPid, 15, "llama-router.log"))) {
      throw new SwitchEngineError(
        "ROUTER_START_FAILED",
        `Router (${rustRouterBin ? "jstack-router" : "llama-router.mjs"}) failed to become healthy on :${rPort}`,
        { port: rPort, pid: routerPid, routerImpl: rustRouterBin ? "rust" : "node" }
      );
    }
    cfg.mode = targetMode;
    saveConfigIfModeChanged(cfg, prevMode);
    try { rmDirWithRetry(join(__dirname, "active-shards.prev")); } catch {}
    console.log(JSON.stringify({ action: targetMode, ok: true, enginePid: lsPid, llamaPid: lsPid, routerPid, routerImpl: rustRouterBin ? "rust" : "node", enginePort: ePort, routerPort: rPort, vram: getFreeVramMiB() }));
  } catch (err) {
    killPidBestEffort(routerPid);
    killPidBestEffort(lsPid);
    cfg.mode = prevMode;
    try { restorePrevShardsIfMissing(__dirname, true); } catch {}
    if (allowRollback && prevMode === "ollama") {
      try {
        await rollbackToOllama(cfg, { allowRollback: false });
      } catch (rbErr) {
        console.error(`[switch-engine] Bounded rollback to ollama after engine failure also failed: ${rbErr?.message || rbErr}`);
      }
    }
    throw err;
  }
}

async function rollbackToOllama(cfg, { allowRollback = true } = {}) {
  const prevMode = cfg.mode;
  // Pre-resolve ollama binary BEFORE stopping the current engine
  const localAppData = process.env.LOCALAPPDATA || join(process.env.USERPROFILE || homedir(), "AppData", "Local");
  const ollamaExe = join(localAppData, "Programs", "Ollama", "ollama.exe");
  const ollamaBin = existsSync(ollamaExe) ? ollamaExe : "ollama";
  if (ollamaBin === "ollama" && process.platform === "win32") {
    try {
      execFileSync("where", ["ollama"], { stdio: "ignore", timeout: 5000 });
    } catch {
      throw new SwitchEngineError(
        "BINARY_NOT_FOUND",
        `Ollama executable not found at '${ollamaExe}' or on PATH`,
        { ollamaExe, action: "ollama-rollback" }
      );
    }
  }

  let ollamaPid = 0;
  try {
    stopRouterAndLlama();
    await sleep(1200);
    const portCheck = await checkPortAvailable(11434, "127.0.0.1");
    if (!portCheck.available) {
      throw new SwitchEngineError(
        "PORT_CONFLICT",
        `Ollama port 11434 is already occupied (${portCheck.code}: ${portCheck.message})`,
        { port: 11434, code: portCheck.code, action: "ollama-rollback" }
      );
    }
    const proc = spawnDetached(ollamaBin, ["serve"], { OLLAMA_HOST: "0.0.0.0:11434" }, "ollama-rollback.log");
    ollamaPid = proc.pid || 0;
    if (!(await waitForUrlOrProcessExit("http://127.0.0.1:11434/api/tags", ollamaPid, 20, "ollama-rollback.log"))) {
      throw new SwitchEngineError(
        "OLLAMA_ROLLBACK_FAILED",
        "Ollama failed to become healthy on :11434 during rollback",
        { port: 11434, pid: ollamaPid }
      );
    }
    cfg.mode = "ollama";
    saveConfigIfModeChanged(cfg, prevMode);
    console.log(JSON.stringify({ action: "ollama-rollback", ok: true, pid: ollamaPid, port: 11434 }));
  } catch (err) {
    killPidBestEffort(ollamaPid);
    cfg.mode = prevMode;
    try { restorePrevShardsIfMissing(__dirname); } catch {}
    throw err;
  }
}

export function isPidAlive(pid) {
  const n = Number(pid || 0);
  if (!Number.isInteger(n) || n <= 0) return false;
  try {
    process.kill(n, 0);
    return true;
  } catch (e) {
    return e?.code === "EPERM";
  }
}

async function main() {
  const cfg = readConfig();
  if (hasFlag("--drain-for-lora")) {
    stopRouterAndLlama();
    stopOllama();
    await sleep(1500);
    console.log(JSON.stringify({ action: "drain-for-lora", ok: true, vram: getFreeVramMiB() }));
    return;
  }
  if (hasFlag("--ensure")) {
    const lkPath = "A:\\qwen4-lora\\state\\run-lock.json";
    const lk = readJsonSafe(lkPath);
    let lockAlive = false;
    if (lk && Number(lk.pid) > 0) {
      lockAlive = isPidAlive(lk.pid);
      if (!lockAlive) { try { unlinkSync(lkPath); } catch {} }
    }
    const ts = readJsonSafe("A:\\qwen4-lora\\state\\training-status.json");
    const tsState = String(ts?.state || "").toLowerCase();
    const tsPid = Number(ts?.pid || 0);
    const tsChildPid = Number(ts?.childPid || 0);
    const tsPidAlive = (tsPid > 0 && isPidAlive(tsPid)) || (tsChildPid > 0 && isPidAlive(tsChildPid));
    const tsActive = (tsState === "running" || tsState === "evaluating" || tsState === "training") && tsPidAlive;
    const lockActive = lockAlive || tsActive;
    if (lockActive && !hasFlag("--force")) {
      console.log(JSON.stringify({ action: "ensure", skipped: true, reason: "training_or_diag_active", state: tsState || "run_lock", trainingPid: tsPid || Number(lk?.pid || 0), pidAlive: true }));
      return;
    }
    const effectiveMode = cfg.mode || "oflo-engine";
    if (effectiveMode === "oflo-engine" || effectiveMode === "llama-server") {
      const eOk = await httpOk(`http://127.0.0.1:${cfg.enginePort || 11436}/health`);
      const rOk = await httpOk(`http://127.0.0.1:${cfg.routerPort || 11434}/router/health`);
      const active = readActiveDigestAndVersion(cfg);
      const loaded = readJsonSafe(SHARDS_MANIFEST_PATH);
      const loadedDigest = String(loaded?.digest || "").replace(/^sha256:/, "").trim();
      const digestMatch = Boolean(active.digest && loadedDigest && active.digest === loadedDigest);
      if (eOk && rOk && digestMatch) {
        console.log(JSON.stringify({ action: "ensure", mode: effectiveMode, alreadyHealthy: true, digest: loadedDigest }));
        return;
      }
      console.log(JSON.stringify({ action: "ensure", mode: effectiveMode, reloading: true, eOk, rOk, digestMatch, activeDigest: active.digest, loadedDigest }));
      await startLlamaProd(cfg);
      return;
    }
    if (effectiveMode === "ollama") {
      if (await httpOk("http://127.0.0.1:11434/api/tags")) {
        console.log(JSON.stringify({ action: "ensure", mode: "ollama", alreadyHealthy: true }));
        return;
      }
      await rollbackToOllama(cfg);
      return;
    }
    console.log(JSON.stringify({ action: "ensure", mode: effectiveMode, skipped: true }));
    return;
  }

  const target = getArg("--engine", "oflo-engine");
  if (target === "canary") return startCanary(cfg);
  if (target === "oflo-engine" || target === "llama-server") {
    return startLlamaProd(cfg, { requestedMode: target });
  }
  if (target === "ollama") return rollbackToOllama(cfg);

  console.error(JSON.stringify({
    ok: false,
    errorCode: "INVALID_ARGS",
    message: "Usage: node switch-engine.mjs --engine <oflo-engine|canary|llama-server|ollama> | --ensure | --drain-for-lora",
  }));
  process.exit(2);
}

const isMain = process.argv[1] && fileURLToPath(import.meta.url).toLowerCase() === process.argv[1].toLowerCase();
if (isMain) {
  main().catch((err) => {
    const structured = err instanceof SwitchEngineError
      ? err.toStructuredJson()
      : {
          ok: false,
          errorCode: err?.code || "SWITCH_ENGINE_FATAL",
          message: err?.message || String(err),
          details: {},
        };
    console.error(JSON.stringify(structured));
    process.exit(1);
  });
}
