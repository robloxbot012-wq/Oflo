#!/usr/bin/env node
// Offload (Oflo) Zero-Dependency Cross-PC Installer & Controller CLI.
// Pure Node.js >= 18 builtins only — works via `npx github:robloxbot012-wq/Oflo`,
// global npm install (`offload` / `oflo`), or directly inside a local checkout.

import { spawn, spawnSync } from "node:child_process";
import { createHash, randomBytes } from "node:crypto";
import {
  closeSync,
  copyFileSync,
  cpSync,
  existsSync,
  fsyncSync,
  mkdirSync,
  openSync,
  readdirSync,
  readFileSync,
  realpathSync,
  renameSync,
  rmSync,
  statSync,
  unlinkSync,
  writeFileSync,
  writeSync,
} from "node:fs";
import { homedir, hostname, tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);
const PACKAGE_ROOT = resolve(__dirname, "..");

const REPO_URL = "https://github.com/robloxbot012-wq/Oflo.git";
const RELEASE_API_URL =
  process.env.OFLO_RELEASE_API_URL ||
  "https://api.github.com/repos/robloxbot012-wq/Oflo/releases/latest";
const RELEASE_ASSET_NAME = "offload-win-x64.zip";
const NODE_RELEASE_ASSET_NAME = "oflo-node-win-x64.zip";

const VALID_ROUTE_MODES = Object.freeze(["low", "medium", "aggressive"]);
const VALID_TRAIN_SUBCOMMANDS = Object.freeze(["up", "join", "status", "stop", "doctor", "export"]);
const ROLE_MAP = Object.freeze({
  standalone: "Standalone",
  server: "Host",
  host: "Host",
  client: "Client",
  cluster: "Cluster",
  node: "Node",
});
const VOLATILE_CONFIG_KEYS = new Set(["configVersion", "updatedUtc", "evaluatedUtc"]);
const RUST_BIN_NAMES = Object.freeze([
  "oflo-mcp.exe",
  "jstack-router.exe",
  "jstack-fast.exe",
  "oflo-verifyd.exe",
  "oflo-engine.exe",
  "oflo-rpc.exe",
  "oflo-bench.exe",
  "jstack_graph_engine.dll",
]);
const NODE_BIN_NAMES = Object.freeze(["oflo-node.exe", "oflo-verifyd.exe"]);
const NODE_FIREWALL_PORTS = Object.freeze([11434, 11435, 11437, 11438, 11440, 11442, 29500, 50052]);

const ROUTING_MODE_SPECS = Object.freeze({
  low: {
    label: "LOW (CLOUD-FIRST)",
    local: "0-LLM deterministic tools & very easy tasks (never hard-blocks edits/commands)",
    cloud: "Routine, complex, and hard work",
  },
  medium: {
    label: "MEDIUM (RECOMMENDED DEFAULT)",
    local: "0-LLM tools + routine reads, triage, boilerplate, tests & code reviews",
    cloud: "Complex multi-file features, architecture & hard debugging",
  },
  aggressive: {
    label: "AGGRESSIVE (MAX OFFLOAD)",
    local: "All non-hard tasks (incl. multi-file refactors & swarms) w/ 1-fail auto-escalation",
    cloud: "Hard reasoning only (architecture, concurrency, security/auth/crypto)",
  },
});

function readPackageVersion() {
  try {
    const pkg = JSON.parse(readFileSync(join(PACKAGE_ROOT, "package.json"), "utf8"));
    if (typeof pkg.version === "string" && pkg.version.trim()) return pkg.version.trim();
  } catch {
    // Fallback to constant below.
  }
  return "2.0.0";
}

const VERSION = readPackageVersion();

function getHomeDir() {
  return process.env.USERPROFILE?.trim() || homedir();
}

function expandHome(inputPath) {
  const s = String(inputPath || "").trim();
  if (!s) return s;
  if (s === "~") return getHomeDir();
  if (s.startsWith("~/") || s.startsWith("~\\")) {
    return join(getHomeDir(), s.slice(2));
  }
  return s;
}

function getStateDir() {
  const override = process.env.LOCAL_AIDE_STATE_DIR?.trim();
  if (override) return resolve(expandHome(override));
  return join(getHomeDir(), "local-aide", "state");
}

function hasStateDirOverride() {
  return Boolean(process.env.LOCAL_AIDE_STATE_DIR?.trim());
}

function getLocalAideBinDir() {
  const override = process.env.LOCAL_AIDE_BIN_DIR?.trim();
  if (override) return resolve(expandHome(override));
  return join(getHomeDir(), "local-aide", "bin");
}

function getDefaultInstallDir() {
  return join(getHomeDir(), "Offload");
}

function getDefaultNodeInstallDir() {
  return join(getHomeDir(), "OfloNode");
}

function isNodeApplianceMode(opts) {
  return Boolean(opts?.node || normalizeRole(opts?.role) === "Node");
}

function normalizeRouteMode(raw) {
  const s = String(raw || "").trim().toLowerCase();
  return VALID_ROUTE_MODES.includes(s) ? s : null;
}

function normalizeRole(raw) {
  const s = String(raw || "").trim().toLowerCase();
  return Object.prototype.hasOwnProperty.call(ROLE_MAP, s) ? ROLE_MAP[s] : null;
}

function buildDefaultRouting(mode = "medium") {
  return {
    mode: normalizeRouteMode(mode) || "medium",
    autoEscalateOnFailure: true,
    maxLocalRetries: 1,
    zeroLlmAlwaysOn: true,
  };
}

function normalizeRoutingConfig(existing, modeOverride = null) {
  const base = existing && typeof existing === "object" && !Array.isArray(existing) ? existing : {};
  const resolvedMode =
    normalizeRouteMode(modeOverride) || normalizeRouteMode(base.mode) || "medium";
  return {
    ...base,
    mode: resolvedMode,
    autoEscalateOnFailure:
      typeof base.autoEscalateOnFailure === "boolean" ? base.autoEscalateOnFailure : true,
    maxLocalRetries:
      Number.isInteger(base.maxLocalRetries) && base.maxLocalRetries >= 0
        ? base.maxLocalRetries
        : 1,
    zeroLlmAlwaysOn:
      typeof base.zeroLlmAlwaysOn === "boolean" ? base.zeroLlmAlwaysOn : true,
  };
}

function buildDefaultOfloConfig(role = "Standalone", routeMode = "medium") {
  return {
    schemaVersion: 2,
    configVersion: 1,
    role,
    machineName: hostname(),
    lanHost: null,
    lastKnownLanHost: null,
    activeModel: {
      tag: "",
      digest: "",
      family: "",
      paramSize: "",
      quant: "",
      sizeBytes: 0,
      nativeContextLength: 0,
      ggufPaths: [],
      capabilities: {
        supportsDraftMtp: false,
        supportsFlashAttn: true,
        supportsUnifiedKv: true,
        canStageForLlamaServer: true,
        isInstruct: true,
        isBaseModel: false,
        isMoe: false,
        fallbackReason: null,
      },
      engineMode: "llama-server",
      gguf: null,
    },
    slots: {
      mode: "Auto",
      manualCount: 4,
      resolvedCount: 4,
      kvPerSlotTokens: 32768,
      ctxTotalTokens: 131072,
      kvCacheType: "q8_0",
      fitStatus: "UnknownHardware",
      rationale: "Pending GPU VRAM probe",
    },
    training: {
      method: "Sft",
      datasets: [
        { packId: "coding", weight: 0.6 },
        { packId: "general", weight: 0.4 },
      ],
      baseModelTag: "",
      baseModelDigest: "",
      lastAdvisorSnapshot: null,
      schedule: {
        enabled: false,
        startTimeLocal: "08:00",
        endTimeLocal: "12:00",
        daysOfWeek: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
        pauseOnActiveQuery: true,
      },
      autoDatasetPacks: false,
      autoPackRationale: "",
    },
    routing: buildDefaultRouting(routeMode),
    ollamaModelsDir: "",
    trainingDir: "",
    connectedHarnesses: [],
    updatedUtc: new Date().toISOString(),
  };
}

function canonicalizeNode(node) {
  if (node === null || typeof node !== "object") return node;
  if (Array.isArray(node)) return node.map(canonicalizeNode);
  const sorted = {};
  for (const key of Object.keys(node).sort()) {
    if (VOLATILE_CONFIG_KEYS.has(key)) continue;
    sorted[key] = canonicalizeNode(node[key]);
  }
  return sorted;
}

function computeSemanticHash(configObj) {
  const canonicalJson = JSON.stringify(canonicalizeNode(configObj));
  return createHash("sha256").update(canonicalJson, "utf8").digest("hex");
}

const RETRYABLE_RENAME_CODES = new Set(["EPERM", "EBUSY", "EACCES"]);
let _quarantineSeq = 0;

function renameSyncWithRetry(src, dest, maxAttempts = 6) {
  let delayMs = 25;
  for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
    try {
      renameSync(src, dest);
      return;
    } catch (err) {
      if (!RETRYABLE_RENAME_CODES.has(err?.code) || attempt === maxAttempts) {
        throw err;
      }
      sleepSyncMs(delayMs);
      delayMs = Math.min(delayMs * 2, 400);
    }
  }
}

function quarantineCorruptJsonFile(filePath, maxQuarantined = 3) {
  if (!filePath || !existsSync(filePath)) return null;
  const dir = dirname(filePath);
  const base = basename(filePath);
  const seq = String(++_quarantineSeq).padStart(4, "0");
  const qPath = join(dir, `${base}.corrupt-${Date.now()}-${seq}-${randomBytes(2).toString("hex")}`);
  try {
    renameSyncWithRetry(filePath, qPath);
  } catch {
    try {
      copyFileSync(filePath, qPath);
      try { unlinkSync(filePath); } catch {}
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

function parseJsonObjectFile(filePath) {
  const raw = readFileSync(filePath, "utf8").replace(/^\uFEFF/, "");
  const parsed = JSON.parse(raw);
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error(`Invalid JSON object in ${filePath}`);
  }
  return parsed;
}

function loadOfloConfig(stateDir) {
  const configPath = join(stateDir, "oflo-config.json");
  const bakPath = `${configPath}.bak`;
  let primaryErr = null;
  if (existsSync(configPath)) {
    try {
      return { exists: true, configPath, config: parseJsonObjectFile(configPath) };
    } catch (err) {
      primaryErr = err;
      quarantineCorruptJsonFile(configPath, 3);
    }
  }
  if (existsSync(bakPath)) {
    try {
      const recovered = parseJsonObjectFile(bakPath);
      try {
        writeFileAtomic(configPath, JSON.stringify(recovered, null, 2) + "\n", { skipBak: true });
      } catch {
        // Best effort self-heal write; still return recovered config.
      }
      return { exists: true, configPath, config: recovered };
    } catch (bakErr) {
      if (primaryErr) throw primaryErr;
      throw bakErr;
    }
  }
  if (primaryErr) {
    throw primaryErr;
  }
  return { exists: false, configPath, config: buildDefaultOfloConfig() };
}

function writeFileAtomic(filePath, content, { skipBak = false } = {}) {
  mkdirSync(dirname(filePath), { recursive: true });
  const payload = Buffer.isBuffer(content) ? content : Buffer.from(String(content), "utf8");
  const tmpPath = `${filePath}.${process.pid}.${randomBytes(6).toString("hex")}.tmp`;
  try {
    const fd = openSync(tmpPath, "wx");
    try {
      let offset = 0;
      while (offset < payload.length) {
        offset += writeSync(fd, payload, offset, payload.length - offset);
      }
      fsyncSync(fd);
    } finally {
      closeSync(fd);
    }

    if (!skipBak && filePath.toLowerCase().endsWith(".json") && existsSync(filePath)) {
      try {
        JSON.parse(readFileSync(filePath, "utf8").replace(/^\uFEFF/, ""));
        const bakTmp = `${filePath}.bak.${process.pid}.${randomBytes(4).toString("hex")}.tmp`;
        try {
          copyFileSync(filePath, bakTmp);
          renameSyncWithRetry(bakTmp, `${filePath}.bak`);
        } finally {
          if (existsSync(bakTmp)) {
            try { unlinkSync(bakTmp); } catch {}
          }
        }
      } catch {
        // Existing target is corrupt or unreadable; preserve any prior valid .bak.
      }
    }

    renameSyncWithRetry(tmpPath, filePath);
  } finally {
    if (existsSync(tmpPath)) {
      try {
        unlinkSync(tmpPath);
      } catch {
        // Best effort temp cleanup.
      }
    }
  }
}

function updateOfloConfig(stateDir, mutator) {
  const loaded = loadOfloConfig(stateDir);
  const existing = loaded.exists ? loaded.config : null;
  const draft = structuredClone(loaded.config);
  if (typeof draft.schemaVersion !== "number") draft.schemaVersion = 2;

  mutator(draft, loaded.exists);

  if (existing && computeSemanticHash(existing) === computeSemanticHash(draft)) {
    return {
      changed: false,
      configPath: loaded.configPath,
      config: existing,
    };
  }

  if (existing) {
    const prevVersion = Number.isFinite(Number(existing.configVersion))
      ? Number(existing.configVersion)
      : 0;
    draft.configVersion = Math.max(prevVersion, 0) + 1;
  } else {
    draft.configVersion = Number.isFinite(Number(draft.configVersion))
      ? Math.max(Number(draft.configVersion), 1)
      : 1;
  }
  draft.updatedUtc = new Date().toISOString();

  writeFileAtomic(loaded.configPath, JSON.stringify(draft, null, 2) + "\n");
  return {
    changed: true,
    configPath: loaded.configPath,
    config: draft,
  };
}

function findOfloMcpBinary(installDir = null) {
  const envExe = process.env.OFLO_MCP_EXE?.trim();
  if (envExe) {
    const resolved = resolve(expandHome(envExe));
    return existsSync(resolved) ? resolved : null;
  }
  const candidates = [];
  if (installDir) candidates.push(join(installDir, "rust", "bin", "oflo-mcp.exe"));
  candidates.push(
    join(PACKAGE_ROOT, "rust", "bin", "oflo-mcp.exe"),
    join(getLocalAideBinDir(), "oflo-mcp.exe"),
    join(getDefaultInstallDir(), "rust", "bin", "oflo-mcp.exe"),
    join(process.cwd(), "rust", "bin", "oflo-mcp.exe")
  );
  for (const candidate of candidates) {
    if (existsSync(candidate)) return candidate;
  }
  return null;
}

function findOfloGuiBinary(installDir = null) {
  const candidates = [];
  if (installDir) {
    candidates.push(
      join(installDir, "dist", "Oflo.exe"),
      join(installDir, "local-aide", "monitor", "dist", "Oflo.exe")
    );
  }
  candidates.push(
    join(PACKAGE_ROOT, "dist", "Oflo.exe"),
    join(getDefaultInstallDir(), "dist", "Oflo.exe"),
    join(process.cwd(), "dist", "Oflo.exe")
  );
  for (const candidate of candidates) {
    if (existsSync(candidate)) return candidate;
  }
  return null;
}

function sha256File(filePath) {
  return createHash("sha256").update(readFileSync(filePath)).digest("hex");
}

function sleepSyncMs(ms) {
  const clamped = Math.max(0, Number(ms) || 0);
  if (clamped <= 0) return;
  try {
    Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, clamped);
  } catch {
    const end = Date.now() + clamped;
    while (Date.now() < end) {
      // Fallback busy-wait only if SharedArrayBuffer is unavailable.
    }
  }
}

function copyFileWithRetry(src, dest, maxAttempts = 8, delayMs = 350) {
  mkdirSync(dirname(dest), { recursive: true });
  let lastErr = null;
  for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
    try {
      copyFileSync(src, dest);
      return;
    } catch (err) {
      lastErr = err;
      if (attempt < maxAttempts) {
        sleepSyncMs(delayMs);
      }
    }
  }
  throw lastErr;
}

function cleanupStaleOldBinaries(dest) {
  const dir = dirname(dest);
  const base = basename(dest);
  if (!existsSync(dir)) return 0;
  let removed = 0;
  try {
    for (const name of readdirSync(dir)) {
      if (name.startsWith(`${base}.`) && name.endsWith(".old")) {
        try {
          unlinkSync(join(dir, name));
          removed += 1;
        } catch {
          // Still locked by a prior running host; will be cleaned next run.
        }
      }
    }
  } catch {
    // Best-effort cleanup.
  }
  return removed;
}

function copyBinarySkipIfIdentical(src, dest) {
  mkdirSync(dirname(dest), { recursive: true });
  cleanupStaleOldBinaries(dest);
  if (existsSync(dest)) {
    try {
      if (sha256File(src) === sha256File(dest)) {
        return { copied: false, skipped: true };
      }
    } catch {
      // Proceed to copy attempt.
    }
  }
  try {
    copyFileWithRetry(src, dest, 5, 250);
    return { copied: true, skipped: false };
  } catch (err) {
    // Self-healing atomic rename-aside fallback: Windows NTFS allows renaming a running EXE in place.
    if (existsSync(dest)) {
      let oldPath = `${dest}.old`;
      if (existsSync(oldPath)) {
        try {
          unlinkSync(oldPath);
        } catch {
          oldPath = `${dest}.${process.pid}.${Date.now()}.old`;
        }
      }
      try {
        renameSync(dest, oldPath);
        copyFileSync(src, dest);
        return { copied: true, skipped: false, selfHealed: true, renamedAside: oldPath };
      } catch (renameErr) {
        return {
          copied: false,
          skipped: false,
          locked: true,
          error: `${err.message}; rename-aside failed: ${renameErr.message}`,
        };
      }
    }
    return { copied: false, skipped: false, locked: true, error: err.message };
  }
}

function resolveInstallDirFromShortcutTarget(targetPath, kind = "oflo") {
  const raw = String(targetPath || "").trim().replace(/^"(.*)"$/, "$1").trim();
  if (!raw) return null;
  const normalized = resolve(expandHome(raw));
  const exeName = basename(normalized).toLowerCase();

  if (kind === "node") {
    if (exeName !== "oflonode.exe") return null;
    return {
      installDir: dirname(normalized),
      exePath: normalized,
      isMonitorDist: false,
      isFlat: true,
    };
  }

  if (exeName !== "oflo.exe") return null;
  const parent = dirname(normalized);
  const parentName = basename(parent).toLowerCase();
  if (parentName === "dist") {
    const grand = dirname(parent);
    const grandName = basename(grand).toLowerCase();
    const greatGrand = dirname(grand);
    const greatGrandName = basename(greatGrand).toLowerCase();
    if (grandName === "monitor" && greatGrandName === "local-aide") {
      return {
        installDir: dirname(greatGrand),
        exePath: normalized,
        isMonitorDist: true,
        isFlat: false,
      };
    }
    return {
      installDir: grand,
      exePath: normalized,
      isMonitorDist: false,
      isFlat: false,
    };
  }

  return {
    installDir: parent,
    exePath: normalized,
    isMonitorDist: false,
    isFlat: true,
  };
}

function detectPinnedInstallTarget(kind = "oflo") {
  if (process.env.OFLO_SKIP_PINNED_DETECT === "1") {
    return null;
  }

  const overrideTarget = process.env.OFLO_PINNED_TARGET_OVERRIDE?.trim();
  if (overrideTarget) {
    const parsed = resolveInstallDirFromShortcutTarget(overrideTarget, kind);
    return parsed ? { ...parsed, source: "env-override", shortcutPath: null } : null;
  }

  if (process.platform !== "win32" || hasStateDirOverride()) {
    return null;
  }

  const psScript =
    "$kind = $env:OFLO_DETECT_KIND; " +
    "$taskbarDir = Join-Path $env:APPDATA 'Microsoft\\Internet Explorer\\Quick Launch\\User Pinned\\TaskBar'; " +
    "$programsDir = Join-Path $env:APPDATA 'Microsoft\\Windows\\Start Menu\\Programs'; " +
    "$lnkNames = if ($kind -eq 'node') { @('OfloNode.lnk') } else { @('Oflo.lnk','Offload.lnk') }; " +
    "$appPathNames = if ($kind -eq 'node') { @('OfloNode.exe') } else { @('Oflo.exe','Offload.exe') }; " +
    "$wsh = New-Object -ComObject WScript.Shell; " +
    "foreach ($name in $lnkNames) { " +
    "  $p = Join-Path $taskbarDir $name; " +
    "  if (Test-Path -LiteralPath $p) { " +
    "    try { $t = $wsh.CreateShortcut($p).TargetPath; if ($t) { ConvertTo-Json -Compress @{ source = 'taskbar'; shortcutPath = $p; targetPath = $t }; exit 0 } } catch { } " +
    "  } " +
    "}; " +
    "foreach ($name in $lnkNames) { " +
    "  $p = Join-Path $programsDir $name; " +
    "  if (Test-Path -LiteralPath $p) { " +
    "    try { $t = $wsh.CreateShortcut($p).TargetPath; if ($t) { ConvertTo-Json -Compress @{ source = 'start-menu'; shortcutPath = $p; targetPath = $t }; exit 0 } } catch { } " +
    "  } " +
    "}; " +
    "foreach ($alias in $appPathNames) { " +
    "  $reg = 'HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\App Paths\\' + $alias; " +
    "  if (Test-Path -LiteralPath $reg) { " +
    "    try { $t = (Get-ItemProperty -LiteralPath $reg -ErrorAction SilentlyContinue).'(Default)'; if ($t) { ConvertTo-Json -Compress @{ source = 'app-paths'; shortcutPath = $reg; targetPath = $t }; exit 0 } } catch { } " +
    "  } " +
    "}";

  const res = runPowerShell(["-Command", psScript], {
    capture: true,
    env: { OFLO_DETECT_KIND: kind },
  });
  if (res.status !== 0) return null;
  const raw = String(res.stdout || "").trim();
  if (!raw) return null;

  try {
    const hit = JSON.parse(raw);
    const parsed = resolveInstallDirFromShortcutTarget(hit?.targetPath, kind);
    if (!parsed) return null;
    if (!existsSync(parsed.exePath) && !existsSync(parsed.installDir)) {
      return null;
    }
    return {
      ...parsed,
      source: String(hit.source || "shortcut"),
      shortcutPath: hit.shortcutPath ? String(hit.shortcutPath) : null,
    };
  } catch {
    return null;
  }
}

function resolveTargetInstall(opts, kind = "oflo") {
  const defaultDir = kind === "node" ? getDefaultNodeInstallDir() : getDefaultInstallDir();
  const hasExplicitDir =
    Boolean(opts.dirExplicit) ||
    (Boolean(opts.dir) && resolve(expandHome(opts.dir)) !== resolve(defaultDir));

  if (hasExplicitDir) {
    return {
      installDir: resolve(expandHome(opts.dir)),
      detectedFrom: null,
      pinned: null,
    };
  }

  const pinned = detectPinnedInstallTarget(kind);
  if (pinned) {
    return {
      installDir: pinned.installDir,
      detectedFrom: pinned.source,
      pinned,
    };
  }

  return {
    installDir: resolve(defaultDir),
    detectedFrom: null,
    pinned: null,
  };
}

function walkFiles(rootDir) {
  const results = [];
  if (!existsSync(rootDir)) return results;
  for (const entry of readdirSync(rootDir, { withFileTypes: true })) {
    const full = join(rootDir, entry.name);
    if (entry.isDirectory()) {
      results.push(...walkFiles(full));
    } else if (entry.isFile()) {
      results.push(full);
    }
  }
  return results;
}

function runPowerShell(args, options = {}) {
  return spawnSync("powershell", ["-NoProfile", "-ExecutionPolicy", "Bypass", ...args], {
    stdio: options.capture ? ["ignore", "pipe", "pipe"] : "inherit",
    encoding: "utf8",
    cwd: options.cwd,
    env: options.env ? { ...process.env, ...options.env } : process.env,
    windowsHide: options.windowsHide ?? true,
  });
}

function stopRunningOfloProcesses() {
  runPowerShell(
    [
      "-Command",
      "foreach ($p in @('Oflo','LocalAideMonitor','jstack-router','oflo-verifyd','oflo-node','oflo-mcp')) { Get-Process -Name $p -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue }; Start-Sleep -Milliseconds 700",
    ],
    { capture: true }
  );
}

function stopRunningOfloNodeProcesses() {
  runPowerShell(
    [
      "-Command",
      "foreach ($p in @('OfloNode','oflo-node','oflo-verifyd','llama-server','rpc-server','ggml-rpc-server')) { Get-Process -Name $p -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue }; Start-Sleep -Milliseconds 700",
    ],
    { capture: true }
  );
}

const APP_DISPLAY_NAME = "Oflo";
const APP_DISPLAY_VERSION = VERSION;
const APP_USER_MODEL_ID = "Oflo.Desktop";
const APP_DESCRIPTION = "Oflo — Local GPU AI Offloading & Training";

const NODE_APP_DISPLAY_NAME = "OfloNode";
const NODE_APP_USER_MODEL_ID = "Oflo.Node";
const NODE_APP_DESCRIPTION = "OfloNode — Dedicated Oflo LAN Cluster Compute Appliance";

function buildNodeWindowsRegistrationSpec(ofloNodeExePath, iconPath = null) {
  const exePath = resolve(String(ofloNodeExePath));
  const installDir = dirname(exePath);
  const bundledIcon = join(installDir, "app.ico");
  const nodeAssetIcon = join(PACKAGE_ROOT, "local-aide", "oflo-node-ui", "Assets", "app.ico");
  const repoAssetIcon = join(PACKAGE_ROOT, "local-aide", "monitor", "Assets", "app.ico");
  const resolvedIconPath =
    iconPath && String(iconPath).trim()
      ? resolve(String(iconPath))
      : existsSync(bundledIcon)
        ? bundledIcon
        : existsSync(nodeAssetIcon)
          ? nodeAssetIcon
          : existsSync(repoAssetIcon)
            ? repoAssetIcon
            : exePath;

  const appData = process.env.APPDATA?.trim() || join(getHomeDir(), "AppData", "Roaming");
  const programsDir = join(appData, "Microsoft", "Windows", "Start Menu", "Programs");

  return {
    displayName: NODE_APP_DISPLAY_NAME,
    displayVersion: APP_DISPLAY_VERSION,
    publisher: APP_DISPLAY_NAME,
    appUserModelId: NODE_APP_USER_MODEL_ID,
    description: NODE_APP_DESCRIPTION,
    exePath,
    installDir,
    iconPath: resolvedIconPath,
    iconLocation: `${resolvedIconPath},0`,
    startupRunKey: "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run\\OfloNode",
    startupRunValue: `"${exePath}" --minimized`,
    startMenuShortcut: join(programsDir, "OfloNode.lnk"),
    appPaths: ["HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\App Paths\\OfloNode.exe"],
    uninstallKey: "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\OfloNode",
    uninstallValues: {
      DisplayName: NODE_APP_DISPLAY_NAME,
      DisplayIcon: `${exePath},0`,
      Publisher: APP_DISPLAY_NAME,
      DisplayVersion: APP_DISPLAY_VERSION,
      InstallLocation: installDir,
      NoModify: 1,
      NoRepair: 1,
    },
  };
}

function registerNodeWindowsStartup(ofloNodeExePath, iconPath = null) {
  const spec = buildNodeWindowsRegistrationSpec(ofloNodeExePath, iconPath);
  const res = runPowerShell(
    [
      "-Command",
      "$ErrorActionPreference = 'Stop'; " +
        "$exe = $env:OFLO_STARTUP_EXE; " +
        "$dir = Split-Path -Parent $exe; " +
        "$icon = $env:OFLO_ICON_PATH; " +
        "$runKey = 'HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Run'; " +
        "Set-ItemProperty -Path $runKey -Name 'OfloNode' -Value ('\"' + $exe + '\" --minimized'); " +
        "$programsDir = Join-Path $env:APPDATA 'Microsoft\\Windows\\Start Menu\\Programs'; " +
        "if (-not (Test-Path -LiteralPath $programsDir)) { New-Item -ItemType Directory -Path $programsDir -Force | Out-Null }; " +
        "$lnkPath = Join-Path $programsDir 'OfloNode.lnk'; " +
        "$wsh = New-Object -ComObject WScript.Shell; " +
        "$lnk = $wsh.CreateShortcut($lnkPath); " +
        "$lnk.TargetPath = $exe; $lnk.WorkingDirectory = $dir; " +
        "$lnk.Description = $env:OFLO_APP_DESC; $lnk.IconLocation = ($icon + ',0'); $lnk.Save(); " +
        "$ap = 'HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\App Paths\\OfloNode.exe'; " +
        "if (-not (Test-Path -LiteralPath $ap)) { New-Item -Path $ap -Force | Out-Null }; " +
        "Set-ItemProperty -Path $ap -Name '(Default)' -Value $exe; " +
        "Set-ItemProperty -Path $ap -Name 'Path' -Value $dir; " +
        "$uk = 'HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\OfloNode'; " +
        "if (-not (Test-Path -LiteralPath $uk)) { New-Item -Path $uk -Force | Out-Null }; " +
        "Set-ItemProperty -Path $uk -Name 'DisplayName' -Value 'OfloNode'; " +
        "Set-ItemProperty -Path $uk -Name 'DisplayIcon' -Value ($exe + ',0'); " +
        "Set-ItemProperty -Path $uk -Name 'Publisher' -Value 'Oflo'; " +
        "Set-ItemProperty -Path $uk -Name 'DisplayVersion' -Value $env:OFLO_APP_VERSION; " +
        "Set-ItemProperty -Path $uk -Name 'InstallLocation' -Value $dir; " +
        "New-ItemProperty -Path $uk -Name 'NoModify' -Value 1 -PropertyType DWord -Force | Out-Null; " +
        "New-ItemProperty -Path $uk -Name 'NoRepair' -Value 1 -PropertyType DWord -Force | Out-Null; " +
        "$tbDir = Join-Path $env:APPDATA 'Microsoft\\Internet Explorer\\Quick Launch\\User Pinned\\TaskBar'; " +
        "$tbPin = Join-Path $tbDir 'OfloNode.lnk'; " +
        "if (Test-Path -LiteralPath $tbPin) { " +
        "try { $p = $wsh.CreateShortcut($tbPin); $p.TargetPath = $exe; $p.WorkingDirectory = $dir; $p.Description = $env:OFLO_APP_DESC; $p.IconLocation = ($icon + ',0'); $p.Save() } catch { } }",
    ],
    {
      capture: true,
      env: {
        OFLO_STARTUP_EXE: spec.exePath,
        OFLO_ICON_PATH: spec.iconPath,
        OFLO_APP_DESC: spec.description,
        OFLO_APP_VERSION: spec.displayVersion,
      },
    }
  );
  if (res.status !== 0) {
    throw new Error(`Windows OfloNode app & startup registration failed: ${(res.stderr || res.stdout || "").trim()}`);
  }
  return spec;
}

function buildWindowsRegistrationSpec(ofloExePath, iconPath = null) {
  const exePath = resolve(String(ofloExePath));
  const installDir = dirname(exePath);
  const bundledIcon = join(installDir, "app.ico");
  const repoAssetIcon = join(PACKAGE_ROOT, "local-aide", "monitor", "Assets", "app.ico");
  const resolvedIconPath =
    iconPath && String(iconPath).trim()
      ? resolve(String(iconPath))
      : existsSync(bundledIcon)
        ? bundledIcon
        : existsSync(repoAssetIcon)
          ? repoAssetIcon
          : exePath;

  const appData = process.env.APPDATA?.trim() || join(getHomeDir(), "AppData", "Roaming");
  const programsDir = join(appData, "Microsoft", "Windows", "Start Menu", "Programs");

  return {
    displayName: APP_DISPLAY_NAME,
    displayVersion: APP_DISPLAY_VERSION,
    publisher: APP_DISPLAY_NAME,
    appUserModelId: APP_USER_MODEL_ID,
    description: APP_DESCRIPTION,
    exePath,
    installDir,
    iconPath: resolvedIconPath,
    iconLocation: `${resolvedIconPath},0`,
    startupRunKey: "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run\\Oflo",
    startupRunValue: `"${exePath}" --minimized`,
    startMenuShortcut: join(programsDir, "Oflo.lnk"),
    staleShortcuts: [join(programsDir, "Oflo.lnk"), join(programsDir, "LocalAideMonitor.lnk")],
    appPaths: [
      "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\App Paths\\Offload.exe",
      "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\App Paths\\Oflo.exe",
    ],
    uninstallKey: "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\Oflo",
    uninstallValues: {
      DisplayName: APP_DISPLAY_NAME,
      DisplayIcon: `${exePath},0`,
      Publisher: APP_DISPLAY_NAME,
      DisplayVersion: APP_DISPLAY_VERSION,
      InstallLocation: installDir,
      NoModify: 1,
      NoRepair: 1,
    },
    staleRegistryKeys: [
      "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\LocalAideMonitor",
    ],
  };
}

function registerWindowsStartup(ofloExePath, iconPath = null) {
  const spec = buildWindowsRegistrationSpec(ofloExePath, iconPath);
  const res = runPowerShell(
    [
      "-Command",
      "$ErrorActionPreference = 'Stop'; " +
        "$exe = $env:OFLO_STARTUP_EXE; " +
        "$dir = Split-Path -Parent $exe; " +
        "$icon = $env:OFLO_ICON_PATH; " +
        "$runKey = 'HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Run'; " +
        "if (Get-ItemProperty -Path $runKey -Name 'LocalAideMonitor' -ErrorAction SilentlyContinue) { " +
        "Remove-ItemProperty -Path $runKey -Name 'LocalAideMonitor' -ErrorAction SilentlyContinue }; " +
        "Set-ItemProperty -Path $runKey -Name 'Oflo' -Value ('\"' + $exe + '\" --minimized'); " +
        "$programsDir = Join-Path $env:APPDATA 'Microsoft\\Windows\\Start Menu\\Programs'; " +
        "if (-not (Test-Path -LiteralPath $programsDir)) { New-Item -ItemType Directory -Path $programsDir -Force | Out-Null }; " +
        "foreach ($s in @('Oflo.lnk','LocalAideMonitor.lnk')) { $p = Join-Path $programsDir $s; if (Test-Path -LiteralPath $p) { Remove-Item -LiteralPath $p -Force -ErrorAction SilentlyContinue } }; " +
        "$lnkPath = Join-Path $programsDir 'Oflo.lnk'; " +
        "$wsh = New-Object -ComObject WScript.Shell; " +
        "$lnk = $wsh.CreateShortcut($lnkPath); " +
        "$lnk.TargetPath = $exe; $lnk.WorkingDirectory = $dir; " +
        "$lnk.Description = $env:OFLO_APP_DESC; $lnk.IconLocation = ($icon + ',0'); $lnk.Save(); " +
        "foreach ($alias in @('Offload.exe','Oflo.exe')) { " +
        "$ap = 'HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\App Paths\\' + $alias; " +
        "if (-not (Test-Path -LiteralPath $ap)) { New-Item -Path $ap -Force | Out-Null }; " +
        "Set-ItemProperty -Path $ap -Name '(Default)' -Value $exe; " +
        "Set-ItemProperty -Path $ap -Name 'Path' -Value $dir }; " +
        "$staleU = 'HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\LocalAideMonitor'; " +
        "if (Test-Path -LiteralPath $staleU) { Remove-Item -LiteralPath $staleU -Recurse -Force -ErrorAction SilentlyContinue }; " +
        "$uk = 'HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\Oflo'; " +
        "if (-not (Test-Path -LiteralPath $uk)) { New-Item -Path $uk -Force | Out-Null }; " +
        "Set-ItemProperty -Path $uk -Name 'DisplayName' -Value 'Oflo'; " +
        "Set-ItemProperty -Path $uk -Name 'DisplayIcon' -Value ($exe + ',0'); " +
        "Set-ItemProperty -Path $uk -Name 'Publisher' -Value 'Oflo'; " +
        "Set-ItemProperty -Path $uk -Name 'DisplayVersion' -Value $env:OFLO_APP_VERSION; " +
        "Set-ItemProperty -Path $uk -Name 'InstallLocation' -Value $dir; " +
        "New-ItemProperty -Path $uk -Name 'NoModify' -Value 1 -PropertyType DWord -Force | Out-Null; " +
        "New-ItemProperty -Path $uk -Name 'NoRepair' -Value 1 -PropertyType DWord -Force | Out-Null; " +
        "try { " +
        "$cs = 'using System; using System.Runtime.InteropServices; using System.Runtime.InteropServices.ComTypes; " +
        "public static class OfloAumid { " +
        "[ComImport, Guid(\"00021401-0000-0000-C000-000000000046\")] private class CShellLink {} " +
        "[ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid(\"886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99\")] " +
        "private interface IPropertyStore { int GetCount(out uint c); int GetAt(uint i, out PK k); int GetValue(ref PK k, out PV v); int SetValue(ref PK k, ref PV v); int Commit(); } " +
        "[StructLayout(LayoutKind.Sequential, Pack=4)] private struct PK { public Guid f; public uint p; } " +
        "[StructLayout(LayoutKind.Sequential)] private struct PV { public ushort vt, r1, r2, r3; public IntPtr p1, p2; } " +
        "[DllImport(\"ole32.dll\")] private static extern int PropVariantClear(ref PV v); " +
        "public static void Set(string lnk, string id) { var l = new CShellLink(); var pf = (IPersistFile)l; pf.Load(lnk, 2); " +
        "var st = (IPropertyStore)l; var k = new PK { f = new Guid(\"9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3\"), p = 5 }; " +
        "var v = new PV { vt = 31, p1 = Marshal.StringToCoTaskMemUni(id) }; " +
        "try { Marshal.ThrowExceptionForHR(st.SetValue(ref k, ref v)); Marshal.ThrowExceptionForHR(st.Commit()); pf.Save(lnk, true); } " +
        "finally { PropVariantClear(ref v); Marshal.ReleaseComObject(l); } } }'; " +
        "Add-Type -TypeDefinition $cs -Language CSharp -ErrorAction Stop; " +
        "[OfloAumid]::Set($lnkPath, $env:OFLO_APP_ID); " +
        "$tbDir = Join-Path $env:APPDATA 'Microsoft\\Internet Explorer\\Quick Launch\\User Pinned\\TaskBar'; " +
        "foreach ($pinName in @('Oflo.lnk','Offload.lnk')) { " +
        "$tbPin = Join-Path $tbDir $pinName; " +
        "if (Test-Path -LiteralPath $tbPin) { " +
        "try { $p = $wsh.CreateShortcut($tbPin); $p.TargetPath = $exe; $p.WorkingDirectory = $dir; $p.Description = $env:OFLO_APP_DESC; $p.IconLocation = ($icon + ',0'); $p.Save(); [OfloAumid]::Set($tbPin, $env:OFLO_APP_ID) } catch { } " +
        "} } " +
        "} catch { }",
    ],
    {
      capture: true,
      env: {
        OFLO_STARTUP_EXE: spec.exePath,
        OFLO_ICON_PATH: spec.iconPath,
        OFLO_APP_DESC: spec.description,
        OFLO_APP_VERSION: spec.displayVersion,
        OFLO_APP_ID: spec.appUserModelId,
      },
    }
  );
  if (res.status !== 0) {
    throw new Error(`Windows app & startup registration failed: ${(res.stderr || res.stdout || "").trim()}`);
  }
  return spec;
}

function launchOfloDetached(ofloExePath) {
  const exePath = resolve(String(ofloExePath));
  const workDir = dirname(exePath);
  const procBase = basename(exePath, ".exe");

  if (process.platform === "win32") {
    const res = runPowerShell(
      [
        "-Command",
        "$ErrorActionPreference = 'Stop'; " +
          "$exe = $env:OFLO_LAUNCH_EXE; " +
          "$dir = $env:OFLO_LAUNCH_DIR; " +
          "$name = $env:OFLO_LAUNCH_NAME; " +
          "$launchedPid = 0; " +
          "try { " +
          "  $p = Start-Process -FilePath $exe -WorkingDirectory $dir -PassThru; " +
          "  if ($p) { $launchedPid = $p.Id } " +
          "} catch { " +
          "  $cim = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = ('\"' + $exe + '\"'); CurrentDirectory = $dir }; " +
          "  if ($cim -and $cim.ReturnValue -eq 0) { $launchedPid = [int]$cim.ProcessId } else { throw } " +
          "} " +
          "Start-Sleep -Milliseconds 1500; " +
          "$alive = Get-Process -Name $name -ErrorAction SilentlyContinue | Select-Object -First 1; " +
          "if ($alive) { Write-Output ('LAUNCH_OK:' + $alive.Id) } else { Write-Output ('LAUNCH_EXITED:' + $launchedPid) }",
      ],
      {
        capture: true,
        env: {
          OFLO_LAUNCH_EXE: exePath,
          OFLO_LAUNCH_DIR: workDir,
          OFLO_LAUNCH_NAME: procBase,
        },
      }
    );
    const out = (res.stdout || "").trim();
    if (res.status === 0 && out.includes("LAUNCH_OK:")) {
      const pid = out.split("LAUNCH_OK:").pop().trim();
      console.log(`      Started ${basename(exePath)} (PID ${pid}).`);
      return true;
    }
    console.warn(
      `      Warning: ${basename(exePath)} did not stay open after launch (${out || (res.stderr || "").trim() || `exit ${res.status}`}).`
    );
    console.warn(`      Launch manually anytime: "${exePath}"`);
    return false;
  }

  const child = spawn(exePath, [], {
    detached: true,
    stdio: "ignore",
    cwd: workDir,
    windowsHide: false,
  });
  child.unref();
  return true;
}

function buildNodeInstallPlan(opts, action = "install") {
  const target = resolveTargetInstall(opts, "node");
  const installDir = target.installDir;
  const stateDir = getStateDir();
  const nodeGuiTarget = join(installDir, "OfloNode.exe");
  const nodeDaemonTarget = join(installDir, "oflo-node.exe");
  const serverModeDirTarget = join(installDir, "server-mode");
  const serverModeScriptTarget = join(serverModeDirTarget, "server-mode.ps1");
  const restoreScriptTarget = join(serverModeDirTarget, "restore-server-mode.ps1");
  const serverModeConfigTarget = join(serverModeDirTarget, "server-mode.local.json");
  const configPath = join(stateDir, "oflo-config.json");
  const applyServerMode = !opts.noServerMode;
  const applyCommand = `powershell -NoProfile -ExecutionPolicy Bypass -File "${serverModeScriptTarget}" -Action Apply -Level Aggressive -ClusterAppliance -ForceHost`;

  const steps = [];
  if (opts.fromSource) {
    steps.push({
      step: 1,
      id: "acquire-node-source",
      action: "Clone/pull GitHub repo and build OfloNode appliance from source via scripts/build-oflo-node.ps1",
      repoUrl: REPO_URL,
      installDir,
      command: `powershell -NoProfile -ExecutionPolicy Bypass -File "${join(installDir, "scripts", "build-oflo-node.ps1")}"${opts.noStartup ? " -SkipStartupRegistration" : ""}${opts.noLaunch ? " -NoLaunch" : ""}`,
      targets: {
        guiExe: nodeGuiTarget,
        daemonExe: nodeDaemonTarget,
        serverModeDir: serverModeDirTarget,
      },
    });
  } else {
    steps.push({
      step: 1,
      id: "acquire-node-release",
      action: `Query latest GitHub Release for ${NODE_RELEASE_ASSET_NAME} (fallback to scripts/build-oflo-node.ps1) and install OfloNode.exe + oflo-node.exe + server-mode/ only`,
      releaseApiUrl: RELEASE_API_URL,
      assetName: NODE_RELEASE_ASSET_NAME,
      fallbackRepoUrl: REPO_URL,
      targets: {
        guiExe: nodeGuiTarget,
        daemonExe: nodeDaemonTarget,
        serverModeDir: serverModeDirTarget,
        binaries: NODE_BIN_NAMES,
      },
    });
  }

  steps.push({
    step: 2,
    id: "configure-node-state",
    action: "Configure minimal cluster node state (role=Node, zero AI harness wiring) and write Aggressive + ClusterAppliance server-mode.local.json",
    configPath,
    role: "Node",
    harnessesWired: false,
    serverModeConfigPath: serverModeConfigTarget,
    serverModeDefaults: {
      defaultLevel: "Aggressive",
      defaultProfile: "DedicatedAI",
      allowThisHost: true,
      clusterApplianceEnabled: true,
      firewallPorts: [...NODE_FIREWALL_PORTS],
    },
  });

  steps.push({
    step: 3,
    id: "verify-and-apply-server-mode",
    action: applyServerMode
      ? "Run oflo-node.exe --self-test and apply Oflo Proprietary Server Mode (Aggressive + ClusterAppliance, write-once baseline + restore-server-mode.ps1 rollback)"
      : "Run oflo-node.exe --self-test (skipping Server Mode apply due to --no-server-mode)",
    daemonBinary: nodeDaemonTarget,
    applyServerMode,
    serverModeCommand: applyCommand,
    restoreScriptPath: restoreScriptTarget,
  });

  const regSpec = buildNodeWindowsRegistrationSpec(nodeGuiTarget, join(installDir, "app.ico"));
  steps.push({
    step: 4,
    id: "startup-and-launch-node",
    action: "Register OfloNode Start Menu shortcut, App Paths, Uninstall entry, Windows Startup Run entry and launch OfloNode.exe",
    registerStartup: !opts.noStartup,
    startupRegistryKey: regSpec.startupRunKey,
    startupValue: regSpec.startupRunValue,
    windowsRegistration: {
      displayName: regSpec.displayName,
      displayVersion: regSpec.displayVersion,
      appUserModelId: regSpec.appUserModelId,
      startMenuShortcut: regSpec.startMenuShortcut,
      iconLocation: regSpec.iconLocation,
      appPaths: regSpec.appPaths,
      uninstallKey: regSpec.uninstallKey,
    },
    launchGui: !opts.noLaunch,
    guiBinary: nodeGuiTarget,
  });

  return {
    ok: true,
    mode: "dry-run",
    action,
    applianceMode: true,
    product: NODE_APP_DISPLAY_NAME,
    version: VERSION,
    platform: process.platform,
    source: opts.fromSource ? "source" : "github-release-with-source-fallback",
    installDir,
    detectedFrom: target.detectedFrom,
    stateDir,
    configPath,
    serverModeDir: serverModeDirTarget,
    serverModeConfigPath: serverModeConfigTarget,
    role: "Node",
    harnessesWired: false,
    includedComponents: ["OfloNode.exe", "oflo-node.exe", "server-mode/"],
    excludedComponents: [
      "Oflo.exe",
      "oflo-mcp.exe",
      "jstack-router.exe",
      "jstack-fast.exe",
      "jstack_graph_engine.dll",
      "harnesses.json",
      "graphify",
      "training",
    ],
    serverMode: {
      enabledByDefault: applyServerMode,
      level: "Aggressive",
      profile: "DedicatedAI",
      clusterAppliance: true,
      allowThisHost: true,
      firewallPorts: [...NODE_FIREWALL_PORTS],
      scriptPath: serverModeScriptTarget,
      restoreScriptPath: restoreScriptTarget,
      applyCommand,
    },
    flags: {
      node: true,
      overwrite: Boolean(opts.overwrite || action === "update"),
      fromSource: Boolean(opts.fromSource),
      noLaunch: Boolean(opts.noLaunch),
      noStartup: Boolean(opts.noStartup),
      noServerMode: Boolean(opts.noServerMode),
      connectAll: false,
      yes: Boolean(opts.yes),
    },
    mutations: "none",
    summary: `Dry-run ${action} plan for OfloNode dedicated cluster appliance v${VERSION} -> ${installDir} (role=Node, serverMode=${applyServerMode ? "Aggressive+ClusterAppliance" : "skipped"}, harnessesWired=false, source=${opts.fromSource ? "build-from-source" : "release-zip"})`,
    steps,
  };
}

function buildInstallPlan(opts, action = "install") {
  if (isNodeApplianceMode(opts)) {
    return buildNodeInstallPlan(opts, action);
  }
  const target = resolveTargetInstall(opts, "oflo");
  const installDir = target.installDir;
  const stateDir = getStateDir();
  const localAideBinDir = getLocalAideBinDir();
  const mappedRole = opts.role ? normalizeRole(opts.role) : null;
  const routeMode = opts.route || "medium";
  const ofloExeTarget = join(installDir, "dist", "Oflo.exe");
  const mcpExeTarget = join(installDir, "rust", "bin", "oflo-mcp.exe");
  const configPath = join(stateDir, "oflo-config.json");

  const steps = [];
  if (opts.fromSource) {
    steps.push({
      step: 1,
      id: "acquire-source",
      action: "Clone/pull GitHub repo and build from source via scripts/build-oflo.ps1",
      repoUrl: REPO_URL,
      installDir,
      command: `powershell -NoProfile -ExecutionPolicy Bypass -File "${join(installDir, "scripts", "build-oflo.ps1")}"${opts.noStartup ? " -SkipStartupRegistration" : ""}`,
    });
  } else {
    steps.push({
      step: 1,
      id: "acquire-release",
      action: `Query latest GitHub Release for ${RELEASE_ASSET_NAME} (fallback to source build if unavailable)`,
      releaseApiUrl: RELEASE_API_URL,
      assetName: RELEASE_ASSET_NAME,
      fallbackRepoUrl: REPO_URL,
      targets: {
        guiExe: ofloExeTarget,
        rustBinDir: join(installDir, "rust", "bin"),
        localAideBinDir,
        binaries: RUST_BIN_NAMES,
      },
    });
  }

  steps.push({
    step: 2,
    id: "configure-state",
    action: "Initialize or safely merge oflo-config.json (preserving lanHost, lastKnownLanHost, connectedHarnesses & training)",
    configPath,
    role: mappedRole || "(preserve existing or Standalone)",
    routing: buildDefaultRouting(routeMode),
  });

  steps.push({
    step: 3,
    id: "verify-and-connect",
    action: opts.connectAll
      ? "Run oflo-mcp.exe --self-test and connect all detected harnesses"
      : "Run oflo-mcp.exe --self-test and display next-step commands",
    mcpBinary: mcpExeTarget,
    connectAll: Boolean(opts.connectAll),
  });

  const regSpec = buildWindowsRegistrationSpec(ofloExeTarget, join(installDir, "dist", "app.ico"));
  steps.push({
    step: 4,
    id: "startup-and-launch",
    action: "Register Offload Start Menu shortcut, App Paths, Uninstall entry, Windows Startup Run entry and launch Oflo.exe",
    registerStartup: !opts.noStartup,
    startupRegistryKey: regSpec.startupRunKey,
    startupValue: regSpec.startupRunValue,
    windowsRegistration: {
      displayName: regSpec.displayName,
      displayVersion: regSpec.displayVersion,
      appUserModelId: regSpec.appUserModelId,
      startMenuShortcut: regSpec.startMenuShortcut,
      iconLocation: regSpec.iconLocation,
      appPaths: regSpec.appPaths,
      uninstallKey: regSpec.uninstallKey,
    },
    launchGui: !opts.noLaunch,
    guiBinary: ofloExeTarget,
  });

  return {
    ok: true,
    mode: "dry-run",
    action,
    version: VERSION,
    platform: process.platform,
    source: opts.fromSource ? "source" : "github-release-with-source-fallback",
    installDir,
    detectedFrom: target.detectedFrom,
    stateDir,
    localAideBinDir,
    configPath,
    role: mappedRole,
    routing: buildDefaultRouting(routeMode),
    flags: {
      overwrite: Boolean(opts.overwrite || action === "update"),
      fromSource: Boolean(opts.fromSource),
      noLaunch: Boolean(opts.noLaunch),
      noStartup: Boolean(opts.noStartup),
      connectAll: Boolean(opts.connectAll),
      yes: Boolean(opts.yes),
    },
    mutations: "none",
    summary: `Dry-run ${action} plan for Offload v${VERSION} -> ${installDir} (role=${mappedRole || "preserve/Standalone"}, route=${routeMode}, source=${opts.fromSource ? "build-from-source" : "release-zip"})`,
    steps,
  };
}

async function fetchLatestReleaseViaWebRedirect(assetName) {
  const m = String(RELEASE_API_URL || "").match(/^https:\/\/api\.github\.com\/repos\/([^/]+\/[^/]+)\/releases\/latest\/?$/i);
  if (!m) return null;
  const repoSlug = m[1];
  try {
    const resp = await fetch(`https://github.com/${repoSlug}/releases/latest`, {
      headers: { "User-Agent": `offload-ai/${VERSION}` },
      redirect: "follow",
      signal: AbortSignal.timeout(15_000),
    });
    const finalUrl = String(resp.url || "");
    const tagMatch = finalUrl.match(/\/releases\/tag\/([^/?#]+)/i);
    if (!tagMatch) return null;
    const tagName = decodeURIComponent(tagMatch[1]);
    return {
      tagName,
      assetName,
      downloadUrl: `https://github.com/${repoSlug}/releases/download/${encodeURIComponent(tagName)}/${assetName}`,
      sizeBytes: 0,
    };
  } catch {
    return null;
  }
}

async function fetchLatestReleaseAsset(assetName = RELEASE_ASSET_NAME) {
  const headers = {
    Accept: "application/vnd.github+json",
    "User-Agent": `offload-ai/${VERSION}`,
  };
  if (process.env.GITHUB_TOKEN?.trim()) {
    headers.Authorization = `Bearer ${process.env.GITHUB_TOKEN.trim()}`;
  }
  try {
    const resp = await fetch(RELEASE_API_URL, {
      headers,
      signal: AbortSignal.timeout(15_000),
    });
    if (resp.ok) {
      const release = await resp.json();
      const assets = Array.isArray(release?.assets) ? release.assets : [];
      const match = assets.find(
        (a) => typeof a?.name === "string" && a.name.toLowerCase() === assetName.toLowerCase()
      );
      if (match && typeof match.browser_download_url === "string") {
        return {
          tagName: String(release.tag_name || "latest"),
          assetName: match.name,
          downloadUrl: match.browser_download_url,
          sizeBytes: Number(match.size) || 0,
        };
      }
    }
  } catch {
    // Fall through to rate-limit-free redirect lookup below.
  }
  return fetchLatestReleaseViaWebRedirect(assetName);
}

function copyDirectoryRecursive(srcDir, destDir) {
  if (!existsSync(srcDir)) return;
  mkdirSync(destDir, { recursive: true });
  for (const entry of readdirSync(srcDir, { withFileTypes: true })) {
    const srcPath = join(srcDir, entry.name);
    const dstPath = join(destDir, entry.name);
    if (entry.isDirectory()) {
      copyDirectoryRecursive(srcPath, dstPath);
    } else if (entry.isFile()) {
      copyFileSync(srcPath, dstPath);
    }
  }
}

function copyCleanServerModeDir(srcDir, destDir) {
  if (!existsSync(join(srcDir, "server-mode.ps1"))) return false;
  mkdirSync(destDir, { recursive: true });
  for (const file of [
    "server-mode.ps1",
    "restore-server-mode.ps1",
    "setup-server-mode.ps1",
    "server-mode.example.json",
    "README.md",
    "LICENSE",
  ]) {
    const s = join(srcDir, file);
    if (existsSync(s)) copyFileSync(s, join(destDir, file));
  }
  copyDirectoryRecursive(join(srcDir, "lib"), join(destDir, "lib"));
  copyDirectoryRecursive(join(srcDir, "scripts"), join(destDir, "scripts"));
  return true;
}

function writeNodeServerModeLocalConfig(serverModeDir) {
  const cfgPath = join(serverModeDir, "server-mode.local.json");
  let existing = {};
  if (existsSync(cfgPath)) {
    try {
      const parsed = JSON.parse(readFileSync(cfgPath, "utf8").replace(/^\uFEFF/, ""));
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        existing = parsed;
      }
    } catch {
      existing = {};
    }
  }
  const merged = {
    ...existing,
    schemaVersion: 2,
    defaultLevel: "Aggressive",
    defaultProfile: "DedicatedAI",
    allowThisHost: true,
    clusterApplianceEnabled: true,
    firewallPorts: Array.isArray(existing.firewallPorts) && existing.firewallPorts.length > 0
      ? Array.from(new Set([...existing.firewallPorts, ...NODE_FIREWALL_PORTS]))
      : [...NODE_FIREWALL_PORTS],
  };
  writeFileAtomic(cfgPath, JSON.stringify(merged, null, 2) + "\n");
  return cfgPath;
}

async function installNodeFromReleaseZip(asset, installDir) {
  const workDir = join(tmpdir(), `oflonode-release-${process.pid}-${randomBytes(4).toString("hex")}`);
  const zipPath = join(workDir, asset.assetName);
  const stageDir = join(workDir, "extracted");
  mkdirSync(stageDir, { recursive: true });

  try {
    console.log(`[1/4] Downloading ${asset.assetName} (${asset.tagName})...`);
    const resp = await fetch(asset.downloadUrl, {
      headers: { "User-Agent": `offload-ai/${VERSION}` },
      redirect: "follow",
      signal: AbortSignal.timeout(300_000),
    });
    if (!resp.ok) {
      throw new Error(`Node release download failed (${resp.status} ${resp.statusText})`);
    }
    const buf = Buffer.from(await resp.arrayBuffer());
    if (buf.length === 0) {
      throw new Error("Downloaded OfloNode release archive is empty");
    }
    writeFileSync(zipPath, buf);
    const assetSha256 = sha256File(zipPath);
    const mb = (buf.length / (1024 * 1024)).toFixed(2);
    console.log(`      Downloaded ${mb} MB (sha256=${assetSha256.slice(0, 12)}...). Extracting OfloNode appliance to ${installDir}...`);

    const expand = runPowerShell(
      [
        "-Command",
        "Expand-Archive -LiteralPath $env:OFLO_ZIP_PATH -DestinationPath $env:OFLO_STAGE_DIR -Force",
      ],
      {
        capture: true,
        env: { OFLO_ZIP_PATH: zipPath, OFLO_STAGE_DIR: stageDir },
      }
    );
    if (expand.status !== 0) {
      throw new Error(`Expand-Archive failed: ${(expand.stderr || expand.stdout || "").trim()}`);
    }

    const extractedFiles = walkFiles(stageDir);
    const byName = new Map();
    let extractedServerModeDir = null;
    let extractedTrainDir = null;
    for (const file of extractedFiles) {
      const base = file.split(/[\\/]/).pop().toLowerCase();
      if (!byName.has(base)) byName.set(base, file);
      if (base === "server-mode.ps1" && !extractedServerModeDir) {
        extractedServerModeDir = dirname(file);
      }
      if (base === "cluster_worker_runner.py" && !extractedTrainDir) {
        extractedTrainDir = dirname(file);
      }
    }

    mkdirSync(installDir, { recursive: true });
    stopRunningOfloNodeProcesses();

    const uiExeSrc = byName.get("oflonode.exe");
    const uiExeTarget = join(installDir, "OfloNode.exe");
    if (uiExeSrc) {
      copyFileWithRetry(uiExeSrc, uiExeTarget);
    }

    const daemonExeSrc = byName.get("oflo-node.exe");
    const daemonExeTarget = join(installDir, "oflo-node.exe");
    if (daemonExeSrc) {
      const res = copyBinarySkipIfIdentical(daemonExeSrc, daemonExeTarget);
      if (res.locked) {
        console.warn(`      Warning: ${daemonExeTarget} is in use; skipped overwrite (${res.error}).`);
      }
    }

    const verifydExeSrc = byName.get("oflo-verifyd.exe");
    if (verifydExeSrc) {
      const res = copyBinarySkipIfIdentical(verifydExeSrc, join(installDir, "oflo-verifyd.exe"));
      if (res.locked) {
        console.warn(`      Warning: oflo-verifyd.exe is in use; skipped overwrite (${res.error}).`);
      }
    }

    const iconSrc =
      byName.get("app.ico") ||
      (existsSync(join(PACKAGE_ROOT, "local-aide", "oflo-node-ui", "Assets", "app.ico"))
        ? join(PACKAGE_ROOT, "local-aide", "oflo-node-ui", "Assets", "app.ico")
        : join(PACKAGE_ROOT, "local-aide", "monitor", "Assets", "app.ico"));
    if (existsSync(iconSrc)) {
      copyFileSync(iconSrc, join(installDir, "app.ico"));
    }

    const smSource = extractedServerModeDir || join(PACKAGE_ROOT, "server-mode");
    const smTarget = join(installDir, "server-mode");
    copyCleanServerModeDir(smSource, smTarget);

    if (extractedTrainDir) {
      const trainTarget = join(installDir, "local-aide", "training-staging");
      mkdirSync(trainTarget, { recursive: true });
      cpSync(extractedTrainDir, trainTarget, { recursive: true, force: true });
    }

    return {
      installedVia: "release-zip",
      tagName: asset.tagName,
      assetSha256,
      ofloNodeExe: existsSync(uiExeTarget) ? uiExeTarget : null,
      daemonExe: existsSync(daemonExeTarget) ? daemonExeTarget : null,
      serverModeDir: existsSync(join(smTarget, "server-mode.ps1")) ? smTarget : null,
    };
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

function installNodeFromSource(installDir, opts) {
  console.log(`[1/4] Building OfloNode appliance from source (${installDir})...`);
  const localBuildScript = join(PACKAGE_ROOT, "scripts", "build-oflo-node.ps1");
  let sourceRoot = installDir;

  if (existsSync(join(installDir, "scripts", "build-oflo-node.ps1"))) {
    if (existsSync(join(installDir, ".git"))) {
      console.log("      Updating existing git checkout...");
      const pull = spawnSync("git", ["-C", installDir, "pull", "--ff-only"], { stdio: "inherit" });
      if (pull.status !== 0) {
        throw new Error(`git pull failed in ${installDir} (exit ${pull.status ?? 1})`);
      }
    }
  } else if (existsSync(localBuildScript)) {
    sourceRoot = PACKAGE_ROOT;
  } else {
    mkdirSync(dirname(installDir), { recursive: true });
    console.log(`      Cloning ${REPO_URL}...`);
    const clone = spawnSync("git", ["clone", "--depth", "1", REPO_URL, installDir], {
      stdio: "inherit",
    });
    if (clone.status !== 0) {
      throw new Error(`git clone failed (exit ${clone.status ?? 1}). Ensure git is installed.`);
    }
  }

  const buildScript = join(sourceRoot, "scripts", "build-oflo-node.ps1");
  if (!existsSync(buildScript)) {
    throw new Error(`OfloNode build script not found at ${buildScript}`);
  }

  const psArgs = ["-File", buildScript, "-SkipStartupRegistration", "-NoLaunch"];
  const build = runPowerShell(psArgs, { cwd: sourceRoot, windowsHide: false });
  if (build.status !== 0) {
    throw new Error(`scripts/build-oflo-node.ps1 failed (exit ${build.status ?? 1})`);
  }

  const builtDistNode = join(sourceRoot, "dist-node");
  mkdirSync(installDir, { recursive: true });
  if (resolve(builtDistNode) !== resolve(installDir)) {
    stopRunningOfloNodeProcesses();
    for (const f of ["OfloNode.exe", "oflo-node.exe", "app.ico"]) {
      const s = join(builtDistNode, f);
      if (existsSync(s)) copyFileSync(s, join(installDir, f));
    }
    copyCleanServerModeDir(join(builtDistNode, "server-mode"), join(installDir, "server-mode"));
  }

  return {
    installedVia: "source",
    ofloNodeExe: existsSync(join(installDir, "OfloNode.exe")) ? join(installDir, "OfloNode.exe") : null,
    daemonExe: existsSync(join(installDir, "oflo-node.exe")) ? join(installDir, "oflo-node.exe") : null,
    serverModeDir: existsSync(join(installDir, "server-mode", "server-mode.ps1"))
      ? join(installDir, "server-mode")
      : null,
  };
}

async function installFromReleaseZip(asset, installDir, localAideBinDir, pinnedTarget = null) {
  const workDir = join(tmpdir(), `offload-release-${process.pid}-${randomBytes(4).toString("hex")}`);
  const zipPath = join(workDir, asset.assetName);
  const stageDir = join(workDir, "extracted");
  mkdirSync(stageDir, { recursive: true });

  try {
    console.log(`[1/4] Downloading ${asset.assetName} (${asset.tagName})...`);
    const resp = await fetch(asset.downloadUrl, {
      headers: { "User-Agent": `offload-ai/${VERSION}` },
      redirect: "follow",
      signal: AbortSignal.timeout(300_000),
    });
    if (!resp.ok) {
      throw new Error(`Release download failed (${resp.status} ${resp.statusText})`);
    }
    const buf = Buffer.from(await resp.arrayBuffer());
    if (buf.length === 0) {
      throw new Error("Downloaded release archive is empty");
    }
    writeFileSync(zipPath, buf);
    const mb = (buf.length / (1024 * 1024)).toFixed(2);
    console.log(`      Downloaded ${mb} MB. Extracting to ${installDir}...`);

    const expand = runPowerShell(
      [
        "-Command",
        "Expand-Archive -LiteralPath $env:OFLO_ZIP_PATH -DestinationPath $env:OFLO_STAGE_DIR -Force",
      ],
      {
        capture: true,
        env: { OFLO_ZIP_PATH: zipPath, OFLO_STAGE_DIR: stageDir },
      }
    );
    if (expand.status !== 0) {
      throw new Error(`Expand-Archive failed: ${(expand.stderr || expand.stdout || "").trim()}`);
    }

    const extractedFiles = walkFiles(stageDir);
    const byName = new Map();
    let extractedServerModeDir = null;
    for (const file of extractedFiles) {
      const base = file.split(/[\\/]/).pop().toLowerCase();
      if (!byName.has(base)) byName.set(base, file);
      if (base === "server-mode.ps1" && !extractedServerModeDir) {
        extractedServerModeDir = dirname(file);
      }
    }

    const distDir = join(installDir, "dist");
    const rustBinDir = join(installDir, "rust", "bin");
    mkdirSync(distDir, { recursive: true });
    mkdirSync(rustBinDir, { recursive: true });
    mkdirSync(localAideBinDir, { recursive: true });

    // Stop running Oflo GUI and helper daemons before overwriting dist/Oflo.exe or rust/bin/*.exe.
    stopRunningOfloProcesses();

    const ofloExeSrc = byName.get("oflo.exe");
    const targetExe = join(distDir, "Oflo.exe");
    if (ofloExeSrc) {
      copyFileWithRetry(ofloExeSrc, targetExe);
      const monitorDistExe = join(installDir, "local-aide", "monitor", "dist", "Oflo.exe");
      if (existsSync(monitorDistExe) || pinnedTarget?.isMonitorDist) {
        copyFileWithRetry(ofloExeSrc, monitorDistExe);
      }
      if (pinnedTarget?.isFlat && pinnedTarget.exePath && resolve(pinnedTarget.exePath) !== resolve(targetExe)) {
        copyFileWithRetry(ofloExeSrc, pinnedTarget.exePath);
      }
      const defaultHomeExe = join(getDefaultInstallDir(), "dist", "Oflo.exe");
      if (existsSync(defaultHomeExe) && resolve(defaultHomeExe) !== resolve(targetExe)) {
        copyFileWithRetry(ofloExeSrc, defaultHomeExe);
      }
    }

    const iconSrc =
      byName.get("app.ico") || join(PACKAGE_ROOT, "local-aide", "monitor", "Assets", "app.ico");
    if (existsSync(iconSrc)) {
      copyFileSync(iconSrc, join(distDir, "app.ico"));
      const monitorDistDir = join(installDir, "local-aide", "monitor", "dist");
      if (existsSync(monitorDistDir)) {
        copyFileSync(iconSrc, join(monitorDistDir, "app.ico"));
      }
    }

    for (const binName of RUST_BIN_NAMES) {
      const src = byName.get(binName.toLowerCase());
      if (!src) continue;
      for (const destDir of [rustBinDir, localAideBinDir]) {
        const dest = join(destDir, binName);
        const res = copyBinarySkipIfIdentical(src, dest);
        if (res.locked) {
          console.warn(`      Warning: ${dest} is in use; skipped overwrite (${res.error}).`);
        }
      }
    }

    // CUDA fatbins live under rust/bin/fatbins/<arch>/*.fatbin and are required by oflo-engine.
    const fatbinFiles = extractedFiles.filter((file) => /\.fatbin$/i.test(file));
    if (fatbinFiles.length > 0) {
      const fatbinsRoot = (() => {
        for (const file of fatbinFiles) {
          let dir = dirname(file);
          while (dir && dir !== dirname(dir)) {
            if (basename(dir).toLowerCase() === "fatbins") return dir;
            dir = dirname(dir);
          }
        }
        return null;
      })();
      if (fatbinsRoot && existsSync(fatbinsRoot)) {
        for (const destDir of [join(rustBinDir, "fatbins"), join(localAideBinDir, "fatbins")]) {
          mkdirSync(destDir, { recursive: true });
          cpSync(fatbinsRoot, destDir, { recursive: true, force: true });
        }
      }
    }

    // Ensure harnesses.json and helper scripts exist inside installDir for oflo-mcp.exe discovery.
    const harnessesSrc = byName.get("harnesses.json") || join(PACKAGE_ROOT, "harnesses.json");
    if (existsSync(harnessesSrc)) {
      copyFileSync(harnessesSrc, join(installDir, "harnesses.json"));
    }
    const scriptsDir = join(installDir, "scripts");
    for (const scriptName of [
      "build-oflo.ps1",
      "build-oflo-node.ps1",
      "build-rust.ps1",
      "register-startup.ps1",
      "reset-server-backend.ps1",
      "install-dependencies.ps1",
      "package-github-release.ps1",
    ]) {
      const src = byName.get(scriptName.toLowerCase()) || join(PACKAGE_ROOT, "scripts", scriptName);
      if (existsSync(src)) {
        mkdirSync(scriptsDir, { recursive: true });
        copyFileSync(src, join(scriptsDir, scriptName));
      }
    }

    for (const rootAsset of ["Install-Oflo-Dependencies.bat", "DEPENDENCIES.md", "package.json"]) {
      const stagedRoot = join(stageDir, rootAsset);
      const src = existsSync(stagedRoot) ? stagedRoot : join(PACKAGE_ROOT, rootAsset);
      if (existsSync(src)) {
        copyFileSync(src, join(installDir, rootAsset));
      }
    }
    const stagedCli = join(stageDir, "bin", "offload.mjs");
    const cliSrc = existsSync(stagedCli) ? stagedCli : join(PACKAGE_ROOT, "bin", "offload.mjs");
    if (existsSync(cliSrc)) {
      const cliDir = join(installDir, "bin");
      mkdirSync(cliDir, { recursive: true });
      copyFileSync(cliSrc, join(cliDir, "offload.mjs"));
    }

    if (extractedServerModeDir) {
      copyCleanServerModeDir(extractedServerModeDir, join(installDir, "server-mode"));
    }

    // Copy full bundled dependency subtrees when present in the release archive
    for (const relSubdir of [
      join("local-aide", "engine"),
      join("local-aide", "scripts"),
      join("local-aide", "training-staging"),
      "graphify",
      "training-cluster",
    ]) {
      const stagedSub = join(stageDir, relSubdir);
      if (existsSync(stagedSub)) {
        const destSub = join(installDir, relSubdir);
        mkdirSync(destSub, { recursive: true });
        cpSync(stagedSub, destSub, { recursive: true, force: true });
      }
    }

    const trainingStagingTarget = join(installDir, "local-aide", "training-staging");
    for (const trainFile of [
      "cluster_trainer.py",
      "continuous_trainer.py",
      "train_lora.py",
      "run-training.ps1",
      "setup-venv.ps1",
      "requirements-training.txt",
    ]) {
      const src = byName.get(trainFile);
      if (src) {
        mkdirSync(trainingStagingTarget, { recursive: true });
        copyFileSync(src, join(trainingStagingTarget, trainFile));
      }
    }

    return {
      installedVia: "release-zip",
      tagName: asset.tagName,
      ofloExe: existsSync(targetExe) ? targetExe : null,
      mcpExe: existsSync(join(rustBinDir, "oflo-mcp.exe"))
        ? join(rustBinDir, "oflo-mcp.exe")
        : join(localAideBinDir, "oflo-mcp.exe"),
    };
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

function installFromSource(installDir, opts) {
  console.log(`[1/4] Building Offload from source in ${installDir}...`);
  const buildScript = join(installDir, "scripts", "build-oflo.ps1");

  if (existsSync(join(installDir, ".git"))) {
    console.log("      Updating existing git checkout...");
    const pull = spawnSync("git", ["-C", installDir, "pull", "--ff-only"], { stdio: "inherit" });
    if (pull.status !== 0) {
      throw new Error(`git pull failed in ${installDir} (exit ${pull.status ?? 1})`);
    }
  } else if (!existsSync(buildScript)) {
    mkdirSync(dirname(installDir), { recursive: true });
    console.log(`      Cloning ${REPO_URL}...`);
    const clone = spawnSync("git", ["clone", "--depth", "1", REPO_URL, installDir], {
      stdio: "inherit",
    });
    if (clone.status !== 0) {
      throw new Error(`git clone failed (exit ${clone.status ?? 1}). Ensure git is installed.`);
    }
  }

  if (!existsSync(buildScript)) {
    throw new Error(`Build script not found at ${buildScript}`);
  }

  const psArgs = ["-File", buildScript];
  if (opts.noStartup) psArgs.push("-SkipStartupRegistration");
  const build = runPowerShell(psArgs, { cwd: installDir, windowsHide: false });
  if (build.status !== 0) {
    throw new Error(`scripts/build-oflo.ps1 failed (exit ${build.status ?? 1})`);
  }

  return {
    installedVia: "source",
    launchedByBuildScript: true,
    ofloExe: findOfloGuiBinary(installDir),
    mcpExe: findOfloMcpBinary(installDir),
  };
}

async function pingLocalRoutingDaemon(stateDir, routingObj) {
  const customUrl = process.env.OFLO_CONTROL_URL?.trim();
  // Never poke the host's live Oflo tray app when LOCAL_AIDE_STATE_DIR is isolated in tests
  // unless an explicit OFLO_CONTROL_URL is supplied.
  if (!customUrl && hasStateDirOverride()) {
    return { attempted: false, synced: false, reason: "isolated-state-dir" };
  }

  const baseUrl = (customUrl || "http://127.0.0.1:11435").replace(/\/+$/, "");
  const headers = { "Content-Type": "application/json" };
  const tokenPath = join(stateDir, "gateway-token.txt");
  if (existsSync(tokenPath)) {
    try {
      const token = readFileSync(tokenPath, "utf8").trim();
      if (token) headers.Authorization = `Bearer ${token}`;
    } catch {
      // Best-effort token read.
    }
  }

  try {
    const resp = await fetch(`${baseUrl}/oflo/routing`, {
      method: "POST",
      headers,
      body: JSON.stringify(routingObj),
      signal: AbortSignal.timeout(900),
    });
    return { attempted: true, synced: resp.ok, status: resp.status };
  } catch {
    return { attempted: true, synced: false, reason: "unreachable" };
  }
}

async function probeHttpReachable(url, timeoutMs = 800) {
  try {
    const resp = await fetch(url, { signal: AbortSignal.timeout(timeoutMs) });
    return { reachable: true, ok: resp.ok, status: resp.status };
  } catch {
    return { reachable: false, ok: false, status: null };
  }
}

function parseInstallFlags(args) {
  const opts = {
    role: null,
    node: false,
    route: "medium",
    routeExplicit: false,
    dir: getDefaultInstallDir(),
    dirExplicit: false,
    overwrite: false,
    fromSource: false,
    noLaunch: false,
    noStartup: false,
    noServerMode: false,
    connectAll: false,
    dryRun: false,
    yes: false,
    json: false,
    help: false,
  };

  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i];
    if (arg === "--help" || arg === "-h") {
      opts.help = true;
    } else if (arg === "--node") {
      opts.node = true;
    } else if (arg === "--overwrite") {
      opts.overwrite = true;
    } else if (arg === "--from-source") {
      opts.fromSource = true;
    } else if (arg === "--no-launch") {
      opts.noLaunch = true;
    } else if (arg === "--no-startup") {
      opts.noStartup = true;
    } else if (arg === "--no-server-mode") {
      opts.noServerMode = true;
    } else if (arg === "--connect-all") {
      opts.connectAll = true;
    } else if (arg === "--dry-run") {
      opts.dryRun = true;
    } else if (arg === "--yes" || arg === "-y") {
      opts.yes = true;
    } else if (arg === "--json") {
      opts.json = true;
    } else if (arg === "--role" || arg.startsWith("--role=")) {
      const val = arg.includes("=") ? arg.slice(arg.indexOf("=") + 1) : args[++i];
      const normRole = normalizeRole(val);
      if (!val || !normRole) {
        throw new CliUsageError(
          `Invalid --role "${val ?? ""}". Expected one of: standalone, server, client, cluster, node.`
        );
      }
      opts.role = val;
      if (normRole === "Node") {
        opts.node = true;
      }
    } else if (arg === "--route" || arg.startsWith("--route=")) {
      const val = arg.includes("=") ? arg.slice(arg.indexOf("=") + 1) : args[++i];
      const norm = normalizeRouteMode(val);
      if (!norm) {
        throw new CliUsageError(
          `Invalid --route "${val ?? ""}". Expected one of: ${VALID_ROUTE_MODES.join(", ")}.`
        );
      }
      opts.route = norm;
      opts.routeExplicit = true;
    } else if (arg === "--dir" || arg.startsWith("--dir=")) {
      const val = arg.includes("=") ? arg.slice(arg.indexOf("=") + 1) : args[++i];
      if (!val || val.startsWith("-")) {
        throw new CliUsageError("Missing path value for --dir.");
      }
      opts.dir = val;
      opts.dirExplicit = true;
    } else {
      throw new CliUsageError(`Unknown option "${arg}". Run "offload --help" for usage.`);
    }
  }

  if (opts.node) {
    if (opts.role && normalizeRole(opts.role) !== "Node") {
      throw new CliUsageError(
        `Cannot combine --node with --role "${opts.role}". Dedicated cluster node mode always uses role "Node".`
      );
    }
    if (opts.connectAll) {
      throw new CliUsageError(
        "--connect-all is not supported in dedicated --node appliance mode (OfloNode installs without AI harness wiring)."
      );
    }
    opts.role = "node";
    if (!opts.dirExplicit) {
      opts.dir = getDefaultNodeInstallDir();
    }
  }
  return opts;
}

class CliUsageError extends Error {
  constructor(message) {
    super(message);
    this.exitCode = 2;
  }
}

async function cmdInstallNode(opts, action = "install") {
  const target = resolveTargetInstall(opts, "node");
  const installDir = target.installDir;
  const stateDir = getStateDir();
  if (target.detectedFrom) {
    console.log(
      `[0/4] Detected ${target.detectedFrom}-pinned OfloNode (${target.pinned?.exePath}) -> overwriting ${installDir}`
    );
  }

  let acquired = null;
  if (!opts.fromSource) {
    let asset = null;
    try {
      asset = await fetchLatestReleaseAsset(NODE_RELEASE_ASSET_NAME);
    } catch {
      asset = null;
    }
    if (asset) {
      acquired = await installNodeFromReleaseZip(asset, installDir);
    } else {
      console.log(
        `[1/4] Prebuilt ${NODE_RELEASE_ASSET_NAME} not found on GitHub Releases; falling back to scripts/build-oflo-node.ps1...`
      );
      acquired = installNodeFromSource(installDir, opts);
    }
  } else {
    acquired = installNodeFromSource(installDir, opts);
  }

  // Step 2: Write minimal dedicated Node config (zero AI harness wiring) & Aggressive ClusterAppliance server-mode.local.json
  console.log(`[2/4] Configuring OfloNode state (${join(stateDir, "oflo-config.json")})...`);
  const saved = updateOfloConfig(stateDir, (draft) => {
    draft.role = "Node";
    if (!Array.isArray(draft.connectedHarnesses)) {
      draft.connectedHarnesses = [];
    }
  });
  const serverModeDir = acquired.serverModeDir || join(installDir, "server-mode");
  let smCfgPath = null;
  if (existsSync(join(serverModeDir, "server-mode.ps1"))) {
    smCfgPath = writeNodeServerModeLocalConfig(serverModeDir);
  }
  console.log(
    `      role=${saved.config.role}  config=v${saved.config.configVersion}` +
      (smCfgPath ? `  serverMode=Aggressive+ClusterAppliance (${smCfgPath})` : "")
  );

  // Record initial auto-update baseline so OfloNode tracks same-version hotfixes & paired LAN pushes cleanly
  const nodeUpdateStatePath = join(stateDir, "autoupdate-node-state.json");
  const installedVersion = String(acquired.tagName || VERSION).replace(/^v/i, "").trim() || VERSION;
  writeFileAtomic(
    nodeUpdateStatePath,
    JSON.stringify(
      {
        installedVersion,
        installedSha256: acquired.assetSha256 || "",
        lastSource: action === "update" ? "npm-update" : "npm-install",
        lastStatus: `Installed OfloNode v${installedVersion} (auto-update + paired LAN push active)`,
        lastError: "",
        lastUpdatedUtc: new Date().toISOString(),
      },
      null,
      2
    ) + "\n"
  );

  // Step 3: Self-test oflo-node.exe + OfloNode.exe & apply Oflo Proprietary Server Mode (Aggressive + ClusterAppliance)
  const daemonExe = acquired.daemonExe || join(installDir, "oflo-node.exe");
  if (existsSync(daemonExe)) {
    console.log(`[3/4] Running self-test (${daemonExe})...`);
    let st = spawnSync(daemonExe, ["--self-test"], {
      stdio: ["ignore", "pipe", "pipe"],
      encoding: "utf8",
      env: { ...process.env, LOCAL_AIDE_STATE_DIR: stateDir },
      windowsHide: true,
    });
    // Exit 0xC0000135 (-1073741515 / 3221225781) = missing Microsoft VC++ 2015-2022 Redistributable (vcruntime140.dll)
    if (st.status === 3221225781 || st.status === -1073741515) {
      console.warn("      Missing Visual C++ 2015-2022 Runtime (vcruntime140.dll); installing automatically via winget...");
      runPowerShell(
        [
          "-Command",
          "winget install -e --id Microsoft.VCRedist.2015+.x64 --silent --accept-package-agreements --accept-source-agreements",
        ],
        { capture: false }
      );
      st = spawnSync(daemonExe, ["--self-test"], {
        stdio: ["ignore", "pipe", "pipe"],
        encoding: "utf8",
        env: { ...process.env, LOCAL_AIDE_STATE_DIR: stateDir },
        windowsHide: true,
      });
    }
    if (st.status !== 0) {
      console.warn(
        `      Warning: oflo-node.exe --self-test exited ${st.status ?? 1}: ${(st.stderr || st.stdout || "").trim()}`
      );
    } else {
      console.log("      oflo-node.exe --self-test passed.");
    }
  } else {
    console.log("[3/4] Note: oflo-node.exe not found; skipping self-test.");
  }

  const ofloNodeSelfTestExe = acquired.ofloNodeExe || join(installDir, "OfloNode.exe");
  if (existsSync(ofloNodeSelfTestExe)) {
    const uiSt = spawnSync(ofloNodeSelfTestExe, ["--self-test"], {
      stdio: ["ignore", "pipe", "pipe"],
      encoding: "utf8",
      cwd: installDir,
      env: { ...process.env, LOCAL_AIDE_STATE_DIR: stateDir },
      windowsHide: true,
    });
    if (uiSt.status !== 0) {
      console.warn(
        `      Warning: OfloNode.exe --self-test exited ${uiSt.status ?? 1} (continuing to launch): ${(uiSt.stderr || uiSt.stdout || "").trim()}`
      );
    } else {
      console.log("      OfloNode.exe --self-test passed (auto-updater & remote LAN push ready).");
    }
  }

  // Ensure Windows Firewall allows paired private LAN & direct Ethernet cluster ports (no-op if non-elevated)
  runPowerShell(
    [
      "-Command",
      "$sub = @('10.0.0.0/8','172.16.0.0/12','192.168.0.0/16','169.254.0.0/16'); " +
        "@(11438,11440,11442,29500,50052) | ForEach-Object { " +
        "if (-not (Get-NetFirewallRule -DisplayName \"Oflo Cluster TCP $_\" -ErrorAction SilentlyContinue)) { " +
        "New-NetFirewallRule -DisplayName \"Oflo Cluster TCP $_\" -Direction Inbound -Action Allow -Protocol TCP -LocalPort $_ -RemoteAddress $sub -Profile Any -ErrorAction SilentlyContinue | Out-Null } }; " +
        "if (-not (Get-NetFirewallRule -DisplayName 'Oflo Discovery UDP 11437' -ErrorAction SilentlyContinue)) { " +
        "New-NetFirewallRule -DisplayName 'Oflo Discovery UDP 11437' -Direction Inbound -Action Allow -Protocol UDP -LocalPort 11437 -RemoteAddress $sub -Profile Any -ErrorAction SilentlyContinue | Out-Null }",
    ],
    { capture: true }
  );

  const smScript = join(serverModeDir, "server-mode.ps1");
  if (!opts.noServerMode && existsSync(smScript)) {
    console.log("      Applying Oflo Proprietary Server Mode (Aggressive + ClusterAppliance)...");
    const smRes = runPowerShell(
      [
        "-File",
        smScript,
        "-Action",
        "Apply",
        "-Level",
        "Aggressive",
        "-ClusterAppliance",
        "-ForceHost",
      ],
      { cwd: serverModeDir, capture: true }
    );
    if (smRes.status === 0) {
      console.log("      Server Mode Aggressive + ClusterAppliance active (baseline-snapshot.json preserved).");
    } else {
      console.warn(
        `      Warning: Server Mode Apply requires Administrator privileges (exit ${smRes.status ?? 1}). Run elevated:`
      );
      console.warn(
        `        powershell -NoProfile -ExecutionPolicy Bypass -File "${smScript}" -Action Apply -Level Aggressive -ClusterAppliance -ForceHost`
      );
    }
  } else if (opts.noServerMode) {
    console.log("      Skipping Server Mode apply (--no-server-mode).");
  }

  // Step 4: Register OfloNode startup & launch
  const ofloNodeExe = acquired.ofloNodeExe || join(installDir, "OfloNode.exe");
  if (existsSync(ofloNodeExe)) {
    if (!opts.noStartup) {
      console.log("[4/4] Registering Windows Startup (HKCU\\...\\Run\\OfloNode)...");
      registerNodeWindowsStartup(ofloNodeExe);
    } else {
      console.log("[4/4] Skipping Windows Startup registration (--no-startup).");
    }
    if (!opts.noLaunch) {
      console.log(`      Launching ${ofloNodeExe}...`);
      launchOfloDetached(ofloNodeExe);
    }
  } else {
    console.log("[4/4] Note: OfloNode.exe not found in install directory; skipping startup/launch.");
  }

  console.log("");
  console.log(`[ OK ] OfloNode dedicated cluster appliance v${VERSION} ready (${installDir})`);
  console.log("Rollback desktop baseline anytime with:");
  console.log(`  powershell -NoProfile -ExecutionPolicy Bypass -File "${join(serverModeDir, "restore-server-mode.ps1")}"`);
  return 0;
}

async function cmdInstallOrUpdate(args, action = "install") {
  const opts = parseInstallFlags(args);
  if (opts.help) {
    printHelp();
    return 0;
  }

  if (opts.dryRun) {
    const plan = buildInstallPlan(opts, action);
    console.log(JSON.stringify(plan, null, 2));
    return 0;
  }

  if (process.platform !== "win32") {
    console.error(
      `Offload native desktop & Rust binary installer currently targets Windows (win32); detected ${process.platform}.`
    );
    return 1;
  }

  if (isNodeApplianceMode(opts)) {
    return cmdInstallNode(opts, action);
  }

  const target = resolveTargetInstall(opts, "oflo");
  const installDir = target.installDir;
  const stateDir = getStateDir();
  const localAideBinDir = getLocalAideBinDir();
  if (target.detectedFrom) {
    console.log(
      `[0/4] Detected ${target.detectedFrom}-pinned Oflo (${target.pinned?.exePath}) -> overwriting ${installDir}`
    );
  }

  let acquired = null;
  if (!opts.fromSource) {
    let asset = null;
    try {
      asset = await fetchLatestReleaseAsset();
    } catch {
      asset = null;
    }
    if (asset) {
      acquired = await installFromReleaseZip(asset, installDir, localAideBinDir, target.pinned);
    } else {
      console.log(
        `[1/4] Prebuilt ${RELEASE_ASSET_NAME} not found on GitHub Releases; falling back to source build...`
      );
      acquired = installFromSource(installDir, opts);
    }
  } else {
    acquired = installFromSource(installDir, opts);
  }

  // Step 2: Safely initialize/update oflo-config.json (never clobbering LAN pairing/harnesses/training!)
  console.log(`[2/4] Updating ${join(stateDir, "oflo-config.json")}...`);
  const mappedRole = opts.role ? normalizeRole(opts.role) : null;
  const saved = updateOfloConfig(stateDir, (draft, existed) => {
    if (mappedRole) {
      draft.role = mappedRole;
    } else if (!existed || !draft.role) {
      draft.role = "Standalone";
    }
    const modeOverride = opts.routeExplicit ? opts.route : existed ? null : opts.route;
    draft.routing = normalizeRoutingConfig(draft.routing, modeOverride);
  });
  console.log(
    `      role=${saved.config.role}  route=${saved.config.routing.mode}  config=v${saved.config.configVersion}` +
      (saved.changed ? "" : " (unchanged)")
  );

  // Step 3: Self-test & optional --connect-all
  const mcpExe = acquired.mcpExe && existsSync(acquired.mcpExe)
    ? acquired.mcpExe
    : findOfloMcpBinary(installDir);
  if (mcpExe) {
    console.log(`[3/4] Running self-test (${mcpExe})...`);
    const childEnv = {
      ...process.env,
      LOCAL_AIDE_STATE_DIR: stateDir,
      OFLO_REPO_ROOT: installDir,
    };
    const selfTest = spawnSync(mcpExe, ["--self-test"], {
      stdio: ["ignore", "pipe", "pipe"],
      encoding: "utf8",
      env: childEnv,
      windowsHide: true,
    });
    if (selfTest.status !== 0) {
      throw new Error(
        `oflo-mcp.exe --self-test failed (exit ${selfTest.status ?? 1}): ${(selfTest.stderr || selfTest.stdout || "").trim()}`
      );
    }
    console.log("      oflo-mcp.exe --self-test passed.");

    if (opts.connectAll) {
      console.log("      Connecting all detected AI harnesses...");
      const conn = spawnSync(mcpExe, ["connect", "all"], {
        stdio: "inherit",
        env: childEnv,
        windowsHide: true,
      });
      if (conn.status !== 0) {
        console.warn(`      Warning: connect all exited with code ${conn.status ?? 1}.`);
      }
    }
  } else {
    console.log("[3/4] Note: oflo-mcp.exe not found yet; skipping self-test.");
  }

  // Step 4: Windows Startup registration & detached launch
  const ofloExe = acquired.ofloExe && existsSync(acquired.ofloExe)
    ? acquired.ofloExe
    : findOfloGuiBinary(installDir);
  if (ofloExe) {
    if (!opts.noStartup) {
      console.log("[4/4] Registering Windows Startup (HKCU\\...\\Run\\Oflo)...");
      registerWindowsStartup(ofloExe);
    } else {
      console.log("[4/4] Skipping Windows Startup registration (--no-startup).");
    }
    if (!opts.noLaunch && !acquired.launchedByBuildScript) {
      console.log(`      Launching ${ofloExe}...`);
      launchOfloDetached(ofloExe);
    }
  } else {
    console.log("[4/4] Note: Oflo.exe not found in install directory; skipping startup/launch.");
  }

  console.log("");
  console.log(`[ OK ] Offload v${VERSION} ready (${installDir})`);
  if (!opts.connectAll) {
    console.log("Next steps:");
    console.log("  offload connect all       Connect detected AI harnesses (14 supported)");
    console.log("  offload route medium      Switch routing mode (low | medium | aggressive)");
    console.log("  offload status            Inspect local GPU, LAN pairing & harnesses");
  }
  return 0;
}

function formatRouteTable(activeMode) {
  const lines = [
    "",
    "  MODE         BEHAVIOR",
    "  -----------  -----------------------------------------------------------------------",
  ];
  for (const mode of VALID_ROUTE_MODES) {
    const marker = mode === activeMode ? "*" : " ";
    const spec = ROUTING_MODE_SPECS[mode];
    const tag = `${marker} ${mode.padEnd(10)}`;
    lines.push(` ${tag}  ${spec.label}`);
    lines.push(`               Local: ${spec.local}`);
    lines.push(`               Cloud: ${spec.cloud}`);
  }
  return lines.join("\n");
}

async function cmdRoute(args) {
  let jsonOut = false;
  const positional = [];
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i];
    if (arg === "--help" || arg === "-h") {
      printHelp();
      return 0;
    } else if (arg === "--json") {
      jsonOut = true;
    } else if (arg.startsWith("-")) {
      throw new CliUsageError(`Unknown flag "${arg}" for "offload route".`);
    } else {
      positional.push(arg);
    }
  }

  if (positional.length > 1) {
    throw new CliUsageError("Usage: offload route [low|medium|aggressive] [--json]");
  }

  const stateDir = getStateDir();

  // Read-only mode when no arg supplied
  if (positional.length === 0) {
    const loaded = loadOfloConfig(stateDir);
    const routing = normalizeRoutingConfig(loaded.config.routing);
    if (jsonOut) {
      console.log(
        JSON.stringify(
          {
            ok: true,
            mode: routing.mode,
            routing,
            configExists: loaded.exists,
            configPath: loaded.configPath,
            configVersion: loaded.config.configVersion ?? 1,
          },
          null,
          2
        )
      );
      return 0;
    }
    console.log(`Offload Routing Mode: ${routing.mode}`);
    console.log(
      `Policy: autoEscalateOnFailure=${routing.autoEscalateOnFailure}  maxLocalRetries=${routing.maxLocalRetries}  zeroLlmAlwaysOn=${routing.zeroLlmAlwaysOn}`
    );
    console.log(`Config: ${loaded.configPath}${loaded.exists ? "" : " (default; not written yet)"}`);
    console.log(formatRouteTable(routing.mode));
    return 0;
  }

  const requestedRaw = positional[0];
  const mode = normalizeRouteMode(requestedRaw);
  if (!mode) {
    throw new CliUsageError(
      `Invalid routing mode "${requestedRaw}". Expected one of: ${VALID_ROUTE_MODES.join(", ")}.`
    );
  }

  const saved = updateOfloConfig(stateDir, (draft) => {
    draft.routing = normalizeRoutingConfig(draft.routing, mode);
  });

  const daemon = await pingLocalRoutingDaemon(stateDir, saved.config.routing);

  if (jsonOut) {
    console.log(
      JSON.stringify(
        {
          ok: true,
          mode: saved.config.routing.mode,
          changed: saved.changed,
          configVersion: saved.config.configVersion,
          configPath: saved.configPath,
          routing: saved.config.routing,
          daemon,
        },
        null,
        2
      )
    );
    return 0;
  }

  const verb = saved.changed ? "updated to" : "unchanged at";
  const syncNote = daemon.synced ? " (live daemon synced)" : "";
  console.log(
    `[ OK ] Routing mode ${verb} ${saved.config.routing.mode} (config v${saved.config.configVersion})${syncNote}`
  );
  console.log(`       ${ROUTING_MODE_SPECS[mode].label} — ${ROUTING_MODE_SPECS[mode].local}`);
  return 0;
}

function delegateToMcp(subcommand, args) {
  const mcpExe = findOfloMcpBinary();
  if (!mcpExe) {
    console.error(
      `oflo-mcp.exe not found. Run "offload install" first to install Offload binaries.`
    );
    return 1;
  }
  const isNodeScript = /\.(mjs|cjs|js)$/i.test(mcpExe);
  const cmd = isNodeScript ? process.execPath : mcpExe;
  const cmdArgs = isNodeScript ? [mcpExe, subcommand, ...args] : [subcommand, ...args];
  const res = spawnSync(cmd, cmdArgs, {
    stdio: "inherit",
    env: {
      ...process.env,
      LOCAL_AIDE_STATE_DIR: getStateDir(),
      OFLO_REPO_ROOT: process.env.OFLO_REPO_ROOT?.trim() || PACKAGE_ROOT,
    },
    windowsHide: true,
  });
  return res.status ?? 1;
}

function printTrainHelp() {
  console.log(`offload train — Containerized multi-PC distributed training cluster

Usage:
  offload train up [options]       Start coordinator training run (Solo / 1F1B / Weighted DiLoCo)
  offload train join [options]     Join a running training cluster as a worker node
  offload train status [options]   Inspect live cluster training status and per-device telemetry
  offload train stop [options]     Stop active training cleanly and restore inference
  offload train doctor [options]   Verify hardware backend (CUDA/ROCm/XPU/MPS/CPU), NICs, Docker & firewall
  offload train export [options]   Export canonical PEFT adapter / merged BF16 / GGUF / Ollama model

All arguments are forwarded verbatim to "oflo-mcp train <subcommand> ...".`);
}

function cmdTrain(args) {
  if (args.length === 0 || args[0] === "--help" || args[0] === "-h" || args[0] === "help") {
    printTrainHelp();
    return 0;
  }
  const sub = String(args[0] || "").trim().toLowerCase();
  if (!VALID_TRAIN_SUBCOMMANDS.includes(sub)) {
    throw new CliUsageError(
      `Unknown train subcommand "${args[0]}". Expected one of: ${VALID_TRAIN_SUBCOMMANDS.join(", ")}.`
    );
  }
  return delegateToMcp("train", [sub, ...args.slice(1)]);
}

async function cmdStatus(args) {
  if (args.includes("--help") || args.includes("-h")) {
    printHelp();
    return 0;
  }
  const jsonOut = args.includes("--json");
  const mcpExe = findOfloMcpBinary();
  if (mcpExe && !jsonOut) {
    return delegateToMcp("status", args);
  }

  const stateDir = getStateDir();
  const loaded = loadOfloConfig(stateDir);
  const routing = normalizeRoutingConfig(loaded.config.routing);
  const routerProbe = await probeHttpReachable("http://127.0.0.1:11434/router/health");
  const routerFallback = routerProbe.reachable
    ? routerProbe
    : await probeHttpReachable("http://127.0.0.1:11434/api/tags");
  const monitorProbe = await probeHttpReachable("http://127.0.0.1:11435/health");

  const statusObj = {
    ok: true,
    version: VERSION,
    source: mcpExe ? "node-json-view" : "node-fallback",
    stateDir,
    configPath: loaded.configPath,
    configExists: loaded.exists,
    configVersion: loaded.config.configVersion ?? 1,
    role: loaded.config.role || "Standalone",
    routing,
    lanHost: loaded.config.lanHost || null,
    connectedHarnesses: Array.isArray(loaded.config.connectedHarnesses)
      ? loaded.config.connectedHarnesses
      : [],
    binaries: {
      ofloGui: findOfloGuiBinary(),
      ofloMcp: mcpExe,
    },
    probes: {
      router11434: routerFallback,
      monitor11435: monitorProbe,
    },
  };

  if (jsonOut) {
    console.log(JSON.stringify(statusObj, null, 2));
    return 0;
  }

  console.log(`Offload Status (v${VERSION} — fallback mode; oflo-mcp.exe not installed)`);
  console.log(`  State Dir   : ${stateDir}`);
  console.log(`  Config      : ${loaded.exists ? `v${statusObj.configVersion}` : "not initialized"}`);
  console.log(`  Role        : ${statusObj.role}`);
  console.log(`  Route Mode  : ${routing.mode}`);
  console.log(
    `  LAN Host    : ${statusObj.lanHost ? `${statusObj.lanHost.ip}:${statusObj.lanHost.routerPort}` : "none"}`
  );
  console.log(
    `  Harnesses   : ${statusObj.connectedHarnesses.length > 0 ? statusObj.connectedHarnesses.join(", ") : "none recorded"}`
  );
  console.log(`  Port :11434 : ${routerFallback.reachable ? `ONLINE (HTTP ${routerFallback.status})` : "OFFLINE"}`);
  console.log(`  Port :11435 : ${monitorProbe.reachable ? `ONLINE (HTTP ${monitorProbe.status})` : "OFFLINE"}`);
  return 0;
}

function isPidAlive(pid) {
  const num = Number(pid);
  if (!Number.isInteger(num) || num <= 0) return false;
  try {
    process.kill(num, 0);
    return true;
  } catch (err) {
    // EPERM means the process exists but belongs to another user/elevation level.
    return err?.code === "EPERM";
  }
}

function inspectStaleStateFiles(stateDir) {
  const stale = [];
  if (!stateDir || !existsSync(stateDir)) return stale;
  let entries = [];
  try {
    entries = readdirSync(stateDir, { withFileTypes: true });
  } catch {
    return stale;
  }
  const now = Date.now();
  for (const entry of entries) {
    if (!entry.isFile()) continue;
    const name = entry.name;
    const full = join(stateDir, name);
    const lower = name.toLowerCase();

    if (lower.endsWith(".lock") || lower.endsWith(".pid") || lower === "operation-in-progress.json") {
      let pid = null;
      let corrupt = false;
      try {
        const raw = readFileSync(full, "utf8").replace(/^\uFEFF/, "").trim();
        if (!raw) {
          corrupt = true;
        } else if (/^\d+$/.test(raw)) {
          pid = Number(raw);
        } else {
          const parsed = JSON.parse(raw);
          const candidate = parsed?.pid ?? parsed?.processId ?? parsed?.PID;
          if (Number.isInteger(Number(candidate)) && Number(candidate) > 0) {
            pid = Number(candidate);
          } else {
            corrupt = true;
          }
        }
      } catch {
        corrupt = true;
      }

      if (corrupt) {
        stale.push({ path: full, name, kind: "corrupt-lock", pid: null, reason: "corrupt/unparseable lock or PID file" });
      } else if (pid !== null && !isPidAlive(pid)) {
        stale.push({ path: full, name, kind: "stale-pid", pid, reason: `dead PID ${pid}` });
      }
      continue;
    }

    if (lower.endsWith(".tmp")) {
      let ageMs = 0;
      try {
        ageMs = now - statSync(full).mtimeMs;
      } catch {
        ageMs = 0;
      }
      const pidMatch = name.match(/\.(\d+)\.[0-9a-f]+\.tmp$/i);
      const tmpPid = pidMatch ? Number(pidMatch[1]) : null;
      if ((tmpPid !== null && !isPidAlive(tmpPid)) || ageMs > 5000) {
        stale.push({
          path: full,
          name,
          kind: "orphaned-tmp",
          pid: tmpPid,
          reason: tmpPid !== null ? `orphaned temp file from dead PID ${tmpPid}` : "orphaned .tmp file",
        });
      }
    }
  }
  return stale;
}

function inspectAndMaybeFixConfig(stateDir, fixMode) {
  const configPath = join(stateDir, "oflo-config.json");
  const bakPath = `${configPath}.bak`;

  if (!existsSync(configPath)) {
    if (existsSync(bakPath)) {
      try {
        const bakCfg = parseJsonObjectFile(bakPath);
        if (fixMode) {
          writeFileAtomic(configPath, JSON.stringify(bakCfg, null, 2) + "\n", { skipBak: true });
          return {
            ok: true,
            exists: true,
            configPath,
            config: bakCfg,
            fixed: true,
            fixAction: `Restored missing oflo-config.json from ${bakPath}`,
            detail: `${configPath} restored from valid .bak backup`,
            hint: null,
          };
        }
        return {
          ok: false,
          exists: false,
          configPath,
          config: bakCfg,
          fixed: false,
          detail: `${configPath} missing while valid .bak exists`,
          hint: 'Run "offload doctor --fix" to restore oflo-config.json from backup.',
        };
      } catch {
        // Ignore corrupt .bak when primary is absent; defaults apply.
      }
    }
    const def = buildDefaultOfloConfig();
    return {
      ok: true,
      exists: false,
      configPath,
      config: def,
      fixed: false,
      detail: `${configPath} not yet created (defaults: Standalone / ${def.routing.mode})`,
      hint: null,
    };
  }

  try {
    const parsed = parseJsonObjectFile(configPath);
    const routing = normalizeRoutingConfig(parsed.routing);
    return {
      ok: true,
      exists: true,
      configPath,
      config: parsed,
      fixed: false,
      detail: `${configPath} (role=${parsed.role || "Standalone"}, route=${routing.mode}, v${parsed.configVersion ?? 1})`,
      hint: null,
    };
  } catch (err) {
    if (!fixMode) {
      return {
        ok: false,
        exists: true,
        configPath,
        config: buildDefaultOfloConfig(),
        fixed: false,
        corrupt: true,
        detail: `Corrupt JSON in ${configPath}: ${err.message}`,
        hint: 'Run "offload doctor --fix" to recover from .bak or quarantine corrupt config and regenerate defaults.',
      };
    }

    const quarantined = quarantineCorruptJsonFile(configPath, 3);
    if (existsSync(bakPath)) {
      try {
        const recovered = parseJsonObjectFile(bakPath);
        writeFileAtomic(configPath, JSON.stringify(recovered, null, 2) + "\n", { skipBak: true });
        return {
          ok: true,
          exists: true,
          configPath,
          config: recovered,
          fixed: true,
          fixAction: `Recovered corrupt oflo-config.json from .bak (quarantined -> ${quarantined ? basename(quarantined) : "removed"})`,
          detail: `${configPath} recovered from .bak backup`,
          hint: null,
        };
      } catch {
        // .bak also corrupt; fall through to clean default regeneration.
      }
    }
    const fresh = buildDefaultOfloConfig();
    writeFileAtomic(configPath, JSON.stringify(fresh, null, 2) + "\n", { skipBak: true });
    return {
      ok: true,
      exists: true,
      configPath,
      config: fresh,
      fixed: true,
      fixAction: `Quarantined corrupt oflo-config.json (${quarantined ? basename(quarantined) : "removed"}) and regenerated clean default config`,
      detail: `${configPath} regenerated with clean defaults (v1)`,
      hint: null,
    };
  }
}

async function cmdDoctor(args) {
  let jsonOut = false;
  let fixMode = false;
  for (const arg of args) {
    if (arg === "--help" || arg === "-h") {
      printHelp();
      return 0;
    } else if (arg === "--json") {
      jsonOut = true;
    } else if (arg === "--fix") {
      fixMode = true;
    } else {
      throw new CliUsageError(`Unknown option "${arg}" for "offload doctor". Expected --fix or --json.`);
    }
  }

  const mcpExe = findOfloMcpBinary();
  if (mcpExe && !jsonOut && !fixMode) {
    const res = spawnSync(mcpExe, ["doctor", ...args], {
      stdio: ["ignore", "pipe", "pipe"],
      encoding: "utf8",
      env: { ...process.env, LOCAL_AIDE_STATE_DIR: getStateDir() },
      windowsHide: true,
    });
    const stderrText = res.stderr || "";
    const unknownSub = res.status === 2 && /unknown subcommand/i.test(stderrText);
    if (!unknownSub) {
      if (res.stdout) process.stdout.write(res.stdout);
      if (res.stderr) process.stderr.write(res.stderr);
      return res.status ?? 1;
    }
  }

  const stateDir = getStateDir();
  const fixes = [];
  const cfgCheck = inspectAndMaybeFixConfig(stateDir, fixMode);
  if (cfgCheck.fixed && cfgCheck.fixAction) {
    fixes.push(cfgCheck.fixAction);
  }

  // Inspect stale lock / PID / orphaned .tmp files in stateDir
  const staleFiles = inspectStaleStateFiles(stateDir);
  let remainingStale = staleFiles;
  if (fixMode && staleFiles.length > 0) {
    remainingStale = [];
    for (const item of staleFiles) {
      try {
        unlinkSync(item.path);
        fixes.push(`Removed ${item.kind} ${item.name} (${item.reason})`);
      } catch (err) {
        remainingStale.push({ ...item, error: err.message });
      }
    }
  }

  // Opportunistically clean stale *.old rename-aside binaries when --fix is enabled
  if (fixMode && !hasStateDirOverride()) {
    const binDir = getLocalAideBinDir();
    if (existsSync(binDir)) {
      try {
        for (const name of readdirSync(binDir)) {
          if (name.endsWith(".old")) {
            try {
              unlinkSync(join(binDir, name));
              fixes.push(`Removed stale rename-aside binary ${name}`);
            } catch {
              // Still locked by running process; skip safely.
            }
          }
        }
      } catch {}
    }
  }

  const guiExe = findOfloGuiBinary();
  const routerProbe = await probeHttpReachable("http://127.0.0.1:11434/router/health");
  const monitorProbe = await probeHttpReachable("http://127.0.0.1:11435/health");

  const nodeMajor = Number(process.versions.node.split(".")[0]);
  const checks = [
    {
      name: "node-version",
      ok: nodeMajor >= 18,
      severity: nodeMajor >= 18 ? "ok" : "error",
      detail: `Node.js v${process.versions.node} (requires >=18)`,
      hint: nodeMajor >= 18 ? null : "Upgrade Node.js to LTS >= 18 (winget install OpenJS.NodeJS.LTS).",
    },
    {
      name: "platform",
      ok: process.platform === "win32",
      severity: process.platform === "win32" ? "ok" : "warn",
      detail: process.platform,
      hint: process.platform === "win32" ? null : "Native desktop installer targets Windows (win32).",
    },
    {
      name: "oflo-config",
      ok: cfgCheck.ok,
      severity: cfgCheck.ok ? "ok" : "error",
      fixed: Boolean(cfgCheck.fixed),
      detail: cfgCheck.detail,
      hint: cfgCheck.hint,
    },
    {
      name: "stale-locks",
      ok: remainingStale.length === 0,
      severity: remainingStale.length === 0 ? "ok" : "warn",
      fixed: fixMode && staleFiles.length > 0 && remainingStale.length === 0,
      detail:
        remainingStale.length === 0
          ? staleFiles.length > 0
            ? `cleaned ${staleFiles.length} stale lock/PID/temp file(s)`
            : "no stale lock, PID, or temp files in state directory"
          : `${remainingStale.length} stale file(s): ${remainingStale.map((s) => `${s.name} (${s.reason})`).join(", ")}`,
      hint:
        remainingStale.length === 0
          ? null
          : 'Run "offload doctor --fix" to remove stale lock/PID/temp files automatically.',
    },
    {
      name: "oflo-gui-binary",
      ok: Boolean(guiExe),
      severity: guiExe ? "ok" : "warn",
      detail: guiExe || "Oflo.exe not found (run `offload install`)",
      hint: guiExe ? null : 'Run "offload install" to download and install Oflo.exe.',
    },
    {
      name: "oflo-mcp-binary",
      ok: Boolean(mcpExe),
      severity: mcpExe ? "ok" : "warn",
      detail: mcpExe || "oflo-mcp.exe not found (run `offload install`)",
      hint: mcpExe ? null : 'Run "offload install" to install oflo-mcp.exe.',
    },
    {
      name: "router-11434",
      ok: routerProbe.reachable,
      severity: routerProbe.reachable ? "ok" : "warn",
      detail: routerProbe.reachable ? `HTTP ${routerProbe.status}` : "not listening on 127.0.0.1:11434",
      hint: routerProbe.reachable ? null : "Start Oflo.exe or jstack-router.exe to bring up local router :11434.",
    },
    {
      name: "monitor-11435",
      ok: monitorProbe.reachable,
      severity: monitorProbe.reachable ? "ok" : "warn",
      detail: monitorProbe.reachable ? `HTTP ${monitorProbe.status}` : "not listening on 127.0.0.1:11435",
      hint: monitorProbe.reachable ? null : "Launch Oflo.exe to start the local monitor & control plane on :11435.",
    },
  ];

  const hasFatalError = checks.some((c) => !c.ok && c.severity === "error");
  const report = {
    ok: !hasFatalError,
    fixMode,
    version: VERSION,
    stateDir,
    fixes,
    checks,
  };

  if (jsonOut) {
    console.log(JSON.stringify(report, null, 2));
    return hasFatalError ? 1 : 0;
  }

  console.log(`Offload Doctor (v${VERSION}${fixMode ? " --fix" : ""})`);
  for (const c of checks) {
    const tag = c.ok ? (c.fixed ? "[FIX ]" : "[ OK ]") : c.severity === "error" ? "[FAIL]" : "[WARN]";
    console.log(`  ${tag} ${c.name.padEnd(16)} ${c.detail}`);
    if (!c.ok && c.hint) {
      console.log(`         Hint: ${c.hint}`);
    }
  }
  if (fixes.length > 0) {
    console.log("  Applied self-healing fixes:");
    for (const f of fixes) {
      console.log(`    - ${f}`);
    }
  }
  return hasFatalError ? 1 : 0;
}

function printHelp() {
  console.log(`offload v${VERSION} — Offload paid cloud LLM coding work to your local GPU

Usage:
  offload [install] [options]           Install Offload (default command)
  offload update [options]              Update binaries from latest Release or source
  offload route [low|medium|aggressive] View or switch 3-mode local routing policy
  offload train <up|join|status|stop|doctor|export> [args]
                                        Manage containerized multi-PC training cluster via oflo-mcp
  offload connect <harness|all>         Connect AI harness(es) via oflo-mcp.exe
  offload disconnect <harness|all>      Disconnect AI harness(es) via oflo-mcp.exe
  offload status [--json]               Inspect Oflo config, LAN routes & live ports
  offload doctor [--fix] [--json]       Run diagnostics (and --fix corrupt config / stale locks)
  offload --version | --help            Print version or this help

Install / Update Options:
  --node                                Dedicated cluster PC appliance mode (OfloNode + oflo-node.exe + server-mode/ only, Aggressive + ClusterAppliance ON by default)
  --role <standalone|server|client|cluster|node>
                                        Set node role (Standalone / Host / Client / Cluster / Node)
  --route <low|medium|aggressive>       Set initial routing mode (default: medium)
  --dir <path>                          Install directory (default: auto-detect taskbar/Start Menu pin, else ~/Offload or ~/OfloNode)
  --overwrite                           Stop running Oflo/OfloNode processes and overwrite the pinned installation in place
  --from-source                         Build from source via scripts/build-oflo.ps1 (or scripts/build-oflo-node.ps1 with --node)
  --connect-all                         Auto-connect all detected AI harnesses (desktop installs only)
  --no-server-mode                      Skip automatic Aggressive + ClusterAppliance Server Mode apply in --node mode
  --no-startup                          Skip Windows Startup registry entry
  --no-launch                           Skip launching Oflo.exe / OfloNode.exe after install
  --dry-run                             Print structured install plan JSON (no changes)
  --yes, -y                             Non-interactive mode

Quick Start:
  npx -y github:robloxbot012-wq/Oflo update
  npx -y github:robloxbot012-wq/Oflo update --node
  npx -y github:robloxbot012-wq/Oflo
  offload route medium
  offload connect all`);
}

async function main(argv) {
  if (argv.length === 0) {
    return cmdInstallOrUpdate([], "install");
  }

  const first = argv[0];
  if (first === "--version" || first === "-v" || first === "-V" || first === "version") {
    console.log(`offload ${VERSION}`);
    return 0;
  }
  if (first === "--help" || first === "-h" || first === "help") {
    printHelp();
    return 0;
  }

  if (first === "install") {
    return cmdInstallOrUpdate(argv.slice(1), "install");
  }
  if (first === "update") {
    return cmdInstallOrUpdate(argv.slice(1), "update");
  }
  if (first === "route") {
    return cmdRoute(argv.slice(1));
  }
  if (first === "train") {
    return cmdTrain(argv.slice(1));
  }
  if (first === "connect") {
    if (argv.slice(1).includes("--help") || argv.slice(1).includes("-h")) {
      printHelp();
      return 0;
    }
    return delegateToMcp("connect", argv.slice(1));
  }
  if (first === "disconnect") {
    if (argv.slice(1).includes("--help") || argv.slice(1).includes("-h")) {
      printHelp();
      return 0;
    }
    return delegateToMcp("disconnect", argv.slice(1));
  }
  if (first === "status") {
    return cmdStatus(argv.slice(1));
  }
  if (first === "doctor") {
    return cmdDoctor(argv.slice(1));
  }

  // Default subcommand is `install` when flags are passed directly (e.g. `offload --dry-run --role server`)
  if (first.startsWith("-")) {
    return cmdInstallOrUpdate(argv, "install");
  }

  throw new CliUsageError(`Unknown command "${first}". Run "offload --help" for usage.`);
}

function checkIsDirectRun() {
  if (typeof process.argv[1] !== "string" || !process.argv[1].trim()) return false;
  const norm = (p) => {
    let resolved = resolve(p);
    try {
      resolved = realpathSync(resolved);
    } catch {
      // Keep resolved path when target is virtual/unresolvable.
    }
    return process.platform === "win32" ? resolved.toLowerCase() : resolved;
  };
  return norm(process.argv[1]) === norm(__filename);
}

const isDirectRun = checkIsDirectRun();

export {
  APP_DISPLAY_NAME,
  APP_DISPLAY_VERSION,
  APP_USER_MODEL_ID,
  NODE_APP_DISPLAY_NAME,
  NODE_APP_USER_MODEL_ID,
  NODE_FIREWALL_PORTS,
  RUST_BIN_NAMES,
  VALID_TRAIN_SUBCOMMANDS,
  buildInstallPlan,
  buildNodeInstallPlan,
  buildNodeWindowsRegistrationSpec,
  buildWindowsRegistrationSpec,
  registerNodeWindowsStartup,
  registerWindowsStartup,
  resolveInstallDirFromShortcutTarget,
};

function getRemediationHint(err) {
  const msg = String(err?.message || err || "");
  const code = String(err?.code || "");
  if (err instanceof CliUsageError) return 'Run "offload --help" for valid commands and options.';
  if (/Unexpected token|JSON|Invalid JSON/i.test(msg)) {
    return 'Run "offload doctor --fix" to recover or regenerate a clean oflo-config.json.';
  }
  if (code === "EBUSY" || code === "EPERM" || code === "EACCES" || /access is denied|in use/i.test(msg)) {
    return 'Close any locked Oflo/IDE processes or run "offload doctor --fix" and retry.';
  }
  if (code === "ENOENT" || /not found/i.test(msg)) {
    return 'Run "offload install" to restore missing Offload binaries.';
  }
  return null;
}

if (isDirectRun) {
  try {
    const exitCode = await main(process.argv.slice(2));
    process.exitCode = exitCode;
  } catch (err) {
    console.error(`Error: ${err?.message || String(err)}`);
    const hint = getRemediationHint(err);
    if (hint) {
      console.error(`Hint: ${hint}`);
    }
    process.exitCode = typeof err?.exitCode === "number" ? err.exitCode : 1;
  }
}
