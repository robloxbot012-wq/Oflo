#!/usr/bin/env node
// Offload (Oflo) Zero-Dependency Cross-PC Installer & Controller CLI.
// Pure Node.js >= 18 builtins only — works via `npx github:robloxbot012-wq/Offload`,
// global npm install (`offload` / `oflo`), or directly inside a local checkout.

import { spawn, spawnSync } from "node:child_process";
import { createHash, randomBytes } from "node:crypto";
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  renameSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { homedir, hostname, tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);
const PACKAGE_ROOT = resolve(__dirname, "..");

const REPO_URL = "https://github.com/robloxbot012-wq/Offload.git";
const RELEASE_API_URL =
  process.env.OFLO_RELEASE_API_URL ||
  "https://api.github.com/repos/robloxbot012-wq/Offload/releases/latest";
const RELEASE_ASSET_NAME = "offload-win-x64.zip";

const VALID_ROUTE_MODES = Object.freeze(["low", "medium", "aggressive"]);
const ROLE_MAP = Object.freeze({
  standalone: "Standalone",
  server: "Host",
  host: "Host",
  client: "Client",
});
const VOLATILE_CONFIG_KEYS = new Set(["configVersion", "updatedUtc", "evaluatedUtc"]);
const RUST_BIN_NAMES = Object.freeze([
  "oflo-mcp.exe",
  "jstack-router.exe",
  "jstack-fast.exe",
  "jstack_graph_engine.dll",
]);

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

function loadOfloConfig(stateDir) {
  const configPath = join(stateDir, "oflo-config.json");
  if (!existsSync(configPath)) {
    return { exists: false, configPath, config: buildDefaultOfloConfig() };
  }
  const raw = readFileSync(configPath, "utf8").replace(/^\uFEFF/, "");
  const parsed = JSON.parse(raw);
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error(`Invalid JSON object in ${configPath}`);
  }
  return { exists: true, configPath, config: parsed };
}

function writeFileAtomic(filePath, content) {
  mkdirSync(dirname(filePath), { recursive: true });
  const tmpPath = `${filePath}.${process.pid}.${randomBytes(4).toString("hex")}.tmp`;
  try {
    writeFileSync(tmpPath, content, "utf8");
    try {
      renameSync(tmpPath, filePath);
    } catch {
      copyFileSync(tmpPath, filePath);
      rmSync(tmpPath, { force: true });
    }
  } finally {
    if (existsSync(tmpPath)) {
      try {
        rmSync(tmpPath, { force: true });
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

function copyBinarySkipIfIdentical(src, dest) {
  mkdirSync(dirname(dest), { recursive: true });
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
    copyFileSync(src, dest);
    return { copied: true, skipped: false };
  } catch (err) {
    return { copied: false, skipped: false, locked: true, error: err.message };
  }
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
      "foreach ($p in @('Oflo','LocalAideMonitor')) { Get-Process -Name $p -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue }; Start-Sleep -Milliseconds 400",
    ],
    { capture: true }
  );
}

const APP_DISPLAY_NAME = "Offload";
const APP_DISPLAY_VERSION = "2.1.0";
const APP_USER_MODEL_ID = "Offload.Desktop";
const APP_DESCRIPTION = "Offload — Local GPU AI Offloading & Training";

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
    startMenuShortcut: join(programsDir, "Offload.lnk"),
    staleShortcuts: [join(programsDir, "Oflo.lnk"), join(programsDir, "LocalAideMonitor.lnk")],
    appPaths: [
      "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\App Paths\\Offload.exe",
      "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\App Paths\\Oflo.exe",
    ],
    uninstallKey: "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\Offload",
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
        "$lnkPath = Join-Path $programsDir 'Offload.lnk'; " +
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
        "$uk = 'HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\Offload'; " +
        "if (-not (Test-Path -LiteralPath $uk)) { New-Item -Path $uk -Force | Out-Null }; " +
        "Set-ItemProperty -Path $uk -Name 'DisplayName' -Value 'Offload'; " +
        "Set-ItemProperty -Path $uk -Name 'DisplayIcon' -Value ($exe + ',0'); " +
        "Set-ItemProperty -Path $uk -Name 'Publisher' -Value 'Offload'; " +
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
        "[OfloAumid]::Set($lnkPath, $env:OFLO_APP_ID) " +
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
  const child = spawn(ofloExePath, [], {
    detached: true,
    stdio: "ignore",
    cwd: dirname(ofloExePath),
    windowsHide: false,
  });
  child.unref();
}

function buildInstallPlan(opts, action = "install") {
  const installDir = resolve(expandHome(opts.dir || getDefaultInstallDir()));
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
    stateDir,
    localAideBinDir,
    configPath,
    role: mappedRole,
    routing: buildDefaultRouting(routeMode),
    flags: {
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

async function fetchLatestReleaseAsset() {
  const headers = {
    Accept: "application/vnd.github+json",
    "User-Agent": `offload-ai/${VERSION}`,
  };
  if (process.env.GITHUB_TOKEN?.trim()) {
    headers.Authorization = `Bearer ${process.env.GITHUB_TOKEN.trim()}`;
  }
  const resp = await fetch(RELEASE_API_URL, {
    headers,
    signal: AbortSignal.timeout(15_000),
  });
  if (!resp.ok) {
    return null;
  }
  const release = await resp.json();
  const assets = Array.isArray(release?.assets) ? release.assets : [];
  const match = assets.find(
    (a) => typeof a?.name === "string" && a.name.toLowerCase() === RELEASE_ASSET_NAME.toLowerCase()
  );
  if (!match || typeof match.browser_download_url !== "string") {
    return null;
  }
  return {
    tagName: String(release.tag_name || "latest"),
    assetName: match.name,
    downloadUrl: match.browser_download_url,
    sizeBytes: Number(match.size) || 0,
  };
}

async function installFromReleaseZip(asset, installDir, localAideBinDir) {
  const workDir = join(tmpdir(), `offload-release-${process.pid}-${randomBytes(4).toString("hex")}`);
  const zipPath = join(workDir, asset.assetName);
  const stageDir = join(workDir, "extracted");
  mkdirSync(stageDir, { recursive: true });

  try {
    console.log(`[1/4] Downloading ${asset.assetName} (${asset.tagName})...`);
    const resp = await fetch(asset.downloadUrl, {
      headers: { "User-Agent": `offload-ai/${VERSION}` },
      redirect: "follow",
      signal: AbortSignal.timeout(120_000),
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
    for (const file of extractedFiles) {
      const base = file.split(/[\\/]/).pop().toLowerCase();
      if (!byName.has(base)) byName.set(base, file);
    }

    const distDir = join(installDir, "dist");
    const rustBinDir = join(installDir, "rust", "bin");
    mkdirSync(distDir, { recursive: true });
    mkdirSync(rustBinDir, { recursive: true });
    mkdirSync(localAideBinDir, { recursive: true });

    const ofloExeSrc = byName.get("oflo.exe");
    if (ofloExeSrc) {
      stopRunningOfloProcesses();
      const targetExe = join(distDir, "Oflo.exe");
      copyFileSync(ofloExeSrc, targetExe);
    }

    const iconSrc =
      byName.get("app.ico") || join(PACKAGE_ROOT, "local-aide", "monitor", "Assets", "app.ico");
    if (existsSync(iconSrc)) {
      copyFileSync(iconSrc, join(distDir, "app.ico"));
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

    // Ensure harnesses.json and helper scripts exist inside installDir for oflo-mcp.exe discovery.
    const harnessesSrc = byName.get("harnesses.json") || join(PACKAGE_ROOT, "harnesses.json");
    if (existsSync(harnessesSrc)) {
      copyFileSync(harnessesSrc, join(installDir, "harnesses.json"));
    }
    const scriptsDir = join(installDir, "scripts");
    for (const scriptName of [
      "build-oflo.ps1",
      "build-rust.ps1",
      "register-startup.ps1",
      "reset-server-backend.ps1",
    ]) {
      const src = byName.get(scriptName.toLowerCase()) || join(PACKAGE_ROOT, "scripts", scriptName);
      if (existsSync(src)) {
        mkdirSync(scriptsDir, { recursive: true });
        copyFileSync(src, join(scriptsDir, scriptName));
      }
    }

    return {
      installedVia: "release-zip",
      tagName: asset.tagName,
      ofloExe: existsSync(join(distDir, "Oflo.exe")) ? join(distDir, "Oflo.exe") : null,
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
    route: "medium",
    routeExplicit: false,
    dir: getDefaultInstallDir(),
    fromSource: false,
    noLaunch: false,
    noStartup: false,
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
    } else if (arg === "--from-source") {
      opts.fromSource = true;
    } else if (arg === "--no-launch") {
      opts.noLaunch = true;
    } else if (arg === "--no-startup") {
      opts.noStartup = true;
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
      if (!val || !normalizeRole(val)) {
        throw new CliUsageError(
          `Invalid --role "${val ?? ""}". Expected one of: standalone, server, client.`
        );
      }
      opts.role = val;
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
    } else {
      throw new CliUsageError(`Unknown option "${arg}". Run "offload --help" for usage.`);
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

  const installDir = resolve(expandHome(opts.dir));
  const stateDir = getStateDir();
  const localAideBinDir = getLocalAideBinDir();

  let acquired = null;
  if (!opts.fromSource) {
    let asset = null;
    try {
      asset = await fetchLatestReleaseAsset();
    } catch {
      asset = null;
    }
    if (asset) {
      acquired = await installFromReleaseZip(asset, installDir, localAideBinDir);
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
  const res = spawnSync(mcpExe, [subcommand, ...args], {
    stdio: "inherit",
    env: {
      ...process.env,
      LOCAL_AIDE_STATE_DIR: getStateDir(),
    },
    windowsHide: true,
  });
  return res.status ?? 1;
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

async function cmdDoctor(args) {
  if (args.includes("--help") || args.includes("-h")) {
    printHelp();
    return 0;
  }
  const jsonOut = args.includes("--json");
  const mcpExe = findOfloMcpBinary();
  if (mcpExe && !jsonOut) {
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
  const loaded = loadOfloConfig(stateDir);
  const routing = normalizeRoutingConfig(loaded.config.routing);
  const guiExe = findOfloGuiBinary();
  const routerProbe = await probeHttpReachable("http://127.0.0.1:11434/router/health");
  const monitorProbe = await probeHttpReachable("http://127.0.0.1:11435/health");

  const nodeMajor = Number(process.versions.node.split(".")[0]);
  const checks = [
    {
      name: "node-version",
      ok: nodeMajor >= 18,
      detail: `Node.js v${process.versions.node} (requires >=18)`,
    },
    {
      name: "platform",
      ok: process.platform === "win32",
      detail: process.platform,
    },
    {
      name: "oflo-config",
      ok: true,
      detail: loaded.exists
        ? `${loaded.configPath} (role=${loaded.config.role || "Standalone"}, route=${routing.mode}, v${loaded.config.configVersion ?? 1})`
        : `${loaded.configPath} not yet created (defaults: Standalone / ${routing.mode})`,
    },
    {
      name: "oflo-gui-binary",
      ok: Boolean(guiExe),
      detail: guiExe || "Oflo.exe not found (run `offload install`)",
    },
    {
      name: "oflo-mcp-binary",
      ok: Boolean(mcpExe),
      detail: mcpExe || "oflo-mcp.exe not found (run `offload install`)",
    },
    {
      name: "router-11434",
      ok: routerProbe.reachable,
      detail: routerProbe.reachable ? `HTTP ${routerProbe.status}` : "not listening on 127.0.0.1:11434",
    },
    {
      name: "monitor-11435",
      ok: monitorProbe.reachable,
      detail: monitorProbe.reachable ? `HTTP ${monitorProbe.status}` : "not listening on 127.0.0.1:11435",
    },
  ];

  const report = {
    ok: nodeMajor >= 18,
    version: VERSION,
    stateDir,
    checks,
  };

  if (jsonOut) {
    console.log(JSON.stringify(report, null, 2));
    return 0;
  }

  console.log(`Offload Doctor (v${VERSION})`);
  for (const c of checks) {
    const tag = c.ok ? "[ OK ]" : "[WARN]";
    console.log(`  ${tag} ${c.name.padEnd(16)} ${c.detail}`);
  }
  return 0;
}

function printHelp() {
  console.log(`offload v${VERSION} — Offload paid cloud LLM coding work to your local GPU

Usage:
  offload [install] [options]           Install Offload (default command)
  offload update [options]              Update binaries from latest Release or source
  offload route [low|medium|aggressive] View or switch 3-mode local routing policy
  offload connect <harness|all>         Connect AI harness(es) via oflo-mcp.exe
  offload disconnect <harness|all>      Disconnect AI harness(es) via oflo-mcp.exe
  offload status [--json]               Inspect Oflo config, LAN routes & live ports
  offload doctor [--json]               Run environment, binary & endpoint diagnostics
  offload --version | --help            Print version or this help

Install / Update Options:
  --role <standalone|server|client>     Set node role (Host / Client / Standalone)
  --route <low|medium|aggressive>       Set initial routing mode (default: medium)
  --dir <path>                          Install directory (default: ~/Offload)
  --from-source                         Build from source via scripts/build-oflo.ps1
  --connect-all                         Auto-connect all detected AI harnesses
  --no-startup                          Skip Windows Startup registry entry
  --no-launch                           Skip launching Oflo.exe after install
  --dry-run                             Print structured install plan JSON (no changes)
  --yes, -y                             Non-interactive mode

Quick Start:
  npx github:robloxbot012-wq/Offload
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

const isDirectRun =
  typeof process.argv[1] === "string" && resolve(process.argv[1]) === __filename;

export {
  APP_DISPLAY_NAME,
  APP_DISPLAY_VERSION,
  APP_USER_MODEL_ID,
  buildInstallPlan,
  buildWindowsRegistrationSpec,
  registerWindowsStartup,
};

if (isDirectRun) {
  try {
    const exitCode = await main(process.argv.slice(2));
    process.exitCode = exitCode;
  } catch (err) {
    console.error(`Error: ${err?.message || String(err)}`);
    process.exitCode = typeof err?.exitCode === "number" ? err.exitCode : 1;
  }
}
