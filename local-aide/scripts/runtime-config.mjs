import { existsSync, mkdirSync, readFileSync, renameSync, statSync, unlinkSync, writeFileSync } from "node:fs";
import http from "node:http";
import https from "node:https";
import net from "node:net";
import os from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
export const ROOT_DIR = resolve(__dirname, "..");
export const PROD_STATE_DIR = join(ROOT_DIR, "state");
export const CONFIG_PATH = join(ROOT_DIR, "config.json");
const JSTACK_LOCAL_CONFIG_PATH = resolve(ROOT_DIR, "..", "jstack.local.json");

function getJStackLocalConfigPath() {
  return process.env.JSTACK_LOCAL_CONFIG ? resolve(process.env.JSTACK_LOCAL_CONFIG) : JSTACK_LOCAL_CONFIG_PATH;
}

function resolveConfiguredStateDir() {
  if (process.env.LOCAL_AIDE_TEST === "1") return "";
  try {
    if (existsSync(CONFIG_PATH)) {
      const cfg = JSON.parse(readFileSync(CONFIG_PATH, "utf8"));
      if (typeof cfg?.stateDir === "string" && cfg.stateDir.trim()) return resolve(cfg.stateDir.trim());
    }
  } catch {}
  try {
    const p = getJStackLocalConfigPath();
    if (existsSync(p)) {
      const cfg = JSON.parse(readFileSync(p, "utf8"));
      if (typeof cfg?.localAide?.stateDir === "string" && cfg.localAide.stateDir.trim()) {
        return resolve(cfg.localAide.stateDir.trim());
      }
    }
  } catch {}
  return "";
}

export function resolveStateDir() {
  if (process.env.LOCAL_AIDE_STATE_DIR) return resolve(process.env.LOCAL_AIDE_STATE_DIR);
  return resolveConfiguredStateDir() || PROD_STATE_DIR;
}

export const STATE_DIR = resolveStateDir();

export const DEFAULT_MODEL = process.env.LOCAL_AIDE_MODEL || "auto";
export const DEFAULT_OLLAMA_PORT = 11434;
export const DEFAULT_MONITOR_PORT = 11435;
// Prefer configured LAN hosts first; 127.0.0.1 is checked last AND gated by GET /router/health identity check
export const DEFAULT_LAN_HOSTS = ["127.0.0.1"];
export const ENDPOINT_CACHE_TTL_MS = 15000;
export const RESOLVED_ENDPOINT_TTL_MS = 15000;
export const ROUTER_STATUS_CACHE_TTL_MS = 1500;

export function isTestIsolated(overridePath = "") {
  if (process.env.LOCAL_AIDE_TEST !== "1") return false;
  if (overridePath) return false;
  if (process.env.LOCAL_AIDE_STATE_DIR && resolve(process.env.LOCAL_AIDE_STATE_DIR) !== PROD_STATE_DIR) {
    return false;
  }
  return true;
}

export function isPidAlive(pid) {
  const n = Number(pid || 0);
  if (!Number.isInteger(n) || n <= 0) return false;
  try {
    process.kill(n, 0);
    return true;
  } catch (err) {
    // EPERM means the process exists under another/elevated security token
    if (err && err.code === "EPERM") return true;
    return false;
  }
}

export function writeFileAtomic(filePath, content) {
  const dir = dirname(filePath);
  mkdirSync(dir, { recursive: true });
  const tmp = `${filePath}.${process.pid}.${Date.now()}.${Math.random().toString(36).slice(2, 8)}.tmp`;
  try {
    writeFileSync(tmp, content, "utf8");
    renameSync(tmp, filePath);
  } catch (err) {
    try { unlinkSync(tmp); } catch {}
    throw err;
  }
}

let _ollamaEndpointCache = null;
let _ollamaEndpointInFlight = null;
let _monitorEndpointCache = null;
let _monitorEndpointInFlight = null;
let _routerStatusCache = null;

function resolvedEndpointFilePath() {
  return join(resolveStateDir(), "resolved-endpoint.json");
}

function getEndpointCacheKey(targetModel = getModelName()) {
  let cfgSig = "";
  try {
    if (existsSync(CONFIG_PATH)) {
      const st = statSync(CONFIG_PATH);
      cfgSig = `${st.mtimeMs}:${st.size}`;
    }
  } catch {}
  let jstackSig = "";
  try {
    const p = getJStackLocalConfigPath();
    if (existsSync(p)) {
      const st = statSync(p);
      jstackSig = `${st.mtimeMs}:${st.size}`;
    }
  } catch {}
  let ofloSig = "";
  try {
    const op = join(resolveStateDir(), "oflo-config.json");
    if (existsSync(op)) {
      const st = statSync(op);
      ofloSig = `${st.mtimeMs}:${st.size}`;
    }
  } catch {}
  return [
    String(targetModel || "").trim().toLowerCase(),
    process.env.LOCAL_AIDE_HOSTS ?? "",
    process.env.LOCAL_AIDE_TAILSCALE_HOST ?? "",
    process.env.LOCAL_AIDE_OLLAMA_PORT ?? "",
    process.env.LOCAL_AIDE_FORCE_REMOTE ?? "",
    process.env.LOCAL_AIDE_URL ?? "",
    process.env.LOCAL_AIDE_TOKEN ?? "",
    cfgSig,
    jstackSig,
    ofloSig,
  ].join("|");
}

function shouldBypassEndpointCache(opts = {}) {
  return Boolean(
    opts?.bypassCache ||
    process.env.LOCAL_AIDE_FORCE_REMOTE === "1" ||
    process.env.LOCAL_AIDE_NO_ENDPOINT_CACHE === "1"
  );
}

function cloneEndpoint(ep) {
  if (!ep) return null;
  return { ...ep, headers: { ...(ep.headers || {}) } };
}

export function invalidateEndpointCache() {
  _ollamaEndpointCache = null;
  _monitorEndpointCache = null;
  _routerStatusCache = null;
  if (!isTestIsolated()) {
    try {
      const p = resolvedEndpointFilePath();
      if (existsSync(p)) unlinkSync(p);
    } catch {}
  }
}

let _detectedMcpClientName = "";

export function setDetectedMcpClientName(name = "") {
  const s = String(name || "").trim();
  if (!s) return;
  _detectedMcpClientName = s;
  if (!process.env.LOCAL_AIDE_MCP_CLIENT) {
    process.env.LOCAL_AIDE_MCP_CLIENT = s;
  }
}

export const KNOWN_HARNESS_IDS = Object.freeze([
  "antigravity",
  "cursor",
  "claude",
  "codex",
  "vscode",
  "windsurf",
  "cline",
  "opencode",
  "roocode",
  "continue",
  "aider",
  "zed",
  "gemini-cli",
  "kilocode",
]);

export function classifyClientHint(raw = "") {
  const v = String(raw || "").trim().toLowerCase();
  if (!v) return "";
  // Check specific compound/extension names before broader substrings (e.g., gemini-cli before gemini, roocode/kilocode/cline before claude/vscode)
  if (
    v === "gemini-cli" ||
    v === "gemini_cli" ||
    v === "geminicli" ||
    v.includes("gemini-cli") ||
    v.includes("gemini_cli") ||
    v.includes("gemini cli")
  ) {
    return "gemini-cli";
  }
  if (
    v === "roocode" ||
    v === "roo-code" ||
    v === "roo_code" ||
    v === "roo" ||
    v.includes("roocode") ||
    v.includes("roo-code") ||
    v.includes("roo_code") ||
    v.includes("roo-cline") ||
    v.includes("roo code")
  ) {
    return "roocode";
  }
  if (
    v === "kilocode" ||
    v === "kilo-code" ||
    v === "kilo_code" ||
    v === "kilo" ||
    v.includes("kilocode") ||
    v.includes("kilo-code") ||
    v.includes("kilo_code") ||
    v.includes("kilo code")
  ) {
    return "kilocode";
  }
  if (
    v === "opencode" ||
    v === "open-code" ||
    v === "open_code" ||
    v.includes("opencode") ||
    v.includes("open-code")
  ) {
    return "opencode";
  }
  if (v === "cline" || v.includes("cline") || v.includes("claude-dev")) {
    return "cline";
  }
  if (
    v === "antigravity" ||
    v === "agy" ||
    v === "gemini" ||
    v.includes("antigravity") ||
    v.includes("gemini")
  ) {
    return "antigravity";
  }
  if (v === "grok" || v === "grok-build" || v === "grok_build" || v === "grokbuild" || v.includes("grok") || v.includes("xai")) {
    return "grok";
  }
  if (v === "cursor" || v.includes("cursor")) return "cursor";
  if (v === "claude" || v === "claude-code" || v === "claude_code" || v === "claudecode" || v.includes("claude")) {
    return "claude";
  }
  if (v === "codex" || v === "codex-cli" || v === "codex_cli" || v.includes("codex")) return "codex";
  if (v === "windsurf" || v === "codeium" || v.includes("windsurf") || v.includes("codeium")) return "windsurf";
  if (v === "continue" || v === "continue-dev" || v === "continue.dev" || v.includes("continue.dev") || v.includes("continue-dev")) {
    return "continue";
  }
  if (v === "aider" || v.includes("aider")) return "aider";
  if (
    v === "zed" ||
    v === "zed-editor" ||
    v === "zed_editor" ||
    v.includes("zed-editor") ||
    v.includes("zed.dev") ||
    v.startsWith("zed ") ||
    v.startsWith("zed/")
  ) {
    return "zed";
  }
  if (
    v === "vscode" ||
    v === "vs-code" ||
    v === "vs_code" ||
    v === "copilot" ||
    v === "visual studio code" ||
    v.includes("vscode") ||
    v.includes("vs-code") ||
    v.includes("copilot")
  ) {
    return "vscode";
  }
  if (v === "cli" || v === "terminal" || v === "shell") return "cli";
  return "";
}

export function detectCallerPlatform(explicitPlatform = "") {
  const direct = classifyClientHint(explicitPlatform || process.env.LOCAL_AIDE_PLATFORM || "");
  if (direct) return direct;

  const argv = Array.isArray(process.argv) ? process.argv : [];
  for (let i = 0; i < argv.length; i++) {
    const arg = String(argv[i] || "");
    if ((arg === "--host" || arg === "--platform") && argv[i + 1]) {
      const v = classifyClientHint(argv[i + 1]);
      if (v) return v;
    } else if (arg.startsWith("--host=")) {
      const v = classifyClientHint(arg.slice("--host=".length));
      if (v) return v;
    } else if (arg.startsWith("--platform=")) {
      const v = classifyClientHint(arg.slice("--platform=".length));
      if (v) return v;
    }
  }

  const mcpHint = classifyClientHint(_detectedMcpClientName || process.env.LOCAL_AIDE_MCP_CLIENT || "");
  if (mcpHint) return mcpHint;

  if (process.env.GEMINI_CLI || process.env.GEMINI_CLI_SESSION_ID) {
    return "gemini-cli";
  }

  if (
    process.env.ANTIGRAVITY_CONVERSATION_ID ||
    process.env.ANTIGRAVITY_AGENT ||
    process.env.ANTIGRAVITY_SESSION_ID ||
    process.env.ANTIGRAVITY_WORKSPACE ||
    process.env.AGY_CONVERSATION_ID ||
    process.env.AGY_AGENT_ID
  ) {
    return "antigravity";
  }

  if (
    process.env.GROK_SESSION_ID ||
    process.env.GROK_AGENT_ID ||
    process.env.GROK_CLI ||
    process.env.GROK_BUILD ||
    process.env.XAI_AGENT ||
    String(process.env.TERM_PROGRAM || "").toLowerCase().includes("grok")
  ) {
    return "grok";
  }

  if (
    process.env.CURSOR_WORKSPACE ||
    process.env.CURSOR_TRACE_ID ||
    process.env.CURSOR_AGENT ||
    process.env.CURSOR_SESSION_ID ||
    process.env.CURSOR_VERSION ||
    String(process.env.TERM_PROGRAM || "").toLowerCase() === "cursor" ||
    String(process.env.VSCODE_GIT_ASKPASS_NODE || "").toLowerCase().includes("cursor") ||
    String(process.env.VSCODE_IPC_HOOK_CLI || "").toLowerCase().includes("cursor")
  ) {
    return "cursor";
  }

  if (
    process.env.WINDSURF_SESSION_ID ||
    process.env.WINDSURF_WORKSPACE ||
    String(process.env.TERM_PROGRAM || "").toLowerCase() === "windsurf"
  ) {
    return "windsurf";
  }

  if (process.env.ROOCODE_TASK_ID || process.env.ROOCODE_SESSION_ID || process.env.ROO_CODE_SESSION_ID) {
    return "roocode";
  }

  if (process.env.KILOCODE_TASK_ID || process.env.KILOCODE_SESSION_ID || process.env.KILO_CODE_SESSION_ID) {
    return "kilocode";
  }

  if (process.env.CLINE_TASK_ID || process.env.CLINE_SESSION_ID) {
    return "cline";
  }

  if (process.env.OPENCODE_SESSION_ID || process.env.OPENCODE) {
    return "opencode";
  }

  if (process.env.CONTINUE_SESSION_ID || process.env.CONTINUE_GLOBAL_DIR) {
    return "continue";
  }

  if (process.env.AIDER_CHAT_HISTORY_FILE || process.env.AIDER_MODEL) {
    return "aider";
  }

  if (
    process.env.ZED_TERM ||
    process.env.ZED_SESSION_ID ||
    process.env.ZED_THREAD_ID ||
    String(process.env.TERM_PROGRAM || "").toLowerCase() === "zed"
  ) {
    return "zed";
  }

  if (
    process.env.CLAUDECODE ||
    process.env.CLAUDE_PROJECT_DIR ||
    process.env.CLAUDE_CODE_ENTRYPOINT ||
    process.env.CLAUDE_SESSION_ID
  ) {
    return "claude";
  }

  if (
    process.env.CODEX_HOME ||
    process.env.CODEX_THREAD_ID ||
    process.env.CODEX_CI
  ) {
    return "codex";
  }

  if (
    process.env.VSCODE_COPILOT_SESSION_ID ||
    process.env.GITHUB_COPILOT_CHAT_ID ||
    String(process.env.TERM_PROGRAM || "").toLowerCase() === "vscode"
  ) {
    return "vscode";
  }

  return "cli";
}

export function getCallerTag(explicitPlatform = "") {
  const p = detectCallerPlatform(explicitPlatform);
  if (p === "antigravity") return "gemini";
  if (p === "grok") return "grok";
  if (KNOWN_HARNESS_IDS.includes(p)) return p;
  return "cli";
}

const HARNESS_MODEL_ENV_MAP = Object.freeze({
  antigravity: ["ANTIGRAVITY_MODEL", "GEMINI_MODEL"],
  cursor: ["CURSOR_MODEL"],
  claude: ["ANTHROPIC_MODEL", "CLAUDE_MODEL"],
  codex: ["CODEX_MODEL", "OPENAI_MODEL"],
  "gemini-cli": ["GEMINI_MODEL"],
  aider: ["AIDER_MODEL"],
  opencode: ["OPENCODE_MODEL"],
  continue: ["CONTINUE_MODEL"],
  zed: ["ZED_MODEL"],
});

const HARNESS_CHAT_ENV_MAP = Object.freeze({
  antigravity: ["ANTIGRAVITY_CONVERSATION_ID", "AGY_CONVERSATION_ID", "ANTIGRAVITY_SESSION_ID"],
  cursor: ["CURSOR_SESSION_ID", "CURSOR_TRACE_ID"],
  claude: ["CLAUDE_SESSION_ID"],
  codex: ["CODEX_THREAD_ID", "CODEX_SESSION_ID"],
  windsurf: ["WINDSURF_SESSION_ID"],
  cline: ["CLINE_TASK_ID", "CLINE_SESSION_ID"],
  roocode: ["ROOCODE_TASK_ID", "ROOCODE_SESSION_ID", "ROO_CODE_SESSION_ID"],
  kilocode: ["KILOCODE_TASK_ID", "KILOCODE_SESSION_ID", "KILO_CODE_SESSION_ID"],
  opencode: ["OPENCODE_SESSION_ID"],
  continue: ["CONTINUE_SESSION_ID"],
  zed: ["ZED_THREAD_ID", "ZED_SESSION_ID"],
  "gemini-cli": ["GEMINI_CLI_SESSION_ID"],
  vscode: ["VSCODE_COPILOT_SESSION_ID", "GITHUB_COPILOT_CHAT_ID"],
  grok: ["GROK_SESSION_ID"],
});

export function detectCallerModel(explicitModel = "", callerHarness = "") {
  const harness = classifyClientHint(callerHarness || "") || "";
  const harnessEnvKeys = HARNESS_MODEL_ENV_MAP[harness] || [];
  const candidates = [
    explicitModel,
    process.env.LOCAL_AIDE_CALLER_MODEL,
    process.env.OFLO_CALLER_MODEL,
    ...harnessEnvKeys.map((k) => process.env[k]),
    process.env.ANTIGRAVITY_MODEL,
    process.env.CURSOR_MODEL,
    process.env.ANTHROPIC_MODEL,
    process.env.CLAUDE_MODEL,
    process.env.OPENAI_MODEL,
    process.env.CODEX_MODEL,
    process.env.GEMINI_MODEL,
    process.env.AIDER_MODEL,
    process.env.OPENCODE_MODEL,
    process.env.CONTINUE_MODEL,
    process.env.ZED_MODEL,
    process.env.LLM_MODEL,
  ];
  for (const c of candidates) {
    const s = String(c || "").trim();
    if (s) return s;
  }
  return "";
}

export function detectCallerChatId(explicitChatId = "", callerHarness = "") {
  const harness = classifyClientHint(callerHarness || "") || "";
  const harnessEnvKeys = HARNESS_CHAT_ENV_MAP[harness] || [];
  const candidates = [
    explicitChatId,
    process.env.LOCAL_AIDE_CALLER_CHAT_ID,
    process.env.OFLO_CALLER_CHAT_ID,
    ...harnessEnvKeys.map((k) => process.env[k]),
    process.env.ANTIGRAVITY_CONVERSATION_ID,
    process.env.AGY_CONVERSATION_ID,
    process.env.ANTIGRAVITY_SESSION_ID,
    process.env.CURSOR_SESSION_ID,
    process.env.CURSOR_TRACE_ID,
    process.env.CLAUDE_SESSION_ID,
    process.env.CODEX_THREAD_ID,
    process.env.CODEX_SESSION_ID,
    process.env.WINDSURF_SESSION_ID,
    process.env.CLINE_TASK_ID,
    process.env.CLINE_SESSION_ID,
    process.env.ROOCODE_TASK_ID,
    process.env.ROOCODE_SESSION_ID,
    process.env.ROO_CODE_SESSION_ID,
    process.env.KILOCODE_TASK_ID,
    process.env.KILOCODE_SESSION_ID,
    process.env.KILO_CODE_SESSION_ID,
    process.env.OPENCODE_SESSION_ID,
    process.env.CONTINUE_SESSION_ID,
    process.env.ZED_THREAD_ID,
    process.env.ZED_SESSION_ID,
    process.env.GEMINI_CLI_SESSION_ID,
    process.env.VSCODE_COPILOT_SESSION_ID,
    process.env.GITHUB_COPILOT_CHAT_ID,
    process.env.GROK_SESSION_ID,
  ];
  for (const c of candidates) {
    const s = String(c || "").trim();
    if (s) return s;
  }
  return "";
}

export function detectWorkspaceRoot(explicitWorkspace = "") {
  const candidates = [
    explicitWorkspace,
    process.env.LOCAL_AIDE_WORKSPACE_ROOT,
    process.env.WORKSPACE_FOLDER,
    process.env.ANTIGRAVITY_WORKSPACE,
    process.env.CURSOR_WORKSPACE,
    process.env.CLAUDE_PROJECT_DIR,
    process.env.WINDSURF_WORKSPACE,
    process.cwd(),
  ];
  for (const c of candidates) {
    const s = String(c || "").trim();
    if (s) return resolve(s);
  }
  return "";
}

export function getMachineName() {
  return process.env.COMPUTERNAME || os.hostname() || "local";
}

export function loadUserConfig() {
  try {
    if (existsSync(CONFIG_PATH)) {
      return JSON.parse(readFileSync(CONFIG_PATH, "utf8")) || {};
    }
  } catch {}
  return {};
}

export function loadJStackLocalConfig() {
  try {
    const p = getJStackLocalConfigPath();
    if (existsSync(p)) {
      return JSON.parse(readFileSync(p, "utf8")) || {};
    }
  } catch {}
  return {};
}

export function getConfiguredNodePath() {
  const envNode = String(process.env.JSTACK_NODE_EXE || "").trim();
  if (envNode && existsSync(envNode)) return envNode;
  const jstackCfg = loadJStackLocalConfig();
  const cfgNode = String(jstackCfg?.node || "").trim();
  if (cfgNode && existsSync(cfgNode)) return cfgNode;
  return process.execPath;
}

export function loadOfloConfig() {
  try {
    const p = join(resolveStateDir(), "oflo-config.json");
    if (existsSync(p)) {
      return JSON.parse(readFileSync(p, "utf8").replace(/^\uFEFF/, "")) || null;
    }
  } catch {}
  return null;
}

export function getModelName() {
  const ofloCfg = loadOfloConfig();
  const cfg = loadUserConfig();
  const jstackCfg = loadJStackLocalConfig();
  return (
    String(
      process.env.LOCAL_AIDE_MODEL ||
        ofloCfg?.activeModel?.tag ||
        ofloCfg?.model?.activeTag ||
        cfg.model ||
        jstackCfg?.localAide?.model ||
        DEFAULT_MODEL
    ).trim() || DEFAULT_MODEL
  );
}

function parseHostsEnv(raw) {
  const s = String(raw || "").trim();
  if (!s) return null;
  if (s.startsWith("[")) {
    try {
      const arr = JSON.parse(s);
      if (Array.isArray(arr)) {
        return arr.map((h) => String(h || "").trim()).filter(Boolean);
      }
    } catch {}
  }
  return s.split(",").map((h) => h.trim()).filter(Boolean);
}

export function getTailscaleHost() {
  if (process.env.LOCAL_AIDE_TAILSCALE_HOST !== undefined) {
    return String(process.env.LOCAL_AIDE_TAILSCALE_HOST || "").trim();
  }
  // Oflo enforces strictly LAN-only discovery (no Tailscale CGNAT).
  if (loadOfloConfig()) {
    return "";
  }
  const cfg = loadUserConfig();
  if (typeof cfg.tailscaleHost === "string" && cfg.tailscaleHost.trim()) {
    return cfg.tailscaleHost.trim();
  }
  const jstackCfg = loadJStackLocalConfig();
  if (typeof jstackCfg?.localAide?.tailscaleHost === "string" && jstackCfg.localAide.tailscaleHost.trim()) {
    return jstackCfg.localAide.tailscaleHost.trim();
  }
  return "";
}

export function getLanHosts() {
  const envHosts = parseHostsEnv(process.env.LOCAL_AIDE_HOSTS);
  if (envHosts && envHosts.length > 0) {
    return [...new Set(envHosts)];
  }
  const ofloCfg = loadOfloConfig();
  const cfg = loadUserConfig();
  const jstackCfg = loadJStackLocalConfig();
  const hosts = [];
  const pushHost = (h) => {
    const s = String(h || "").trim();
    if (s && !hosts.includes(s)) hosts.push(s);
  };
  // Read oflo-config.json lanHost.ip (and lastKnownLanHost.ip / legacy lan.hostIp) first,
  // then preserve existing LAN routes from jstack.local.json and config.json without overwriting them.
  if (ofloCfg) {
    const hostIp = String(ofloCfg?.lanHost?.ip || ofloCfg?.lan?.hostIp || "").trim();
    if (hostIp) pushHost(hostIp);
    const lastKnownIp = String(ofloCfg?.lastKnownLanHost?.ip || "").trim();
    if (lastKnownIp) pushHost(lastKnownIp);
  }
  if (Array.isArray(jstackCfg?.localAide?.lanHosts)) {
    for (const h of jstackCfg.localAide.lanHosts) pushHost(h);
  }
  if (Array.isArray(cfg.hosts)) {
    for (const h of cfg.hosts) pushHost(h);
  }
  for (const h of DEFAULT_LAN_HOSTS) {
    pushHost(h);
  }
  return hosts;
}

export function parseHostEntry(entry, defaultPort) {
  const s = String(entry || "").trim();
  const m = s.match(/^([^:]+):(\d+)$/);
  if (m) {
    return { host: m[1].trim(), port: Number(m[2]) || defaultPort };
  }
  return { host: s, port: defaultPort };
}

export function isLoopbackHost(host) {
  const h = String(host || "").trim().toLowerCase();
  return h === "127.0.0.1" || h === "localhost" || h === "::1";
}

export function tagsResponseHasModel(tagsJson, targetModel) {
  const wanted = String(targetModel || "").trim().toLowerCase();
  if (!wanted) return true;
  const models = tagsJson?.models;
  if (!Array.isArray(models) || models.length === 0) return false;
  const wantedNoLatest = wanted.endsWith(":latest") ? wanted.slice(0, -7) : wanted;
  const wantedWithLatest = wanted.includes(":") ? wanted : `${wanted}:latest`;
  for (const m of models) {
    for (const rawName of [m?.name, m?.model]) {
      const n = String(rawName || "").trim().toLowerCase();
      if (!n) continue;
      if (n === wanted || n === wantedWithLatest) return true;
      if (!wanted.includes(":") && n === wantedNoLatest) return true;
      if (wanted.endsWith(":latest") && n === wantedNoLatest) return true;
    }
  }
  return false;
}

export function getRemoteConfig() {
  const cfg = loadUserConfig();
  const rawUrl = String(process.env.LOCAL_AIDE_URL || cfg.remoteUrl || "").trim().replace(/\/+$/, "");
  const token = String(process.env.LOCAL_AIDE_TOKEN || cfg.remoteToken || "").trim();
  if (!rawUrl || !/^https?:\/\//i.test(rawUrl)) return null;
  return { url: rawUrl, token };
}

export function checkTcpPort(host, port, timeoutMs = 250) {
  return new Promise((resolvePromise) => {
    const sock = new net.Socket();
    let done = false;
    const finish = (ok) => {
      if (!done) {
        done = true;
        sock.destroy();
        resolvePromise(ok);
      }
    };
    sock.setTimeout(timeoutMs);
    sock.once("connect", () => finish(true));
    sock.once("timeout", () => finish(false));
    sock.once("error", () => finish(false));
    try {
      sock.connect(port, host);
    } catch {
      finish(false);
    }
  });
}

export function httpRequestJson(urlStr, { method = "GET", headers = {}, body = null, timeoutMs = 1500 } = {}) {
  return new Promise((resolvePromise) => {
    let parsed;
    try {
      parsed = new URL(urlStr);
    } catch {
      return resolvePromise({ ok: false, status: 0, text: "invalid url", json: null });
    }
    const mod = parsed.protocol === "https:" ? https : http;
    const reqHeaders = { ...headers };
    let bodyBuf = null;
    if (body !== null && body !== undefined) {
      bodyBuf = Buffer.from(typeof body === "string" ? body : JSON.stringify(body), "utf8");
      if (!reqHeaders["Content-Type"]) reqHeaders["Content-Type"] = "application/json; charset=utf-8";
      reqHeaders["Content-Length"] = bodyBuf.length;
    }

    let done = false;
    let totalTimer = null;
    const finish = (res) => {
      if (!done) {
        done = true;
        if (totalTimer) clearTimeout(totalTimer);
        resolvePromise(res);
      }
    };

    const req = mod.request(
      {
        protocol: parsed.protocol,
        hostname: parsed.hostname,
        port: parsed.port || (parsed.protocol === "https:" ? 443 : 80),
        path: parsed.pathname + parsed.search,
        method,
        timeout: timeoutMs,
        headers: reqHeaders,
      },
      (res) => {
        let data = "";
        res.setEncoding("utf8");
        res.on("data", (chunk) => {
          data += chunk;
          if (data.length > 2 * 1024 * 1024) {
            req.destroy();
            finish({ ok: false, status: res.statusCode || 0, text: "response too large", json: null });
          }
        });
        res.on("end", () => {
          let json = null;
          try { json = JSON.parse(data); } catch {}
          const status = res.statusCode || 0;
          finish({ ok: status >= 200 && status < 300, status, text: data, json });
        });
      }
    );
    totalTimer = setTimeout(() => {
      req.destroy();
      finish({ ok: false, status: 0, text: "timeout", json: null });
    }, Math.max(50, Number(timeoutMs) || 1500));
    if (typeof totalTimer.unref === "function") totalTimer.unref();
    req.on("timeout", () => {
      req.destroy();
      finish({ ok: false, status: 0, text: "timeout", json: null });
    });
    req.on("error", (err) => finish({ ok: false, status: 0, text: err?.message || "error", json: null }));
    if (bodyBuf) req.write(bodyBuf);
    req.end();
  });
}

function isJStackRouterHealth(healthRes) {
  if (!healthRes?.ok || !healthRes.json || typeof healthRes.json !== "object") return false;
  const r = String(healthRes.json.router || "").trim().toLowerCase();
  return r === "rust" || r === "node";
}

async function probeCandidateHost(rawEntry, defaultPort, monitorPort, targetModel, { timeoutMs, mode, requireRouterHealth = false } = {}) {
  const { host, port } = parseHostEntry(rawEntry, defaultPort);
  if (!host) return null;
  const baseUrl = `http://${host}:${port}`;
  const loopback = isLoopbackHost(host);
  const effTimeout = timeoutMs || (loopback ? 300 : 500);

  // Critical Main PC RTX 5080 isolation:
  // On 127.0.0.1 / localhost, require GET /router/health returning {"router": "rust"|"node"}
  // so Main PC's local ollama.exe (which returns 404 on /router/health) NEVER hijacks routing.
  let routerType = "";
  if (loopback || requireRouterHealth) {
    const health = await httpRequestJson(`${baseUrl}/router/health`, { timeoutMs: effTimeout });
    if (!isJStackRouterHealth(health)) {
      return null;
    }
    routerType = String(health.json.router || "").toLowerCase();
  }

  const probe = await httpRequestJson(`${baseUrl}/api/tags`, { timeoutMs: effTimeout });
  if (!probe.ok || !tagsResponseHasModel(probe.json, targetModel)) {
    return null;
  }

  return {
    mode: mode || (loopback ? "local" : "lan"),
    host,
    router: routerType || undefined,
    ollamaBaseUrl: baseUrl,
    monitorBaseUrl: `http://${host}:${monitorPort}`,
    headers: {},
  };
}

function persistResolvedEndpoint(endpoints, key, model) {
  if (isTestIsolated() || !Array.isArray(endpoints) || endpoints.length === 0) return;
  try {
    const primary = endpoints[0];
    const now = Date.now();
    const record = {
      schemaVersion: 1,
      resolvedAtMs: now,
      expiresAtMs: now + RESOLVED_ENDPOINT_TTL_MS,
      ttlMs: RESOLVED_ENDPOINT_TTL_MS,
      cacheKey: key,
      model,
      mode: primary.mode,
      host: primary.host,
      router: primary.router || "",
      ollamaBaseUrl: primary.ollamaBaseUrl,
      monitorBaseUrl: primary.monitorBaseUrl,
      hasAuth: Boolean(primary.headers?.Authorization),
      endpoints: endpoints.map((e) => ({
        mode: e.mode,
        host: e.host,
        router: e.router || "",
        ollamaBaseUrl: e.ollamaBaseUrl,
        monitorBaseUrl: e.monitorBaseUrl,
        hasAuth: Boolean(e.headers?.Authorization),
      })),
    };
    writeFileAtomic(resolvedEndpointFilePath(), JSON.stringify(record, null, 2) + "\n");
  } catch {}
}

export function readResolvedEndpointFile(expectedKey = null) {
  try {
    const p = resolvedEndpointFilePath();
    if (!existsSync(p)) return null;
    const raw = readFileSync(p, "utf8").replace(/^\uFEFF/, "");
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object") return null;
    if (Date.now() >= Number(parsed.expiresAtMs || 0)) return null;
    if (expectedKey && parsed.cacheKey !== expectedKey) return null;
    const remote = getRemoteConfig();
    const attachHeaders = (ep) => {
      const headers = ep.hasAuth && remote?.token ? { Authorization: `Bearer ${remote.token}` } : {};
      return {
        mode: ep.mode,
        host: ep.host,
        router: ep.router || undefined,
        ollamaBaseUrl: ep.ollamaBaseUrl,
        monitorBaseUrl: ep.monitorBaseUrl,
        headers,
      };
    };
    if (Array.isArray(parsed.endpoints) && parsed.endpoints.length > 0) {
      return parsed.endpoints.map(attachHeaders);
    }
    if (parsed.ollamaBaseUrl) {
      return [attachHeaders(parsed)];
    }
  } catch {}
  return null;
}

async function probeOllamaEndpointsUncached(opts = {}) {
  const ofloCfg = loadOfloConfig();
  const cfg = loadUserConfig();
  const jstackCfg = loadJStackLocalConfig();
  const ollamaPort = Number(
    process.env.LOCAL_AIDE_OLLAMA_PORT ||
      ofloCfg?.lanHost?.routerPort ||
      cfg.ollamaPort ||
      jstackCfg?.localAide?.ports?.router ||
      DEFAULT_OLLAMA_PORT
  );
  const monitorPort = Number(
    ofloCfg?.lanHost?.statsPort ||
      cfg.monitorPort ||
      jstackCfg?.localAide?.ports?.monitor ||
      DEFAULT_MONITOR_PORT
  );
  const targetModel = opts.model !== undefined ? String(opts.model || "").trim() : getModelName();
  const endpoints = [];
  const pushUnique = (ep) => {
    if (!ep) return;
    if (!endpoints.some((e) => e.ollamaBaseUrl === ep.ollamaBaseUrl)) {
      endpoints.push(ep);
    }
  };

  if (process.env.LOCAL_AIDE_FORCE_REMOTE !== "1") {
    // Stage 1: Fast LAN parallel probe (127.0.0.1 gated by /router/health identity check)
    const lanHosts = Array.isArray(opts.hosts) && opts.hosts.length > 0 ? opts.hosts : getLanHosts();
    const lanResults = await Promise.all(
      lanHosts.map((rawEntry) =>
        probeCandidateHost(rawEntry, ollamaPort, monitorPort, targetModel, {
          timeoutMs: isLoopbackHost(parseHostEntry(rawEntry, ollamaPort).host) ? 300 : 500,
        })
      )
    );
    for (const hit of lanResults) {
      if (hit) pushUnique(hit);
    }

    // Stage 2: Tailscale direct fallback (600ms timeout) when no LAN host responded
    const tsHost = !opts.hosts ? getTailscaleHost() : "";
    if (tsHost && (endpoints.length === 0 || opts.includeRemote === true)) {
      const tsHit = await probeCandidateHost(tsHost, ollamaPort, monitorPort, targetModel, {
        timeoutMs: 600,
        mode: "tailscale",
      });
      if (tsHit) pushUnique(tsHit);
    }
  }

  // Stage 3: Remote HTTPS gateway fallback (Cursor Cloud Mode or off-LAN PCs)
  const remote = getRemoteConfig();
  if (remote && (endpoints.length === 0 || opts.includeRemote === true)) {
    const headers = remote.token ? { Authorization: `Bearer ${remote.token}` } : {};
    const probe = await httpRequestJson(`${remote.url}/api/tags`, { headers, timeoutMs: 1200 });
    if (probe.ok && tagsResponseHasModel(probe.json, targetModel)) {
      pushUnique({
        mode: "remote",
        host: new URL(remote.url).hostname,
        ollamaBaseUrl: remote.url,
        monitorBaseUrl: remote.url,
        headers,
      });
    }
  }

  return endpoints;
}

function filterEndpoints(list, excludeBaseUrls) {
  const arr = Array.isArray(list) ? list : [];
  const excluded = Array.isArray(excludeBaseUrls) && excludeBaseUrls.length > 0
    ? new Set(excludeBaseUrls.map((u) => String(u || "").trim().replace(/\/+$/, "").toLowerCase()))
    : null;
  return arr
    .filter((ep) => !excluded || !excluded.has(String(ep?.ollamaBaseUrl || "").replace(/\/+$/, "").toLowerCase()))
    .map(cloneEndpoint);
}

export async function resolveOllamaEndpoints(opts = {}) {
  const targetModel = opts.model !== undefined ? String(opts.model || "").trim() : getModelName();
  const hasCustomOpts = Boolean(
    opts.includeRemote ||
    (Array.isArray(opts.hosts) && opts.hosts.length > 0)
  );
  const bypass = shouldBypassEndpointCache(opts) || hasCustomOpts;
  const key = getEndpointCacheKey(targetModel);
  const now = Date.now();

  if (!bypass && _ollamaEndpointCache && _ollamaEndpointCache.key === key && now < _ollamaEndpointCache.expiresAt) {
    return filterEndpoints(_ollamaEndpointCache.value, opts.excludeBaseUrls);
  }
  if (!bypass && !isTestIsolated()) {
    const diskCached = readResolvedEndpointFile(key);
    if (diskCached && diskCached.length > 0) {
      _ollamaEndpointCache = { key, expiresAt: now + ENDPOINT_CACHE_TTL_MS, value: diskCached };
      return filterEndpoints(diskCached, opts.excludeBaseUrls);
    }
  }
  if (!bypass && _ollamaEndpointInFlight && _ollamaEndpointInFlight.key === key) {
    return filterEndpoints(await _ollamaEndpointInFlight.promise, opts.excludeBaseUrls);
  }

  const promise = probeOllamaEndpointsUncached({ ...opts, model: targetModel });
  if (!bypass) {
    _ollamaEndpointInFlight = { key, promise };
  }
  try {
    const res = await promise;
    if (!bypass && !shouldBypassEndpointCache(opts) && getEndpointCacheKey(targetModel) === key) {
      _ollamaEndpointCache = { key, expiresAt: Date.now() + ENDPOINT_CACHE_TTL_MS, value: res };
      if (res.length > 0) persistResolvedEndpoint(res, key, targetModel);
    }
    return filterEndpoints(res, opts.excludeBaseUrls);
  } finally {
    if (_ollamaEndpointInFlight?.promise === promise) {
      _ollamaEndpointInFlight = null;
    }
  }
}

export async function resolveOllamaEndpoint(opts = {}) {
  const endpoints = await resolveOllamaEndpoints(opts);
  return endpoints[0] || null;
}

/**
 * Fetch live router capacity & lock state from GET /router/status (1.5s TTL cache).
 *
 * @param {{ endpoint?: object, timeoutMs?: number, bypassCache?: boolean }} [opts]
 * @returns {Promise<object|null>}
 */
export async function fetchRouterStatus(opts = {}) {
  const ep = opts.endpoint || (await resolveOllamaEndpoint());
  if (!ep?.ollamaBaseUrl) return null;

  const cacheKey = `${ep.ollamaBaseUrl}|${process.env.LOCAL_AIDE_URL ?? ""}|${process.env.LOCAL_AIDE_HOSTS ?? ""}`;
  const now = Date.now();
  if (!opts.bypassCache && _routerStatusCache && _routerStatusCache.key === cacheKey && now < _routerStatusCache.expiresAt) {
    return { ..._routerStatusCache.value };
  }

  const res = await httpRequestJson(`${ep.ollamaBaseUrl}/router/status`, {
    headers: ep.headers || {},
    timeoutMs: Math.max(100, Number(opts.timeoutMs || 600)),
  });
  if (!res.ok || !res.json || typeof res.json !== "object") {
    return null;
  }

  const j = res.json;
  const slotsArr = Array.isArray(j.slots) ? j.slots : [];
  const totalSlots = Number(j.totalSlots ?? j.maxSlots ?? (slotsArr.length || 5));
  const freeSlots = Number.isFinite(Number(j.freeSlots))
    ? Number(j.freeSlots)
    : slotsArr.length > 0
      ? slotsArr.filter((s) => !s?.busy).length
      : totalSlots;
  const slotCtxCap = Number(j.slotCtxCap || j.kvUnifiedPerSlot || j.kv_unified_per_slot || 131072);

  const normalized = {
    ok: true,
    router: String(j.router || "unknown"),
    role: String(j.role || "serverpc"),
    engine: String(j.engine || "llama-server"),
    freeSlots: Math.max(0, freeSlots),
    totalSlots: Math.max(1, totalSlots),
    maxSlots: Math.max(1, totalSlots),
    slotCtxCap: Number.isFinite(slotCtxCap) && slotCtxCap >= 4096 ? slotCtxCap : 131072,
    locked: Boolean(j.locked),
    lockReason: String(j.lockReason || ""),
    trainingPid: Number(j.trainingPid || 0),
    trainingPidAlive: Boolean(j.trainingPidAlive),
    cacheHits: Number(j.cacheHits || 0),
    cacheMisses: Number(j.cacheMisses || 0),
    slots: slotsArr,
    endpoint: cloneEndpoint(ep),
  };

  _routerStatusCache = {
    key: cacheKey,
    expiresAt: Date.now() + ROUTER_STATUS_CACHE_TTL_MS,
    value: normalized,
  };
  return { ...normalized };
}

async function probeMonitorEndpointUncached() {
  const ofloCfg = loadOfloConfig();
  const cfg = loadUserConfig();
  const jstackCfg = loadJStackLocalConfig();
  const monitorPort = Number(
    ofloCfg?.lanHost?.statsPort ||
      cfg.monitorPort ||
      jstackCfg?.localAide?.ports?.monitor ||
      DEFAULT_MONITOR_PORT
  );

  if (process.env.LOCAL_AIDE_FORCE_REMOTE !== "1") {
    const lanHosts = [...new Set(getLanHosts().map((raw) => parseHostEntry(raw, monitorPort).host))];
    const results = await Promise.all(
      lanHosts.map((host) =>
        httpRequestJson(`http://${host}:${monitorPort}/stats`, {
          timeoutMs: isLoopbackHost(host) ? 150 : 350,
        }).then((res) => ({ host, res }))
      )
    );
    const hit = results.find((r) => r.res.ok && r.res.json && typeof r.res.json === "object");
    if (hit) {
      return { baseUrl: `http://${hit.host}:${monitorPort}`, headers: {}, snapshot: hit.res.json };
    }

    const tsHost = getTailscaleHost();
    if (tsHost) {
      const tsRes = await httpRequestJson(`http://${tsHost}:${monitorPort}/stats`, { timeoutMs: 600 });
      if (tsRes.ok && tsRes.json && typeof tsRes.json === "object") {
        return { baseUrl: `http://${tsHost}:${monitorPort}`, headers: {}, snapshot: tsRes.json };
      }
    }
  }

  const remote = getRemoteConfig();
  if (remote) {
    const headers = remote.token ? { Authorization: `Bearer ${remote.token}` } : {};
    const res = await httpRequestJson(`${remote.url}/stats`, { headers, timeoutMs: 1200 });
    if (res.ok && res.json && typeof res.json === "object") {
      return { baseUrl: remote.url, headers, snapshot: res.json };
    }
  }

  return null;
}

export async function resolveMonitorEndpoint(opts = {}) {
  const bypass = shouldBypassEndpointCache(opts);
  const key = getEndpointCacheKey();
  const now = Date.now();

  if (!bypass && _monitorEndpointCache && _monitorEndpointCache.key === key && now < _monitorEndpointCache.expiresAt) {
    return cloneEndpoint(_monitorEndpointCache.value);
  }
  if (!bypass && _monitorEndpointInFlight && _monitorEndpointInFlight.key === key) {
    return cloneEndpoint(await _monitorEndpointInFlight.promise);
  }

  const promise = probeMonitorEndpointUncached();
  if (!bypass) {
    _monitorEndpointInFlight = { key, promise };
  }
  try {
    const res = await promise;
    if (!bypass && !shouldBypassEndpointCache(opts) && getEndpointCacheKey() === key) {
      _monitorEndpointCache = { key, expiresAt: Date.now() + ENDPOINT_CACHE_TTL_MS, value: res };
    }
    return cloneEndpoint(res);
  } finally {
    if (_monitorEndpointInFlight?.promise === promise) {
      _monitorEndpointInFlight = null;
    }
  }
}

export async function isOllamaReachable(opts = {}) {
  return Boolean(await resolveOllamaEndpoint(opts));
}
