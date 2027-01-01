import { spawn } from "node:child_process";
import { appendFileSync, existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { basename, dirname, extname, join, relative, resolve } from "node:path";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import { execFileAsync } from "./async-exec.mjs";
import { buildTelemetryRecordV3, estimateBpeTokens, runLocalAide } from "./local-aide-client.mjs";
import {
  runLocalApplyPatch,
  runLocalCodeReview,
  runLocalInvestigate,
  runLocalTestFixLoop,
} from "./local-macros.mjs";
import { applyTextPatches } from "./patch-utils.mjs";
import { distill } from "./post-compress-hook.mjs";
import {
  detectCallerChatId,
  detectCallerModel,
  detectCallerPlatform,
  detectWorkspaceRoot,
  getCallerTag,
  getMachineName,
  httpRequestJson,
  isTestIsolated,
  resolveMonitorEndpoint,
  resolveStateDir,
  setDetectedMcpClientName,
  writeFileAtomic,
} from "./runtime-config.mjs";
import { getLocalAiDisabledReason } from "./training-guard.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = resolve(__dirname, "..");
const STATE_DIR = resolveStateDir();
const LAST_CALL_FILE = join(STATE_DIR, "last-call.txt");
const LAST_SWARM_FILE = join(STATE_DIR, "last-swarm.txt");
const LAST_AGENTS_FILE = join(STATE_DIR, "last-agents.txt");
const AGENTS_DIR = join(STATE_DIR, "agents");
const RUNNER_SCRIPT = join(__dirname, "local-agent-runner.mjs");
const CONFIG_PATH = join(ROOT_DIR, "swarm-config.json");
const USAGE_LOG_FILE = join(STATE_DIR, "usage.log");
const TELEMETRY_FILE = join(STATE_DIR, "telemetry.jsonl");
const MAX_SKELETON_BYTES = 2 * 1024 * 1024;

// Mode-aware output caps (never truncate <=6KB repomap/skeleton/read_smart or <=8KB agent results)
export const MODE_OUTPUT_CAPS = Object.freeze({
  repomap: 6144,
  skeleton: 6144,
  read_smart: 6144,
  investigate: 4096,
  diff: 4096,
  search: 4096,
  triage: 4096,
  run_triage: 4096,
  code_review: 4096,
  files: 4096,
  prompt: 4096,
  compact: 4096,
  write_file: 4096,
  edit_file: 4096,
  apply_patch: 4096,
  test_fix_loop: 4096,
  git: 4096,
  agent: 8192,
});

function getCapForOp(op) {
  const s = String(op || "");
  if (s.startsWith("agent:")) return MODE_OUTPUT_CAPS.agent;
  const sub = s.includes(":") ? s.split(":")[1] : s;
  return MODE_OUTPUT_CAPS[sub] || 4096;
}

const SENSITIVE_WRITE_PATH_RX =
  /(?:^|[\\/])(?:\.ssh|\.gnupg|\.aws|\.git[\\/]hooks)(?:[\\/]|$)|^[a-z]:[\\/]windows(?:[\\/]|$)|^\/(?:etc|bin|sbin|usr|boot|sys|proc)(?:\/|$)/i;

function isSensitiveWritePath(targetPath) {
  const abs = resolve(String(targetPath || ""));
  return SENSITIVE_WRITE_PATH_RX.test(abs);
}

function assertSafeGitRef(name, label) {
  const val = String(name || "").trim();
  if (!val || val.startsWith("-") || /[\s\r\n\0]/.test(val)) {
    throw new Error(`Invalid git ${label}: "${name}"`);
  }
  return val;
}

function getMaxLocalSlots() {
  try {
    const ofloPath = join(STATE_DIR, "oflo-config.json");
    if (existsSync(ofloPath)) {
      const oflo = JSON.parse(readFileSync(ofloPath, "utf8").replace(/^\uFEFF/, ""));
      const n = Number(oflo?.slots?.resolvedCount || oflo?.slots?.manualCount || 0);
      if (Number.isInteger(n) && n >= 1 && n <= 8) return n;
    }
  } catch {}
  try {
    if (existsSync(CONFIG_PATH)) {
      const cfg = JSON.parse(readFileSync(CONFIG_PATH, "utf8").replace(/^\uFEFF/, ""));
      const n = Number(cfg?.localAgentsFirst || 5);
      if (Number.isInteger(n) && n >= 1 && n <= 8) return n;
    }
  } catch {}
  return 5;
}

const SKIP_DIRS = new Set([
  "node_modules", ".git", "dist", "build", "out", ".next", ".venv", "venv",
  "__pycache__", "target", "bin", "obj", ".idea", ".vscode", ".cursor", "coverage",
]);

const CODE_EXTS = new Set([
  ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".py", ".ps1", ".psm1",
  ".go", ".rs", ".cs", ".java", ".kt", ".cpp", ".c", ".h", ".hpp", ".md",
]);

const SYMBOL_REGEXES = [
  /^\s*(export\s+)?(async\s+)?function\s+([A-Za-z0-9_$]+)\s*\([^)]*\)/,
  /^\s*(export\s+)?(default\s+)?(abstract\s+)?(class|interface|type|enum|struct|trait)\s+([A-Za-z0-9_$]+)/,
  /^\s*(export\s+)?const\s+([A-Za-z0-9_$]+)\s*(?::[^=]+)?=\s*(async\s+)?(\([^)]*\)|[A-Za-z0-9_$]+)(?:\s*:\s*[^=>{]+)?\s*=>/,
  /^\s*(async\s+)?def\s+([A-Za-z0-9_]+)\s*\([^)]*\)/,
  /^\s*function\s+([A-Za-z0-9_-]+)\s*(\([^)]*\))?/,
  /^\s*param\s*\(/i,
  /^\s*(pub\s+)?(async\s+)?fn\s+([A-Za-z0-9_]+)/,
  /^\s*func\s+(\([^)]+\)\s*)?([A-Za-z0-9_]+)\s*\(/,
  /^\s*(public|private|protected|internal)\s+(static\s+)?(async\s+)?[A-Za-z0-9_<>\[\]]+\s+([A-Za-z0-9_]+)\s*\(/,
  /^\s*#{1,3}\s+.+/,
];

function recordLocalTool(mode, rawTokens, returnedTokens, durationMs, inBytes, outBytes, summary = "", workspaceHint = "") {
  if (isTestIsolated()) return;
  try {
    mkdirSync(STATE_DIR, { recursive: true });
    const now = new Date().toISOString();
    writeFileSync(LAST_CALL_FILE, now, "utf8");
    const host = getMachineName();
    const callerHarness = detectCallerPlatform();
    const line = `${now}\t${host}\tin-process\t${mode}\t${inBytes}\t${outBytes}\n`;
    appendFileSync(USAGE_LOG_FILE, line, "utf8");
    const rec = buildTelemetryRecordV3({
      ts: now,
      slot: 0,
      sourceHost: host,
      caller: getCallerTag(callerHarness),
      callerHarness,
      callerModel: detectCallerModel("", callerHarness),
      callerChatId: detectCallerChatId("", callerHarness),
      workspaceRoot: detectWorkspaceRoot(workspaceHint || defaultWorkspace()),
      targetHost: "in-process",
      model: "zero-llm-parser",
      mode,
      tier: "zero-llm",
      summary: summary || `${mode} scan`,
      promptTokens: Math.max(0, rawTokens),
      completionTokens: 0,
      rawPromptTokens: Math.max(0, rawTokens),
      cachedKvTokens: 0,
      uniqueContextTokens: Math.max(0, rawTokens),
      returnedCloudTokens: Math.max(0, returnedTokens),
      tokensPerSec: 0,
      durationMs: Math.max(1, Math.round(durationMs)),
      cacheHit: false,
      status: "done",
    });
    appendFileSync(TELEMETRY_FILE, JSON.stringify(rec) + "\n", "utf8");
    resolveMonitorEndpoint()
      .then((ep) => {
        if (ep?.baseUrl) {
          return httpRequestJson(`${ep.baseUrl}/ingest/finish`, {
            method: "POST",
            headers: ep.headers || {},
            body: rec,
            timeoutMs: 1000,
          });
        }
      })
      .catch(() => {});
  } catch {}
}

function defaultWorkspace() {
  return process.env.WORKSPACE_FOLDER || process.env.CURSOR_WORKSPACE || process.env.CLAUDE_PROJECT_DIR || process.cwd();
}

function loadSwarmConfig() {
  const candidates = [CONFIG_PATH];
  const home = process.env.USERPROFILE || process.env.HOME || "";
  if (home) candidates.push(join(home, "local-aide", "swarm-config.json"));
  for (const p of candidates) {
    try {
      if (existsSync(p)) return JSON.parse(readFileSync(p, "utf8").replace(/^\uFEFF/, ""));
    } catch {}
  }
  return { localAgentsFirst: 5, agent: { maxSteps: 60, maxMinutes: 30 } };
}

function normalizeMaxSteps(requested, fallback = 60) {
  const def = Number.isFinite(Number(fallback)) && Number(fallback) > 0 ? Math.round(Number(fallback)) : 60;
  const raw = Number(requested);
  const chosen = Number.isFinite(raw) && raw > 0 ? Math.round(raw) : def;
  return Math.min(100, Math.max(1, chosen));
}

function formatAgentStatus(st) {
  if (!st || st.status === "not_found" || st.status === "read_error") return st;
  const out = {
    jobId: st.jobId,
    label: st.label,
    name: st.name,
    status: st.status,
    step: st.step,
    maxSteps: st.maxSteps,
    lastAction: st.lastAction,
    filesChanged: st.filesChanged || [],
    tokensPerSec: st.tokensPerSec || 0,
    summary: st.summary || "",
    error: st.error || "",
  };
  if (st.deliverablePath) out.deliverablePath = st.deliverablePath;
  if (st.lastToolError) out.lastToolError = st.lastToolError;
  if (Array.isArray(st.recentActions) && st.recentActions.length > 0) {
    out.recentActions = st.recentActions.slice(-6);
  }
  return out;
}

function capOutputBytes(text, maxBytes = MODE_OUTPUT_CAPS.skeleton) {
  const s = String(text ?? "");
  const totalBytes = Buffer.byteLength(s, "utf8");
  if (totalBytes <= maxBytes) return s;
  const note = `\n... (truncated from ${totalBytes}B to ${maxBytes}B cap)`;
  const budget = Math.max(0, maxBytes - Buffer.byteLength(note, "utf8"));
  const lines = s.split("\n");
  const kept = [];
  let used = 0;
  for (const line of lines) {
    const addBytes = Buffer.byteLength(line, "utf8") + (kept.length > 0 ? 1 : 0);
    if (used + addBytes > budget) break;
    kept.push(line);
    used += addBytes;
  }
  if (kept.length > 0) return kept.join("\n") + note;
  let out = "";
  let bytes = 0;
  for (const ch of s) {
    const b = Buffer.byteLength(ch, "utf8");
    if (bytes + b > budget) break;
    out += ch;
    bytes += b;
  }
  return out + note;
}

function normalizeMacroResult(res) {
  if (typeof res === "string") return { isError: false, text: res };
  if (res && typeof res === "object") {
    const isError = typeof res.isError === "boolean" ? res.isError : res.ok === false;
    if (typeof res.text === "string") return { isError, text: res.text };
    if (typeof res.output === "string") return { isError, text: res.output };
    if (typeof res.error === "string" && isError) return { isError: true, text: res.error };
    return { isError, text: JSON.stringify(res, null, 2) };
  }
  return { isError: false, text: String(res ?? "") };
}

let _cachedRustFastBin = undefined;
function resolveRustFastBin() {
  if (_cachedRustFastBin !== undefined) return _cachedRustFastBin;
  if (process.env.JSTACK_NO_RUST_MACROS === "1") {
    _cachedRustFastBin = null;
    return null;
  }
  const binName = process.platform === "win32" ? "jstack-fast.exe" : "jstack-fast";
  const candidates = [
    process.env.JSTACK_FAST_BIN || "",
    join(ROOT_DIR, "..", "rust", "bin", binName),
    join(ROOT_DIR, "bin", binName),
    join(homedir(), "local-aide", "bin", binName),
  ].filter(Boolean);
  for (const p of candidates) {
    if (existsSync(p)) {
      _cachedRustFastBin = p;
      return p;
    }
  }
  _cachedRustFastBin = null;
  return null;
}

async function extractSkeletonsBatch(files, maxLines = 60, capBytes = MODE_OUTPUT_CAPS.skeleton) {
  const rustBin = resolveRustFastBin();
  if (rustBin && files.length >= 2) {
    try {
      const res = await execFileAsync(
        rustBin,
        ["macro", "skeleton", "--max-lines", String(maxLines), ...files],
        { timeoutMs: 10000, maxBytes: 2 * 1024 * 1024 }
      );
      const out = (res.stdout || "").trimEnd();
      if (res.ok && out) return capOutputBytes(out, capBytes);
    } catch {}
  }
  return capOutputBytes(files.map((f) => extractSkeleton(f, maxLines, capBytes)).join("\n\n"), capBytes);
}

function extractSkeleton(filePath, maxLines = 60, capBytes = MODE_OUTPUT_CAPS.skeleton) {
  if (!existsSync(filePath)) return `=== ${filePath} (not found) ===`;
  const st = statSync(filePath);
  if (!st.isFile()) return `=== ${filePath} (not a file) ===`;
  if (st.size > MAX_SKELETON_BYTES) return `=== ${filePath} (skipped: ${(st.size / 1048576).toFixed(1)}MB > 2MB) ===`;
  const lines = readFileSync(filePath, "utf8").split(/\r?\n/);
  const out = [`=== SKELETON: ${filePath} (${lines.length} lines) ===`];
  let count = 0;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (SYMBOL_REGEXES.some((re) => re.test(line))) {
      out.push(`L${i + 1}: ${line.trimEnd().slice(0, 100)}`);
      count++;
      if (count >= maxLines) {
        out.push(`... (truncated at ${maxLines} symbols)`);
        break;
      }
    }
  }
  if (count === 0) {
    out.push("(no top-level symbols matched; preview first 15 lines)");
    for (let i = 0; i < Math.min(15, lines.length); i++) {
      out.push(`L${i + 1}: ${lines[i].trimEnd().slice(0, 100)}`);
    }
  }
  return capOutputBytes(out.join("\n"), capBytes);
}

async function buildRepoMap(rootDir, maxFiles = 40, capBytes = MODE_OUTPUT_CAPS.repomap) {
  if (!existsSync(rootDir)) return `Directory not found: ${rootDir}`;
  const rustBin = maxFiles > 120 ? resolveRustFastBin() : null;
  if (rustBin) {
    try {
      const res = await execFileAsync(
        rustBin,
        ["macro", "repomap", "--dir", rootDir, "--max-files", String(maxFiles)],
        { timeoutMs: 15000, maxBytes: 2 * 1024 * 1024 }
      );
      const out = (res.stdout || "").trimEnd();
      if (res.ok && out) return capOutputBytes(out, capBytes);
    } catch {}
  }
  const files = [];
  const queue = [rootDir];
  while (queue.length > 0 && files.length < maxFiles) {
    const dir = queue.shift();
    let entries;
    try {
      entries = readdirSync(dir, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const ent of entries) {
      if (files.length >= maxFiles) break;
      if (ent.isDirectory()) {
        if (!SKIP_DIRS.has(ent.name)) queue.push(join(dir, ent.name));
      } else if (ent.isFile()) {
        const ext = extname(ent.name).toLowerCase();
        if (CODE_EXTS.has(ext)) files.push(join(dir, ent.name));
      }
    }
  }
  const blocks = [`=== REPOMAP: ${rootDir} (${files.length} files) ===`];
  for (const f of files) {
    try {
      const st = statSync(f);
      if (st.size > 512 * 1024) continue;
      const lines = readFileSync(f, "utf8").split(/\r?\n/);
      const syms = [];
      for (let i = 0; i < lines.length && syms.length < 6; i++) {
        const l = lines[i];
        if (SYMBOL_REGEXES.some((re) => re.test(l))) {
          syms.push(`L${i + 1}:${l.trim().slice(0, 60)}`);
        }
      }
      const rel = relative(rootDir, f) || f;
      blocks.push(`${rel} (${lines.length}L)${syms.length ? " -> " + syms.join(" | ") : ""}`);
    } catch {}
  }
  return capOutputBytes(blocks.join("\n"), capBytes);
}

function stripOuterCodeFence(rawText) {
  const s = String(rawText || "").trim();
  const m = s.match(/^```[a-zA-Z0-9_+-]*\r?\n([\s\S]*?)\r?\n```\s*$/);
  return m ? m[1] : s;
}

function parseJsonObjectLoose(rawText) {
  const cleaned = stripOuterCodeFence(rawText);
  try {
    return JSON.parse(cleaned);
  } catch {}
  const first = cleaned.indexOf("{");
  const last = cleaned.lastIndexOf("}");
  if (first >= 0 && last > first) {
    try {
      return JSON.parse(cleaned.slice(first, last + 1));
    } catch {}
  }
  return null;
}

function buildCompactDiffSummary(beforeText, afterText, maxLines = 24) {
  const oldLines = beforeText.split(/\r?\n/);
  const newLines = afterText.split(/\r?\n/);
  let prefix = 0;
  while (prefix < oldLines.length && prefix < newLines.length && oldLines[prefix] === newLines[prefix]) {
    prefix++;
  }
  let oldEnd = oldLines.length - 1;
  let newEnd = newLines.length - 1;
  while (oldEnd >= prefix && newEnd >= prefix && oldLines[oldEnd] === newLines[newEnd]) {
    oldEnd--;
    newEnd--;
  }
  const removed = oldLines.slice(prefix, oldEnd + 1);
  const added = newLines.slice(prefix, newEnd + 1);
  const preview = [];
  for (const l of removed.slice(0, Math.floor(maxLines / 2))) preview.push(`- ${l}`);
  for (const l of added.slice(0, Math.floor(maxLines / 2))) preview.push(`+ ${l}`);
  const more = removed.length + added.length - preview.length;
  if (more > 0) preview.push(`... (${more} more changed line(s))`);
  return {
    addedCount: added.length,
    removedCount: removed.length,
    startLine: prefix + 1,
    preview: preview.join("\n"),
  };
}

function touchLocalSessionFiles(includeLlm = true) {
  if (isTestIsolated()) return;
  try {
    mkdirSync(STATE_DIR, { recursive: true });
    const now = new Date().toISOString();
    writeFileSync(LAST_CALL_FILE, now, "utf8");
    if (includeLlm) writeFileSync(join(STATE_DIR, "last-llm-call.txt"), now, "utf8");
  } catch {}
}

// ── Serialized JSON-RPC stdout framing (safe for concurrent request dispatch) ─

let _stdoutChain = Promise.resolve();

function writeJsonRpc(msg) {
  const payload = JSON.stringify(msg) + "\n";
  _stdoutChain = _stdoutChain
    .then(
      () =>
        new Promise((resolveWrite) => {
          if (process.stdout.write(payload)) resolveWrite();
          else process.stdout.once("drain", resolveWrite);
        })
    )
    .catch(() => {});
  return _stdoutChain;
}

async function sendToolResult(id, toolName, text, isError = false, { op = "", noLlm = false } = {}) {
  let finalText = String(text ?? "");
  const capBytes = getCapForOp(op);
  if (!isError && process.env.LOCAL_AIDE_DISABLE_POST_COMPRESS !== "1") {
    if (Buffer.byteLength(finalText, "utf8") > capBytes) {
      try {
        const d = await distill(finalText, {
          toolName: String(toolName || "local_aide"),
          thresholdBytes: capBytes,
          capBytes,
          noLlm: noLlm || true,
          ignoreAutoCompacted: true,
        });
        if (d.compressed) finalText = d.text;
      } catch {}
    }
  }
  await writeJsonRpc({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: finalText }], isError } });
}

function runPsJson(payloadObj) {
  const callerHarness = detectCallerPlatform();
  return runLocalAide({
    callerPlatform: callerHarness,
    callerHarness,
    callerModel: detectCallerModel("", callerHarness),
    callerChatId: detectCallerChatId("", callerHarness),
    workspaceRoot: detectWorkspaceRoot(payloadObj?.cwd || payloadObj?.repoDir || payloadObj?.searchDir || defaultWorkspace()),
    noAutoCompact: true,
    ...payloadObj,
  });
}

// ── Consolidated 3-Meta-Tool Schema (strictly typed + concise descriptions) ─

export const TOOLS = [
  {
    name: "local_analyze",
    description:
      "Read-only local qwen4/0-LLM analysis (0 cloud tokens). Modes: prompt|files, read_smart, skeleton, repomap, search, diff, compact, investigate (graphify+files), code_review.",
    annotations: { readOnlyHint: true },
    inputSchema: {
      type: "object",
      properties: {
        mode: {
          type: "string",
          enum: ["prompt", "files", "read_smart", "skeleton", "repomap", "search", "diff", "compact", "investigate", "code_review"],
          description: "Analysis mode.",
        },
        prompt: { type: "string", description: "Question/instruction." },
        files: { type: "array", items: { type: "string" }, description: "File paths." },
        dir: { type: "string", description: "Target directory." },
        pattern: { type: "string", description: "Search pattern." },
        repoDir: { type: "string", description: "Git repo directory." },
        staged: { type: "boolean", description: "Diff/review staged only." },
        text: { type: "string", description: "Text to compact." },
        goal: { type: "string", description: "Goal for compact/investigate." },
        query: { type: "string", description: "Query for read_smart/investigate." },
        startLine: { type: "number", description: "1-based start line." },
        endLine: { type: "number", description: "1-based end line." },
        maxLines: { type: "number", description: "Line cap." },
        maxFiles: { type: "number", description: "File cap." },
        focus: { type: "string", description: "Code review focus." },
        systemPrompt: { type: "string", description: "Extra system instructions." },
      },
      required: ["mode"],
    },
  },
  {
    name: "local_execute",
    description:
      "Local execution & file edits (0-LLM parsers + exact apply_patch + qwen4). Modes: run_triage, write_file, edit_file, apply_patch, test_fix_loop, git.",
    inputSchema: {
      type: "object",
      properties: {
        mode: {
          type: "string",
          enum: ["run_triage", "write_file", "edit_file", "apply_patch", "test_fix_loop", "git"],
          description: "Execution mode.",
        },
        command: { type: "string", description: "Shell command." },
        cwd: { type: "string", description: "Working directory." },
        prompt: { type: "string", description: "Triage goal." },
        path: { type: "string", description: "Target file path." },
        instruction: { type: "string", description: "File write/edit brief." },
        contextFiles: { type: "array", items: { type: "string" }, description: "Reference files." },
        overwrite: { type: "boolean", description: "Allow overwriting existing file." },
        startLine: { type: "number", description: "Edit slice start." },
        endLine: { type: "number", description: "Edit slice end." },
        edits: {
          type: "array",
          description: "Patch specs: {path,target,replacement} (0-LLM) or {path,instruction}.",
          items: {
            type: "object",
            properties: {
              path: { type: "string" },
              target: { type: "string" },
              replacement: { type: "string" },
              instruction: { type: "string" },
              startLine: { type: "number" },
              endLine: { type: "number" },
            },
            required: ["path"],
          },
        },
        files: { type: "array", items: { type: "string" }, description: "Allowed files." },
        maxIters: { type: "number", description: "Max fix iterations." },
        syntaxCheck: { type: "boolean", description: "Verify syntax & rollback on error." },
        repoDir: { type: "string", description: "Git repo path." },
        action: { type: "string", enum: ["commit_and_push", "commit", "push", "status"], description: "Git action." },
        message: { type: "string", description: "Explicit commit message." },
        remote: { type: "string", description: "Git remote." },
        branch: { type: "string", description: "Git branch." },
      },
      required: ["mode"],
    },
  },
  {
    name: "local_agent",
    description:
      "Manage up to 5 parallel local qwen4 agents (0 cloud tokens). Actions: start, status, wait (waitMode='any'|'all', <=120s), swarm.",
    inputSchema: {
      type: "object",
      properties: {
        action: { type: "string", enum: ["start", "status", "wait", "swarm"], description: "Agent action." },
        tasks: {
          type: "array",
          description: "start: up to 5 agent tasks. swarm: one-shot prompts.",
          items: {
            type: "object",
            properties: {
              name: { type: "string", description: "Role name." },
              prompt: { type: "string", description: "Task brief." },
              owns: { type: "array", items: { type: "string" }, description: "Editable paths/globs." },
              workspace: { type: "string", description: "Workspace root." },
              readRoots: { type: "array", items: { type: "string" }, description: "Extra read-only roots." },
              outputPath: { type: "string", description: "Path for full deliverable." },
              verifyCommand: { type: "string", description: "Verify command before finish." },
              files: { type: "array", items: { type: "string" }, description: "swarm files." },
              maxSteps: { type: "number", description: "Step cap (default 60, max 100)." },
            },
            required: ["prompt"],
          },
        },
        jobIds: { type: "array", items: { type: "string" }, description: "Target job IDs." },
        timeoutSec: { type: "number", description: "Wait seconds (<=120)." },
        waitMode: { type: "string", enum: ["any", "all"], description: "Wait for any or all jobs." },
        systemPrompt: { type: "string", description: "Swarm system prompt." },
      },
      required: ["action"],
    },
  },
];

const LEGACY_TOOL_OP = {
  local_aide: "analyze:prompt",
  local_skeleton: "analyze:skeleton",
  local_repomap: "analyze:repomap",
  local_search: "analyze:search",
  local_diff: "analyze:diff",
  local_compact: "analyze:compact",
  local_read_smart: "analyze:read_smart",
  local_run_triage: "execute:run_triage",
  local_write_file: "execute:write_file",
  local_edit_file: "execute:edit_file",
  local_git: "execute:git",
  local_swarm: "agent:swarm",
  local_agent_start: "agent:start",
  local_agent_status: "agent:status",
  local_agent_wait: "agent:wait",
};

const ANALYZE_MODES = new Set([
  "prompt", "files", "read_smart", "skeleton", "repomap",
  "search", "diff", "compact", "investigate", "code_review",
]);

const EXECUTE_MODES = new Set([
  "run_triage", "write_file", "edit_file", "apply_patch", "test_fix_loop", "git",
]);

const AGENT_ACTIONS = new Set(["start", "status", "wait", "swarm"]);

function resolveOperation(toolName, args) {
  if (toolName === "local_analyze") {
    const mode = String(args?.mode ?? "").trim().toLowerCase();
    if (!mode) return { errorText: "local_analyze: mode is required" };
    if (!ANALYZE_MODES.has(mode)) return { errorText: `local_analyze: unknown mode '${mode}'` };
    return { op: mode === "files" ? "analyze:prompt" : `analyze:${mode}` };
  }
  if (toolName === "local_execute") {
    const mode = String(args?.mode ?? "").trim().toLowerCase();
    if (!mode) return { errorText: "local_execute: mode is required" };
    if (!EXECUTE_MODES.has(mode)) return { errorText: `local_execute: unknown mode '${mode}'` };
    return { op: `execute:${mode}` };
  }
  if (toolName === "local_agent") {
    const action = String(args?.action ?? "").trim().toLowerCase();
    if (!action) return { errorText: "local_agent: action is required" };
    if (!AGENT_ACTIONS.has(action)) return { errorText: `local_agent: unknown action '${action}'` };
    return { op: `agent:${action}` };
  }
  if (Object.prototype.hasOwnProperty.call(LEGACY_TOOL_OP, toolName)) {
    return { op: LEGACY_TOOL_OP[toolName] };
  }
  return { unknownTool: true };
}

async function handleRequest(req) {
  const { id, method, params } = req;

  if (method === "initialize") {
    if (params?.clientInfo?.name) {
      setDetectedMcpClientName(params.clientInfo.name);
    }
    await writeJsonRpc({
      jsonrpc: "2.0",
      id,
      result: {
        protocolVersion: "2024-11-05",
        capabilities: { tools: {} },
        serverInfo: { name: "local-aide", version: "5.0.0" },
      },
    });
    return;
  }

  if (method === "notifications/initialized" || id === undefined) return;

  if (method === "tools/list") {
    await writeJsonRpc({ jsonrpc: "2.0", id, result: { tools: TOOLS } });
    return;
  }

  if (method === "tools/call") {
    try {
      const a = params?.arguments ?? {};
      const name = params?.name;
      const resolved = resolveOperation(name, a);
      if (resolved.unknownTool) {
        await writeJsonRpc({ jsonrpc: "2.0", id, error: { code: -32601, message: `Unknown tool: ${name}` } });
        return;
      }
      if (resolved.errorText) {
        await writeJsonRpc({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: resolved.errorText }], isError: true } });
        return;
      }
      const op = resolved.op;

      if (op === "analyze:skeleton") {
        const t0 = performance.now();
        const files = Array.isArray(a.files) ? a.files.map(String) : [];
        const maxLines = Number(a.maxLines || 60);
        const text = await extractSkeletonsBatch(files, maxLines, MODE_OUTPUT_CAPS.skeleton);
        let inBytes = 0;
        let rawTokens = 0;
        for (const f of files) {
          try {
            if (existsSync(f)) {
              const st = statSync(f);
              inBytes += st.size;
              if (st.size <= MAX_SKELETON_BYTES) rawTokens += estimateBpeTokens(readFileSync(f, "utf8"));
            }
          } catch {}
        }
        const outTokens = estimateBpeTokens(text);
        const label = files.length === 1 ? `Outlined ${files[0].split(/[\\/]/).pop()}` : `Outlined ${files.length} files`;
        recordLocalTool("skeleton", rawTokens, outTokens, performance.now() - t0, inBytes, Buffer.byteLength(text, "utf8"), label, files.length > 0 ? dirname(resolve(files[0])) : defaultWorkspace());
        await sendToolResult(id, name, text, false, { op, noLlm: true });
        return;
      }

      if (op === "analyze:repomap") {
        const t0 = performance.now();
        const dir = String(a.dir || a.repoDir || defaultWorkspace());
        const text = await buildRepoMap(dir, Number(a.maxFiles || 40), MODE_OUTPUT_CAPS.repomap);
        const outTokens = estimateBpeTokens(text);
        const label = `Mapped ${dir.split(/[\\/]/).filter(Boolean).pop() || dir}`;
        // Honest repomap raw context estimate: ~5x the compressed symbol map
        recordLocalTool("repomap", outTokens * 5, outTokens, performance.now() - t0, Buffer.byteLength(dir, "utf8"), Buffer.byteLength(text, "utf8"), label, dir);
        await sendToolResult(id, name, text, false, { op, noLlm: true });
        return;
      }

      if (op === "analyze:investigate") {
        const rawRes = await runLocalInvestigate({
          query: a.query || a.goal || a.prompt,
          dir: a.dir || a.repoDir || defaultWorkspace(),
          maxFiles: a.maxFiles || 6,
        });
        const { isError, text } = normalizeMacroResult(rawRes);
        if (!isError) touchLocalSessionFiles(true);
        await sendToolResult(id, name, text, isError, { op });
        return;
      }

      if (op === "analyze:code_review") {
        if (Boolean(a.autoFix)) {
          await writeJsonRpc({
            jsonrpc: "2.0",
            id,
            result: {
              content: [{
                type: "text",
                text: "local_analyze is strictly read-only (readOnlyHint: true) and refuses autoFix=true. Run local_analyze(mode=\"code_review\") first, then apply desired edits via local_execute(mode=\"apply_patch\").",
              }],
              isError: true,
            },
          });
          return;
        }
        const rawRes = await runLocalCodeReview({
          repoDir: a.repoDir || a.dir || defaultWorkspace(),
          staged: Boolean(a.staged),
          autoFix: false,
          focus: String(a.focus || a.prompt || ""),
        });
        const { isError, text } = normalizeMacroResult(rawRes);
        if (!isError) touchLocalSessionFiles(true);
        await sendToolResult(id, name, text, isError, { op });
        return;
      }

      if (op === "execute:apply_patch") {
        const rawRes = await runLocalApplyPatch({
          edits: a.edits,
          syntaxCheck: a.syntaxCheck !== false,
        });
        const { isError, text } = normalizeMacroResult(rawRes);
        if (!isError) touchLocalSessionFiles(rawRes?.tier !== "zero-llm");
        await sendToolResult(id, name, text, isError, { op, noLlm: true });
        return;
      }

      if (op === "execute:test_fix_loop") {
        const rawRes = await runLocalTestFixLoop({
          command: a.command,
          cwd: a.cwd || defaultWorkspace(),
          files: a.files || [],
          maxIters: a.maxIters || 4,
        });
        const { isError, text } = normalizeMacroResult(rawRes);
        if (!isError) touchLocalSessionFiles(true);
        await sendToolResult(id, name, text, isError, { op });
        return;
      }

      if (op === "agent:start") {
        const disabled = await getLocalAiDisabledReason();
        if (disabled) {
          await writeJsonRpc({
            jsonrpc: "2.0",
            id,
            result: {
              content: [{ type: "text", text: `Local AI disabled (${disabled}). Local models cannot be used and are not required right now—proceed directly on the cloud model.` }],
              isError: true,
            },
          });
          return;
        }
        const swarmCfg = loadSwarmConfig();
        const MAX_LOCAL_SLOTS = Math.max(1, Math.min(8, getMaxLocalSlots()));
        const defaultMaxSteps = swarmCfg?.agent?.maxSteps || 60;
        const tasks = Array.isArray(a.tasks) ? a.tasks.slice(0, MAX_LOCAL_SLOTS) : [];
        if (tasks.length === 0) {
          await writeJsonRpc({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: "local_agent_start: empty tasks array" }], isError: true } });
          return;
        }
        mkdirSync(AGENTS_DIR, { recursive: true });
        const launched = [];
        for (let i = 0; i < tasks.length; i++) {
          const t = tasks[i] || {};
          const jobId = `la-${Date.now().toString(36)}-${i + 1}-${Math.random().toString(16).slice(2, 6)}`;
          const label = `local-${i + 1}`;
          const ws = String(t.workspace || defaultWorkspace()).trim() || defaultWorkspace();
          const owns = Array.isArray(t.owns) ? t.owns.map((x) => String(x || "").trim()).filter(Boolean) : [];
          const readRoots = Array.isArray(t.readRoots) ? t.readRoots.map((x) => String(x || "").trim()).filter(Boolean) : [];
          const outputPath = String(t.outputPath || "").trim();
          const verifyCommand = String(t.verifyCommand || "").trim();
          const maxSteps = normalizeMaxSteps(t.maxSteps, defaultMaxSteps);
          const initState = {
            jobId,
            label,
            name: String(t.name || label),
            prompt: String(t.prompt || "").trim(),
            owns,
            workspace: ws,
            callerHarness: detectCallerPlatform(),
            callerModel: detectCallerModel("", detectCallerPlatform()),
            callerChatId: detectCallerChatId("", detectCallerPlatform()),
            ...(readRoots.length > 0 ? { readRoots } : {}),
            ...(outputPath ? { outputPath } : {}),
            ...(verifyCommand ? { verifyCommand } : {}),
            maxSteps,
            status: "queued",
            step: 0,
            lastAction: "queued",
            recentActions: [],
            filesChanged: [],
            summary: "",
            error: "",
            lastToolError: "",
            createdAt: new Date().toISOString(),
            updatedAt: new Date().toISOString(),
          };
          const jobFile = join(AGENTS_DIR, `${jobId}.json`);
          writeFileSync(jobFile, JSON.stringify(initState, null, 2) + "\n", "utf8");
          const child = spawn(process.execPath, [RUNNER_SCRIPT, "--job-file", jobFile], {
            detached: true,
            stdio: "ignore",
            windowsHide: true,
          });
          child.unref();
          launched.push({ jobId, label, name: initState.name, owns, workspace: ws, maxSteps });
        }
        if (!isTestIsolated()) {
          try {
            const now = new Date().toISOString();
            writeFileSync(LAST_AGENTS_FILE, now, "utf8");
            writeFileSync(LAST_CALL_FILE, now, "utf8");
          } catch {}
        }
        const freeSlots = Math.max(0, MAX_LOCAL_SLOTS - launched.length);
        await writeJsonRpc({
          jsonrpc: "2.0",
          id,
          result: {
            content: [
              {
                type: "text",
                text: JSON.stringify(
                  {
                    jobIds: launched.map((x) => x.jobId),
                    maxSlots: MAX_LOCAL_SLOTS,
                    freeSlots,
                    agents: launched,
                  },
                  null,
                  2
                ),
              },
            ],
            isError: false,
          },
        });
        return;
      }

      if (op === "agent:status") {
        const MAX_LOCAL_SLOTS = getMaxLocalSlots();
        mkdirSync(AGENTS_DIR, { recursive: true });
        let ids = Array.isArray(a.jobIds) ? a.jobIds.map(String).filter(Boolean) : [];
        if (ids.length === 0) {
          ids = readdirSync(AGENTS_DIR)
            .filter((f) => f.endsWith(".json"))
            .map((f) => ({ f, m: statSync(join(AGENTS_DIR, f)).mtimeMs }))
            .sort((x, y) => y.m - x.m)
            .slice(0, 8)
            .map((x) => x.f.replace(/\.json$/, ""));
        }
        const statuses = ids.map((jid) => {
          const fp = join(AGENTS_DIR, `${jid}.json`);
          if (!existsSync(fp)) return { jobId: jid, status: "not_found" };
          try {
            const st = JSON.parse(readFileSync(fp, "utf8").replace(/^\uFEFF/, ""));
            return formatAgentStatus(st);
          } catch (e) {
            return { jobId: jid, status: "read_error", error: e.message };
          }
        });
        const activeCount = statuses.filter((s) => s.status === "queued" || s.status === "running").length;
        const completedJobIds = statuses.filter((s) => s.status === "done" || s.status === "error" || s.status === "stopped").map((s) => s.jobId);
        const freeSlots = Math.max(0, MAX_LOCAL_SLOTS - activeCount);
        const payload = {
          activeCount,
          maxSlots: MAX_LOCAL_SLOTS,
          freeSlots,
          completedJobIds,
          slotAvailableNotice: freeSlots > 0 ? `${freeSlots} of ${MAX_LOCAL_SLOTS} local qwen4 slots are free for the next tedious task.` : "",
          agents: statuses,
        };
        await writeJsonRpc({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: JSON.stringify(payload, null, 2) }], isError: false } });
        return;
      }

      if (op === "agent:wait") {
        const MAX_LOCAL_SLOTS = getMaxLocalSlots();
        const ids = Array.isArray(a.jobIds) ? a.jobIds.map(String).filter(Boolean) : [];
        if (ids.length === 0) {
          await writeJsonRpc({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: "local_agent_wait: empty jobIds" }], isError: true } });
          return;
        }
        const waitMode = String(a.waitMode || (ids.length > 1 ? "any" : "all")).toLowerCase() === "all" ? "all" : "any";
        // Raised ceiling to 120s so longer multi-step agent runs can complete cleanly in one wait call
        const timeoutSec = Math.min(120, Math.max(1, Number(a.timeoutSec || 45)));
        const deadline = Date.now() + timeoutSec * 1000;
        const readAll = () =>
          ids.map((jid) => {
            const fp = join(AGENTS_DIR, `${jid}.json`);
            if (!existsSync(fp)) return { jobId: jid, status: "not_found" };
            try { return JSON.parse(readFileSync(fp, "utf8").replace(/^\uFEFF/, "")); } catch { return { jobId: jid, status: "running" }; }
          });
        const isActive = (s) => s.status === "queued" || s.status === "running";
        let cur = readAll();
        const shouldContinue = (list) => (waitMode === "any" ? list.every(isActive) : list.some(isActive));
        while (Date.now() < deadline && shouldContinue(cur)) {
          await new Promise((r) => setTimeout(r, 300));
          cur = readAll();
        }
        const out = cur.map(formatAgentStatus);
        const activeCount = out.filter(isActive).length;
        const newlyCompleted = out.filter((s) => !isActive(s)).map((s) => s.jobId);
        const freeSlots = Math.max(0, MAX_LOCAL_SLOTS - activeCount);
        const payload = {
          waitMode,
          newlyCompleted,
          activeCount,
          maxSlots: MAX_LOCAL_SLOTS,
          freeSlots,
          slotAvailableNotice: freeSlots > 0 ? `${freeSlots} of ${MAX_LOCAL_SLOTS} local qwen4 slots are free — orchestrator may assign the next tedious task.` : "",
          agents: out,
        };
        await writeJsonRpc({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: JSON.stringify(payload, null, 2) }], isError: false } });
        return;
      }

      if (op === "agent:swarm") {
        const disabled = await getLocalAiDisabledReason();
        if (disabled) {
          await writeJsonRpc({
            jsonrpc: "2.0",
            id,
            result: {
              content: [{ type: "text", text: `Local AI disabled (${disabled}). Local models cannot be used and are not required right now—proceed directly on the cloud model.` }],
              isError: true,
            },
          });
          return;
        }
        const tasks = Array.isArray(a.tasks) ? a.tasks : [];
        if (tasks.length === 0) {
          await writeJsonRpc({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: "local_swarm: empty tasks array" }], isError: true } });
          return;
        }
        const sysPrompt = String(a.systemPrompt ?? "");
        const results = [];
        for (let i = 0; i < tasks.length; i += 4) {
          const batch = tasks.slice(i, i + 4);
          const batchOut = await Promise.all(
            batch.map(async (t, idx) => {
              const label = String(t?.name || `local-worker-${i + idx + 1}`);
              const prompt = String(t?.prompt ?? "").trim();
              const files = Array.isArray(t?.files) ? t.files.map(String).filter(Boolean) : [];
              if (!prompt && files.length === 0) return `### ${label}\n[error] empty prompt`;
              const res = await runPsJson({ prompt, files, systemPrompt: sysPrompt });
              return `### ${label}${res.isError ? " [error]" : ""}\n${res.text}`;
            })
          );
          results.push(...batchOut);
        }
        if (!isTestIsolated()) {
          try {
            mkdirSync(STATE_DIR, { recursive: true });
            const now = new Date().toISOString();
            writeFileSync(LAST_SWARM_FILE, now, "utf8");
            writeFileSync(LAST_CALL_FILE, now, "utf8");
          } catch {}
        }
        await sendToolResult(id, name, results.join("\n\n"), false, { op });
        return;
      }

      if (op === "execute:git") {
        const repoDir = String(a.repoDir || a.cwd || defaultWorkspace());
        const action = String(a.action || "commit_and_push").toLowerCase();
        const remote = assertSafeGitRef(a.remote || "origin", "remote");
        const branch = assertSafeGitRef(a.branch || "HEAD", "branch");
        const files = Array.isArray(a.files) ? a.files.map(String).filter(Boolean) : [];
        const runGit = async (gitArgs) => {
          const r = await execFileAsync("git", ["-C", repoDir, ...gitArgs], { timeoutMs: 60000, throwOnError: true });
          return (r.stdout || "").trim();
        };

        if (action === "status") {
          const st = await runGit(["status", "--short"]);
          const head = await runGit(["log", "-n", "3", "--oneline"]);
          await sendToolResult(id, name, `STATUS:\n${st || "(clean)"}\n\nRECENT:\n${head}`, false, { op, noLlm: true });
          return;
        }

        const explicitMsg = String(a.message || "").trim();
        const needsLlm = (action === "commit" || action === "commit_and_push") && !explicitMsg;
        if (needsLlm) {
          const disabled = await getLocalAiDisabledReason();
          if (disabled) {
            await writeJsonRpc({
              jsonrpc: "2.0",
              id,
              result: {
                content: [{ type: "text", text: `Local AI disabled (${disabled}). Pass 'message' or run git directly on the cloud model.` }],
                isError: true,
              },
            });
            return;
          }
        }

        let usedLlm = false;
        const outLines = [];
        if (action === "commit" || action === "commit_and_push") {
          if (files.length > 0) await runGit(["add", "--", ...files]);
          else await runGit(["add", "-A"]);
          const stagedList = await runGit(["diff", "--staged", "--name-only"]);
          if (!stagedList) {
            outLines.push("Nothing staged to commit.");
          } else {
            let commitMsg = explicitMsg;
            if (!commitMsg) {
              const draft = await runPsJson({
                gitDiff: true,
                modeOverride: "git",
                repoDir,
                staged: true,
                prompt:
                  "Write ONLY a single concise imperative git commit subject line (<=72 characters, no quotes, no markdown, no code fences, no body) summarizing these staged changes.",
              });
              if (!draft.isError && draft.text) {
                commitMsg = draft.text.split(/\r?\n/)[0].replace(/^["'`]+|["'`]+$/g, "").trim().slice(0, 72);
                if (commitMsg) usedLlm = true;
              }
              if (!commitMsg) commitMsg = "Update project files";
            }
            const commitOut = await runGit(["commit", "-m", commitMsg]);
            outLines.push(`COMMITTED: ${commitMsg}`);
            outLines.push(commitOut.split(/\r?\n/)[0] || "");
          }
        }

        if (action === "push" || action === "commit_and_push") {
          const pushOut = await runGit(["push", "--", remote, branch]);
          outLines.push(`PUSHED: ${remote} ${branch}${pushOut ? ` (${pushOut})` : ""}`);
        }

        const head = await runGit(["log", "-n", "1", "--oneline"]);
        outLines.push(`HEAD: ${head}`);
        touchLocalSessionFiles(usedLlm);
        await sendToolResult(id, name, outLines.filter(Boolean).join("\n"), false, { op, noLlm: true });
        return;
      }

      if (op === "analyze:read_smart") {
        const t0 = performance.now();
        const files = Array.isArray(a.files) ? a.files.map((x) => String(x || "").trim()).filter(Boolean) : [];
        if (files.length === 0) {
          await writeJsonRpc({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: "local_read_smart: files array is required" }], isError: true } });
          return;
        }
        const missing = files.filter((f) => !existsSync(f));
        if (missing.length > 0) {
          await writeJsonRpc({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: `local_read_smart: file not found: ${missing.join(", ")}` }], isError: true } });
          return;
        }
        const query = String(a.query ?? a.prompt ?? "").trim();
        const maxLines = Math.max(20, Math.min(400, Number(a.maxLines || 150)));
        const reqStart = Number(a.startLine || 0);
        const reqEnd = Number(a.endLine || 0);
        const hasRange = (Number.isFinite(reqStart) && reqStart > 0) || (Number.isFinite(reqEnd) && reqEnd > 0);
        let totalLines = 0;
        let totalBytes = 0;
        let rawTokens = 0;

        if (hasRange && !query) {
          const rangeBlocks = [];
          for (const f of files) {
            const st = statSync(f);
            totalBytes += st.size;
            const content = readFileSync(f, "utf8");
            const lines = content ? content.replace(/\r?\n$/, "").split(/\r?\n/) : [];
            rawTokens += estimateBpeTokens(content);
            const s = Math.max(1, Math.min(lines.length, Math.floor(reqStart || 1)));
            const e = reqEnd > 0
              ? Math.min(lines.length, Math.max(s, Math.floor(reqEnd)))
              : Math.min(lines.length, s + maxLines - 1);
            const slice = lines.slice(s - 1, e);
            const numbered = slice.map((l, idx) => `${s + idx}: ${l}`).join("\n");
            rangeBlocks.push(`=== FILE: ${f} (lines ${s}-${e} of ${lines.length}) ===\n${numbered}`);
          }
          const outText = rangeBlocks.join("\n\n");
          const outTokens = estimateBpeTokens(outText);
          touchLocalSessionFiles(false);
          recordLocalTool("read-smart", rawTokens, outTokens, performance.now() - t0, totalBytes, Buffer.byteLength(outText, "utf8"), `Range read: ${files.map((f) => basename(f)).join(", ")}`, dirname(resolve(files[0])));
          await sendToolResult(id, name, outText, false, { op, noLlm: true });
          return;
        }

        const smallBlocks = [];
        for (const f of files) {
          const st = statSync(f);
          totalBytes += st.size;
          if (st.size <= 256 * 1024) {
            const content = readFileSync(f, "utf8");
            const lines = content ? content.replace(/\r?\n$/, "").split(/\r?\n/) : [];
            totalLines += lines.length;
            rawTokens += estimateBpeTokens(content);
            if (!query && totalLines <= maxLines) {
              const numbered = lines.map((l, idx) => `${idx + 1}: ${l}`).join("\n");
              smallBlocks.push(`=== FILE: ${f} (${lines.length} lines) ===\n${numbered}`);
            }
          } else {
            totalLines += maxLines + 1;
          }
        }
        if (!query && totalLines <= maxLines && smallBlocks.length === files.length) {
          const outText = smallBlocks.join("\n\n");
          const outTokens = estimateBpeTokens(outText);
          touchLocalSessionFiles(false);
          recordLocalTool("read-smart", rawTokens, outTokens, performance.now() - t0, totalBytes, Buffer.byteLength(outText, "utf8"), `Instant read: ${files.map((f) => basename(f)).join(", ")}`, dirname(resolve(files[0])));
          await sendToolResult(id, name, outText, false, { op, noLlm: true });
          return;
        }
        if (!query) {
          const skelText = await extractSkeletonsBatch(files, 60, MODE_OUTPUT_CAPS.read_smart);
          const outTokens = estimateBpeTokens(skelText);
          touchLocalSessionFiles(false);
          recordLocalTool("read-smart", rawTokens, outTokens, performance.now() - t0, totalBytes, Buffer.byteLength(skelText, "utf8"), `Smart skeleton: ${files.map((f) => basename(f)).join(", ")}`, dirname(resolve(files[0])));
          await sendToolResult(
            id,
            name,
            `${skelText}\n\n[Tip: Pass query="..." or startLine/endLine to local_analyze(mode="read_smart") to extract specific logic via qwen4, or use read_file with StartLine/EndLine.]`,
            false,
            { op, noLlm: true }
          );
          return;
        }
        const disabled = await getLocalAiDisabledReason();
        if (disabled) {
          await writeJsonRpc({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: `Local AI disabled (${disabled}). Proceed directly on the cloud model.` }], isError: true } });
          return;
        }
        const rangeHint = hasRange ? ` (focus on lines ${Math.max(1, Math.floor(reqStart || 1))}-${reqEnd > 0 ? Math.floor(reqEnd) : "end"})` : "";
        const { isError, text } = await runPsJson({
          modeOverride: "files",
          files,
          ...(totalBytes > 32000 ? { allowLongTimeout: true, timeoutMs: 35000, ttftMs: 25000 } : {}),
          systemPrompt:
            "You are a precise code extractor. Answer the query concisely using ONLY facts from the provided files, citing exact file paths and approximate line numbers / symbol names. Keep output compact.",
          prompt: `Query${rangeHint}: ${query}`,
          summaryOverride: `Smart read (${files.map((f) => basename(f)).join(", ")}): ${query.slice(0, 45)}`,
        });
        if (!isError) touchLocalSessionFiles(true);
        await sendToolResult(id, name, text, isError, { op });
        return;
      }

      if (op === "execute:write_file") {
        const targetPath = String(a.path ?? a.filePath ?? a.file ?? "").trim();
        const instruction = String(a.instruction ?? a.prompt ?? "").trim();
        const overwrite = a.overwrite !== false;
        const contextFiles = Array.isArray(a.contextFiles) ? a.contextFiles.map((x) => String(x || "").trim()).filter(Boolean) : [];
        if (!targetPath || !instruction) {
          await writeJsonRpc({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: "local_write_file: both 'path' and 'instruction' are required" }], isError: true } });
          return;
        }
        if (isSensitiveWritePath(targetPath)) {
          await writeJsonRpc({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: `local_write_file: refused sensitive system/credential path: ${targetPath}` }], isError: true } });
          return;
        }
        if (!overwrite && existsSync(targetPath)) {
          await writeJsonRpc({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: `local_write_file: file already exists and overwrite=false: ${targetPath}` }], isError: true } });
          return;
        }
        const disabled = await getLocalAiDisabledReason();
        if (disabled) {
          await writeJsonRpc({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: `Local AI disabled (${disabled}). Proceed directly on the cloud model.` }], isError: true } });
          return;
        }
        const extraSys = String(a.systemPrompt ?? "").trim();
        const sys = [
          "You are a senior software engineer authoring a complete production file.",
          "Output ONLY the exact raw file contents to write to disk.",
          "Do NOT include prose, explanations, or markdown commentary outside the file contents.",
          extraSys,
        ].filter(Boolean).join("\n");
        const { isError, text } = await runPsJson({
          modeOverride: "write",
          allowLongTimeout: true,
          timeoutMs: 60000,
          files: contextFiles,
          systemPrompt: sys,
          prompt: `Target file path: ${targetPath}\n\nInstruction:\n${instruction}`,
          noAutoCompact: true,
          numPredict: 8192,
          summaryOverride: `Local write: ${basename(targetPath)}`,
        });
        if (isError || !text.trim()) {
          await writeJsonRpc({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: text || "local_write_file: empty model output" }], isError: true } });
          return;
        }
        const finalBody = stripOuterCodeFence(text);
        mkdirSync(dirname(targetPath), { recursive: true });
        writeFileSync(targetPath, finalBody.endsWith("\n") ? finalBody : finalBody + "\n", "utf8");
        touchLocalSessionFiles(true);
        const lineCount = finalBody.split(/\r?\n/).length;
        const byteCount = Buffer.byteLength(finalBody, "utf8");
        const skel = extractSkeleton(targetPath, 40, MODE_OUTPUT_CAPS.write_file);
        const manifest = `WROTE: ${targetPath} (${lineCount} lines, ${byteCount} bytes)\n${skel}`;
        await sendToolResult(id, name, manifest, false, { op, noLlm: true });
        return;
      }

      if (op === "execute:edit_file") {
        const targetPath = String(a.path ?? a.filePath ?? a.file ?? "").trim();
        const instruction = String(a.instruction ?? a.prompt ?? "").trim();
        const contextFiles = Array.isArray(a.contextFiles) ? a.contextFiles.map((x) => String(x || "").trim()).filter(Boolean) : [];
        if (!targetPath || !instruction) {
          await writeJsonRpc({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: "local_edit_file: both 'path' and 'instruction' are required" }], isError: true } });
          return;
        }
        if (isSensitiveWritePath(targetPath)) {
          await writeJsonRpc({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: `local_edit_file: refused sensitive system/credential path: ${targetPath}` }], isError: true } });
          return;
        }
        if (!existsSync(targetPath)) {
          await writeJsonRpc({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: `local_edit_file: file not found: ${targetPath}` }], isError: true } });
          return;
        }
        const disabled = await getLocalAiDisabledReason();
        if (disabled) {
          await writeJsonRpc({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: `Local AI disabled (${disabled}). Proceed directly on the cloud model.` }], isError: true } });
          return;
        }
        const original = readFileSync(targetPath, "utf8");
        const origLines = original.split(/\r?\n/);
        const startLine = Math.max(1, Number(a.startLine || 1));
        const endLine = Math.min(origLines.length, Number(a.endLine || origLines.length));
        const snippet = origLines.slice(startLine - 1, endLine).join("\n");
        const sys = [
          "You are a precise code editor. Return ONLY a valid JSON object (no prose) of the form:",
          '{"summary":"one concise sentence","edits":[{"target":"exact verbatim substring from the file","replacement":"replacement text"}]}',
          "Rules: Every 'target' MUST appear verbatim and uniquely in the target file snippet (include 1-2 surrounding lines if needed for uniqueness). Preserve indentation and line endings.",
        ].join("\n");
        const editPrompt = [
          `Target file: ${targetPath} (lines ${startLine}-${endLine} of ${origLines.length})`,
          `Instruction: ${instruction}`,
          "",
          "=== TARGET FILE SNIPPET ===",
          snippet,
        ].join("\n");
        const { isError, text } = await runPsJson({
          modeOverride: "edit",
          allowLongTimeout: true,
          timeoutMs: 45000,
          files: contextFiles,
          systemPrompt: sys,
          prompt: editPrompt,
          noAutoCompact: true,
          numPredict: 6144,
          summaryOverride: `Local edit: ${basename(targetPath)}`,
        });
        if (isError || !text.trim()) {
          await writeJsonRpc({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: text || "local_edit_file: empty model output" }], isError: true } });
          return;
        }
        const parsed = parseJsonObjectLoose(text);
        const edits = Array.isArray(parsed?.edits) ? parsed.edits : [];
        if (edits.length === 0) {
          await writeJsonRpc({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: `local_edit_file: model returned no valid edits JSON. Raw snippet: ${text.slice(0, 300)}` }], isError: true } });
          return;
        }
        const applied = applyTextPatches(original, edits);
        if (!applied.ok) {
          await writeJsonRpc({
            jsonrpc: "2.0",
            id,
            result: { content: [{ type: "text", text: `local_edit_file: ${applied.errors.join("; ")} (file unchanged)` }], isError: true },
          });
          return;
        }
        const working = applied.content;
        writeFileAtomic(targetPath, working);
        touchLocalSessionFiles(true);
        const diff = buildCompactDiffSummary(original, working, 24);
        const summaryLine = String(parsed?.summary || `Applied ${edits.length} edit(s)`).trim();
        const out = `EDITED: ${targetPath} (${edits.length} edit(s), +${diff.addedCount}/-${diff.removedCount} lines near L${diff.startLine})\nSummary: ${summaryLine}\n${diff.preview}`;
        await sendToolResult(id, name, out, false, { op, noLlm: true });
        return;
      }

      let psPayload = null;
      if (op === "analyze:prompt") {
        const prompt = String(a.prompt ?? "").trim();
        const files = Array.isArray(a.files) ? a.files.map(String).filter(Boolean) : [];
        if (!prompt && files.length === 0) {
          await writeJsonRpc({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: `${name}: empty prompt` }], isError: true } });
          return;
        }
        psPayload = { prompt, files, systemPrompt: String(a.systemPrompt ?? "") };
      } else if (op === "analyze:search") {
        const pattern = String(a.pattern ?? "").trim();
        if (!pattern) {
          await writeJsonRpc({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: `${name}: empty pattern` }], isError: true } });
          return;
        }
        psPayload = {
          searchDir: String(a.dir || a.searchDir || a.repoDir || defaultWorkspace()),
          pattern,
          prompt: String(a.prompt ?? "").trim() || "Summarize matches.",
        };
      } else if (op === "analyze:diff") {
        psPayload = {
          gitDiff: true,
          repoDir: String(a.repoDir || a.dir || defaultWorkspace()),
          staged: Boolean(a.staged),
          prompt: String(a.prompt ?? "").trim() || "Summarize and review this git diff.",
        };
      } else if (op === "execute:run_triage") {
        const command = String(a.command ?? "").trim();
        if (!command) {
          await writeJsonRpc({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: `${name}: empty command` }], isError: true } });
          return;
        }
        psPayload = {
          command,
          cwd: String(a.cwd || a.repoDir || defaultWorkspace()),
          prompt: String(a.prompt ?? "").trim() || "Triage this command output.",
        };
      } else if (op === "analyze:compact") {
        const rawText = String(a.text ?? "").trim();
        if (!rawText) {
          await writeJsonRpc({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: `${name}: empty text` }], isError: true } });
          return;
        }
        const goalVal = String(a.goal || a.prompt || "").trim();
        const goal = goalVal ? ` Preserve: ${goalVal}` : "";
        psPayload = {
          modeOverride: "compact",
          systemPrompt: "Compress the input into a dense, factual bullet summary under 200 tokens. Keep file paths, symbols, errors, and decisions; drop filler.",
          prompt: `Compact this context.${goal}\n\n${rawText}`,
        };
      } else {
        await writeJsonRpc({ jsonrpc: "2.0", id, error: { code: -32601, message: `Unknown tool: ${name}` } });
        return;
      }

      const disabled = await getLocalAiDisabledReason();
      if (disabled) {
        await writeJsonRpc({
          jsonrpc: "2.0",
          id,
          result: {
            content: [{ type: "text", text: `Local AI disabled (${disabled}). Local models cannot be used and are not required right now—proceed directly on the cloud model.` }],
            isError: true,
          },
        });
        return;
      }

      const { isError, text } = await runPsJson(psPayload);
      await sendToolResult(id, name, text, isError, { op });
    } catch (err) {
      await writeJsonRpc({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text: err?.message || "internal error" }], isError: true } });
    }
    return;
  }

  await writeJsonRpc({ jsonrpc: "2.0", id, error: { code: -32601, message: `Method not found: ${method}` } });
}

// Only start stdin JSON-RPC loop when invoked directly
const isMain = Boolean(process.argv[1]) && resolve(process.argv[1]) === resolve(fileURLToPath(import.meta.url));
if (isMain) {
  const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
  const inFlight = new Set();

  rl.on("line", (line) => {
    if (!line.trim()) return;
    let req;
    try {
      req = JSON.parse(line);
    } catch {
      return;
    }
    // Concurrent dispatch: fast requests (e.g. local_agent(start)) never queue behind slow ones!
    const p = handleRequest(req).catch((err) => {
      if (req?.id !== undefined) {
        return writeJsonRpc({
          jsonrpc: "2.0",
          id: req.id,
          result: { content: [{ type: "text", text: err?.message || "internal error" }], isError: true },
        });
      }
    });
    inFlight.add(p);
    p.finally(() => inFlight.delete(p));
  });

  rl.on("close", () => {
    Promise.allSettled([...inFlight]).then(() => _stdoutChain);
  });
}
