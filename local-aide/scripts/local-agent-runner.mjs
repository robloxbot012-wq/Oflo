import { spawnSync } from "node:child_process";
import {
  appendFileSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  realpathSync,
  statSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import http from "node:http";
import https from "node:https";
import { createHash } from "node:crypto";
import { homedir } from "node:os";
import { dirname, extname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { execFileAsync, runShellAsync, spawnAsync } from "./async-exec.mjs";
import { distillErrorsFirst } from "./deterministic-parsers.mjs";
import { buildTelemetryRecordV2, estimateBpeTokens } from "./local-aide-client.mjs";
import { queryGraphifyIndex, syntaxCheck } from "./local-macros.mjs";
import { applyTextPatches } from "./patch-utils.mjs";
import {
  fetchRouterStatus,
  getCallerTag,
  getMachineName,
  getModelName,
  httpRequestJson,
  invalidateEndpointCache,
  isTestIsolated,
  resolveOllamaEndpoint,
  resolveOllamaEndpoints,
  resolveStateDir,
  writeFileAtomic,
} from "./runtime-config.mjs";
import { getLocalAiDisabledReason } from "./training-guard.mjs";
import { checkCircuitBreakerWithProbe, recordLocalFailure, recordLocalSuccess } from "./circuit-breaker.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = resolve(__dirname, "..");
const CONFIG_PATH = join(ROOT_DIR, "swarm-config.json");
const MODEL = getModelName();

const KEEP_ALIVE_HTTP_AGENT = new http.Agent({ keepAlive: true, maxSockets: 16 });
const KEEP_ALIVE_HTTPS_AGENT = new https.Agent({ keepAlive: true, maxSockets: 16 });
const SKIP_DIRS = new Set([
  "node_modules", ".git", "bin", "obj", "dist", "build", ".venv", "venv",
  "__pycache__", "target", "coverage", ".next", "graphify-out",
]);

const CODE_EXTS = new Set([
  ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".py", ".ps1", ".psm1",
  ".go", ".rs", ".cs", ".java", ".kt", ".cpp", ".c", ".h", ".hpp", ".md", ".json",
]);

const SYMBOL_REGEXES = [
  /^\s*(export\s+)?(async\s+)?function\s+([A-Za-z0-9_$]+)\s*\([^)]*\)/,
  /^\s*(export\s+)?(default\s+)?(abstract\s+)?(class|interface|type|enum|struct|trait)\s+([A-Za-z0-9_$]+)/,
  /^\s*(export\s+)?const\s+([A-Za-z0-9_$]+)\s*(?::[^=]+)?=\s*(async\s+)?(\([^)]*\)|[A-Za-z0-9_$]+)(?:\s*:\s*[^=>{]+)?\s*=>/,
  /^\s*(async\s+)?def\s+([A-Za-z0-9_]+)\s*\([^)]*\)/,
  /^\s*function\s+([A-Za-z0-9_-]+)\s*(\([^)]*\))?/,
  /^\s*(pub\s+)?(async\s+)?fn\s+([A-Za-z0-9_]+)/,
  /^\s*func\s+(\([^)]+\)\s*)?([A-Za-z0-9_]+)\s*\(/,
  /^\s*(public|private|protected|internal)\s+(static\s+)?(async\s+)?[A-Za-z0-9_<>\[\]]+\s+([A-Za-z0-9_]+)\s*\(/,
  /^\s*#{1,3}\s+.+/,
];

const SENSITIVE_WRITE_PATH_RX =
  /(?:^|[\\/])(?:\.ssh|\.gnupg|\.aws|\.git[\\/]hooks)(?:[\\/]|$)|^[a-z]:[\\/]windows(?:[\\/]|$)|^\/(?:etc|bin|sbin|usr|boot|sys|proc)(?:\/|$)/i;

const FALLBACK_CONFIG_PATH = join(homedir(), "local-aide", "swarm-config.json");

export const PER_TOOL_OUTPUT_CAP_BYTES = 12 * 1024;

export function loadSwarmConfig() {
  for (const cfgPath of [CONFIG_PATH, FALLBACK_CONFIG_PATH]) {
    try {
      if (existsSync(cfgPath)) return JSON.parse(readFileSync(cfgPath, "utf8").replace(/^\uFEFF/, ""));
    } catch {}
  }
  return {
    localAgentsFirst: 5,
    modelLadder: [
      "Claude Opus 5.5 (High)",
      "Gemini 4 Carbon (High)",
      "Gemini 4 Carbon (Medium)",
      "Gemini 4 Neon (High)",
      "Gemini 4 Neon (Medium)",
      "Gemini 4 Hydrogen (High)",
      "Gemini 4 Hydrogen (Medium)",
      "Gemini 4 Hydrogen (Low)",
    ],
    tiersBelowOrchestrator: 1,
    agent: {
      maxSteps: 60,
      maxMinutes: 30,
      commandAllowList: [
        "dotnet build",
        "dotnet test",
        "npm test",
        "npm run",
        "node",
        "npx",
        "python -m pytest",
        "python -m py_compile",
        "pytest",
        "powershell -NoProfile -Command",
        "pwsh",
        "cargo check",
        "cargo test",
        "go test",
        "git status",
        "git diff",
        "git log",
      ],
    },
  };
}

// ── Rolling Context Window Manager ──────────────────────────────────────────

export class ContextWindowManager {
  constructor({
    slotCtxCap = 131072,
    perToolMaxBytes = PER_TOOL_OUTPUT_CAP_BYTES,
    compactTriggerRatio = 0.70,
    emergencyTargetRatio = 0.40,
  } = {}) {
    this.slotCtxCap = Math.max(8192, Number(slotCtxCap) || 131072);
    this.maxContextTokens = Math.floor(this.slotCtxCap * 0.75);
    this.perToolMaxBytes = Math.max(1024, Number(perToolMaxBytes) || PER_TOOL_OUTPUT_CAP_BYTES);
    this.compactTriggerRatio = compactTriggerRatio;
    this.emergencyTargetRatio = emergencyTargetRatio;
    this.compactionCount = 0;
  }

  capToolOutput(toolName, rawText) {
    const text = String(rawText ?? "");
    const bytes = Buffer.byteLength(text, "utf8");
    if (bytes <= this.perToolMaxBytes) return text;
    const notice = `\n\n[Tool output capped: ${(bytes / 1024).toFixed(1)}KB -> ${(this.perToolMaxBytes / 1024).toFixed(1)}KB]`;
    const budgetChars = Math.max(400, this.perToolMaxBytes - Buffer.byteLength(notice, "utf8") - 64);
    const distilled = distillErrorsFirst(text, { toolName: String(toolName || "tool"), maxChars: budgetChars });
    return `${distilled}${notice}`;
  }

  estimateMessageTokens(msg) {
    if (!msg) return 0;
    let tok = 8;
    if (typeof msg.content === "string") tok += estimateBpeTokens(msg.content);
    if (Array.isArray(msg.tool_calls)) {
      tok += estimateBpeTokens(JSON.stringify(msg.tool_calls));
    }
    return tok;
  }

  estimateTotalTokens(messages) {
    let total = 0;
    for (const m of messages) total += this.estimateMessageTokens(m);
    return total;
  }

  summarizeDropped(dropped) {
    const lines = [`[Context Compaction Summary: ${dropped.length} earlier message(s) compacted to stay within ${this.maxContextTokens} token budget]`];
    const toolsUsed = [];
    const errorsSeen = [];
    for (const m of dropped) {
      if (m.role === "assistant" && Array.isArray(m.tool_calls)) {
        for (const tc of m.tool_calls) {
          const fn = tc?.function?.name || "tool";
          let argsPreview = "";
          try {
            const a = typeof tc?.function?.arguments === "string" ? JSON.parse(tc.function.arguments) : tc?.function?.arguments || {};
            argsPreview = a.path || a.dir || a.pattern || a.command || a.query || "";
          } catch {}
          toolsUsed.push(`${fn}${argsPreview ? `(${String(argsPreview).slice(0, 50)})` : ""}`);
        }
      } else if (m.role === "tool" && typeof m.content === "string") {
        const firstLine = m.content.split(/\r?\n/)[0]?.slice(0, 110) || "";
        if (/^(Error:|exit=[1-9]|\[LOOP-BREAKER\])/i.test(m.content.trim())) {
          errorsSeen.push(`${m.name || "tool"}: ${firstLine}`);
        }
      } else if (m.role === "assistant" && typeof m.content === "string" && m.content.trim()) {
        lines.push(`Assistant note: ${m.content.trim().replace(/\s+/g, " ").slice(0, 180)}`);
      }
    }
    if (toolsUsed.length > 0) {
      lines.push(`Earlier actions: ${toolsUsed.slice(-24).join("; ")}`);
    }
    if (errorsSeen.length > 0) {
      lines.push(`Earlier errors: ${errorsSeen.slice(-8).join(" | ")}`);
    }
    return lines.join("\n").slice(0, 2400);
  }

  /**
   * Compact conversation messages in place if estimated tokens cross trigger ratio (70%)
   * or when forced on HTTP 400 retry (40%). Preserves valid tool_call/tool message pairs.
   */
  maybeCompact(messages, { forceRatio = null } = {}) {
    if (!Array.isArray(messages) || messages.length <= 4) {
      return { compacted: false, beforeTokens: this.estimateTotalTokens(messages || []), afterTokens: this.estimateTotalTokens(messages || []) };
    }
    const beforeTokens = this.estimateTotalTokens(messages);
    const triggerLimit = forceRatio !== null
      ? Math.floor(this.maxContextTokens * forceRatio)
      : Math.floor(this.maxContextTokens * this.compactTriggerRatio);

    if (forceRatio === null && beforeTokens < triggerLimit) {
      return { compacted: false, beforeTokens, afterTokens: beforeTokens };
    }

    const targetTokens = forceRatio !== null
      ? Math.floor(this.maxContextTokens * forceRatio)
      : Math.floor(this.maxContextTokens * 0.50);

    // Keep pinned prefix: system (index 0) + initial user prompt (index 1)
    const pinnedCount = Math.min(2, messages.length);
    const pinned = messages.slice(0, pinnedCount);
    const rest = messages.slice(pinnedCount);

    // Group `rest` into atomic turn units so an assistant tool_calls message stays paired with its tool responses
    const groups = [];
    for (let i = 0; i < rest.length; i++) {
      const m = rest[i];
      if (m.role === "assistant" && Array.isArray(m.tool_calls) && m.tool_calls.length > 0) {
        const grp = [m];
        while (i + 1 < rest.length && rest[i + 1].role === "tool") {
          grp.push(rest[++i]);
        }
        groups.push(grp);
      } else {
        groups.push([m]);
      }
    }

    // Keep as many recent groups as fit under targetTokens (minimum 1 most recent group)
    const pinnedTok = this.estimateTotalTokens(pinned);
    const summaryReserve = 450;
    const availForTail = Math.max(600, targetTokens - pinnedTok - summaryReserve);

    const keptGroups = [];
    let tailTok = 0;
    for (let i = groups.length - 1; i >= 0; i--) {
      const gTok = this.estimateTotalTokens(groups[i]);
      if (keptGroups.length > 0 && tailTok + gTok > availForTail) break;
      keptGroups.unshift(groups[i]);
      tailTok += gTok;
    }

    const dropCount = groups.length - keptGroups.length;
    const droppedMsgs = groups.slice(0, dropCount).flat();
    let keptMsgs = keptGroups.flat();

    // On emergency compaction (HTTP 400 retry), also shrink large tool payloads inside kept tail
    if (forceRatio !== null && pinnedTok + tailTok > targetTokens) {
      const maxPerKeptTool = Math.max(800, Math.floor((targetTokens * 2.5) / Math.max(1, keptMsgs.length)));
      keptMsgs = keptMsgs.map((m) => {
        if (m.role === "tool" && typeof m.content === "string" && m.content.length > maxPerKeptTool) {
          return {
            ...m,
            content: distillErrorsFirst(m.content, { toolName: m.name || "tool", maxChars: maxPerKeptTool }) + "\n[compacted for context retry]",
          };
        }
        return m;
      });
    }

    const next = [...pinned];
    if (droppedMsgs.length > 0) {
      next.push({ role: "user", content: this.summarizeDropped(droppedMsgs) });
    }
    next.push(...keptMsgs);

    messages.splice(0, messages.length, ...next);
    this.compactionCount++;
    const afterTokens = this.estimateTotalTokens(messages);
    return { compacted: true, beforeTokens, afterTokens, droppedCount: droppedMsgs.length };
  }
}

// ── Path & Symlink Sandbox Helpers ──────────────────────────────────────────

function normSlash(p) {
  return String(p || "").replace(/\\/g, "/").replace(/\/+$/, "");
}

function resolveRealAncestor(absPath) {
  let cur = absPath;
  const tail = [];
  while (!existsSync(cur)) {
    const parent = dirname(cur);
    if (parent === cur) break;
    tail.unshift(cur.slice(parent.length + (parent.endsWith(sep) ? 0 : 1)));
    cur = parent;
  }
  let realBase = cur;
  try {
    if (existsSync(cur)) realBase = realpathSync(cur);
  } catch {}
  return tail.length ? join(realBase, ...tail) : realBase;
}

function isInsideRootWithRealpath(rootDir, candidate) {
  const rootAbs = resolve(rootDir);
  const rootReal = resolveRealAncestor(rootAbs);
  const rel = relative(rootAbs, candidate);
  if (rel.startsWith("..") || isAbsolute(rel)) return false;
  const realCand = resolveRealAncestor(candidate);
  const realRel = relative(rootReal, realCand);
  if (realRel.startsWith("..") || isAbsolute(realRel)) return false;
  return true;
}

export function resolveInsideWorkspace(workspace, targetPath) {
  const wsAbs = resolve(workspace);
  const wsReal = resolveRealAncestor(wsAbs);
  const candidate = isAbsolute(String(targetPath || ""))
    ? resolve(String(targetPath))
    : resolve(wsAbs, String(targetPath || "."));
  const rel = relative(wsAbs, candidate);
  if (rel.startsWith("..") || isAbsolute(rel)) {
    throw new Error(`Path "${targetPath}" escapes workspace "${wsAbs}"`);
  }
  const realCandidate = resolveRealAncestor(candidate);
  const realRel = relative(wsReal, realCandidate);
  if (realRel.startsWith("..") || isAbsolute(realRel)) {
    throw new Error(`Path "${targetPath}" escapes workspace "${wsAbs}" via symlink`);
  }
  return candidate;
}

/**
 * Resolve a read-only path against `workspace` OR any configured `readRoots`,
 * enforcing lexical containment AND realpath symlink escape protection on every root.
 */
export function resolveReadablePath(workspace, readRoots, targetPath) {
  const raw = String(targetPath || ".").trim() || ".";
  const wsAbs = resolve(workspace);
  const candidate = isAbsolute(raw) ? resolve(raw) : resolve(wsAbs, raw);

  if (isInsideRootWithRealpath(wsAbs, candidate)) {
    return candidate;
  }

  const extras = Array.isArray(readRoots) ? readRoots.map((r) => String(r || "").trim()).filter(Boolean) : [];
  for (const root of extras) {
    const rootAbs = resolve(root);
    if (isInsideRootWithRealpath(rootAbs, candidate)) {
      return candidate;
    }
  }

  throw new Error(`Path "${targetPath}" escapes workspace "${wsAbs}" and configured readRoots`);
}

function globToRegex(glob) {
  const g = normSlash(glob).replace(/^\.\//, "");
  let re = "^";
  for (let i = 0; i < g.length; i++) {
    const ch = g[i];
    if (ch === "*" && g[i + 1] === "*") {
      if (g[i + 2] === "/") {
        re += "(?:.*/)?";
        i += 2;
      } else {
        re += ".*";
        i += 1;
      }
    } else if (ch === "*") {
      re += "[^/]*";
    } else if (ch === "?") {
      re += "[^/]";
    } else if (/[.+^${}()|[\]\\]/.test(ch)) {
      re += "\\" + ch;
    } else {
      re += ch;
    }
  }
  re += "$";
  return new RegExp(re, "i");
}

export function isPathOwned(workspace, absPath, owns) {
  if (!Array.isArray(owns) || owns.length === 0) return false;
  const wsAbs = resolve(workspace);
  const rel = normSlash(relative(wsAbs, absPath));
  const absNorm = normSlash(absPath);
  for (const rawPattern of owns) {
    const pat = String(rawPattern || "").trim();
    if (!pat) continue;
    const patNorm = normSlash(pat);
    if (isAbsolute(pat)) {
      if (absNorm.toLowerCase() === patNorm.toLowerCase() || absNorm.toLowerCase().startsWith(patNorm.toLowerCase() + "/")) {
        return true;
      }
      const patRel = normSlash(relative(wsAbs, resolve(pat)));
      if (!patRel.startsWith("..") && globToRegex(patRel).test(rel)) return true;
    } else {
      const clean = patNorm.replace(/^\.\//, "");
      if (rel.toLowerCase() === clean.toLowerCase() || rel.toLowerCase().startsWith(clean.toLowerCase() + "/")) {
        return true;
      }
      if (globToRegex(clean).test(rel)) return true;
    }
  }
  return false;
}

// ── Command Validation (with safe chained && / ; / read-only | support) ─────

const FORBIDDEN_UNQUOTED_OP_RE = /([><`]|[$]\(|\|\|)/;
const BLOCKED_BIN_RE = /(?:^|\s)(rm|del|erase|rmdir|rd|remove-item|curl|wget|invoke-webrequest|iwr|irm|ssh|scp|cmd)(?=$|\s)/i;
const BLOCKED_SHELL_BIN_RE = /(?:^|\s)(powershell|pwsh)(?=$|\s)/i;
const BLOCKED_INLINE_PS_RE = /(?:^|[\s;|&"'()])(remove-item|ri|iex|invoke-expression|start-process|saps|set-content|sc|out-file|new-object|webclient|new-webserviceproxy|invoke-webrequest|invoke-restmethod|iwr|irm|curl|wget|rm|del|erase|rmdir|rd|ssh|scp|cmd\.exe|-enc(?:odedcommand)?)(?=$|[\s;|&"'()])|\[(?:system\.)?io\.file\]|\[(?:system\.)?net\.webclient\]/i;
const BLOCKED_NODE_EVAL_RE = /\b(?:require\s*\(\s*['"](?:node:)?(?:fs|child_process|http|https|net|dgram)['"]\s*\)|import\s*\(\s*['"](?:node:)?(?:fs|child_process|http|https|net|dgram)['"]\s*\)|unlinkSync|rmSync|writeFileSync|execSync|spawnSync)\b/i;
const READONLY_PIPE_FILTER_RE = /^(?:Select-Object|Select-String|Measure-Object|Sort-Object|Where-Object|Format-Table|head|tail|grep|rg|wc|sort|uniq|findstr|cut)(?:\s|$)/i;

function scanUnquotedCommand(cmd) {
  let unquoted = "";
  let quote = null;
  for (let i = 0; i < cmd.length; i++) {
    const c = cmd[i];
    if (quote) {
      if (c === "\\" && cmd[i + 1] === quote) {
        i++;
      } else if (c === "\\" && cmd[i + 1] === "\\" && cmd[i + 2] === quote) {
        i++;
      } else if (c === quote) {
        quote = null;
        unquoted += " ";
      }
    } else if (c === '"' || c === "'") {
      quote = c;
      unquoted += " ";
    } else {
      unquoted += c;
    }
  }
  return { unquoted, unclosedQuote: quote };
}

/**
 * Split a command string on unquoted `&&`, `;`, and `|` while preserving quoted strings.
 * Rejects single unquoted `&` (background) and `||`.
 */
function splitChainedSegments(cmd) {
  const segments = [];
  let cur = "";
  let prevSep = "";
  let quote = null;

  for (let i = 0; i < cmd.length; i++) {
    const c = cmd[i];
    if (quote) {
      cur += c;
      if (c === "\\" && i + 1 < cmd.length && cmd[i + 1] === quote) {
        cur += cmd[++i];
      } else if (c === "\\" && i + 2 < cmd.length && cmd[i + 1] === "\\" && cmd[i + 2] === quote) {
        cur += cmd[++i];
      } else if (c === quote) {
        quote = null;
      }
      continue;
    }
    if (c === '"' || c === "'") {
      quote = c;
      cur += c;
      continue;
    }
    if (c === "&" && cmd[i + 1] === "&") {
      segments.push({ sep: prevSep, text: cur.trim() });
      cur = "";
      prevSep = "&&";
      i++;
      continue;
    }
    if (c === "&") {
      return { error: 'Command contains forbidden unquoted shell operator "&"' };
    }
    if (c === "|" && cmd[i + 1] === "|") {
      return { error: 'Command contains forbidden unquoted shell operator "||"' };
    }
    if (c === "|" || c === ";") {
      segments.push({ sep: prevSep, text: cur.trim() });
      cur = "";
      prevSep = c;
      continue;
    }
    cur += c;
  }

  if (quote) {
    return { error: `Command has unclosed ${quote} quote` };
  }
  segments.push({ sep: prevSep, text: cur.trim() });
  return { segments };
}

function validateSingleSegment(segText, allowList, isPipeStage = false, sepLabel = "") {
  const cmd = String(segText || "").trim();
  if (!cmd) return { ok: false, reason: `Empty command segment${sepLabel ? ` after "${sepLabel}"` : ""}` };

  const { unquoted, unclosedQuote } = scanUnquotedCommand(cmd);
  if (unclosedQuote) {
    return { ok: false, reason: `Command has unclosed ${unclosedQuote} quote` };
  }
  const opMatch = unquoted.match(FORBIDDEN_UNQUOTED_OP_RE);
  if (opMatch) {
    return {
      ok: false,
      reason: `Command contains forbidden unquoted shell operator "${opMatch[1]}"`,
    };
  }
  const binMatch = unquoted.match(BLOCKED_BIN_RE);
  if (binMatch) {
    return { ok: false, reason: `Command contains blocked executable "${binMatch[1]}"` };
  }

  if (isPipeStage) {
    if (!READONLY_PIPE_FILTER_RE.test(cmd)) {
      return {
        ok: false,
        reason: `Pipe segment after "|" must be a read-only filter (Select-Object, Select-String, head, tail, grep, rg, wc, sort, uniq, findstr), got "${cmd.slice(0, 40)}"`,
      };
    }
    const shMatch = unquoted.match(BLOCKED_SHELL_BIN_RE);
    if (shMatch) return { ok: false, reason: `Pipe segment contains blocked shell "${shMatch[1]}"` };
    if (cmd.includes("`")) return { ok: false, reason: "Pipe segment contains backtick obfuscation" };
    return { ok: true };
  }

  const lower = cmd.toLowerCase();
  const matchedPrefix = (allowList || [])
    .map((p) => String(p || "").trim())
    .find((p) => p && (lower === p.toLowerCase() || lower.startsWith(p.toLowerCase() + " ")));
  if (!matchedPrefix) {
    const sepNote = sepLabel ? ` after "${sepLabel}"` : "";
    return {
      ok: false,
      reason: `Command segment${sepNote} does not start with an allowed prefix: [${(allowList || []).join(", ")}]`,
    };
  }

  const isPsPrefix = /^(powershell|pwsh)(\s|$)/i.test(matchedPrefix);
  if (!isPsPrefix) {
    const shMatch = unquoted.match(BLOCKED_SHELL_BIN_RE);
    if (shMatch) {
      return { ok: false, reason: `Command contains blocked shell executable "${shMatch[1]}"` };
    }
    if (/^(node|npx)(\s|$)/i.test(matchedPrefix) && /(?:^|\s)(?:-e|--eval)(?=$|\s)/i.test(unquoted)) {
      const nodeBad = cmd.match(BLOCKED_NODE_EVAL_RE);
      if (nodeBad) {
        return { ok: false, reason: `Node inline eval contains blocked API "${nodeBad[0]}"` };
      }
    }
  } else {
    if (cmd.includes("`")) {
      return { ok: false, reason: "PowerShell command contains backtick escape obfuscation" };
    }
    const psDangerous = cmd.match(BLOCKED_INLINE_PS_RE);
    if (psDangerous) {
      return { ok: false, reason: `PowerShell command contains blocked destructive/network cmdlet "${psDangerous[0].trim()}"` };
    }
  }
  return { ok: true };
}

export function validateCommand(command, allowList) {
  const cmd = String(command || "").trim();
  if (!cmd) return { ok: false, reason: "Empty command" };
  if (/[\r\n]/.test(cmd)) {
    return { ok: false, reason: "Command contains forbidden newline character" };
  }

  const split = splitChainedSegments(cmd);
  if (split.error) return { ok: false, reason: split.error };
  const segments = split.segments;

  for (let i = 0; i < segments.length; i++) {
    const seg = segments[i];
    const isPipe = seg.sep === "|";
    const res = validateSingleSegment(seg.text, allowList, isPipe, seg.sep);
    if (!res.ok) return res;
  }

  return { ok: true, chained: segments.length > 1 };
}

export function splitArgs(cmd) {
  const out = [];
  let cur = "";
  let quote = null;
  let hasToken = false;
  for (let i = 0; i < cmd.length; i++) {
    const c = cmd[i];
    if (quote) {
      if (c === "\\" && cmd[i + 1] === quote) {
        cur += quote;
        i++;
      } else if (c === "\\" && cmd[i + 1] === "\\" && cmd[i + 2] === quote) {
        cur += "\\";
        i++;
      } else if (c === quote) {
        quote = null;
      } else {
        cur += c;
      }
    } else if (c === '"' || c === "'") {
      quote = c;
      hasToken = true;
    } else if (/\s/.test(c)) {
      if (hasToken) {
        out.push(cur);
        cur = "";
        hasToken = false;
      }
    } else {
      cur += c;
      hasToken = true;
    }
  }
  if (hasToken) out.push(cur);
  return out;
}

export function isToolResultErrorOrEmpty(toolOut) {
  const s = String(toolOut ?? "").trim();
  if (!s) return true;
  return /^(Error:|Disallowed|Command not allowed|No matches|\(no matches\)|\[\]|exit=[1-9]\d*\b)/i.test(s);
}

// ── Shared 0-LLM Tool Implementations (skeleton, repomap, graphify_query) ──

function extractSkeletonLocal(filePath, maxLines = 80) {
  if (!existsSync(filePath)) return `Error: file not found: ${filePath}`;
  const st = statSync(filePath);
  if (!st.isFile()) return `Error: not a file: ${filePath}`;
  if (st.size > 2 * 1024 * 1024) return `Error: file too large (>2MB): ${filePath}`;
  const lines = readFileSync(filePath, "utf8").split(/\r?\n/);
  const out = [`=== SKELETON: ${filePath} (${lines.length} lines) ===`];
  let count = 0;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (SYMBOL_REGEXES.some((re) => re.test(line))) {
      out.push(`L${i + 1}: ${line.trimEnd().slice(0, 110)}`);
      count++;
      if (count >= maxLines) {
        out.push(`... (truncated at ${maxLines} symbols)`);
        break;
      }
    }
  }
  if (count === 0) {
    out.push("(no top-level symbols matched; preview first 20 lines)");
    for (let i = 0; i < Math.min(20, lines.length); i++) {
      out.push(`L${i + 1}: ${lines[i].trimEnd().slice(0, 110)}`);
    }
  }
  return out.join("\n");
}

function buildRepoMapLocal(rootDir, maxFiles = 50) {
  if (!existsSync(rootDir)) return `Error: directory not found: ${rootDir}`;
  const files = [];
  const queue = [rootDir];
  while (queue.length > 0 && files.length < maxFiles) {
    const dir = queue.shift();
    let entries;
    try { entries = readdirSync(dir, { withFileTypes: true }); } catch { continue; }
    for (const ent of entries) {
      if (files.length >= maxFiles) break;
      if (ent.isDirectory()) {
        if (!SKIP_DIRS.has(ent.name)) queue.push(join(dir, ent.name));
      } else if (ent.isFile()) {
        if (CODE_EXTS.has(extname(ent.name).toLowerCase())) files.push(join(dir, ent.name));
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
        if (SYMBOL_REGEXES.some((re) => re.test(lines[i]))) {
          syms.push(`L${i + 1}:${lines[i].trim().slice(0, 60)}`);
        }
      }
      const rel = relative(rootDir, f) || f;
      blocks.push(`${rel} (${lines.length}L)${syms.length ? " -> " + syms.join(" | ") : ""}`);
    } catch {}
  }
  return blocks.join("\n");
}

function searchPureJs(dir, workspace, pattern, useRegex = false) {
  const hits = [];
  let rx = null;
  if (useRegex) {
    try {
      rx = new RegExp(pattern, "i");
    } catch (err) {
      return `Error: invalid regex "${pattern}": ${err.message}`;
    }
  }
  const queue = [dir];
  while (queue.length && hits.length < 100) {
    const cur = queue.shift();
    let ents = [];
    try { ents = readdirSync(cur, { withFileTypes: true }); } catch { continue; }
    for (const e of ents) {
      if (hits.length >= 100) break;
      if (e.isDirectory()) {
        if (!SKIP_DIRS.has(e.name)) queue.push(join(cur, e.name));
      } else if (e.isFile()) {
        const fp = join(cur, e.name);
        try {
          if (statSync(fp).size > 512 * 1024) continue;
          const ls = readFileSync(fp, "utf8").split(/\r?\n/);
          for (let i = 0; i < ls.length && hits.length < 100; i++) {
            const matched = rx ? rx.test(ls[i]) : ls[i].includes(pattern);
            if (matched) {
              const displayPath = isInsideRootWithRealpath(workspace, fp) ? relative(workspace, fp) : fp;
              hits.push(`${displayPath}:${i + 1}:${ls[i].slice(0, 160)}`);
            }
          }
        } catch {}
      }
    }
  }
  return hits.length ? hits.join("\n") : "(no matches)";
}

function syntaxCheckSync(filePath) {
  const ext = extname(filePath).toLowerCase();
  if (ext === ".json") {
    try {
      JSON.parse(readFileSync(filePath, "utf8").replace(/^\uFEFF/, ""));
      return { ok: true, output: "" };
    } catch (err) {
      return { ok: false, output: `JSON syntax error: ${err?.message || err}` };
    }
  }
  if (ext === ".js" || ext === ".mjs" || ext === ".cjs") {
    const r = spawnSync(process.execPath, ["--check", filePath], { encoding: "utf8", windowsHide: true, timeout: 10000 });
    return { ok: r.status === 0, output: (r.stderr || r.stdout || "").trim() };
  }
  if (ext === ".py") {
    const r = spawnSync("python", ["-m", "py_compile", filePath], { encoding: "utf8", windowsHide: true, timeout: 10000 });
    if (r.error && r.error.code === "ENOENT") return { ok: true, output: "" };
    return { ok: r.status === 0, output: (r.stderr || r.stdout || "").trim() };
  }
  return { ok: true, output: "" };
}

function prepareBatchedPatch(args, ctx) {
  const { workspace, owns } = ctx;
  const edits = Array.isArray(args?.edits) ? args.edits : [];
  if (edits.length === 0) return { error: "Error: apply_patch requires a non-empty edits array" };
  if (edits.length > 20) return { error: "Error: apply_patch max 20 edits per call" };

  // Group edits per file and validate ownership + targets in memory BEFORE touching disk
  const byFile = new Map();
  for (let i = 0; i < edits.length; i++) {
    const e = edits[i] || {};
    if (!e.path || typeof e.target !== "string" || typeof e.replacement !== "string") {
      return { error: `Error: edit[${i}] requires path, target (string), and replacement (string)` };
    }
    const absPath = resolveInsideWorkspace(workspace, e.path);
    if (!isPathOwned(workspace, absPath, owns)) {
      return { error: `Error: apply_patch refused — "${e.path}" is outside owns [${owns.join(", ")}]` };
    }
    if (!byFile.has(absPath)) {
      const existed = existsSync(absPath);
      const original = existed ? readFileSync(absPath, "utf8") : "";
      byFile.set(absPath, { absPath, relPath: normSlash(relative(workspace, absPath)), existed, original, working: original, count: 0 });
    }
    const entry = byFile.get(absPath);
    if (e.target === "") {
      entry.working = e.replacement;
    } else {
      if (!entry.existed && entry.working === "") {
        return { error: `Error: file not found for target patch: ${e.path}` };
      }
      const applied = applyTextPatches(entry.working, [{ target: e.target, replacement: e.replacement }], { requireUnique: true });
      if (!applied.ok) {
        return { error: `Error: ${applied.errors.join("; ")} in ${e.path} (batch aborted; no files modified)` };
      }
      entry.working = applied.content;
    }
    entry.count++;
  }

  return { entries: [...byFile.values()] };
}

function rollbackBatch(entries) {
  for (const entry of entries) {
    try {
      if (entry.existed) writeFileSync(entry.absPath, entry.original, "utf8");
      else if (existsSync(entry.absPath)) unlinkSync(entry.absPath);
    } catch {}
  }
}

/**
 * Synchronous tool executor (12 tools) — preserved for unit tests & direct synchronous callers.
 */
export function executeTool(toolName, args, ctx) {
  const { workspace, readRoots = [], owns, allowList, filesChanged } = ctx;

  if (toolName === "list_dir") {
    const dir = resolveReadablePath(workspace, readRoots, args?.path || ".");
    if (!existsSync(dir)) return `Error: directory not found: ${dir}`;
    const entries = readdirSync(dir, { withFileTypes: true })
      .filter((e) => !SKIP_DIRS.has(e.name))
      .slice(0, 200)
      .map((e) => (e.isDirectory() ? `${e.name}/` : e.name));
    return entries.length ? entries.join("\n") : "(empty directory)";
  }

  if (toolName === "read_file") {
    const filePath = resolveReadablePath(workspace, readRoots, args?.path);
    if (!existsSync(filePath)) return `Error: file not found: ${args?.path}`;
    const st = statSync(filePath);
    if (!st.isFile()) return `Error: not a file: ${args?.path}`;
    if (st.size > 2 * 1024 * 1024) return `Error: file too large (>2MB): ${args?.path}`;
    const allLines = readFileSync(filePath, "utf8").split(/\r?\n/);
    const start = Math.max(1, Number(args?.startLine || 1));
    const end = Math.min(allLines.length, Number(args?.endLine || Math.min(allLines.length, start + 299)));
    const cappedEnd = Math.min(end, start + 299);
    const label = isInsideRootWithRealpath(workspace, filePath) ? relative(workspace, filePath) : filePath;
    const out = [`File: ${label} (showing L${start}-L${cappedEnd} of ${allLines.length})`];
    for (let i = start; i <= cappedEnd; i++) {
      out.push(`L${i}: ${allLines[i - 1]}`);
    }
    return out.join("\n");
  }

  if (toolName === "skeleton") {
    const filePath = resolveReadablePath(workspace, readRoots, args?.path);
    return extractSkeletonLocal(filePath, Math.max(10, Math.min(200, Number(args?.maxLines || 80))));
  }

  if (toolName === "repomap") {
    const dir = resolveReadablePath(workspace, readRoots, args?.dir || args?.path || ".");
    return buildRepoMapLocal(dir, Math.max(10, Math.min(120, Number(args?.maxFiles || 50))));
  }

  if (toolName === "graphify_query") {
    const dir = resolveReadablePath(workspace, readRoots, args?.dir || ".");
    const query = String(args?.query || "").trim();
    if (!query) return "Error: graphify_query requires non-empty query";
    const res = queryGraphifyIndex(dir, query, { maxHints: 25 });
    if (!res.usedGraphify || res.hints.length === 0) {
      return `(no graphify matches for "${query}" in ${dir})`;
    }
    return res.graphHintsText.trim();
  }

  if (toolName === "search") {
    const dir = resolveReadablePath(workspace, readRoots, args?.dir || ".");
    const pattern = String(args?.pattern || "").trim();
    if (!pattern) return "Error: empty search pattern";
    const useRegex = Boolean(args?.regex);
    const rgArgs = ["-n", "--max-count", "100", "--no-heading"];
    if (!useRegex) rgArgs.push("--fixed-strings");
    rgArgs.push("--", pattern, dir);
    const rg = spawnSync("rg", rgArgs, { encoding: "utf8", timeout: 15000, windowsHide: true });
    if (!rg.error && (rg.status === 0 || rg.status === 1)) {
      const txt = (rg.stdout || "").trim();
      return txt ? txt.split(/\r?\n/).slice(0, 100).join("\n") : "(no matches)";
    }
    return searchPureJs(dir, workspace, pattern, useRegex);
  }

  if (toolName === "git_diff") {
    const dir = resolveReadablePath(workspace, readRoots, args?.dir || ".");
    const gitArgs = ["-C", dir, "diff"];
    if (args?.staged) gitArgs.push("--staged");
    if (args?.statOnly) gitArgs.push("--stat");
    if (args?.path) {
      const target = resolveReadablePath(workspace, readRoots, args.path);
      gitArgs.push("--", target);
    }
    const r = spawnSync("git", gitArgs, { encoding: "utf8", timeout: 20000, windowsHide: true });
    if (r.error) return `Error: git diff failed: ${r.error.message}`;
    const out = (r.stdout || "").trim();
    return out || "(no diff)";
  }

  if (toolName === "write_file") {
    const filePath = resolveInsideWorkspace(workspace, args?.path);
    if (!isPathOwned(workspace, filePath, owns)) {
      return `Error: write refused — "${args?.path}" is outside owns [${owns.join(", ")}]`;
    }
    mkdirSync(dirname(filePath), { recursive: true });
    const content = String(args?.content ?? "");
    writeFileSync(filePath, content, "utf8");
    const rel = normSlash(relative(workspace, filePath));
    if (!filesChanged.includes(rel)) filesChanged.push(rel);
    return `Wrote ${rel} (${Buffer.byteLength(content, "utf8")} bytes)`;
  }

  if (toolName === "edit_file") {
    const filePath = resolveInsideWorkspace(workspace, args?.path);
    if (!isPathOwned(workspace, filePath, owns)) {
      return `Error: edit refused — "${args?.path}" is outside owns [${owns.join(", ")}]`;
    }
    if (!existsSync(filePath)) return `Error: file not found: ${args?.path}`;
    const target = String(args?.target ?? "");
    const replacement = String(args?.replacement ?? "");
    if (!target) return "Error: empty target string";
    const cur = readFileSync(filePath, "utf8");
    const applied = applyTextPatches(cur, [{ target, replacement }], { requireUnique: true });
    if (!applied.ok) return `Error: ${applied.errors.join("; ")} in ${args?.path}`;
    writeFileSync(filePath, applied.content, "utf8");
    const rel = normSlash(relative(workspace, filePath));
    if (!filesChanged.includes(rel)) filesChanged.push(rel);
    return `Edited ${rel}`;
  }

  if (toolName === "apply_patch") {
    const prep = prepareBatchedPatch(args, ctx);
    if (prep.error) return prep.error;
    const doSyntax = args?.syntaxCheck !== false;
    try {
      for (const entry of prep.entries) {
        mkdirSync(dirname(entry.absPath), { recursive: true });
        writeFileSync(entry.absPath, entry.working, "utf8");
      }
      if (doSyntax) {
        for (const entry of prep.entries) {
          const syn = syntaxCheckSync(entry.absPath);
          if (!syn.ok) {
            rollbackBatch(prep.entries);
            return `Error: syntax check failed on ${entry.relPath} (rolled back entire batch): ${syn.output}`;
          }
        }
      }
      for (const entry of prep.entries) {
        if (!filesChanged.includes(entry.relPath)) filesChanged.push(entry.relPath);
      }
      return `Patched ${prep.entries.length} file(s): ${prep.entries.map((e) => `${e.relPath} (${e.count} edit)`).join(", ")}`;
    } catch (err) {
      rollbackBatch(prep.entries);
      return `Error: apply_patch failed (rolled back): ${err.message}`;
    }
  }

  if (toolName === "run_command") {
    const check = validateCommand(args?.command, allowList);
    if (!check.ok) return `Error: command refused — ${check.reason}`;
    let res;
    if (check.chained) {
      const isWin = process.platform === "win32";
      res = spawnSync(
        isWin ? "powershell.exe" : "/bin/sh",
        isWin ? ["-NoProfile", "-NonInteractive", "-Command", String(args.command)] : ["-c", String(args.command)],
        { cwd: resolve(workspace), encoding: "utf8", timeout: 5 * 60 * 1000, windowsHide: true, shell: false }
      );
    } else {
      const parts = splitArgs(String(args.command));
      res = spawnSync(parts[0], parts.slice(1), {
        cwd: resolve(workspace),
        encoding: "utf8",
        timeout: 5 * 60 * 1000,
        windowsHide: true,
        shell: false,
      });
    }
    if (res.error) return `Error running command: ${res.error.message}`;
    const combined = `${res.stdout || ""}${res.stderr ? "\n" + res.stderr : ""}`.trim();
    const trimmed = combined.length > 8000 ? distillErrorsFirst(combined, { toolName: "run_command", exitCode: res.status ?? 0, maxChars: 8000 }) : combined;
    return `exit=${res.status ?? 0}\n${trimmed || "(no output)"}`;
  }

  if (toolName === "finish") {
    return `__FINISH__:${JSON.stringify({
      summary: String(args?.summary || "Completed.").trim(),
      deliverable: typeof args?.deliverable === "string" ? args.deliverable : "",
    })}`;
  }

  return `Error: unknown tool "${toolName}"`;
}

/**
 * Non-blocking async tool executor used by runAgentJob() so dashboard cancellation & heartbeats stay responsive.
 */
export async function executeToolAsync(toolName, args, ctx) {
  const { workspace, readRoots = [], allowList, filesChanged } = ctx;

  if (toolName === "search") {
    const dir = resolveReadablePath(workspace, readRoots, args?.dir || ".");
    const pattern = String(args?.pattern || "").trim();
    if (!pattern) return "Error: empty search pattern";
    const useRegex = Boolean(args?.regex);
    const rgArgs = ["-n", "--max-count", "100", "--no-heading"];
    if (!useRegex) rgArgs.push("--fixed-strings");
    rgArgs.push("--", pattern, dir);
    const rg = await execFileAsync("rg", rgArgs, { timeoutMs: 15000, maxBytes: 1024 * 1024 });
    if (!rg.error && (rg.code === 0 || rg.code === 1)) {
      const txt = (rg.stdout || "").trim();
      return txt ? txt.split(/\r?\n/).slice(0, 100).join("\n") : "(no matches)";
    }
    return searchPureJs(dir, workspace, pattern, useRegex);
  }

  if (toolName === "git_diff") {
    const dir = resolveReadablePath(workspace, readRoots, args?.dir || ".");
    const gitArgs = ["-C", dir, "diff"];
    if (args?.staged) gitArgs.push("--staged");
    if (args?.statOnly) gitArgs.push("--stat");
    if (args?.path) {
      const target = resolveReadablePath(workspace, readRoots, args.path);
      gitArgs.push("--", target);
    }
    const r = await execFileAsync("git", gitArgs, { timeoutMs: 20000, maxBytes: 2 * 1024 * 1024 });
    if (r.error) return `Error: git diff failed: ${r.error.message}`;
    return (r.stdout || "").trim() || "(no diff)";
  }

  if (toolName === "apply_patch") {
    const prep = prepareBatchedPatch(args, ctx);
    if (prep.error) return prep.error;
    const doSyntax = args?.syntaxCheck !== false;
    try {
      for (const entry of prep.entries) {
        mkdirSync(dirname(entry.absPath), { recursive: true });
        writeFileSync(entry.absPath, entry.working, "utf8");
      }
      if (doSyntax) {
        for (const entry of prep.entries) {
          const syn = await syntaxCheck(entry.absPath);
          if (!syn.ok) {
            rollbackBatch(prep.entries);
            return `Error: syntax check failed on ${entry.relPath} (rolled back entire batch): ${syn.output}`;
          }
        }
      }
      for (const entry of prep.entries) {
        if (!filesChanged.includes(entry.relPath)) filesChanged.push(entry.relPath);
      }
      return `Patched ${prep.entries.length} file(s): ${prep.entries.map((e) => `${e.relPath} (${e.count} edit)`).join(", ")}`;
    } catch (err) {
      rollbackBatch(prep.entries);
      return `Error: apply_patch failed (rolled back): ${err.message}`;
    }
  }

  if (toolName === "run_command") {
    const check = validateCommand(args?.command, allowList);
    if (!check.ok) return `Error: command refused — ${check.reason}`;
    let res;
    if (check.chained) {
      res = await runShellAsync(String(args.command), {
        cwd: resolve(workspace),
        timeoutMs: 5 * 60 * 1000,
        maxBytes: 2 * 1024 * 1024,
      });
    } else {
      const parts = splitArgs(String(args.command));
      res = await spawnAsync(parts[0], parts.slice(1), {
        cwd: resolve(workspace),
        timeoutMs: 5 * 60 * 1000,
        maxBytes: 2 * 1024 * 1024,
        shell: false,
      });
    }
    if (res.error && !res.timedOut) return `Error running command: ${res.error.message}`;
    const combined = res.combined.trim();
    const trimmed = combined.length > 8000 ? distillErrorsFirst(combined, { toolName: "run_command", exitCode: res.code, maxChars: 8000 }) : combined;
    return `exit=${res.code}\n${trimmed || "(no output)"}`;
  }

  return executeTool(toolName, args, ctx);
}

// ── 12 Agent Tools Schema ───────────────────────────────────────────────────

export const TOOL_DEFS = [
  {
    type: "function",
    function: {
      name: "list_dir",
      description: "List files and subdirectories inside workspace or configured readRoots.",
      parameters: { type: "object", properties: { path: { type: "string", description: "Relative path inside workspace or absolute path inside readRoots (default '.')." } } },
    },
  },
  {
    type: "function",
    function: {
      name: "read_file",
      description: "Read up to 300 lines of a file inside workspace or readRoots with line numbers.",
      parameters: {
        type: "object",
        properties: {
          path: { type: "string" },
          startLine: { type: "integer" },
          endLine: { type: "integer" },
        },
        required: ["path"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "skeleton",
      description: "Extract top-level symbol declarations and line numbers from a file (0-LLM fast overview).",
      parameters: {
        type: "object",
        properties: {
          path: { type: "string" },
          maxLines: { type: "integer" },
        },
        required: ["path"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "repomap",
      description: "Generate a compact directory map with file line counts and key symbols.",
      parameters: {
        type: "object",
        properties: {
          dir: { type: "string" },
          maxFiles: { type: "integer" },
        },
      },
    },
  },
  {
    type: "function",
    function: {
      name: "graphify_query",
      description: "Query graphify symbol index and edges (0-LLM) to locate definitions, callers, and related files.",
      parameters: {
        type: "object",
        properties: {
          query: { type: "string" },
          dir: { type: "string" },
        },
        required: ["query"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "search",
      description: "Search text or regex inside workspace or readRoots (max 100 matches).",
      parameters: {
        type: "object",
        properties: {
          pattern: { type: "string" },
          dir: { type: "string" },
          regex: { type: "boolean", description: "Set true to treat pattern as a regex instead of literal text." },
        },
        required: ["pattern"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "git_diff",
      description: "Inspect git diff (unstaged, staged, or --stat) in workspace or readRoots.",
      parameters: {
        type: "object",
        properties: {
          staged: { type: "boolean" },
          statOnly: { type: "boolean" },
          path: { type: "string" },
          dir: { type: "string" },
        },
      },
    },
  },
  {
    type: "function",
    function: {
      name: "write_file",
      description: "Create or overwrite a file inside your assigned owns paths.",
      parameters: {
        type: "object",
        properties: {
          path: { type: "string" },
          content: { type: "string" },
        },
        required: ["path", "content"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "edit_file",
      description: "Replace an exact unique target string inside a file within your assigned owns paths.",
      parameters: {
        type: "object",
        properties: {
          path: { type: "string" },
          target: { type: "string" },
          replacement: { type: "string" },
        },
        required: ["path", "target", "replacement"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "apply_patch",
      description: "Atomically apply batched exact edits across owned files with automatic syntaxCheck and rollback on error.",
      parameters: {
        type: "object",
        properties: {
          edits: {
            type: "array",
            items: {
              type: "object",
              properties: {
                path: { type: "string" },
                target: { type: "string" },
                replacement: { type: "string" },
              },
              required: ["path", "target", "replacement"],
            },
          },
          syntaxCheck: { type: "boolean" },
        },
        required: ["edits"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "run_command",
      description: "Run an allow-listed build/test/inspect command (supports safe && / ; allow-listed chains and read-only | filters).",
      parameters: {
        type: "object",
        properties: { command: { type: "string" } },
        required: ["command"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "finish",
      description: "Finish the task. Always provide a substantive summary, plus optional full markdown deliverable for reports/audits.",
      parameters: {
        type: "object",
        properties: {
          summary: { type: "string", description: "Concrete summary of changes, findings, and verification results." },
          deliverable: { type: "string", description: "Optional complete markdown report/audit/deliverable to save verbatim to disk." },
        },
        required: ["summary"],
      },
    },
  },
];

// ── Network & State Helpers ─────────────────────────────────────────────────

async function resolveOllamaHost() {
  return resolveOllamaEndpoint({ model: MODEL });
}

function postTelemetry(endpoint, path, obj) {
  if (isTestIsolated() || !endpoint?.monitorBaseUrl) return Promise.resolve();
  return httpRequestJson(`${endpoint.monitorBaseUrl}${path}`, {
    method: "POST",
    headers: endpoint.headers || {},
    body: obj,
    timeoutMs: 1500,
  }).catch(() => {});
}

function isAgentCancelRequested(jobFile, jobId) {
  try {
    const agentsDir = dirname(jobFile);
    if (existsSync(join(agentsDir, `${jobId}.cancel`))) return true;
    if (existsSync(join(agentsDir, "cancel-all.flag"))) return true;
    if (existsSync(jobFile)) {
      const disk = JSON.parse(readFileSync(jobFile, "utf8").replace(/^\uFEFF/, ""));
      if (disk?.cancelRequested === true || disk?.status === "stopped") return true;
    }
  } catch {}
  return false;
}

function clearAgentCancelFlag(jobFile, jobId) {
  try {
    const flag = join(dirname(jobFile), `${jobId}.cancel`);
    if (existsSync(flag)) unlinkSync(flag);
  } catch {}
}

function callOllamaChat(endpoint, messages, onTick, prefixHash = "", shouldCancel = null) {
  return new Promise((resolvePromise, reject) => {
    if (typeof shouldCancel === "function" && shouldCancel()) {
      const err = new Error("Stopped by user from dashboard");
      err.code = "AGENT_STOPPED";
      return reject(err);
    }
    const parsed = new URL(`${endpoint.ollamaBaseUrl}/api/chat`);
    const mod = parsed.protocol === "https:" ? https : http;
    let settled = false;
    let cancelTimer = null;
    const finishResolve = (val) => {
      if (settled) return;
      settled = true;
      if (cancelTimer) clearInterval(cancelTimer);
      resolvePromise(val);
    };
    const finishReject = (err) => {
      if (settled) return;
      settled = true;
      if (cancelTimer) clearInterval(cancelTimer);
      reject(err);
    };
    const body = JSON.stringify({
      model: MODEL,
      messages,
      tools: TOOL_DEFS,
      stream: true,
      think: false,
      options: { temperature: 0 },
    });
    const req = mod.request(
      {
        protocol: parsed.protocol,
        hostname: parsed.hostname,
        port: parsed.port || (parsed.protocol === "https:" ? 443 : 80),
        path: parsed.pathname + parsed.search,
        method: "POST",
        timeout: 300000,
        agent: parsed.protocol === "https:" ? KEEP_ALIVE_HTTPS_AGENT : KEEP_ALIVE_HTTP_AGENT,
        headers: {
          ...(endpoint.headers || {}),
          "Content-Type": "application/json; charset=utf-8",
          "Content-Length": Buffer.byteLength(body, "utf8"),
          "X-Aide-Priority": "swarm",
          ...(prefixHash ? { "X-Aide-Prefix-Hash": prefixHash } : {}),
        },
      },
      (res) => {
        res.setEncoding("utf8");
        const slotHeader = Number(res.headers?.["x-aide-slot"] || 0);
        let rawErr = "";
        let buf = "";
        let content = "";
        const toolCalls = [];
        let promptEvalCount = 0;
        let promptCachedCount = 0;
        let evalCount = 0;
        let evalDuration = 0;
        let tokChunks = 0;
        let firstTokMs = -1;
        let lastTickMs = 0;
        let prevTickChunks = 0;
        const startMs = Date.now();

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
            if (Array.isArray(m.tool_calls) && m.tool_calls.length > 0) {
              for (const tc of m.tool_calls) toolCalls.push(tc);
              hasTok = true;
            }
            if (Number(chunk?._tool_tokens || 0) > 0) {
              hasTok = true;
            }
            if (hasTok) {
              const now = Date.now();
              if (firstTokMs < 0) {
                firstTokMs = now;
                lastTickMs = now;
              }
              tokChunks += Number(chunk?._tool_tokens || 0) > 0 ? Number(chunk._tool_tokens) : 1;
            }
          }
          const now = Date.now();
          if (onTick && firstTokMs >= 0 && now - lastTickMs >= 500 && tokChunks > prevTickChunks) {
            const dtSec = (now - lastTickMs) / 1000;
            const delta = tokChunks - prevTickChunks;
            const liveTps = (delta >= 3 && dtSec >= 0.25)
              ? Math.round((delta / dtSec) * 10) / 10
              : Math.round((tokChunks / Math.max(0.1, (now - firstTokMs) / 1000)) * 10) / 10;
            lastTickMs = now;
            prevTickChunks = tokChunks;
            try { onTick(liveTps); } catch {}
          }
          if (chunk?.done === true) {
            if (chunk.prompt_eval_count) promptEvalCount = Number(chunk.prompt_eval_count);
            if (chunk.prompt_cached_count) promptCachedCount = Number(chunk.prompt_cached_count);
            if (chunk.eval_count) evalCount = Number(chunk.eval_count);
            if (chunk.eval_duration) evalDuration = Number(chunk.eval_duration);
          }
        };

        res.on("data", (chunk) => {
          if (res.statusCode < 200 || res.statusCode >= 300) {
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
          if (res.statusCode < 200 || res.statusCode >= 300) {
            const err = new Error(`Ollama HTTP ${res.statusCode}: ${rawErr.slice(0, 240)}`);
            err.httpStatus = res.statusCode;
            return finishReject(err);
          }
          if (buf.trim()) processLine(buf);
          finishResolve({
            message: {
              role: "assistant",
              content,
              ...(toolCalls.length ? { tool_calls: toolCalls } : {}),
            },
            prompt_eval_count: promptEvalCount,
            prompt_cached_count: promptCachedCount,
            eval_count: evalCount,
            eval_duration: evalDuration,
            slot: Number.isFinite(slotHeader) ? slotHeader : 0,
            elapsed_ms: Date.now() - startMs,
          });
        });
      }
    );
    if (typeof shouldCancel === "function") {
      cancelTimer = setInterval(() => {
        if (settled) return;
        if (shouldCancel()) {
          const err = new Error("Stopped by user from dashboard");
          err.code = "AGENT_STOPPED";
          try { req.destroy(); } catch {}
          finishReject(err);
        }
      }, 250);
      if (typeof cancelTimer.unref === "function") cancelTimer.unref();
    }
    req.on("timeout", () => { req.destroy(); finishReject(new Error("Ollama request timed out")); });
    req.on("error", (err) => finishReject(err));
    req.write(body, "utf8");
    req.end();
  });
}

function saveState(jobFile, state) {
  state.updatedAt = new Date().toISOString();
  writeFileAtomic(jobFile, JSON.stringify(state, null, 2) + "\n");
}

function persistDeliverable(jobFile, state, workspace, summaryText, deliverableText) {
  const fullBody = String(deliverableText || "").trim();
  const hasOutputPath = Boolean(String(state.outputPath || "").trim());
  const contentToWrite = fullBody || String(summaryText || "").trim();
  if (!contentToWrite) return "";

  const defaultDeliverablePath = join(dirname(jobFile), `${state.jobId}.deliverable.md`);
  let chosenPath = "";

  if (hasOutputPath) {
    try {
      const candidate = isAbsolute(state.outputPath) ? resolve(state.outputPath) : resolve(workspace, state.outputPath);
      const agentsDir = resolve(dirname(jobFile));
      const allowedDest =
        !SENSITIVE_WRITE_PATH_RX.test(candidate) &&
        (isInsideRootWithRealpath(workspace, candidate) || isInsideRootWithRealpath(agentsDir, candidate));
      if (allowedDest) {
        mkdirSync(dirname(candidate), { recursive: true });
        writeFileSync(candidate, contentToWrite.endsWith("\n") ? contentToWrite : contentToWrite + "\n", "utf8");
        chosenPath = candidate;
      }
    } catch {}
  }

  if (fullBody || (!chosenPath && contentToWrite.length > 400)) {
    try {
      mkdirSync(dirname(defaultDeliverablePath), { recursive: true });
      writeFileSync(defaultDeliverablePath, contentToWrite.endsWith("\n") ? contentToWrite : contentToWrite + "\n", "utf8");
      if (!chosenPath) chosenPath = defaultDeliverablePath;
    } catch {}
  }

  return chosenPath;
}

function recordTelemetryFinish(endpoint, state, stats, durationMs) {
  if (isTestIsolated()) return Promise.resolve();
  const stateDir = resolveStateDir();
  const now = new Date().toISOString();
  const srcHost = getMachineName();
  const targetHost = endpoint?.host || "offline";
  const returnedCloudTokens = estimateBpeTokens(state.summary || "");
  const rec = buildTelemetryRecordV2({
    ts: now,
    jobId: state.jobId,
    slot: state.slot || 0,
    sourceHost: srcHost,
    caller: getCallerTag(),
    targetHost,
    model: MODEL,
    mode: "local-agent",
    tier: "agent",
    summary: `${state.label}: ${state.summary || state.error || state.lastAction || "finished"}`,
    promptTokens: stats.uniqueContextTokens,
    completionTokens: stats.totalCompTok,
    rawPromptTokens: stats.totalPromptTok,
    cachedKvTokens: stats.totalCachedKvTok,
    uniqueContextTokens: stats.uniqueContextTokens,
    returnedCloudTokens,
    writtenTokens: stats.writtenTokens,
    tokensPerSec: stats.lastTps,
    durationMs,
    cacheHit: false,
    status: state.status,
  });
  try {
    mkdirSync(stateDir, { recursive: true });
    appendFileSync(join(stateDir, "telemetry.jsonl"), JSON.stringify(rec) + "\n", "utf8");
    appendFileSync(join(stateDir, "usage.log"), `${now}\t${srcHost}\t${targetHost}\tlocal-agent\t${stats.uniqueContextTokens * 4}\t${stats.totalCompTok * 4}\n`, "utf8");
    writeFileSync(join(stateDir, "last-call.txt"), now, "utf8");
    writeFileSync(join(stateDir, "last-llm-call.txt"), now, "utf8");
  } catch {}
  return postTelemetry(endpoint, "/ingest/finish", rec);
}

export async function runAgentJob(jobFile) {
  const state = JSON.parse(readFileSync(jobFile, "utf8").replace(/^\uFEFF/, ""));
  const cfg = loadSwarmConfig();
  const maxSteps = Math.max(1, Number(state.maxSteps || cfg.agent?.maxSteps || 60));
  const maxMinutes = Math.max(1, Number(state.maxMinutes || cfg.agent?.maxMinutes || 30));
  const allowList = Array.isArray(cfg.agent?.commandAllowList) ? cfg.agent.commandAllowList : [];
  const readRoots = Array.isArray(state.readRoots) ? state.readRoots.map((r) => String(r || "").trim()).filter(Boolean) : [];
  const verifyCommand = String(state.verifyCommand || "").trim();
  const startMs = Date.now();
  const deadlineMs = startMs + maxMinutes * 60 * 1000;

  state.status = "running";
  state.pid = process.pid;
  state.sourceHost = getMachineName();
  state.step = 0;
  state.maxSteps = maxSteps;
  state.filesChanged = state.filesChanged || [];
  state.recentActions = Array.isArray(state.recentActions) ? state.recentActions : [];
  state.lastAction = "starting";
  saveState(jobFile, state);

  const disabledReason = await getLocalAiDisabledReason();
  if (disabledReason) {
    state.status = "error";
    state.error = `Local AI disabled (${disabledReason}) — cannot run during active training`;
    saveState(jobFile, state);
    return state;
  }

  const breakerReason = await checkCircuitBreakerWithProbe();
  if (breakerReason) {
    state.status = "error";
    state.error = `Local AI paused (${breakerReason})`;
    saveState(jobFile, state);
    return state;
  }

  let host = await resolveOllamaHost();
  if (!host) {
    const errMsg = `ServerPC Ollama (11434) unreachable or model '${MODEL}' not found`;
    recordLocalFailure(errMsg, { immediateOpen: false });
    state.status = "error";
    state.error = errMsg;
    saveState(jobFile, state);
    return state;
  }

  // Query live router slot context cap so ContextWindowManager matches 131K / 65K dynamically
  let slotCtxCap = Number(state.slotCtxCap || 0);
  if (!slotCtxCap) {
    const routerStatus = await fetchRouterStatus({ endpoint: host, timeoutMs: 400 });
    slotCtxCap = routerStatus?.slotCtxCap || 131072;
  }
  const ctxMgr = new ContextWindowManager({ slotCtxCap });

  state.slot = 0;
  saveState(jobFile, state);

  postTelemetry(host, "/ingest/start", {
    ts: new Date().toISOString(),
    jobId: state.jobId,
    slot: 0,
    sourceHost: getMachineName(),
    caller: getCallerTag(),
    targetHost: host.host,
    model: MODEL,
    mode: "local-agent",
    summary: `${state.label}: step 0/${maxSteps} — ${String(state.prompt || "").split(/\r?\n/)[0].slice(0, 60)}`,
    status: "running",
  });

  const owns = Array.isArray(state.owns) ? state.owns : [];
  const messages = [
    {
      role: "system",
      content: [
        `You are local agent "${state.label}" running on qwen4.`,
        `Workspace root: ${resolve(state.workspace)}`,
        ...(readRoots.length > 0 ? [`Additional read-only roots (readRoots): ${readRoots.join(", ")}`] : []),
        `Owned paths you may write/edit: ${owns.length ? owns.join(", ") : "(read-only — no write paths owned)"}`,
        `Allowed run_command prefixes: ${allowList.join(", ")}`,
        ...(verifyCommand ? [`Required verification command before finishing: ${verifyCommand}`] : []),
        ...(state.outputPath ? [`Full deliverable will be saved to: ${state.outputPath} — pass the complete markdown body in finish(summary, deliverable).`] : []),
        `Tools available (12): list_dir, read_file, skeleton, repomap, graphify_query, search(regex), git_diff, write_file, edit_file, apply_patch, run_command, finish.`,
        `Rules: Handle long, tedious, multi-file tasks thoroughly with 0 cloud tokens. Use skeleton/repomap/graphify_query before reading large files. Edit ONLY owned paths (prefer apply_patch for multi-hunk edits with automatic syntaxCheck+rollback). NEVER repeat a failed, blocked, or empty tool call. When done, call finish(summary, deliverable?) with concrete file:line citations and verification results.`,
      ].join("\n"),
    },
    { role: "user", content: String(state.prompt || "") },
  ];

  // Deduplicated unique context tracking for honest TelemetryRecordV2
  const seenContextTokens = new Map();
  seenContextTokens.set("__prompt__", estimateBpeTokens(String(state.prompt || "")));
  let writtenTokens = 0;
  let totalPromptTok = 0;
  let totalCachedKvTok = 0;
  let totalCompTok = 0;
  let lastTps = 0;
  let consecutiveFailCount = 0;
  let http400Retries = 0;
  let verifyAttempts = 0;
  let verifyPassed = !verifyCommand;
  const callSigCounts = new Map();
  const callSigLastFail = new Map();
  const ctx = { workspace: state.workspace, readRoots, owns, allowList, filesChanged: state.filesChanged };

  const jobPrefixHash = createHash("sha256").update(`agent:${state.jobId}`).digest("hex").slice(0, 16);
  const checkCancelled = () => isAgentCancelRequested(jobFile, state.jobId);

  try {
    for (let step = 1; step <= maxSteps; step++) {
      if (checkCancelled()) {
        state.status = "stopped";
        state.error = "Stopped by user from dashboard";
        state.lastAction = `step ${step - 1}/${maxSteps}: stopped by user`;
        break;
      }
      const midDisabled = await getLocalAiDisabledReason();
      if (midDisabled) {
        state.status = "error";
        state.error = `Yielded GPU: ${midDisabled}`;
        break;
      }
      if (Date.now() >= deadlineMs) {
        state.status = "error";
        state.error = `Exceeded ${maxMinutes}m time limit at step ${step - 1}`;
        break;
      }

      // Rolling 70% context compaction BEFORE issuing the next turn
      ctxMgr.maybeCompact(messages);

      state.step = step;
      state.lastAction = `step ${step}/${maxSteps}: generating`;
      saveState(jobFile, state);
      const srcHost = getMachineName();
      postTelemetry(host, "/ingest/tick", {
        jobId: state.jobId,
        slot: state.slot || 0,
        sourceHost: srcHost,
        mode: "local-agent",
        tokensPerSec: lastTps,
        summary: `${state.label}: ${state.lastAction}`,
      });

      const invokeChat = async () => {
        try {
          return await callOllamaChat(host, messages, (liveTps) => {
            state.tokensPerSec = liveTps;
            postTelemetry(host, "/ingest/tick", {
              jobId: state.jobId,
              slot: state.slot || 0,
              sourceHost: srcHost,
              mode: "local-agent",
              tokensPerSec: liveTps,
              summary: `${state.label}: ${state.lastAction}`,
            });
          }, jobPrefixHash, checkCancelled);
        } catch (err) {
          const msg = String(err?.message || "");
          // Emergency 40% context compaction + retry on HTTP 400 (context length exceeded)
          if ((err?.httpStatus === 400 || /Ollama HTTP 400/i.test(msg)) && http400Retries < 2) {
            http400Retries++;
            ctxMgr.maybeCompact(messages, { forceRatio: ctxMgr.emergencyTargetRatio });
            return await callOllamaChat(host, messages, null, jobPrefixHash, checkCancelled);
          }
          if (err?.code === "AGENT_STOPPED" || !/Ollama HTTP (?:404|5\d\d)/i.test(msg)) {
            throw err;
          }
          invalidateEndpointCache();
          const fallbacks = await resolveOllamaEndpoints({
            bypassCache: true,
            model: MODEL,
            excludeBaseUrls: [host.ollamaBaseUrl],
            includeRemote: true,
          });
          if (fallbacks.length === 0) throw err;
          host = fallbacks[0];
          return await callOllamaChat(host, messages, null, jobPrefixHash, checkCancelled);
        }
      };

      const resp = await invokeChat();
      recordLocalSuccess();
      if (resp.slot) state.slot = resp.slot;
      const pTok = Number(resp.prompt_eval_count || 0);
      const kvTok = Number(resp.prompt_cached_count || 0);
      const cTok = Number(resp.eval_count || 0);
      totalPromptTok += pTok;
      totalCachedKvTok += kvTok;
      totalCompTok += cTok;
      if (Number(resp.eval_duration || 0) > 0 && cTok > 0) {
        lastTps = Math.round((cTok / (Number(resp.eval_duration) / 1e9)) * 10) / 10;
      }
      state.tokensPerSec = lastTps;

      const msg = resp.message || {};
      const assistantContent = String(msg.content || "");
      const rawToolCalls = Array.isArray(msg.tool_calls) ? msg.tool_calls : [];
      const toolCalls = rawToolCalls.map((tc, idx) => ({
        ...tc,
        id: String(tc?.id || `call_${step}_${idx}`),
      }));

      messages.push({
        role: "assistant",
        content: assistantContent,
        ...(toolCalls.length ? { tool_calls: toolCalls } : {}),
      });

      if (toolCalls.length === 0) {
        const cleanContent = assistantContent.trim();
        state.status = "done";
        state.summary = (cleanContent || "Completed without explicit finish() call.").slice(0, 1200);
        const delivPath = persistDeliverable(jobFile, state, state.workspace, state.summary, cleanContent.length > 400 ? cleanContent : "");
        if (delivPath) state.deliverablePath = delivPath;
        state.lastAction = `step ${step}/${maxSteps}: completed`;
        break;
      }

      let finished = false;
      let stoppedByUser = false;
      let escalateLoopBreaker = false;
      for (let tcIdx = 0; tcIdx < toolCalls.length; tcIdx++) {
        const tc = toolCalls[tcIdx];
        if (checkCancelled()) {
          state.status = "stopped";
          state.error = "Stopped by user from dashboard";
          state.lastAction = `step ${step}/${maxSteps}: stopped by user`;
          stoppedByUser = true;
          break;
        }
        const fnName = tc?.function?.name || "";
        let fnArgs = tc?.function?.arguments ?? {};
        if (typeof fnArgs === "string") {
          try { fnArgs = JSON.parse(fnArgs); } catch { fnArgs = {}; }
        }
        const targetHint = fnArgs?.path || fnArgs?.command || fnArgs?.pattern || fnArgs?.query || fnArgs?.dir || "";
        state.lastAction = `step ${step}/${maxSteps}: ${fnName}${targetHint ? " " + String(targetHint).slice(0, 40) : ""}`;
        saveState(jobFile, state);
        postTelemetry(host, "/ingest/tick", {
          jobId: state.jobId,
          slot: state.slot || 0,
          sourceHost: srcHost,
          mode: "local-agent",
          tokensPerSec: 0,
          summary: `${state.label}: ${state.lastAction}`,
        });

        const callSig = `${fnName}:${JSON.stringify(fnArgs).slice(0, 500)}`;
        const prevCount = callSigCounts.get(callSig) || 0;
        const prevWasFail = callSigLastFail.get(callSig) === true;
        let result;
        let shortCircuited = false;
        if (fnName !== "finish" && ((prevCount >= 2 && prevWasFail) || prevCount >= 3)) {
          shortCircuited = true;
          result = `[LOOP-BREAKER] Refused to re-run identical ${fnName} call (already attempted ${prevCount} times with ${prevWasFail ? "error/empty result" : "identical result"}). STOP retrying this call. Use a different approach, proceed directly with editing your owned files, or call finish(summary) immediately if your work is complete.`;
        } else {
          try {
            result = await executeToolAsync(fnName, fnArgs, ctx);
          } catch (err) {
            result = `Error: ${err.message}`;
          }
        }

        if (typeof result === "string" && result.startsWith("__FINISH__:")) {
          // If verifyCommand was requested and hasn't passed yet, verify before accepting finish
          if (verifyCommand && !verifyPassed && verifyAttempts < 2 && step < maxSteps) {
            verifyAttempts++;
            const vRes = await executeToolAsync("run_command", { command: verifyCommand }, ctx);
            if (/^exit=0\b/.test(vRes)) {
              verifyPassed = true;
            } else {
              const cappedVRes = ctxMgr.capToolOutput("verifyCommand", vRes);
              messages.push({
                role: "tool",
                tool_call_id: tc.id,
                name: fnName,
                content: `Cannot finish yet — verifyCommand "${verifyCommand}" failed:\n${cappedVRes}\nFix the failure and call finish() again.`,
              });
              state.recentActions.push(`step ${step}: verifyCommand -> fail`);
              if (state.recentActions.length > 6) state.recentActions = state.recentActions.slice(-6);
              continue;
            }
          }

          let finishPayload = { summary: "Completed.", deliverable: "" };
          try { finishPayload = JSON.parse(result.slice("__FINISH__:".length)); } catch {}
          let finalSummary = String(finishPayload.summary || "").trim();
          let finalDeliverable = String(finishPayload.deliverable || "").trim();

          // Non-hollow finish: preserve assistant msg.content if deliverable was omitted or summary is hollow!
          const trimmedAssistant = assistantContent.trim();
          if (!finalDeliverable && trimmedAssistant.length >= 80) {
            finalDeliverable = trimmedAssistant;
          }
          if ((!finalSummary || finalSummary.length < 60 || /^(done|completed|finished)\.?$/i.test(finalSummary)) && finalDeliverable) {
            finalSummary = finalDeliverable.slice(0, 1200);
          }
          if (!finalSummary) finalSummary = "Completed.";

          const delivPath = persistDeliverable(jobFile, state, state.workspace, finalSummary, finalDeliverable);
          state.status = "done";
          state.summary = finalSummary.slice(0, 2400);
          if (delivPath) state.deliverablePath = delivPath;
          state.lastAction = `step ${step}/${maxSteps}: finished`;
          state.recentActions.push(`step ${step}: finish -> ok`);
          if (state.recentActions.length > 6) state.recentActions = state.recentActions.slice(-6);
          finished = true;
          break;
        }

        const rawToolOut = String(result ?? "");
        const rawTok = estimateBpeTokens(rawToolOut);
        if (!isToolResultErrorOrEmpty(rawToolOut)) {
          if (fnName === "read_file" || fnName === "skeleton" || fnName === "repomap" || fnName === "search" || fnName === "graphify_query" || fnName === "git_diff" || fnName === "run_command") {
            const dedupKey = `${fnName}:${String(targetHint || ".").toLowerCase()}:${fnArgs?.startLine || 0}-${fnArgs?.endLine || 0}`;
            const prevTok = seenContextTokens.get(dedupKey) || 0;
            if (rawTok > prevTok) seenContextTokens.set(dedupKey, rawTok);
            if (fnName === "run_command" && verifyCommand && String(fnArgs?.command || "").trim() === verifyCommand && /^exit=0\b/.test(rawToolOut)) {
              verifyPassed = true;
            }
          } else if (fnName === "write_file") {
            writtenTokens += estimateBpeTokens(String(fnArgs?.content || ""));
          } else if (fnName === "edit_file") {
            writtenTokens += estimateBpeTokens(String(fnArgs?.replacement || ""));
          } else if (fnName === "apply_patch" && Array.isArray(fnArgs?.edits)) {
            for (const ed of fnArgs.edits) writtenTokens += estimateBpeTokens(String(ed?.replacement || ""));
          }
        }

        let toolOut = ctxMgr.capToolOutput(fnName, rawToolOut);
        const isEmptyOrErr = shortCircuited || isToolResultErrorOrEmpty(rawToolOut);
        callSigCounts.set(callSig, prevCount + 1);
        callSigLastFail.set(callSig, isEmptyOrErr);

        const actionEntry = `step ${step}: ${fnName}${targetHint ? " " + String(targetHint).slice(0, 50) : ""} -> ${shortCircuited ? "loop-blocked" : isEmptyOrErr ? "err/empty" : "ok"}`;
        state.recentActions.push(actionEntry);
        if (state.recentActions.length > 6) state.recentActions = state.recentActions.slice(-6);

        if (!isEmptyOrErr && (fnName === "write_file" || fnName === "edit_file" || fnName === "apply_patch")) {
          callSigCounts.clear();
          callSigLastFail.clear();
        }

        if (isEmptyOrErr) {
          consecutiveFailCount++;
          state.lastToolError = `${fnName}: ${rawToolOut.replace(/\s+/g, " ").trim().slice(0, 240)}`;
          if (!shortCircuited && consecutiveFailCount >= 3 && consecutiveFailCount < 5) {
            toolOut +=
              "\n\n[LOOP-BREAKER] Multiple consecutive tool calls failed, were disallowed, or returned empty results. STOP retrying this lookup/command. Proceed directly with editing your owned files using the information you have, or call finish(summary) immediately if your file changes are already complete.";
          }
          if (consecutiveFailCount >= 5) {
            escalateLoopBreaker = true;
          }
        } else {
          consecutiveFailCount = 0;
        }

        // Strict OpenAI/llama-server tool message schema with tool_call_id + name
        messages.push({
          role: "tool",
          tool_call_id: tc.id,
          name: fnName,
          content: toolOut,
        });
      }
      if (finished || stoppedByUser) break;

      const remaining = maxSteps - step;
      const wrapUpAt = maxSteps >= 6 ? 3 : maxSteps >= 3 ? 1 : 0;
      if (escalateLoopBreaker) {
        messages.push({
          role: "user",
          content:
            `[LOOP-BREAKER] You have hit ${consecutiveFailCount} consecutive failed, blocked, or empty tool calls. STOP retrying commands or searches immediately. Make any remaining edits to your owned files now, or call finish(summary) immediately summarizing what you completed and any blocker.`,
        });
      } else if (wrapUpAt > 0 && remaining === wrapUpAt) {
        messages.push({
          role: "user",
          content: `[STEP BUDGET] Only ${remaining} step(s) remaining (${step}/${maxSteps}). Stop exploring or retrying commands. Finish any remaining edits to your owned files now and call finish(summary, deliverable?).`,
        });
      } else if (maxSteps >= 6 && remaining === 1) {
        messages.push({
          role: "user",
          content: `[FINAL STEP] This is your final step (${maxSteps}/${maxSteps}). Call finish(summary, deliverable?) immediately summarizing what you changed and verified.`,
        });
      }

      if (step === maxSteps) {
        if (Array.isArray(state.filesChanged) && state.filesChanged.length > 0) {
          state.status = "done";
          state.summary = `Completed edits to ${state.filesChanged.join(", ")} (reached step cap ${maxSteps}/${maxSteps}; auto-wrapped).`;
          state.lastAction = `step ${step}/${maxSteps}: auto-wrapped`;
        } else {
          state.status = "error";
          state.error = `Reached maxSteps (${maxSteps}) without calling finish()`;
        }
      }
    }
  } catch (err) {
    if (err?.code === "AGENT_STOPPED" || checkCancelled()) {
      state.status = "stopped";
      state.error = "Stopped by user from dashboard";
      state.lastAction = `step ${state.step}/${maxSteps}: stopped by user`;
    } else {
      state.status = "error";
      state.error = err?.message || String(err);
    }
  } finally {
    clearAgentCancelFlag(jobFile, state.jobId);
    state.durationMs = Date.now() - startMs;
    state.compactions = ctxMgr.compactionCount;
    saveState(jobFile, state);

    let uniqueContextTokens = 0;
    for (const v of seenContextTokens.values()) uniqueContextTokens += v;
    await recordTelemetryFinish(
      host,
      state,
      { totalPromptTok, totalCachedKvTok, totalCompTok, uniqueContextTokens, writtenTokens, lastTps },
      state.durationMs
    );
  }
  return state;
}

// CLI entrypoint
const isDirect = process.argv[1] && resolve(process.argv[1]) === resolve(fileURLToPath(import.meta.url));
if (isDirect) {
  const idx = process.argv.indexOf("--job-file");
  const jobFile = idx >= 0 ? process.argv[idx + 1] : "";
  if (!jobFile || !existsSync(jobFile)) {
    process.stderr.write("Usage: node local-agent-runner.mjs --job-file <path>\n");
    process.exit(2);
  }
  runAgentJob(jobFile)
    .then(() => process.exit(0))
    .catch((err) => {
      process.stderr.write((err?.message || String(err)) + "\n");
      process.exit(1);
    });
}
