import { existsSync, mkdirSync, readFileSync } from "node:fs";
import { extname, isAbsolute, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { isPathExempt } from "./path-policy.mjs";
import {
  fetchRouterStatus,
  isOllamaReachable,
  isTestIsolated,
  resolveStateDir,
  writeFileAtomic,
} from "./runtime-config.mjs";
import { getGuardBypassReason } from "./training-guard.mjs";
import { checkAndRecordOptout, runHookMain, sessionKey } from "./hook-common.mjs";

export const LARGE_WRITE_LINES = 80;
export const SOFT_NUDGE_ALLOW_COUNT = 2;
export const WRITE_WINDOW_MS = 10 * 60 * 1000;

const EDIT_TOOLS_RX =
  /^(edit_file|StrReplace|Edit|MultiEdit|EditNotebook|NotebookEdit|replace_file_content|multi_replace_file_content|apply_patch)$/i;
const DOC_OR_CONFIG_EXTS = new Set([
  ".md", ".mdc", ".txt", ".json", ".jsonc", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".env", ".gitignore", ".dockerignore",
]);

function countLines(text) {
  const s = String(text ?? "");
  return s ? s.replace(/\r?\n$/, "").split(/\r?\n/).length : 0;
}

/**
 * Parse Codex unified `apply_patch` payloads (*** Begin Patch ... *** Add/Update/Delete File: ...).
 */
export function parseApplyPatchInput(patchText) {
  const raw = String(patchText || "");
  const files = [];
  let hunks = 0;
  let addedLines = 0;
  let inAddFile = false;

  for (const line of raw.split(/\r?\n/)) {
    const fileMatch = line.match(/^\*\*\*\s+(?:Add|Update|Delete|Move\s+to)\s+File:\s*(.+)$/i);
    if (fileMatch) {
      const p = fileMatch[1].trim();
      if (p && !files.includes(p)) files.push(p);
      inAddFile = /^\*\*\*\s+Add\s+File:/i.test(line);
      if (inAddFile) hunks++;
      continue;
    }
    if (/^@@/.test(line)) {
      hunks++;
      continue;
    }
    if (/^\*\*\*/.test(line)) {
      inAddFile = false;
      continue;
    }
    if (line.startsWith("+") && !line.startsWith("+++")) {
      addedLines++;
    } else if (inAddFile && line.length > 0 && !line.startsWith("-")) {
      addedLines++;
    }
  }

  return { files, hunks: Math.max(hunks, files.length > 0 ? 1 : 0), lines: addedLines };
}

function measureEditSize(args) {
  const chunks = args.Edits || args.ReplacementChunks || args.edits;
  if (Array.isArray(chunks) && chunks.length > 0) {
    let lines = 0;
    for (const c of chunks) {
      lines += countLines(c?.Replacement ?? c?.ReplacementContent ?? c?.replacement ?? c?.new_string ?? "");
    }
    return { hunks: chunks.length, lines };
  }
  const rep = args.Replacement ?? args.ReplacementContent ?? args.new_string ?? args.replacement ?? args.new_str ?? args.patch ?? "";
  return { hunks: rep ? 1 : 0, lines: countLines(rep) };
}

function isSourcePathGuarded(rawPath, cwd) {
  const p = String(rawPath || "").trim();
  if (!p) return false;
  const full = isAbsolute(p) ? p : resolve(cwd || process.cwd(), p);
  if (isPathExempt(full)) return false;
  const ext = extname(full).toLowerCase();
  if (DOC_OR_CONFIG_EXTS.has(ext)) return false;
  return true;
}

function readRecentLargeWrites(trackerPath, now) {
  try {
    if (!existsSync(trackerPath)) return [];
    const parsed = JSON.parse(readFileSync(trackerPath, "utf8").replace(/^\uFEFF/, ""));
    const list = Array.isArray(parsed?.timestamps) ? parsed.timestamps : [];
    return list.filter((ts) => Number.isFinite(Number(ts)) && now - Number(ts) <= WRITE_WINDOW_MS);
  } catch {
    return [];
  }
}

function saveRecentLargeWrites(trackerPath, timestamps) {
  if (isTestIsolated()) return;
  try {
    mkdirSync(join(trackerPath, ".."), { recursive: true });
    writeFileAtomic(trackerPath, JSON.stringify({ timestamps, updatedAt: Date.now() }) + "\n");
  } catch {}
}

async function hasLocalFreeCapacity() {
  const status = await fetchRouterStatus({ timeoutMs: 250 });
  if (status) {
    return !status.locked && status.freeSlots > 0;
  }
  return isOllamaReachable();
}

const isMain = Boolean(process.argv[1]) && resolve(process.argv[1]) === resolve(fileURLToPath(import.meta.url));
if (isMain) {
  runHookMain(
    async (ev, { allow: emitAllow, deny: emitDeny }) => {
      if (checkAndRecordOptout(ev)) return emitAllow();
      if (await getGuardBypassReason()) return emitAllow();

      const toolName = ev.toolName || "write_file";
      const args = ev.input || ev.raw || {};
      const patchStr = String(args.patch ?? args.input ?? "");
      const isCodexPatch =
        /^apply_patch$/i.test(toolName) || /\*\*\*\s+Begin\s+Patch\b/i.test(patchStr);

      let targetLabel = "";
      let lineCount = 0;

      if (isCodexPatch && patchStr) {
        const parsed = parseApplyPatchInput(patchStr);
        const guardedFiles = parsed.files.filter((f) => isSourcePathGuarded(f, ev.cwd));
        if (parsed.files.length > 0 && guardedFiles.length === 0) return emitAllow();
        targetLabel = guardedFiles[0] || parsed.files[0] || "apply_patch";
        lineCount = parsed.lines;
      } else {
        const filePath = String(
          args.Path || args.TargetFile || args.path || args.file_path || args.target_file || ""
        );
        if (!filePath || !isSourcePathGuarded(filePath, ev.cwd)) return emitAllow();
        targetLabel = filePath.replace(/\\/g, "/");

        if (EDIT_TOOLS_RX.test(toolName)) {
          lineCount = measureEditSize(args).lines;
        } else {
          const writeContent = String(args.Content ?? args.CodeContent ?? args.content ?? args.contents ?? "");
          lineCount = countLines(writeContent);
        }
      }

      // Small surgical writes/edits (<= 80L) are always allowed directly
      if (lineCount <= LARGE_WRITE_LINES) return emitAllow();

      // Soft-Nudge-Then-Cap: allow large writes #1 and #2 within 10 minutes (eliminates 172K-tok cloud retries);
      // cap large write #3+ (>80L in 10m) ONLY when ServerPC has freeSlots > 0.
      const stateDir = resolveStateDir();
      const convKey = sessionKey(ev) || "global";
      const trackerPath = join(stateDir, "sessions", `${convKey}.writes.json`);
      const now = Date.now();
      const recent = readRecentLargeWrites(trackerPath, now);

      if (recent.length < SOFT_NUDGE_ALLOW_COUNT) {
        recent.push(now);
        saveRecentLargeWrites(trackerPath, recent);
        return emitAllow();
      }

      if (!(await hasLocalFreeCapacity())) return emitAllow();

      return emitDeny(
        `Blocked repeated large source write/edit (#${recent.length + 1} >${LARGE_WRITE_LINES}L in 10m: ${lineCount} lines on "${targetLabel}"). Offload multi-file/large edits to local_execute(mode="write_file"|"apply_patch") or local_agent(action="start") so ServerPC qwen4 writes them with zero cloud output tokens.`,
        toolName,
        targetLabel
      );
    },
    { hookName: "write", deadlineMs: 4200 }
  );
}
