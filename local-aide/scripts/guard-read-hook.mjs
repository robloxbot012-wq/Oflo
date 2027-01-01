import { closeSync, existsSync, mkdirSync, openSync, readFileSync, readSync, statSync, writeFileSync } from "node:fs";
import { extname, isAbsolute, join, resolve } from "node:path";
import { isPathExempt } from "./path-policy.mjs";
import { isOllamaReachable, resolveStateDir } from "./runtime-config.mjs";
import { getGuardBypassReason } from "./training-guard.mjs";
import { argVal, checkAndRecordOptout, hostStripsReadRange, runHookMain, sessionKey } from "./hook-common.mjs";

const MAX_FULL_LINES = 150;
const MAX_RANGE_LINES = 120;
const MAX_FILE_BYTES = 512 * 1024;
const LAST_CALL_TTL_MS = 15 * 60 * 1000;
const MAX_UNASSISTED_NARROW_READS = 2;

const BINARY_EXTS = new Set([
  ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".svg",
  ".pdf", ".mp4", ".mov", ".avi", ".mp3", ".wav", ".ogg", ".zip", ".gz", ".tar", ".7z", ".exe", ".dll", ".pdb", ".woff", ".woff2", ".ttf",
]);

const DOC_EXTS = new Set([".md", ".mdc", ".txt"]);

const mode = argVal("--mode", "read");

function countFileLinesFast(filePath, fileSize, stopAfter) {
  if (fileSize <= 0) return 0;
  const fd = openSync(filePath, "r");
  try {
    const buf = Buffer.allocUnsafe(16384);
    let lines = 0;
    let lastByte = 0;
    let totalRead = 0;
    while (true) {
      const n = readSync(fd, buf, 0, buf.length, null);
      if (n <= 0) break;
      totalRead += n;
      lastByte = buf[n - 1];
      let idx = -1;
      while ((idx = buf.indexOf(0x0a, idx + 1)) !== -1 && idx < n) {
        lines++;
        if (stopAfter > 0 && lines > stopAfter) return lines;
      }
    }
    if (totalRead > 0 && lastByte !== 0x0a) lines++;
    return lines;
  } finally {
    closeSync(fd);
  }
}

function hasRecentLocalCall(stateDir, convKey) {
  const now = Date.now();
  if (convKey) {
    for (const suffix of [".llm", ".call"]) {
      const p = join(stateDir, "sessions", convKey + suffix);
      if (existsSync(p) && now - statSync(p).mtimeMs <= LAST_CALL_TTL_MS) return true;
    }
    return false;
  }
  const lastCallFile = join(stateDir, "last-call.txt");
  const lastLlmFile = join(stateDir, "last-llm-call.txt");
  return (
    (existsSync(lastLlmFile) && now - statSync(lastLlmFile).mtimeMs <= LAST_CALL_TTL_MS) ||
    (existsSync(lastCallFile) && now - statSync(lastCallFile).mtimeMs <= LAST_CALL_TTL_MS)
  );
}

runHookMain(
  async (ev, { allow: emitAllow, deny: emitDeny }) => {
    if (checkAndRecordOptout(ev)) return emitAllow();
    if (mode === "optout") return emitAllow();
    if (await getGuardBypassReason()) return emitAllow();

    const stateDir = resolveStateDir();
    const sessionsDir = join(stateDir, "sessions");
    const convKey = sessionKey(ev);

    const toolName = ev.toolName || "read_file";
    const args = ev.input || ev.raw;
    let filePath = String(
      args.Path || args.AbsolutePath || args.path || args.file_path || args.target_file || ""
    );
    if (!filePath) return emitAllow();

    if (!isAbsolute(filePath)) filePath = resolve(ev.cwd, filePath);
    if (!existsSync(filePath)) return emitAllow();

    const ext = extname(filePath).toLowerCase();
    if (BINARY_EXTS.has(ext)) return emitAllow();

    const st = statSync(filePath);
    if (!st.isFile()) return emitAllow();

    // Canonical path-policy (forceGuardPrefixes evaluated BEFORE exemptSubtrees)
    if (isPathExempt(filePath)) return emitAllow();
    if (DOC_EXTS.has(ext) && st.size <= MAX_FILE_BYTES) return emitAllow();

    const normPath = filePath.replace(/\\/g, "/");
    const startLine = Number(args.StartLine ?? args.offset ?? args.start_line_one_indexed ?? 0);
    const endLine = Number(args.EndLine ?? args.end_line_one_indexed ?? 0);
    const limit = Number(args.limit ?? 0);

    const isNarrowRange =
      (startLine > 0 && endLine >= startLine && endLine - startLine + 1 <= MAX_RANGE_LINES) ||
      (limit > 0 && limit <= MAX_RANGE_LINES);

    if (st.size > MAX_FILE_BYTES && !isNarrowRange) {
      if (!(await isOllamaReachable())) return emitAllow();
      return emitDeny(
        `Blocked full read of massive file (${(st.size / 1024).toFixed(0)}KB > 512KB) on "${filePath}". Use local_analyze(mode="read_smart", files=["${filePath}"], query="...") or local_analyze(mode="skeleton", files=["${filePath}"]), or pass a narrow line range (<=${MAX_RANGE_LINES} lines).`,
        toolName,
        filePath
      );
    }

    let lineCount = MAX_FULL_LINES + 1;
    try {
      if (st.size <= 5 * 1024 * 1024) {
        lineCount = countFileLinesFast(filePath, st.size, MAX_FULL_LINES + 1);
      }
    } catch {}

    if (lineCount <= MAX_FULL_LINES) return emitAllow();

    // Narrow-range reads (<=120L) on >150L source files: allow freely after a local call/graphify in this session;
    // before any local call, cap at 2 narrow reads total (max 1 per >150L file) to prevent chunked-read evasion.
    if (isNarrowRange) {
      if (!convKey || hasRecentLocalCall(stateDir, convKey)) return emitAllow();
      if (!(await isOllamaReachable())) return emitAllow();

      const trackerPath = join(sessionsDir, `${convKey}.reads.json`);
      let tracker = { count: 0, files: {}, updatedAt: Date.now() };
      try {
        if (existsSync(trackerPath)) {
          const parsed = JSON.parse(readFileSync(trackerPath, "utf8").replace(/^\uFEFF/, ""));
          if (parsed && Date.now() - Number(parsed.updatedAt || 0) <= LAST_CALL_TTL_MS) {
            tracker = { count: Number(parsed.count || 0), files: parsed.files || {}, updatedAt: Date.now() };
          }
        }
      } catch {}

      const fileKey = normPath.toLowerCase();
      const prevForFile = Number(tracker.files[fileKey] || 0);
      if (prevForFile >= 1 || tracker.count >= MAX_UNASSISTED_NARROW_READS) {
        return emitDeny(
          `Blocked chunked read evasion (${tracker.count} narrow reads without calling local qwen4 yet; "${filePath}" has ${lineCount} lines). Call local_analyze(mode="read_smart"|"skeleton"|"files", files=["${filePath}"], query="...") first to analyze locally with zero cloud tokens, then do targeted surgical reads.`,
          toolName,
          filePath
        );
      }

      tracker.count += 1;
      tracker.files[fileKey] = prevForFile + 1;
      tracker.updatedAt = Date.now();
      try {
        mkdirSync(sessionsDir, { recursive: true });
        writeFileSync(trackerPath, JSON.stringify(tracker), "utf8");
      } catch {}
      return emitAllow();
    }

    // Hosts that strip offset/limit from Read preToolUse payloads: allow once THIS conversation called a local tool
    if (hostStripsReadRange(ev.host) && startLine === 0 && endLine === 0 && limit === 0) {
      if (hasRecentLocalCall(stateDir, convKey)) return emitAllow();
    }

    if (!(await isOllamaReachable())) return emitAllow();

    return emitDeny(
      `Blocked full-file read (${lineCount} lines > ${MAX_FULL_LINES}) on "${filePath}" to offload busy work to local qwen4 and save cloud tokens. Call local_analyze(mode="read_smart", files=["${filePath}"], query="...") or local_analyze(mode="skeleton", files=["${filePath}"]), or pass a targeted line range (<=${MAX_RANGE_LINES} lines).`,
      toolName,
      filePath
    );
  },
  { mode, hookName: "read", deadlineMs: 4200 }
);
