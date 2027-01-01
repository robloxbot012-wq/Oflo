import { appendFileSync, existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { randomBytes } from "node:crypto";
import { dirname, join, resolve } from "node:path";
import os from "node:os";

const MAX_INBOX_BYTES = 1024 * 1024;
const KEEP_ON_ROTATE = 500;
const DEDUP_WINDOW_MS = 30_000;

const SECRET_RE =
  /(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{30,}|Bearer\s+[A-Za-z0-9._-]{16,})/g;

function redact(text) {
  return String(text || "").replace(SECRET_RE, "[REDACTED]");
}

export function getFailureInboxPath() {
  if (process.env.JSTACK_FAILURE_LOG) return resolve(process.env.JSTACK_FAILURE_LOG);
  const stateDir = process.env.JSTACK_STATE_DIR
    ? resolve(process.env.JSTACK_STATE_DIR)
    : join(os.homedir(), ".jstack", "state");
  return join(stateDir, "failure-inbox.jsonl");
}

function isDisabled() {
  if (process.env.JSTACK_FAILURE_DISABLE === "1") return true;
  if (process.env.JSTACK_FAILURE_LOG) return false;
  if (process.env.LOCAL_AIDE_TEST === "1" || process.env.PROMPT_TRANSLATOR_TEST === "1") return true;
  return false;
}

function readTail(inboxPath, limit = 10) {
  try {
    if (!existsSync(inboxPath)) return [];
    const lines = readFileSync(inboxPath, "utf8")
      .split(/\r?\n/)
      .filter((l) => l.trim().length > 0)
      .slice(-limit);
    const out = [];
    for (const line of lines) {
      try {
        out.push(JSON.parse(line));
      } catch {}
    }
    return out;
  } catch {
    return [];
  }
}

/**
 * Append a local-aide lockout or fallback error to ~/.jstack/state/failure-inbox.jsonl
 * so it is permanently saved and automatically forwarded to the Jstack chat.
 * @param {object} entry
 */
export function recordLocalAideFailureToJStack(entry = {}) {
  if (isDisabled()) return null;
  try {
    const inboxPath = getFailureInboxPath();
    const nowMs = Date.now();
    const source = String(entry.source || "local-aide").trim();
    const code = String(entry.code || "local_fallback").trim();
    const category =
      String(entry.category || "").trim() ||
      (code.includes("lockout") || code.includes("circuit") || code.includes("quiet") || code.includes("training")
        ? "lockout"
        : "fallback");
    const reason = redact(entry.reason || code).replace(/\s+/g, " ").trim().slice(0, 320);
    const editor = String(entry.editor || process.env.LOCAL_AIDE_CALLER || "antigravity").trim();
    const originChatId = String(entry.originChatId || process.env.ANTIGRAVITY_CONVERSATION_ID || "").trim();
    const model = String(entry.model || "").trim();

    const recent = readTail(inboxPath, 10);
    const dup = recent.find((r) => {
      if (r.source !== source || r.code !== code || r.reason !== reason) return false;
      const rMs = Date.parse(r.ts || "");
      return Number.isFinite(rMs) && Math.abs(nowMs - rMs) <= DEDUP_WINDOW_MS;
    });
    if (dup) return dup;

    const record = {
      id: `fail_${nowMs}_${randomBytes(3).toString("hex")}`,
      ts: new Date(nowMs).toISOString(),
      source,
      category,
      code,
      reason,
      editor,
      originChatId,
      originChatTitle: "",
      workspace: String(entry.workspace || process.cwd() || "").slice(0, 260),
      model,
      promptPreview: "",
    };

    mkdirSync(dirname(inboxPath), { recursive: true });
    if (existsSync(inboxPath)) {
      try {
        if (statSync(inboxPath).size >= MAX_INBOX_BYTES) {
          const kept = readFileSync(inboxPath, "utf8")
            .split(/\r?\n/)
            .filter((l) => l.trim().length > 0)
            .slice(-KEEP_ON_ROTATE);
          writeFileSync(inboxPath, `${kept.join("\n")}\n`, "utf8");
        }
      } catch {}
    }
    appendFileSync(inboxPath, `${JSON.stringify(record)}\n`, "utf8");
    return record;
  } catch {
    return null;
  }
}
