import { appendFileSync, existsSync, mkdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { isTestIsolated, resolveStateDir, writeFileAtomic } from "./runtime-config.mjs";

const MAX_LINES = 500;
const TRIM_AT = 650;

function auditFilePath() {
  return process.env.LOCAL_AIDE_BLOCKS_FILE || join(resolveStateDir(), "hook-blocks.jsonl");
}

export function logHookBlock({ hook = "", platform = "", tool = "", target = "", reason = "" } = {}) {
  if (isTestIsolated(process.env.LOCAL_AIDE_BLOCKS_FILE)) return;
  try {
    const p = auditFilePath();
    mkdirSync(dirname(p), { recursive: true });
    const rec = {
      ts: new Date().toISOString(),
      hook: String(hook || ""),
      platform: String(platform || ""),
      tool: String(tool || ""),
      target: String(target || "").slice(0, 200),
      reason: String(reason || "").replace(/\s+/g, " ").trim().slice(0, 200),
    };
    appendFileSync(p, JSON.stringify(rec) + "\n", "utf8");
    if (existsSync(p)) {
      const text = readFileSync(p, "utf8");
      const lines = text.split(/\r?\n/).filter(Boolean);
      if (lines.length > TRIM_AT) {
        writeFileAtomic(p, lines.slice(-MAX_LINES).join("\n") + "\n");
      }
    }
  } catch {}
}
