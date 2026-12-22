/**
 * Canonical path-policy evaluator shared by Node guards and post-compress.
 *
 * Evaluation order (critical):
 *   1. alwaysExemptSubtrees (/local-aide/state/, /state/tool-cache/, /state/outputs/, /graphify-out/)
 *      — never guard or re-compress archived logs, runtime state, or graphify outputs even inside scratch repos.
 *   2. exemptFilenames / exemptFilenamePrefixes / exemptExtensions (SKILL.md, *.mdc, etc.)
 *      — allow agent instruction docs when doc-exempt is enabled.
 *   3. forceGuardPrefixes (/.gemini/antigravity/scratch/, /local-aide/{engine,monitor,scripts,training-staging}/)
 *      — evaluated BEFORE exemptSubtrees so all active scratch repos and local-aide source code are guarded.
 *   4. exemptSubtrees (/.gemini/config/, /.gemini/antigravity/{brain,annotations,builtin,cache}/,
 *      /.cursor/, /.claude/, /.codex/, /.agents/, /brain/, /artifacts/, etc.)
 */

import { existsSync, readFileSync, statSync } from "node:fs";
import { basename, dirname, extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
export const PATH_POLICY_FILE = join(resolve(__dirname, ".."), "path-policy.json");

const DEFAULT_POLICY = Object.freeze({
  version: 1,
  alwaysExemptSubtrees: [
    "/local-aide/state/",
    "/state/tool-cache/",
    "/state/outputs/",
    "/graphify-out/",
  ],
  forceGuardPrefixes: [
    "/.gemini/antigravity/scratch/",
    "/local-aide/engine/",
    "/local-aide/monitor/",
    "/local-aide/scripts/",
    "/local-aide/training-staging/",
  ],
  exemptSubtrees: [
    "/.gemini/config/",
    "/.gemini/antigravity/brain/",
    "/.gemini/antigravity/annotations/",
    "/.gemini/antigravity/builtin/",
    "/.gemini/antigravity/cache/",
    "/.cursor/",
    "/.claude/",
    "/.codex/",
    "/.agents/",
    "/local-aide/state/",
    "/state/tool-cache/",
    "/state/outputs/",
    "/graphify-out/",
    "/brain/",
    "/artifacts/",
    "/skills/",
    "/rules/",
    "/agents/",
    "/docs/",
    "/references/",
    "/notes/",
    "/.github/",
  ],
  exemptFilenames: [
    "skill.md",
    "agents.md",
    "claude.md",
    "readme.md",
    "changelog.md",
    "contributing.md",
    "plan.md",
    "walkthrough.md",
    "task.md",
  ],
  exemptFilenamePrefixes: ["gates"],
  exemptExtensions: [".mdc"],
});

let _cachedPolicy = null;
let _cachedSig = "";

function normalizeList(arr, fallback) {
  const src = Array.isArray(arr) ? arr : fallback;
  return src.map((s) => String(s || "").trim().toLowerCase().replace(/\\/g, "/")).filter(Boolean);
}

export function loadPathPolicy(policyPath = PATH_POLICY_FILE) {
  const target = process.env.LOCAL_AIDE_PATH_POLICY_FILE || policyPath;
  try {
    if (existsSync(target)) {
      const st = statSync(target);
      const sig = `${target}:${st.mtimeMs}:${st.size}`;
      if (_cachedPolicy && _cachedSig === sig) return _cachedPolicy;
      const parsed = JSON.parse(readFileSync(target, "utf8"));
      _cachedPolicy = {
        version: Number(parsed?.version || 1),
        alwaysExemptSubtrees: normalizeList(parsed?.alwaysExemptSubtrees, DEFAULT_POLICY.alwaysExemptSubtrees),
        forceGuardPrefixes: normalizeList(parsed?.forceGuardPrefixes, DEFAULT_POLICY.forceGuardPrefixes),
        exemptSubtrees: normalizeList(parsed?.exemptSubtrees, DEFAULT_POLICY.exemptSubtrees),
        exemptFilenames: new Set(normalizeList(parsed?.exemptFilenames, DEFAULT_POLICY.exemptFilenames)),
        exemptFilenamePrefixes: normalizeList(parsed?.exemptFilenamePrefixes, DEFAULT_POLICY.exemptFilenamePrefixes),
        exemptExtensions: new Set(normalizeList(parsed?.exemptExtensions, DEFAULT_POLICY.exemptExtensions)),
      };
      _cachedSig = sig;
      return _cachedPolicy;
    }
  } catch {}
  return {
    version: DEFAULT_POLICY.version,
    alwaysExemptSubtrees: [...DEFAULT_POLICY.alwaysExemptSubtrees],
    forceGuardPrefixes: [...DEFAULT_POLICY.forceGuardPrefixes],
    exemptSubtrees: [...DEFAULT_POLICY.exemptSubtrees],
    exemptFilenames: new Set(DEFAULT_POLICY.exemptFilenames),
    exemptFilenamePrefixes: [...DEFAULT_POLICY.exemptFilenamePrefixes],
    exemptExtensions: new Set(DEFAULT_POLICY.exemptExtensions),
  };
}

export function normalizePolicyPath(filePath) {
  const raw = String(filePath || "").trim().replace(/\\/g, "/").replace(/\/+/g, "/");
  if (!raw) return "";
  const lower = raw.toLowerCase();
  return lower.startsWith("/") ? lower : `/${lower}`;
}

/**
 * Evaluate canonical path policy.
 *
 * @param {string} filePath
 * @param {{ checkDocNames?: boolean, policy?: object }} [opts]
 * @returns {{ exempt: boolean, forcedGuard: boolean, reason: string }}
 */
export function evaluatePathPolicy(filePath, { checkDocNames = true, policy = null } = {}) {
  const check = normalizePolicyPath(filePath);
  if (!check) return { exempt: false, forcedGuard: false, reason: "empty" };

  const pol = policy || loadPathPolicy();

  // 1. Always-exempt runtime state, archived tool-cache outputs, and graphify outputs
  for (const sub of pol.alwaysExemptSubtrees) {
    if (check.includes(sub)) {
      return { exempt: true, forcedGuard: false, reason: `always_exempt:${sub}` };
    }
  }

  // 2. Canonical agent/doc filenames & extensions (e.g. SKILL.md, *.mdc, GATES*.md)
  if (checkDocNames) {
    const base = basename(check);
    const ext = extname(base);
    if (pol.exemptExtensions.has(ext)) {
      return { exempt: true, forcedGuard: false, reason: `exempt_ext:${ext}` };
    }
    if (pol.exemptFilenames.has(base)) {
      return { exempt: true, forcedGuard: false, reason: `exempt_file:${base}` };
    }
    if (ext === ".md" && pol.exemptFilenamePrefixes.some((pfx) => base.startsWith(pfx))) {
      return { exempt: true, forcedGuard: false, reason: `exempt_prefix:${base}` };
    }
  }

  // 3. Force-guard prefixes evaluated BEFORE exemptSubtrees
  for (const pfx of pol.forceGuardPrefixes) {
    if (check.includes(pfx)) {
      return { exempt: false, forcedGuard: true, reason: `force_guard:${pfx}` };
    }
  }

  // 4. Exempt subtrees (brain, config, editor homes, artifacts, etc.)
  for (const sub of pol.exemptSubtrees) {
    if (check.includes(sub)) {
      return { exempt: true, forcedGuard: false, reason: `exempt_subtree:${sub}` };
    }
  }

  return { exempt: false, forcedGuard: false, reason: "default_guard" };
}

export function isPathExempt(filePath, opts = {}) {
  return evaluatePathPolicy(filePath, opts).exempt;
}

export function isPathForcedGuarded(filePath, opts = {}) {
  return evaluatePathPolicy(filePath, opts).forcedGuard;
}
