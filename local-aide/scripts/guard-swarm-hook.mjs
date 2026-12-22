import { closeSync, existsSync, openSync, readFileSync, readSync, statSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { fetchRouterStatus, isOllamaReachable, resolveStateDir, ROOT_DIR } from "./runtime-config.mjs";
import { getGuardBypassReason } from "./training-guard.mjs";
import { checkAndRecordOptout, runHookMain, sessionKey } from "./hook-common.mjs";

const CONFIG_PATH = join(ROOT_DIR, "swarm-config.json");
const MAX_AGE_MS = 30 * 60 * 1000;
export const OBJECTIVE_ZONE_MAX_CHARS = 350;

const EXEMPT_SUBTYPE_RX =
  /^(explore|research|browser|shell|firestore-rules-author|image-generator|plan|verifier|reviewer|auditor|security)$/i;

const INFRA_ROLE_RX =
  /^(monitor|narrator|verifier|reviewer|judge|cross-judge|auditor|security-auditor|submit-shepherd|architect|investigator|debugger|planner)(-[a-z0-9]+)?$/i;

const TEDIOUS_LOCAL_RX =
  /\b(boilerplate|crud|bulk[\s-]?rename|find[\s-]?and[\s-]?replace|repetitive|scaffold(?:ing)?|stub(?:s|bing)?|unit[\s-]?tests?|test[\s-]?fixtures?|golden[\s-]?fixtures?|readmes?|docs?|documentation|docstrings?|jsdocs?|comments?|changelogs?|formatting|lint[\s-]?cleanup|prettier|eslint[\s-]?fix|type[\s-]?annotations?|rename[\s-]?across|mechanical|copy[\s-]?paste|json[\s-]?fixtures?|migration[\s-]?boilerplate|schema[\s-]?types?|update[\s-]?imports?)\b/gi;

const COMPLEX_CLOUD_RX =
  /\b(architect(?:ure|ural)?|system\s+design|race[\s-]?condition|deadlock|concurrency|root[\s-]?cause|diagnos(?:e|is|tic)|security[\s-]?audit|threat[\s-]?model|vulnerabilit(?:y|ies)|exploit|pentest|kernel|gpu[\s-]?driver|oom|memory[\s-]?leak|win32|ffi|live[\s-]?debug|cross[\s-]?system|protocol|state[\s-]?machine|consensus|arena|rubric|cross[\s-]?judge|investigat(?:e|ion)|deploy(?:ment)?|rollback|incident|postmortem|ssh[\s-]?infra|tunnel|performance\s+profil|compiler|lockout)\b/gi;

export function loadConfig() {
  try {
    if (existsSync(CONFIG_PATH)) return JSON.parse(readFileSync(CONFIG_PATH, "utf8").replace(/^\uFEFF/, ""));
  } catch {}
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
    modelLadders: {
      antigravity: [
        "Claude Opus 5.5 (High)",
        "Gemini 4 Carbon (High)",
        "Gemini 4 Carbon (Medium)",
        "Gemini 4 Neon (High)",
        "Gemini 4 Neon (Medium)",
        "Gemini 4 Hydrogen (High)",
        "Gemini 4 Hydrogen (Medium)",
        "Gemini 4 Hydrogen (Low)",
      ],
      cursor: ["claude-4.5-opus", "claude-4-sonnet", "gemini-2.5-pro", "gpt-5", "gpt-5-mini", "gemini-2.5-flash"],
      claude: ["claude-opus-4-6", "claude-opus-4-5", "claude-opus-4-1", "claude-sonnet-4-6", "claude-sonnet-4-5", "claude-haiku-4-5"],
      codex: ["gpt-5.4", "gpt-5.3-codex", "gpt-5.2-codex", "gpt-5.1-codex", "gpt-5-codex", "gpt-5-mini"],
    },
    tiersBelowOrchestrator: 1,
    cloudModelFloor: "Gemini 4 Hydrogen (Medium)",
  };
}

/**
 * Extract the 350-char objective zone from a worker brief:
 *   - Strips kickoff boilerplate (`Read .../worker.md before anything else.`)
 *   - Starts at explicit `Goal:` / `Objective:` / `Task:` if present
 *   - Cuts off trailing file-ownership / verification sections so file paths & test commands never cause false positives
 */
export function extractObjectiveZone(briefText) {
  let s = String(briefText || "").replace(/\r\n?/g, "\n").trim();
  if (!s) return "";

  // Drop leading worker.md kickoff preamble line(s)
  s = s.replace(/^\s*Read\s+\S+worker\.md\s+before\s+anything\s+else\.?\s*/i, "").trim();

  // If explicit Goal:/Objective:/Task: exists early in brief, start there
  const goalMatch = s.match(/(?:^|\n)\s*(?:Goal|Objective|Task|Mission)\s*:\s*/i);
  if (goalMatch && goalMatch.index !== undefined && goalMatch.index < 240) {
    s = s.slice(goalMatch.index + goalMatch[0].length).trim();
  }

  // Stop before trailing ownership / verification / file-list boilerplate
  const stopMatch = s.match(
    /(?:^|\n)\s*(?:STRICT\s+FILE\s+OWNERSHIP|FILE\s+OWNERSHIP|Verify\s+BEFORE|Verification\s*:|Owned\s+files\s*:|Post\s+`?@)/i
  );
  if (stopMatch && stopMatch.index !== undefined && stopMatch.index > 0) {
    s = s.slice(0, stopMatch.index).trim();
  }

  return s.slice(0, OBJECTIVE_ZONE_MAX_CHARS).replace(/\s+/g, " ").trim();
}

/**
 * Deterministic 350-char objective-zone classifier (0% FP on complex/infra briefs, >=95% recall on tedious busy work).
 */
export function classifySwarmObjective(briefText, workerName = "", subType = "") {
  const cleanName = String(workerName || "").trim();
  const cleanSub = String(subType || "").trim().toLowerCase();

  if (EXEMPT_SUBTYPE_RX.test(cleanSub) || INFRA_ROLE_RX.test(cleanName)) {
    return { kind: "infra_exempt", zone: "", complexScore: 0, tediousScore: 0 };
  }

  const zone = extractObjectiveZone(briefText);
  if (!zone) {
    return { kind: "neutral", zone: "", complexScore: 0, tediousScore: 0 };
  }

  const complexMatches = [...zone.matchAll(COMPLEX_CLOUD_RX)];
  const tediousMatches = [...zone.matchAll(TEDIOUS_LOCAL_RX)];
  const complexScore = complexMatches.length * 3;
  const tediousScore = tediousMatches.length * 2;

  if (complexScore > 0 && complexScore >= tediousScore) {
    return { kind: "cloud_complex", zone, complexScore, tediousScore };
  }
  if (tediousScore > 0 && (complexScore === 0 || tediousScore >= complexScore + 2)) {
    return { kind: "local_tedious", zone, complexScore, tediousScore };
  }
  return { kind: "neutral", zone, complexScore, tediousScore };
}

function normModel(s) {
  return String(s || "").toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
}

function findLadderIndex(modelStr, ladder) {
  const n = normModel(modelStr);
  if (!n) return -1;
  for (let i = 0; i < ladder.length; i++) {
    if (normModel(ladder[i]) === n) return i;
  }
  return -1;
}

function readLastModelFromTranscript(transcriptPath) {
  if (!transcriptPath || !existsSync(transcriptPath)) return "";
  try {
    const st = statSync(transcriptPath);
    const readLen = Math.min(st.size, 65536);
    const buf = Buffer.alloc(readLen);
    const fd = openSync(transcriptPath, "r");
    try {
      readSync(fd, buf, 0, readLen, Math.max(0, st.size - readLen));
    } finally {
      closeSync(fd);
    }
    const text = buf.toString("utf8");
    const matches = [...text.matchAll(/"model"\s*:\s*"([^"]+)"/g)];
    for (let i = matches.length - 1; i >= 0; i--) {
      const val = matches[i][1];
      if (val && val.toLowerCase() !== "auto") return val;
    }
  } catch {}
  return "";
}

function collectCandidateLadders(cfg, host) {
  const out = [];
  const seen = new Set();
  const add = (key, arr) => {
    if (!Array.isArray(arr) || arr.length === 0 || seen.has(key)) return;
    seen.add(key);
    out.push({ key, ladder: arr });
  };
  const laddersObj = cfg?.modelLadders && typeof cfg.modelLadders === "object" ? cfg.modelLadders : {};
  if (host && laddersObj[host]) add(host, laddersObj[host]);
  if (Array.isArray(cfg?.modelLadder)) add("default", cfg.modelLadder);
  for (const [k, v] of Object.entries(laddersObj)) add(k, v);
  return out;
}

export function resolveLowerModel(ev, requestedModel, cfg) {
  const tiers = Math.max(1, Number(cfg.tiersBelowOrchestrator || 1));

  let orch = String(ev.model || "").trim();
  if (!orch || orch.toLowerCase() === "auto") {
    orch = readLastModelFromTranscript(String(ev.transcriptPath || ""));
  }
  if (!orch) return null;

  const candidates = collectCandidateLadders(cfg, ev.host);
  let matched = null;
  let orchIdx = -1;
  for (const cand of candidates) {
    const idx = findLadderIndex(orch, cand.ladder);
    if (idx >= 0) {
      matched = cand;
      orchIdx = idx;
      break;
    }
  }
  if (!matched || orchIdx < 0) return null;

  const ladder = matched.ladder;
  const floorModel = cfg?.cloudModelFloors?.[matched.key] || (matched.key === "default" || matched.key === "antigravity" ? cfg.cloudModelFloor : "");
  const floorIdx = floorModel ? findLadderIndex(floorModel, ladder) : -1;
  const maxAllowedIdx = floorIdx >= 0 ? floorIdx : ladder.length - 1;
  const targetIdx = Math.min(maxAllowedIdx, Math.min(ladder.length - 1, orchIdx + tiers));
  const reqIdx = findLadderIndex(requestedModel, ladder);

  if (!requestedModel || reqIdx < 0 || reqIdx < targetIdx || (floorIdx >= 0 && reqIdx > floorIdx)) {
    return ladder[targetIdx];
  }
  return null;
}

async function getLiveSlotAvailability() {
  const st = await fetchRouterStatus({ timeoutMs: 250 });
  if (st) {
    return {
      reachable: true,
      available: !st.locked && st.freeSlots > 0,
      freeSlots: st.freeSlots,
      totalSlots: st.totalSlots,
    };
  }
  const reachable = await isOllamaReachable();
  return { reachable, available: reachable, freeSlots: reachable ? 5 : 0, totalSlots: 5 };
}

const isMain = Boolean(process.argv[1]) && resolve(process.argv[1]) === resolve(fileURLToPath(import.meta.url));
if (isMain) {
  runHookMain(
    async (ev, { allow, rewriteInput, deny: emitDeny }) => {
      const args = ev.input || {};
      const toolLabel = ev.toolName || "subagent";
      const isInvokeSubagent = /^invoke_subagent$/i.test(ev.toolName || "");
      const allowWithModel = (rewriteModel = null) => {
        if (rewriteModel && ev.input && !isInvokeSubagent) {
          return rewriteInput(
            { model: rewriteModel },
            {
              tool: toolLabel,
              target: String(args.name || args.Role || args.description || "subagent"),
              reason: `Enforce one-tier-lower cloud worker model: ${rewriteModel}`,
            }
          );
        }
        return allow();
      };

      if ((ev.toolName === "swarm" || "action" in args) && String(args.action || "").toLowerCase() !== "add") {
        return allow();
      }

      const cfg = loadConfig();
      const rewriteModel = resolveLowerModel(ev, String(args.model || args.Model || "").trim(), cfg);

      const subType = String(args.subagent_type || args.TypeName || ev.raw.subagent_type || "").trim();
      const workerName = String(args.name || args.Role || "").trim();
      const briefText = String(args.brief || args.Prompt || args.prompt || args.description || "");
      const cls = classifySwarmObjective(briefText, workerName, subType);

      // Stage 1 & Stage 2 infra/reasoning exemptions (monitor, verifier, judge, auditor, explore, research, etc.)
      if (cls.kind === "infra_exempt") {
        return allowWithModel(rewriteModel);
      }

      const stateDir = resolveStateDir();
      const lastAgentsFile = join(stateDir, "last-agents.txt");

      const skipLocalCheck = checkAndRecordOptout(ev) || Boolean(await getGuardBypassReason());
      if (!skipLocalCheck) {
        let hasLocalAgents = false;
        const convKey = sessionKey(ev);
        if (convKey) {
          const convAgents = join(stateDir, "sessions", convKey + ".agents");
          if (existsSync(convAgents) && Date.now() - statSync(convAgents).mtimeMs <= MAX_AGE_MS) {
            hasLocalAgents = true;
          }
        }
        if (!hasLocalAgents && !convKey && existsSync(lastAgentsFile)) {
          if (Date.now() - statSync(lastAgentsFile).mtimeMs <= MAX_AGE_MS) {
            hasLocalAgents = true;
          }
        }

        const shouldRouteLocal = !hasLocalAgents
          ? cls.kind !== "cloud_complex" // Stage 1: route tedious/general work locally first; exempt genuine complex/architecture briefs
          : cls.kind === "local_tedious"; // Stage 2: ONLY route high-confidence tedious objective-zone briefs locally

        if (shouldRouteLocal) {
          const cap = await getLiveSlotAvailability();
          if (cap.available) {
            const firstCount = Math.max(1, Number(cfg.localAgentsFirst || 5));
            const slotSummary = `ServerPC has ${cap.freeSlots}/${cap.totalSlots} local qwen4 slots free`;
            if (!hasLocalAgents) {
              return emitDeny(
                `Blocked cloud worker (Stage 1 — ${slotSummary}): Spawn local qwen4 workers via local_agent(action="start", tasks=[...]) (up to ${firstCount} parallel slots) for mechanical/tedious work FIRST. Reserve cloud workers for architecture, root-cause debugging, security audits, and infra roles.`,
                toolLabel,
                workerName || briefText.slice(0, 60) || "swarm-add"
              );
            }
            return emitDeny(
              `Dynamic routing -> LOCAL qwen4 (Stage 2 — ${slotSummary}): Objective zone matches tedious/mechanical work (boilerplate, unit tests, docs, fixtures, formatting, bulk renames). Route via local_agent(action="start", tasks=[...]) so cloud workers stay reserved for complex judgment tasks.`,
              toolLabel,
              workerName || briefText.slice(0, 60)
            );
          }
        }
      }

      return allowWithModel(rewriteModel);
    },
    { hookName: "swarm", deadlineMs: 4200 }
  );
}
