import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { isTestIsolated, resolveStateDir } from "./runtime-config.mjs";
import { commandOf, pruneStaleDirFiles, runHookMain, sessionKey } from "./hook-common.mjs";

const SESSION_PRUNE_AGE_MS = 24 * 60 * 60 * 1000;

runHookMain(
  async (ev, { allow }) => {
    const rawToolName = ev.toolName;
    const args = ev.input || {};
    const effectiveArgs = args.arguments && typeof args.arguments === "object" ? args.arguments : args;
    const cmdLine = String(effectiveArgs.CommandLine || effectiveArgs.command || commandOf(ev).command || "");
    const isShellTool = /^(run_command|Shell|Bash)$/i.test(rawToolName);

    let isLocalMcp = false;
    let isLocalLlm = false;
    let isLocalSwarm = false;
    let isLocalAgents = false;
    let isLocalCli = false;
    let isGraphifyCli = false;

    if (isShellTool) {
      isLocalCli = /(?:^|[\s"'\\/])(local-aide\.ps1|local-git\.mjs)\b/i.test(cmdLine);
      isGraphifyCli = /\bpython3?(?:\.exe)?\s+-m\s+graphify\b/i.test(cmdLine);
    } else {
      const mcpTarget = [
        rawToolName,
        ev.raw.toolCall?.toolName,
        ev.raw.mcp_tool_name,
        args.toolName,
        args.name,
      ]
        .filter(Boolean)
        .join(" ");

      const mode = String(effectiveArgs.mode ?? args.mode ?? "").trim().toLowerCase();
      const action = String(effectiveArgs.action ?? args.action ?? "").trim().toLowerCase();

      const isMetaAnalyze = /(?:^|[^a-z0-9])local_analyze(?:$|[^a-z0-9_])/i.test(mcpTarget);
      const isMetaExecute = /(?:^|[^a-z0-9])local_execute(?:$|[^a-z0-9_])/i.test(mcpTarget);
      const isMetaAgent = /(?:^|[^a-z0-9])local_agent(?:$|[^a-z0-9_])/i.test(mcpTarget);
      const isLegacyMcp = /(?:^|[^a-z0-9])local_(aide|skeleton|repomap|search|diff|git|run_triage|compact|swarm|agent_start|agent_status|agent_wait|write_file|edit_file|read_smart)(?:$|[^a-z0-9_])/i.test(mcpTarget);

      isLocalMcp = isMetaAnalyze || isMetaExecute || isMetaAgent || isLegacyMcp;

      const isLegacyLlm = /(?:^|[^a-z0-9])local_(aide|search|diff|git|run_triage|compact|swarm|agent_start|write_file|edit_file|read_smart)(?:$|[^a-z0-9_])/i.test(mcpTarget);
      const isMetaAnalyzeLlm = isMetaAnalyze && mode !== "skeleton" && mode !== "repomap";
      const isMetaAgentLlm = isMetaAgent && (action === "start" || action === "swarm");
      isLocalLlm = isLegacyLlm || isMetaAnalyzeLlm || isMetaExecute || isMetaAgentLlm;

      const isLegacySwarm = /(?:^|[^a-z0-9])local_swarm(?:$|[^a-z0-9_])/i.test(mcpTarget);
      isLocalSwarm = isLegacySwarm || (isMetaAgent && action === "swarm");

      const isLegacyAgents = /(?:^|[^a-z0-9])local_agent_start(?:$|[^a-z0-9_])/i.test(mcpTarget);
      isLocalAgents = isLegacyAgents || (isMetaAgent && action === "start");
    }

    if (!isLocalMcp && !isLocalCli && !isGraphifyCli) return allow();
    if (isTestIsolated()) return allow();

    const convKey = sessionKey(ev);
    if (!convKey) return allow();

    const sessionsDir = join(resolveStateDir(), "sessions");
    mkdirSync(sessionsDir, { recursive: true });
    const now = new Date().toISOString();
    writeFileSync(join(sessionsDir, `${convKey}.call`), now, "utf8");
    if (isLocalLlm || isLocalCli) {
      writeFileSync(join(sessionsDir, `${convKey}.llm`), now, "utf8");
    }
    if (isLocalSwarm) {
      writeFileSync(join(sessionsDir, `${convKey}.swarm`), now, "utf8");
    }
    if (isLocalAgents) {
      writeFileSync(join(sessionsDir, `${convKey}.agents`), now, "utf8");
    }
    if (Math.random() < 0.05) pruneStaleDirFiles(sessionsDir, SESSION_PRUNE_AGE_MS);
    return allow();
  },
  { defaultEvent: "post_tool", hookName: "track", deadlineMs: 2500 }
);
