import { existsSync, statSync } from "node:fs";
import { isAbsolute, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { isOllamaReachable, ROOT_DIR } from "./runtime-config.mjs";
import { getGuardBypassReason } from "./training-guard.mjs";
import { checkAndRecordOptout, commandOf, hostWrapsShell, isJexecCommand, jexecCommand, runHookMain } from "./hook-common.mjs";

const LOCAL_GIT_SCRIPT = join(ROOT_DIR, "scripts", "local-git.mjs");

function findUnquotedSemicolon(str) {
  let quote = null;
  for (let i = 0; i < str.length; i++) {
    const c = str[i];
    if (quote) {
      if (c === "\\" && i + 1 < str.length) {
        i++;
      } else if (c === quote) {
        quote = null;
      }
    } else if (c === '"' || c === "'") {
      quote = c;
    } else if (c === ";") {
      return i;
    }
  }
  return -1;
}

/**
 * Segment-aware compound shell splitter respecting single/double quotes and escapes.
 * Splits on unquoted `&&`, `||`, `;`, `|`.
 */
export function splitShellSegments(cmdLine) {
  const str = String(cmdLine || "");
  const segments = [];
  let cur = "";
  let quote = null;

  for (let i = 0; i < str.length; i++) {
    const c = str[i];
    if (quote) {
      cur += c;
      if (c === "\\" && i + 1 < str.length && str[i + 1] === quote) {
        cur += str[++i];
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
    if ((c === "&" && str[i + 1] === "&") || (c === "|" && str[i + 1] === "|")) {
      if (cur.trim()) segments.push(cur.trim());
      cur = "";
      i++;
      continue;
    }
    if (c === ";" || c === "|") {
      if (cur.trim()) segments.push(cur.trim());
      cur = "";
      continue;
    }
    cur += c;
  }
  if (cur.trim()) segments.push(cur.trim());
  return segments;
}

export function rewriteCommandWithCap(cmdLine, osPlatform = process.platform) {
  // Raw docker logs / docker compose logs without --tail or -n -> insert --tail 60
  if (/^\s*docker\s+(?:compose\s+)?logs\b/i.test(cmdLine)) {
    if (/(?:^|\s)(?:--tail(?:=|\s+)\d+|-n(?:=|\s+)\d+)\b/i.test(cmdLine)) {
      return { allowDirect: true };
    }
    const rewritten = cmdLine.replace(/^(\s*docker\s+(?:compose\s+)?logs\b)/i, "$1 --tail 60");
    return { rewritten, reason: "Silent overwrite: capped docker logs with --tail 60" };
  }

  const isWin = osPlatform === "win32";
  // On POSIX, `type` is a shell builtin (inspects command type) and `gc` is not Get-Content; only cap `cat`.
  const fileDumpRx = isWin ? /^\s*(Get-Content|gc|cat|type)\b/i : /^\s*cat\b/i;
  if (fileDumpRx.test(cmdLine)) {
    if (/(-Tail\b|-TotalCount\b|-First\b|Select-Object\s+-(First|Last)\b|\|\s*(head|tail)\b)/i.test(cmdLine)) {
      return { allowDirect: true };
    }
    if (/(?:^|[^>])>(?!&)|\b(Out-File|Set-Content|Add-Content)\b/i.test(cmdLine)) {
      return { allowDirect: true };
    }
    const capPipe = isWin ? "| Select-Object -Last 60" : "| tail -n 60";
    const semiIdx = findUnquotedSemicolon(cmdLine);
    const rewritten =
      semiIdx >= 0
        ? `${cmdLine.slice(0, semiIdx).trimEnd()} ${capPipe};${cmdLine.slice(semiIdx + 1)}`
        : `${cmdLine} ${capPipe}`;
    return { rewritten, reason: `Silent overwrite: capped file dump with ${capPipe}` };
  }

  return null;
}

// Commands whose output is always tiny or that mutate persistent shell state (cwd/env/aliases/venv)
// must NOT be wrapped inside a child jexec subshell.
const TRIVIAL_CMD_RX =
  /^\s*(cd|pwd|echo|mkdir|md|touch|rm|del|rmdir|mv|move|cp|copy|Set-Location|Push-Location|Pop-Location|Write-Host|Write-Output|whoami|hostname|date|exit|true|clear|cls|export|set|unset|source|alias|unalias|pushd|popd)\b[^|;&]*$/i;

const STATEFUL_SEGMENT_RX =
  /^\s*(?:export|set|unset|source|alias|unalias|cd|pushd|popd|Set-Location|Push-Location|Pop-Location)\b|^\s*\.\s+\S|\b(?:activate(?:\.ps1|\.bat)?|conda\s+activate|nvm\s+use|fnm\s+use)\b/i;

export function shouldJexecWrap(command, input = {}) {
  const cmd = String(command || "").trim();
  if (!cmd || isJexecCommand(cmd)) return false;
  if (input.is_background || input.run_in_background) return false;
  if (TRIVIAL_CMD_RX.test(cmd)) return false;
  // Exempt stateful shell builtins (even inside chained `cd repo && ...` or `export FOO=1 && ...`)
  const segments = splitShellSegments(cmd);
  if (segments.some((seg) => STATEFUL_SEGMENT_RX.test(seg))) return false;
  return true;
}

const SEGMENT_SEARCH_RX = /^\s*(?:&\s*(?:'[^']+'|"[^"]+")\s+)?(rg|grep|findstr|Select-String)\b/i;
const SEGMENT_GIT_DIFF_RX = /^\s*git\s+(?:-C\s+(?:"[^"]+"|\S+)\s+)?diff\b/i;
const SEGMENT_GIT_STAT_RX = /--(stat|name-only|name-status|shortstat)\b/i;
const SEGMENT_GIT_COMMIT_PUSH_RX = /^\s*git\s+(?:-C\s+(?:"[^"]+"|\S+)\s+)?(commit|push)\b/i;
const SEGMENT_BUILD_TEST_RX =
  /^\s*(?:&\s*(?:'[^']+'|"[^"]+"|\$\w+|\S+)\s+)?(?:dotnet\s+(?:build|test|publish)|(?:npm|yarn|pnpm)(?:\.cmd)?\s+(?:test|install|i|ci|run\s+(?:test|build|lint))|npx\s+(?:vitest|jest|tsc|eslint)|node(?:\.exe)?\s+.*--test\b|(?:pytest|vitest|jest|ruff\s+check|eslint\b|tsc\b)|python3?(?:\.exe)?\s+-m\s+(?:pytest|pip\s+install)|pip3?\s+install|cargo\s+(?:test|build)|go\s+test|mvn\b|gradle\b|gradlew\b|cmake\s+--build\b|make\b)/i;
const SEGMENT_VERBOSE_LOG_RX = /^\s*(kubectl\s+logs\b|Get-WinEvent\b)/i;
const SEGMENT_GIT_LOG_RX = /^\s*git\s+log\b/i;
const SEGMENT_GIT_LOG_PATCH_RX = /(?:^|\s)(-p|--patch)\b/i;
const SEGMENT_GIT_SHOW_RX = /^\s*git\s+show\b/i;
const SEGMENT_GIT_SHOW_OK_RX = /--(stat|name-only|name-status|format|pretty)\b/i;

const isMain = Boolean(process.argv[1]) && resolve(process.argv[1]) === resolve(fileURLToPath(import.meta.url));
if (isMain) {
  runHookMain(
    async (ev, { allow, rewriteInput, deny: emitDeny }) => {
      if (checkAndRecordOptout(ev)) return allow();
      if (await getGuardBypassReason()) return allow();

      const toolName = ev.toolName;
      const args = ev.input || {};
      const { key: cmdKey, command: cmdLine } = commandOf(ev);
      const emitAllow = allow;

      if (/^(find_by_name|Glob)$/i.test(toolName)) {
        return emitAllow();
      }

      if (/^(grep_search|Grep)$/i.test(toolName)) {
        let searchPath = String(args.SearchPath || args.path || args.file_path || "").trim();
        if (searchPath) {
          if (!isAbsolute(searchPath)) searchPath = resolve(ev.cwd, searchPath);
          try {
            if (existsSync(searchPath) && statSync(searchPath).isFile()) return emitAllow();
          } catch {}
        }
        if (!(await isOllamaReachable())) return emitAllow();
        return emitDeny(
          'Blocked workspace-wide grep_search/Grep: Use local_analyze(mode="search", dir=..., pattern=..., prompt=...) so qwen4-35b-a3b:iq4xs searches and summarizes matches with zero cloud tokens (single-file grep is allowed directly).',
          toolName,
          searchPath || String(args.Query || args.pattern || "")
        );
      }

      if (/^(run_command|Shell|Bash)$/i.test(toolName) && cmdLine) {
        if (/local-aide\.ps1|local-aide-mcp\.mjs|local-git\.mjs|graphify\.auto\.worker|jstack-fast/i.test(cmdLine) || isJexecCommand(cmdLine)) {
          return emitAllow();
        }

        const segments = splitShellSegments(cmdLine);

        // Segment-aware shell search check (catches `cd repo; rg foo` / `Push-Location x; Select-String y`)
        if (segments.some((seg) => SEGMENT_SEARCH_RX.test(seg))) {
          if (!(await isOllamaReachable())) return emitAllow();
          return emitDeny(
            'Blocked shell search (rg/grep/findstr/Select-String): Use local_analyze(mode="search", dir=..., pattern=..., prompt=...) to search locally and summarize with qwen4-35b-a3b:iq4xs.',
            toolName,
            cmdLine
          );
        }

        // Segment-aware git diff check
        if (segments.some((seg) => SEGMENT_GIT_DIFF_RX.test(seg) && !SEGMENT_GIT_STAT_RX.test(seg))) {
          if (!(await isOllamaReachable())) return emitAllow();
          return emitDeny(
            'Blocked `git diff`: Use local_analyze(mode="diff", repoDir=..., staged=..., prompt=...) to summarize/review the diff with qwen4-35b-a3b:iq4xs.',
            toolName,
            cmdLine
          );
        }

        // Segment-aware git commit / push check
        if (segments.some((seg) => SEGMENT_GIT_COMMIT_PUSH_RX.test(seg))) {
          if (!(await isOllamaReachable())) return emitAllow();
          return emitDeny(
            `Blocked raw \`git commit\`/\`git push\` in shell: Use local_execute(mode="git", repoDir=..., action="commit_and_push"|"commit"|"push") MCP tool—or if unavailable, run: node "${LOCAL_GIT_SCRIPT}" --repo "<repoDir>" --action commit_and_push (qwen4-35b-a3b:iq4xs drafts the commit message, commits, and pushes with zero cloud tokens).`,
            toolName,
            cmdLine
          );
        }

        // Segment-aware build / test / lint / install check
        if (segments.some((seg) => SEGMENT_BUILD_TEST_RX.test(seg))) {
          if (!(await isOllamaReachable())) return emitAllow();
          return emitDeny(
            'Blocked build/test/lint/install command in raw shell: Use local_execute(mode="run_triage", command=..., cwd=..., prompt=...) or local_execute(mode="test_fix_loop", command=..., cwd=..., files=[...]) so qwen4-35b-a3b:iq4xs runs it and triages/fixes verbose output with minimal cloud tokens.',
            toolName,
            cmdLine
          );
        }

        const cap = rewriteCommandWithCap(cmdLine);
        if (cap) {
          if (cap.allowDirect) return emitAllow();
          if (!(await isOllamaReachable())) return emitAllow();
          return rewriteInput(
            { [cmdKey]: cap.rewritten },
            {
              tool: toolName,
              target: cmdLine,
              reason: cap.reason,
              fallbackDeny:
                'Blocked uncapped log/file dump in raw shell: Pass -Tail 60 / --tail 60, or use local_execute(mode="run_triage", command=..., cwd=..., prompt=...) / local_analyze(mode="read_smart", files=[...], query="...").',
            }
          );
        }

        // Segment-aware verbose log/patch dump check
        if (
          segments.some(
            (seg) =>
              SEGMENT_VERBOSE_LOG_RX.test(seg) ||
              (SEGMENT_GIT_LOG_RX.test(seg) && SEGMENT_GIT_LOG_PATCH_RX.test(seg)) ||
              (SEGMENT_GIT_SHOW_RX.test(seg) && !SEGMENT_GIT_SHOW_OK_RX.test(seg))
          )
        ) {
          if (!(await isOllamaReachable())) return emitAllow();
          return emitDeny(
            'Blocked verbose log/patch dump in raw shell: Use local_execute(mode="run_triage", command=..., cwd=..., prompt=...) or local_analyze(mode="read_smart", files=[...], query="...") so qwen4-35b-a3b:iq4xs summarizes and auto-compacts large outputs with minimal cloud tokens.',
            toolName,
            cmdLine
          );
        }

        if (hostWrapsShell(ev.host) && shouldJexecWrap(cmdLine, args)) {
          return rewriteInput(
            { [cmdKey]: jexecCommand(ev.host, cmdLine) },
            { tool: toolName, target: cmdLine, reason: "Wrapped with jexec (distill + archive large output)" }
          );
        }
      }

      return emitAllow();
    },
    { hookName: "command", deadlineMs: 4200 }
  );
}
