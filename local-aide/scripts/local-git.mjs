import { execFileSync } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { runLocalAide } from "./local-aide-client.mjs";
import { isTestIsolated, resolveStateDir } from "./runtime-config.mjs";
import { getLocalAiDisabledReason } from "./training-guard.mjs";

function getArg(flag, fallback = "") {
  const idx = process.argv.indexOf(flag);
  return idx >= 0 && process.argv[idx + 1] ? process.argv[idx + 1] : fallback;
}

function getMultiArg(flag) {
  const out = [];
  for (let i = 0; i < process.argv.length; i++) {
    if (process.argv[i] === flag && process.argv[i + 1]) {
      out.push(process.argv[i + 1]);
    }
  }
  return out;
}

function assertSafeGitRef(name, label) {
  const val = String(name || "").trim();
  if (!val || val.startsWith("-") || /[\s\r\n\0]/.test(val)) {
    throw new Error(`Invalid git ${label}: "${name}"`);
  }
  return val;
}

function runGit(repoDir, args) {
  return execFileSync("git", ["-C", repoDir, ...args], {
    encoding: "utf8",
    windowsHide: true,
    timeout: 60000,
  }).trim();
}

async function draftMessageWithQwen(repoDir) {
  const res = await runLocalAide({
    gitDiff: true,
    modeOverride: "git",
    repoDir,
    staged: true,
    prompt:
      "Write ONLY a single concise imperative git commit subject line (<=72 characters, no quotes, no markdown, no code fences, no body) summarizing these staged changes.",
  });
  if (!res.isError && res.text) {
    const line = String(res.text)
      .split(/\r?\n/)[0]
      .replace(/^["'`]+|["'`]+$/g, "")
      .trim()
      .slice(0, 72);
    if (line) return { message: line, usedLlm: true };
  }
  return { message: "Update project files", usedLlm: false };
}

async function main() {
  const repoDir = getArg("--repo", process.cwd());
  const action = getArg("--action", "commit_and_push").toLowerCase();
  const explicitMsg = getArg("--message", "").trim();
  const remote = assertSafeGitRef(getArg("--remote", "origin") || "origin", "remote");
  const branch = assertSafeGitRef(getArg("--branch", "HEAD") || "HEAD", "branch");
  const files = getMultiArg("--file");

  if (action === "status") {
    const st = runGit(repoDir, ["status", "--short"]);
    const head = runGit(repoDir, ["log", "-n", "3", "--oneline"]);
    process.stdout.write(`STATUS:\n${st || "(clean)"}\n\nRECENT:\n${head}\n`);
    return;
  }

  const needsLlm = (action === "commit" || action === "commit_and_push") && !explicitMsg;
  if (needsLlm) {
    const disabled = await getLocalAiDisabledReason();
    if (disabled) {
      process.stderr.write(
        `local-git: Local AI disabled (${disabled}). Pass --message or proceed with standard git directly.\n`
      );
      process.exit(1);
    }
  }

  let usedLlm = false;
  const outLines = [];
  if (action === "commit" || action === "commit_and_push") {
    if (files.length > 0) {
      runGit(repoDir, ["add", "--", ...files]);
    } else {
      runGit(repoDir, ["add", "-A"]);
    }
    const stagedList = runGit(repoDir, ["diff", "--staged", "--name-only"]);
    if (!stagedList) {
      outLines.push("Nothing staged to commit.");
    } else {
      let msg = explicitMsg;
      if (!msg) {
        const drafted = await draftMessageWithQwen(repoDir);
        msg = drafted.message;
        usedLlm = drafted.usedLlm;
      }
      const commitOut = runGit(repoDir, ["commit", "-m", msg]);
      outLines.push(`COMMITTED: ${msg}`);
      if (commitOut) outLines.push(commitOut.split(/\r?\n/)[0]);
    }
  }

  if (action === "push" || action === "commit_and_push") {
    const pushOut = runGit(repoDir, ["push", "--", remote, branch]);
    outLines.push(`PUSHED: ${remote} ${branch}${pushOut ? ` (${pushOut})` : ""}`);
  }

  const head = runGit(repoDir, ["log", "-n", "1", "--oneline"]);
  outLines.push(`HEAD: ${head}`);
  if (!isTestIsolated()) {
    try {
      const stateDir = resolveStateDir();
      mkdirSync(stateDir, { recursive: true });
      const now = new Date().toISOString();
      writeFileSync(join(stateDir, "last-call.txt"), now, "utf8");
      if (usedLlm) {
        writeFileSync(join(stateDir, "last-llm-call.txt"), now, "utf8");
      }
    } catch {}
  }
  process.stdout.write(outLines.filter(Boolean).join("\n") + "\n");
}

main().catch((err) => {
  process.stderr.write((err?.stderr || err?.message || String(err)) + "\n");
  process.exit(1);
});
