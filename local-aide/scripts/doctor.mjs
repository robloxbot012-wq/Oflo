#!/usr/bin/env node
/**
 * Self-diagnostics & health CLI for local-aide.
 * Catches silent hook, config, secret, lockout, endpoint, and IDE wiring failures.
 *
 * Usage:
 *   node scripts/doctor.mjs [--offline] [--json]
 *
 * Exit codes:
 *   0 = all pass (or skip only)
 *   1 = warnings / degraded (e.g., ServerPC offline)
 *   2 = hard failure (broken JSON, missing required script, leaked secret config)
 */

import { execFileSync } from "node:child_process";
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { homedir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { getCircuitBreakerReason, readCircuitState } from "./circuit-breaker.mjs";
import {
  getLanHosts,
  getModelName,
  getRemoteConfig,
  httpRequestJson,
  isPidAlive,
  resolveMonitorEndpoint,
  resolveOllamaEndpoint,
  resolveStateDir,
  ROOT_DIR,
} from "./runtime-config.mjs";
import { getTrainingStatus, inQuietHours } from "./training-guard.mjs";

function checkJsonFileNoBom(filePath) {
  const buf = readFileSync(filePath);
  const hasBom = buf.length >= 3 && buf[0] === 0xef && buf[1] === 0xbb && buf[2] === 0xbf;
  const text = buf.toString("utf8").replace(/^\uFEFF/, "");
  const json = JSON.parse(text);
  return { hasBom, json };
}

function collectStrings(node, out = []) {
  if (typeof node === "string") {
    out.push(node);
  } else if (Array.isArray(node)) {
    for (const item of node) collectStrings(item, out);
  } else if (node && typeof node === "object") {
    for (const val of Object.values(node)) collectStrings(val, out);
  }
  return out;
}

function extractScriptPathsFromCommand(cmd) {
  const s = String(cmd || "").trim();
  if (!s) return [];
  // Direct path string (e.g. JSON args[] entry like "C:\\My Folder\\script.mjs")
  if (
    /\.mjs$/i.test(s) &&
    !s.startsWith('"') &&
    !s.startsWith("'") &&
    !/\.(?:exe|cmd|bat|ps1)\s/i.test(s) &&
    !/^\s*(?:node|pwsh|powershell|bash|sh)\b/i.test(s)
  ) {
    return [s];
  }
  const matches = [];
  const rx = /"([^"]+\.mjs)"|'([^']+\.mjs)'|(?:^|\s)([^\s"']+\.mjs)(?=\s|$)/gi;
  let m;
  while ((m = rx.exec(s)) !== null) {
    matches.push(m[1] || m[2] || m[3]);
  }
  return matches;
}

export async function runDoctor({
  rootDir = ROOT_DIR,
  offline = false,
  homeDir = homedir(),
} = {}) {
  const checks = [];
  const add = (id, subsystem, status, message, remediation) => {
    checks.push(remediation ? { id, subsystem, status, message, remediation } : { id, subsystem, status, message });
  };

  // 1. Runtime & Repo Security
  const nodeMajor = Number(process.versions.node.split(".")[0] || 0);
  if (nodeMajor >= 18) {
    add("runtime.node", "runtime", "pass", `Node.js v${process.versions.node} (>= 18)`);
  } else {
    add("runtime.node", "runtime", "fail", `Node.js v${process.versions.node} is below minimum v18`, "Upgrade Node.js to >= 18");
  }

  const gitignorePath = join(rootDir, ".gitignore");
  if (existsSync(gitignorePath)) {
    const gi = readFileSync(gitignorePath, "utf8");
    const hasConfig = /^\s*config\.json\s*$/m.test(gi);
    const hasInbox = /^\s*inbox\/?\s*$/m.test(gi);
    if (hasConfig && hasInbox) {
      add("security.gitignore", "runtime", "pass", ".gitignore protects config.json and inbox/");
    } else {
      add("security.gitignore", "runtime", "fail", `.gitignore missing ${!hasConfig ? "config.json " : ""}${!hasInbox ? "inbox/" : ""}`.trim(), "Add config.json and inbox/ to .gitignore");
    }
  } else {
    add("security.gitignore", "runtime", "warn", ".gitignore not found");
  }

  // Check if config.json is tracked in git
  try {
    const tracked = execFileSync("git", ["-C", rootDir, "ls-files", "config.json"], {
      encoding: "utf8",
      windowsHide: true,
      timeout: 3000,
    }).trim();
    if (tracked) {
      add("security.config_tracked", "runtime", "fail", "config.json is tracked in git (risk of leaking remoteToken)", "Run: git rm --cached config.json");
    } else {
      add("security.config_tracked", "runtime", "pass", "config.json is not tracked in git");
    }
  } catch {
    add("security.config_tracked", "runtime", "skip", "git not available or not a git repository");
  }

  // Check swarm-config.json and config.json JSON validity
  const swarmCfgPath = join(rootDir, "swarm-config.json");
  if (existsSync(swarmCfgPath)) {
    try {
      const { hasBom } = checkJsonFileNoBom(swarmCfgPath);
      add("runtime.swarm_config", "runtime", hasBom ? "warn" : "pass", hasBom ? "swarm-config.json is valid JSON but has UTF-8 BOM" : "swarm-config.json valid JSON");
    } catch (e) {
      add("runtime.swarm_config", "runtime", "fail", `swarm-config.json invalid JSON: ${e.message}`);
    }
  } else {
    add("runtime.swarm_config", "runtime", "fail", "swarm-config.json is missing");
  }

  const cfgPath = join(rootDir, "config.json");
  if (existsSync(cfgPath)) {
    try {
      const { hasBom, json } = checkJsonFileNoBom(cfgPath);
      const insecureRemote = typeof json?.remoteUrl === "string" && /^http:\/\//i.test(json.remoteUrl) && !/^http:\/\/(127\.0\.0\.1|localhost|192\.168\.|10\.|172\.(1[6-9]|2\d|3[01])\.)/i.test(json.remoteUrl);
      if (insecureRemote) {
        add("security.remote_https", "runtime", "warn", "config.json remoteUrl uses cleartext http:// to non-LAN host", "Use https:// for remote Cloudflare tunnel URL");
      } else {
        add("runtime.config_json", "runtime", hasBom ? "warn" : "pass", hasBom ? "config.json has UTF-8 BOM" : `config.json valid (model=${getModelName()})`);
      }
    } catch (e) {
      add("runtime.config_json", "runtime", "fail", `config.json invalid JSON: ${e.message}`);
    }
  }

  // 2. Lockouts, Circuit Breaker & State Hygiene
  const stateDir = resolveStateDir();
  const quiet = inQuietHours();
  add("lockout.quiet_hours", "runtime", quiet ? "warn" : "pass", quiet ? "Quiet hours active (00:30-06:00 Asia/Shanghai)" : "Outside quiet hours");

  const cbReason = getCircuitBreakerReason();
  const cbState = readCircuitState();
  if (cbReason) {
    add("runtime.circuit_breaker", "runtime", "warn", `Circuit breaker OPEN: ${cbReason}`, "Wait for cooldown or delete state/circuit-breaker.json after ServerPC recovers");
  } else {
    add("runtime.circuit_breaker", "runtime", "pass", `Circuit breaker CLOSED (recent failures=${cbState.consecutiveFailures})`);
  }

  const slotsDir = join(stateDir, "slots");
  let staleSlots = 0;
  if (existsSync(slotsDir)) {
    for (const f of readdirSync(slotsDir).filter((x) => x.endsWith(".lock"))) {
      try {
        const p = join(slotsDir, f);
        const ageMin = (Date.now() - statSync(p).mtimeMs) / 60000;
        const txt = readFileSync(p, "utf8");
        const m = txt.match(/^([^:]+):(\d+)/);
        if (ageMin > 30 || (m && !isPidAlive(Number(m[2])))) staleSlots++;
      } catch {}
    }
  }
  add(
    "runtime.slots",
    "runtime",
    staleSlots > 0 ? "warn" : "pass",
    staleSlots > 0 ? `${staleSlots} stale slot lock(s) in state/slots` : "No stale slot locks",
    staleSlots > 0 ? "Stale locks auto-reclaim on next run or can be removed from state/slots" : undefined
  );

  // 3. Endpoints (skipped in --offline)
  if (offline) {
    add("endpoints.ollama", "runtime", "skip", "Skipped in --offline mode");
    add("endpoints.monitor", "monitor", "skip", "Skipped in --offline mode");
    add("lockout.training", "training", "skip", "Skipped remote training probe in --offline mode");
  } else {
    const ep = await resolveOllamaEndpoint({ bypassCache: true });
    if (ep) {
      const [tags, routerSt] = await Promise.all([
        httpRequestJson(`${ep.ollamaBaseUrl}/api/tags`, { headers: ep.headers, timeoutMs: 2500 }),
        httpRequestJson(`${ep.ollamaBaseUrl}/router/status`, { headers: ep.headers, timeoutMs: 1500 }),
      ]);
      const targetModel = getModelName();
      const hasModel = Array.isArray(tags.json?.models) && tags.json.models.some((m) => String(m?.name || "") === targetModel);
      const busySlots = Array.isArray(routerSt.json?.slots) ? routerSt.json.slots.filter((s) => s?.busy).length : 0;
      const engineTag = routerSt.ok && routerSt.json?.engine
        ? `llama-router (${routerSt.json.engine}, ${routerSt.json.maxSlots || 5} slots, ${busySlots} busy)`
        : "Ollama";
      add(
        "endpoints.ollama",
        "runtime",
        tags.ok && hasModel ? "pass" : "warn",
        tags.ok
          ? `${engineTag} reachable via ${ep.mode} (${ep.ollamaBaseUrl}); model ${targetModel} ${hasModel ? "present" : "NOT listed"}`
          : `Inference TCP reachable at ${ep.ollamaBaseUrl} but /api/tags failed (status=${tags.status})`
      );
    } else {
      add("endpoints.ollama", "runtime", "warn", `Ollama unreachable (checked LAN [${getLanHosts().join(", ")}]${getRemoteConfig() ? " + remoteUrl" : ""})`);
    }

    const mon = await resolveMonitorEndpoint({ bypassCache: true });
    if (mon) {
      add("endpoints.monitor", "monitor", "pass", `Oflo monitor reachable at ${mon.baseUrl}`);
    } else {
      add("endpoints.monitor", "monitor", "warn", "Oflo monitor /stats unreachable on LAN or remote gateway");
    }

    const ts = await getTrainingStatus();
    add("lockout.training", "training", ts.active ? "warn" : "pass", ts.active ? `LoRA training active (${ts.state}: ${ts.stage})` : "LoRA training idle");
  }

  // 4. IDE Wiring (Cursor & Antigravity)
  const checkIdeJson = (id, label, jsonPath) => {
    if (!existsSync(jsonPath)) {
      add(id, "hooks", "skip", `${label} not present (${jsonPath})`);
      return null;
    }
    try {
      const { hasBom, json } = checkJsonFileNoBom(jsonPath);
      if (hasBom) {
        add(id, "hooks", "warn", `${label} has UTF-8 BOM (${jsonPath})`, "Run: node scripts/install.mjs --target all");
      }
      // Verify referenced .mjs scripts exist on disk (walk parsed JSON strings so escapes are decoded)
      const allStrings = collectStrings(json);
      const scriptPaths = [...new Set(allStrings.flatMap((s) => extractScriptPathsFromCommand(s)))];
      const missingScripts = scriptPaths.filter((p) => !existsSync(p));
      if (missingScripts.length > 0) {
        add(id, "hooks", "fail", `${label} references missing script(s): ${missingScripts.join(", ")}`, "Run: node scripts/install.mjs --target all");
      } else if (!hasBom) {
        add(id, "hooks", "pass", `${label} valid JSON with all referenced scripts present (${scriptPaths.length})`);
      }
      return json;
    } catch (e) {
      add(id, "hooks", "fail", `${label} invalid JSON: ${e.message}`, "Run: node scripts/install.mjs --target all");
      return null;
    }
  };

  checkIdeJson("ide.cursor.mcp", "Cursor mcp.json", join(homeDir, ".cursor", "mcp.json"));
  checkIdeJson("ide.cursor.hooks", "Cursor hooks.json", join(homeDir, ".cursor", "hooks.json"));
  const agyDir = join(homeDir, ".gemini", "config", "plugins", "jstack");
  checkIdeJson("ide.agy.mcp", "Antigravity mcp_config.json", join(agyDir, "mcp_config.json"));
  checkIdeJson("ide.agy.hooks", "Antigravity hooks.json", join(agyDir, "hooks.json"));

  // 5. Graphify freshness
  const graphReport = join(rootDir, "graphify-out", "GRAPH_REPORT.md");
  if (existsSync(graphReport)) {
    const txt = readFileSync(graphReport, "utf8");
    const m = txt.match(/Built from commit:\s*`([0-9a-f]+)`/i);
    try {
      const head = execFileSync("git", ["-C", rootDir, "rev-parse", "--short=8", "HEAD"], {
        encoding: "utf8",
        windowsHide: true,
        timeout: 3000,
      }).trim();
      if (m && head.startsWith(m[1].slice(0, 7))) {
        add("repo.graphify", "runtime", "pass", `graphify-out matches HEAD (${head})`);
      } else {
        add("repo.graphify", "runtime", "warn", `graphify-out built from ${m ? m[1] : "unknown"} vs HEAD ${head}`, "Run: python -m graphify update .");
      }
    } catch {
      add("repo.graphify", "runtime", "pass", "graphify-out present");
    }
  } else {
    add("repo.graphify", "runtime", "warn", "graphify-out/GRAPH_REPORT.md not found", "Run: python -m graphify update .");
  }

  const hasFail = checks.some((c) => c.status === "fail");
  const hasWarn = checks.some((c) => c.status === "warn");
  const status = hasFail ? "fail" : hasWarn ? "warn" : "ok";
  const exitCode = hasFail ? 2 : hasWarn ? 1 : 0;

  return {
    schemaVersion: 1,
    tsUtc: new Date().toISOString(),
    mode: offline ? "offline" : "online",
    status,
    exitCode,
    checks,
  };
}

if (process.argv[1] && resolve(process.argv[1]) === resolve(fileURLToPath(import.meta.url))) {
  const argv = process.argv.slice(2);
  const offline = argv.includes("--offline");
  const jsonOut = argv.includes("--json");

  const report = await runDoctor({ rootDir: ROOT_DIR, offline });
  if (jsonOut) {
    process.stdout.write(JSON.stringify(report, null, 2) + "\n");
  } else {
    console.log(`=== local-aide doctor (${report.mode}) — ${report.status.toUpperCase()} ===`);
    for (const c of report.checks) {
      const badge = c.status.toUpperCase().padEnd(4);
      console.log(`  [${badge}] ${c.id}: ${c.message}`);
      if (c.remediation) console.log(`         -> Fix: ${c.remediation}`);
    }
  }
  process.exit(report.exitCode);
}
