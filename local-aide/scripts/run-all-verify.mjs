/**
 * run-all-verify.mjs — runs every scripts/verify-*.mjs and reports a single pass/fail.
 *
 * Why: tools were consolidated (local_analyze/local_execute/local_agent) and hooks changed
 * deny->silent-cap, so keep verification suites green after ANY change under scripts/.
 *
 * Run: node scripts/run-all-verify.mjs [--unit]   (--unit skips suites that need live ServerPC)
 */

import { spawnSync } from "node:child_process";
import { readdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const unitOnly = process.argv.includes("--unit");

// Suites that require live ServerPC completely (cannot run offline)
const LIVE_ONLY = new Set(["verify-engine-ctx.mjs", "verify-training-parity.mjs"]);
// Suites that support --unit-only in offline mode
const SUPPORTS_UNIT_FLAG = new Set(["verify-local-agent.mjs", "verify-mcp-agents.mjs"]);

const suites = readdirSync(__dirname)
  .filter((f) => /^verify-.*\.mjs$/.test(f))
  .filter((f) => !(unitOnly && LIVE_ONLY.has(f)))
  .sort();

const results = [];
for (const name of suites) {
  const t0 = Date.now();
  const extraArgs = unitOnly && SUPPORTS_UNIT_FLAG.has(name) ? ["--unit-only"] : [];
  const r = spawnSync(process.execPath, [join(__dirname, name), ...extraArgs], {
    cwd: __dirname,
    encoding: "utf8",
    windowsHide: true,
    timeout: 10 * 60 * 1000,
    env: { ...process.env, LOCAL_AIDE_IGNORE_QUIET: "1" },
  });
  const ok = r.status === 0;
  const secs = ((Date.now() - t0) / 1000).toFixed(1);
  results.push({ name, ok, secs });
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}  (${secs}s)`);
  if (!ok) {
    const tail = `${r.stdout || ""}\n${r.stderr || ""}`.trim().split(/\r?\n/).slice(-12).join("\n");
    console.log(tail.replace(/^/gm, "    | "));
  }
}

const failed = results.filter((r) => !r.ok);
console.log(`\n${results.length - failed.length}/${results.length} suites passed`);
process.exit(failed.length ? 1 : 0);
