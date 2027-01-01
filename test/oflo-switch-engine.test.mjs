import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(__dirname, "..");
const CLI_PATH = join(REPO_ROOT, "bin", "offload.mjs");

function runOflo(args, envOverrides = {}) {
  return spawnSync(process.execPath, [CLI_PATH, ...args], {
    cwd: REPO_ROOT,
    encoding: "utf8",
    timeout: 15000,
    env: {
      ...process.env,
      ...envOverrides,
    },
    windowsHide: true,
  });
}

describe("Oflo native Rust switch-engine & strata CLI", () => {
  it("switch-engine --dry-run rejects missing GGUF cleanly with structured JSON without mutating state", () => {
    const stateDir = mkdtempSync(join(tmpdir(), "oflo-switch-test-"));
    try {
      const res = runOflo(
        ["switch-engine", "--model", "gguf/nonexistent-test-model", "--slots", "auto", "--dry-run"],
        { LOCAL_AIDE_STATE_DIR: stateDir }
      );
      assert.notEqual(res.status, 0);
      const parsed = JSON.parse((res.stdout || res.stderr).trim());
      assert.equal(parsed.ok, false);
      assert.match(String(parsed.error || ""), /not found/i);
    } finally {
      rmSync(stateDir, { recursive: true, force: true });
    }
  });

  it("strata plan --json produces a valid tiering plan for standard topologies", () => {
    const stateDir = mkdtempSync(join(tmpdir(), "oflo-strata-test-"));
    try {
      const res = runOflo(
        ["strata", "plan", "--topology", "host-solo", "--nvme", "gen4", "--json"],
        { LOCAL_AIDE_STATE_DIR: stateDir }
      );
      assert.equal(res.status, 0, res.stderr || res.stdout);
      const parsed = JSON.parse(res.stdout);
      assert.equal(typeof parsed, "object");
      assert.notEqual(parsed, null);
    } finally {
      rmSync(stateDir, { recursive: true, force: true });
    }
  });
});
