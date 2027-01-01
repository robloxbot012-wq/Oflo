import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(__dirname, "..");

describe("Oflo native switch-engine leftovers after JS engine removal", () => {
  it("does not ship or import the retired local-aide/engine JS switcher", () => {
    assert.equal(
      existsSync(join(REPO_ROOT, "local-aide", "engine", "switch-engine.mjs")),
      false,
      "switch-engine.mjs was retired in favor of oflo-mcp.exe switch-engine"
    );
    assert.equal(
      existsSync(join(REPO_ROOT, "local-aide", "engine", "llama-router.mjs")),
      false,
      "llama-router.mjs was retired in favor of jstack-router / oflo-engine"
    );
  });

  it("training drain and recovery call oflo-mcp.exe instead of switch-engine.mjs", () => {
    const runTraining = readFileSync(join(REPO_ROOT, "local-aide", "training-staging", "run-training.ps1"), "utf8");
    assert.match(runTraining, /oflo-mcp\.exe stop-engine/);
    assert.match(runTraining, /oflo-mcp\.exe start-engine/);
    assert.doesNotMatch(runTraining, /switch-engine\.mjs/);
    assert.match(runTraining, /oflo-engine/);

    const deploy = readFileSync(join(REPO_ROOT, "local-aide", "training-staging", "deploy-training.ps1"), "utf8");
    assert.doesNotMatch(deploy, /switch-engine\.mjs/);
    assert.doesNotMatch(deploy, /llama-router\.mjs/);

    const cfg = JSON.parse(readFileSync(join(REPO_ROOT, "local-aide", "training-staging", "config.json"), "utf8"));
    assert.equal(cfg.oflo_mcp_exe.includes("oflo-mcp.exe"), true);
    assert.equal(Object.hasOwn(cfg, "switch_engine_script"), false);
  });

  it("oflo-mcp CLI help still advertises native switch-engine and stop-engine", async () => {
    const { spawnSync } = await import("node:child_process");
    const candidates = [
      process.env.OFLO_MCP_BIN,
      join(REPO_ROOT, "rust", "bin", process.platform === "win32" ? "oflo-mcp.exe" : "oflo-mcp"),
      join(REPO_ROOT, "rust", "target", "debug", process.platform === "win32" ? "oflo-mcp.exe" : "oflo-mcp"),
      join(REPO_ROOT, "rust", "target", "release", process.platform === "win32" ? "oflo-mcp.exe" : "oflo-mcp"),
    ].filter(Boolean);

    const mcpBin = candidates.find((p) => existsSync(p));
    if (!mcpBin) {
      // Source checkout without a compiled binary: the script-level contract above is the gate.
      return;
    }

    const help = spawnSync(mcpBin, ["--help"], { encoding: "utf8" });
    const text = `${help.stdout}\n${help.stderr}`;
    assert.equal(help.status, 0, text);
    assert.match(text, /switch-engine/);
    assert.match(text, /stop-engine/);
    assert.match(text, /start-engine/);
  });
});
