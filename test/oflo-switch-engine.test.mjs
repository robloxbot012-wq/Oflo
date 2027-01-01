import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(__dirname, "..");

function nativeBinaryNames() {
  return process.platform === "win32" ? ["oflo-mcp.exe", "oflo-mcp"] : ["oflo-mcp", "oflo-mcp.exe"];
}

function findNativeMcp() {
  const dirs = [
    join(REPO_ROOT, "rust", "bin"),
    join(REPO_ROOT, "rust", "target", "release"),
    join(REPO_ROOT, "rust", "target", "debug"),
  ];
  for (const dir of dirs) {
    for (const name of nativeBinaryNames()) {
      const candidate = join(dir, name);
      if (existsSync(candidate)) return candidate;
    }
  }
  return null;
}

describe("Oflo native switch-engine path (oflo-mcp.exe)", () => {
  it("does not ship retired Node switch-engine.mjs or llama-router.mjs", () => {
    assert.equal(existsSync(join(REPO_ROOT, "local-aide", "engine", "switch-engine.mjs")), false);
    assert.equal(existsSync(join(REPO_ROOT, "local-aide", "engine", "llama-router.mjs")), false);
    assert.equal(existsSync(join(REPO_ROOT, "rust", "oflo-mcp", "src", "switch_engine.rs")), true);
  });

  it("training scripts resolve oflo-mcp.exe instead of switch-engine.mjs", () => {
    const runTraining = readFileSync(join(REPO_ROOT, "local-aide", "training-staging", "run-training.ps1"), "utf8");
    assert.match(runTraining, /Resolve-OfloMcpExecutable/);
    assert.match(runTraining, /oflo-mcp\.exe stop-engine/);
    assert.match(runTraining, /oflo-mcp\.exe start-engine/);
    assert.doesNotMatch(runTraining, /switch-engine\.mjs/);

    const deploy = readFileSync(join(REPO_ROOT, "local-aide", "training-staging", "deploy-training.ps1"), "utf8");
    assert.doesNotMatch(deploy, /switch-engine\.mjs/);
    assert.doesNotMatch(deploy, /llama-router\.mjs/);
  });

  it("oflo-mcp --help documents native switch-engine when the binary is present", () => {
    const native = findNativeMcp();
    if (!native) return;
    const help = spawnSync(native, ["--help"], {
      encoding: "utf8",
      cwd: REPO_ROOT,
    });
    const text = `${help.stdout}\n${help.stderr}`;
    assert.equal(help.status, 0, text);
    assert.match(text, /switch-engine/);
    assert.match(text, /--model/);
  });
});
