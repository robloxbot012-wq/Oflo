import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { chmodSync, existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(__dirname, "..");
const CLI_PATH = join(REPO_ROOT, "bin", "offload.mjs");
const PKG_VERSION = JSON.parse(readFileSync(join(REPO_ROOT, "package.json"), "utf8")).version;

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

function runCli(args, envOverrides = {}) {
  return spawnSync(process.execPath, [CLI_PATH, ...args], {
    cwd: REPO_ROOT,
    encoding: "utf8",
    env: {
      ...process.env,
      ...envOverrides,
    },
    windowsHide: true,
  });
}

function withTempDir(fn) {
  const dir = mkdtempSync(join(tmpdir(), "offload-cli-test-"));
  try {
    return fn(dir);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

test("offload shim reports a missing oflo-mcp binary without mutating disk", () => {
  withTempDir((tmp) => {
    const missing = join(tmp, "missing-oflo-mcp.exe");
    const res = runCli(["--help"], {
      OFLO_MCP_BIN: missing,
      OFLO_MCP_EXE: missing,
    });
    assert.notEqual(res.status, 0);
    assert.match(res.stderr, /oflo-mcp\.exe' was not found/);
    assert.equal(existsSync(missing), false);
  });
});

test("offload shim honors OFLO_MCP_EXE and forwards --help/--version to a mock binary", () => {
  withTempDir((tmp) => {
    const mockExe = join(tmp, "mock-oflo-mcp.mjs");
    writeFileSync(
      mockExe,
      "#!/usr/bin/env node\nprocess.stdout.write(JSON.stringify({ argv: process.argv.slice(2) }));\n",
      "utf8"
    );
    chmodSync(mockExe, 0o755);

    const help = runCli(["--help"], { OFLO_MCP_EXE: mockExe, OFLO_MCP_BIN: "" });
    assert.equal(help.status, 0, help.stderr);
    assert.deepEqual(JSON.parse(help.stdout).argv, ["--help"]);

    const ver = runCli(["--version"], { OFLO_MCP_BIN: mockExe });
    assert.equal(ver.status, 0, ver.stderr);
    assert.deepEqual(JSON.parse(ver.stdout).argv, ["--version"]);
  });
});

test("offload train forwards verbatim args through the shim", () => {
  withTempDir((tmp) => {
    const mockExe = join(tmp, "mock-oflo-mcp.mjs");
    writeFileSync(
      mockExe,
      '#!/usr/bin/env node\nprocess.stdout.write(JSON.stringify({ argv: process.argv.slice(2), stateDir: process.env.LOCAL_AIDE_STATE_DIR || "" }));\n',
      "utf8"
    );
    chmodSync(mockExe, 0o755);
    const stateDir = join(tmp, "state");
    const res = runCli(["train", "doctor", "--json"], {
      LOCAL_AIDE_STATE_DIR: stateDir,
      OFLO_MCP_EXE: mockExe,
    });
    assert.equal(res.status, 0, res.stderr);
    const captured = JSON.parse(res.stdout);
    assert.deepEqual(captured.argv, ["train", "doctor", "--json"]);
    assert.equal(captured.stateDir, stateDir);
  });
});

test("scripts/build-oflo.ps1 and package metadata stay on the unified Oflo layout", () => {
  const buildOfloPs = readFileSync(join(REPO_ROOT, "scripts", "build-oflo.ps1"), "utf8");
  assert.match(buildOfloPs, /\[switch\]\$StageOnly/);
  assert.match(buildOfloPs, /\[switch\]\$SkipRustBuild/);
  assert.match(buildOfloPs, /--self-test/);
  assert.match(buildOfloPs, /Oflo\.exe/);
  assert.match(buildOfloPs, /oflo-engine\.exe/);
  assert.match(buildOfloPs, /oflo-rpc\.exe/);
  assert.doesNotMatch(buildOfloPs, /build-oflo-node\.ps1/);
  assert.doesNotMatch(buildOfloPs, /oflo-node\.exe/);

  const pkg = JSON.parse(readFileSync(join(REPO_ROOT, "package.json"), "utf8"));
  assert.equal(pkg.version, PKG_VERSION);
  for (const required of [
    "scripts/install-dependencies.ps1",
    "scripts/package-github-release.ps1",
    "local-aide/training-staging/requirements-training.txt",
    "Install-Oflo-Dependencies.bat",
    "DEPENDENCIES.md",
  ]) {
    assert.ok(pkg.files.includes(required), `package.json files missing ${required}`);
    assert.ok(existsSync(join(REPO_ROOT, required)), `Repo file missing: ${required}`);
  }

  assert.equal(existsSync(join(REPO_ROOT, "scripts", "build-oflo-node.ps1")), false);
  assert.equal(existsSync(join(REPO_ROOT, "local-aide", "oflo-node-ui")), false);
  assert.equal(existsSync(join(REPO_ROOT, "local-aide", "engine", "switch-engine.mjs")), false);
  assert.equal(existsSync(join(REPO_ROOT, "local-aide", "scripts", "local-aide-mcp.mjs")), false);
});

test("build-oflo.ps1 passes PowerShell 5.1 AST parse and stages training-cluster/", () => {
  const buildOflo = readFileSync(join(REPO_ROOT, "scripts", "build-oflo.ps1"), "utf8");
  assert.match(buildOflo, /Copy-CleanTrainingClusterBundle/, "build-oflo.ps1 must define Copy-CleanTrainingClusterBundle");
  assert.match(buildOflo, /training-cluster/, "build-oflo.ps1 must stage training-cluster/");
  assert.doesNotMatch(buildOflo, /&&|\|\|/, "build-oflo.ps1 must remain strict PowerShell 5.1 (no && or ||)");

  if (process.platform !== "win32") return;

  const psAst = spawnSync(
    "powershell.exe",
    [
      "-NoProfile",
      "-Command",
      "$errs = @(); foreach ($f in @('scripts\\build-oflo.ps1','scripts\\package-github-release.ps1')) { $tokens=$null; $parseErr=$null; [void][System.Management.Automation.Language.Parser]::ParseFile((Join-Path $env:REPO_ROOT $f), [ref]$tokens, [ref]$parseErr); if ($parseErr -and $parseErr.Count -gt 0) { $errs += \"$f : $($parseErr[0].Message)\" } }; if ($errs.Count -gt 0) { Write-Error ($errs -join '; '); exit 1 }",
    ],
    { encoding: "utf8", env: { ...process.env, REPO_ROOT } }
  );
  assert.equal(psAst.status, 0, `PS 5.1 AST check failed: ${psAst.stderr || psAst.stdout}`);
});

test("native oflo-mcp route --help or --version works when the binary is present", () => {
  const native = findNativeMcp();
  if (!native) return;
  const help = spawnSync(native, ["--help"], { encoding: "utf8", cwd: REPO_ROOT });
  assert.equal(help.status, 0, help.stderr);
  assert.match(`${help.stdout}\n${help.stderr}`, /oflo-mcp/);
});
