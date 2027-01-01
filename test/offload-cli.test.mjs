import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(__dirname, "..");
const CLI_PATH = join(REPO_ROOT, "bin", "offload.mjs");

function runCli(args, envOverrides = {}) {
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

function withTempDir(fn) {
  const dir = mkdtempSync(join(tmpdir(), "offload-cli-test-"));
  try {
    return fn(dir);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

test("--help and --version delegate to native oflo-mcp and exit 0", () => {
  const help = runCli(["--help"]);
  assert.equal(help.status, 0, help.stderr);
  const helpOut = `${help.stdout}\n${help.stderr}`;
  assert.match(helpOut, /oflo-mcp v\d+\.\d+\.\d+/);
  assert.match(helpOut, /oflo-mcp daemon/);
  assert.match(helpOut, /oflo-mcp route \[low\|medium\|aggressive\]/);
  assert.match(helpOut, /oflo-mcp connect <id\|all>/);
  assert.match(helpOut, /oflo-mcp switch-engine/);

  const ver = runCli(["--version"]);
  assert.equal(ver.status, 0, ver.stderr);
  const verOut = `${ver.stdout}\n${ver.stderr}`.trim();
  assert.match(verOut, /oflo-mcp\s+v?\d+\.\d+\.\d+/);
});

test("unknown subcommand exits non-zero with usage message", () => {
  const res = runCli(["nonexistent-subcommand-xyz"]);
  assert.notEqual(res.status, 0);
  assert.match(res.stderr + res.stdout, /Unknown subcommand/i);
});

test("route defaults to medium, switches modes, and persists in isolated LOCAL_AIDE_STATE_DIR", () => {
  withTempDir((tmp) => {
    const stateDir = join(tmp, "state");

    const initial = runCli(["route"], { LOCAL_AIDE_STATE_DIR: stateDir });
    assert.equal(initial.status, 0, initial.stderr);
    const initialJson = JSON.parse(initial.stdout);
    assert.equal(initialJson.ok, true);
    assert.equal(initialJson.mode, "medium");

    const low = runCli(["route", "low"], { LOCAL_AIDE_STATE_DIR: stateDir });
    assert.equal(low.status, 0, low.stderr);
    const lowJson = JSON.parse(low.stdout);
    assert.equal(lowJson.ok, true);
    assert.equal(lowJson.mode, "low");

    const aggr = runCli(["route", "aggressive"], { LOCAL_AIDE_STATE_DIR: stateDir });
    assert.equal(aggr.status, 0, aggr.stderr);
    const aggrJson = JSON.parse(aggr.stdout);
    assert.equal(aggrJson.ok, true);
    assert.equal(aggrJson.mode, "aggressive");

    const cfgPath = join(stateDir, "oflo-config.json");
    assert.equal(existsSync(cfgPath), true, "route update must persist oflo-config.json");
    const persisted = JSON.parse(readFileSync(cfgPath, "utf8"));
    assert.equal(persisted.routing.mode, "aggressive");
  });
});

test("route invalid exits non-zero and does not mutate config", () => {
  withTempDir((tmp) => {
    const stateDir = join(tmp, "state");
    const bad = runCli(["route", "invalid-mode"], { LOCAL_AIDE_STATE_DIR: stateDir });
    assert.notEqual(bad.status, 0);
    assert.match(bad.stderr + bad.stdout, /invalid|unknown|low|medium|aggressive/i);
    assert.equal(existsSync(join(stateDir, "oflo-config.json")), false);
  });
});

test("doctor, status, and --self-test return valid structured JSON", () => {
  withTempDir((tmp) => {
    const stateDir = join(tmp, "state");

    const selfTest = runCli(["--self-test"], { LOCAL_AIDE_STATE_DIR: stateDir });
    assert.equal(selfTest.status, 0, selfTest.stderr);
    const selfJson = JSON.parse(selfTest.stdout);
    assert.equal(selfJson.ok, true);
    assert.ok(Array.isArray(selfJson.tools) && selfJson.tools.length >= 3);

    const doctor = runCli(["doctor"], { LOCAL_AIDE_STATE_DIR: stateDir });
    assert.equal(doctor.status, 0, doctor.stderr);
    const doctorJson = JSON.parse(doctor.stdout);
    assert.equal(typeof doctorJson.ok, "boolean");
    assert.ok(Array.isArray(doctorJson.checks) && doctorJson.checks.length > 0);

    const status = runCli(["status"], { LOCAL_AIDE_STATE_DIR: stateDir });
    assert.equal(status.status, 0, status.stderr);
    const statusJson = JSON.parse(status.stdout);
    assert.equal(statusJson.ok, true);
    assert.equal(statusJson.stateDir, stateDir);
    assert.ok(typeof statusJson.connectivityRole === "string");
  });
});
