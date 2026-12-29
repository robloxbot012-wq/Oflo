import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import http from "node:http";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(__dirname, "..");
const CLI_PATH = join(REPO_ROOT, "bin", "offload.mjs");
const PKG_VERSION = JSON.parse(readFileSync(join(REPO_ROOT, "package.json"), "utf8")).version;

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

function runCliAsync(args, envOverrides = {}) {
  return new Promise((resolveDone, rejectErr) => {
    const child = spawn(process.execPath, [CLI_PATH, ...args], {
      cwd: REPO_ROOT,
      env: { ...process.env, ...envOverrides },
      windowsHide: true,
    });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (chunk) => {
      stdout += chunk.toString("utf8");
    });
    child.stderr.on("data", (chunk) => {
      stderr += chunk.toString("utf8");
    });
    child.on("error", rejectErr);
    child.on("close", (code) => resolveDone({ status: code, stdout, stderr }));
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

test("--help and --version exit 0 with expected output", () => {
  const help = runCli(["--help"]);
  assert.equal(help.status, 0, help.stderr);
  assert.ok(help.stdout.includes(`offload v${PKG_VERSION}`), `expected offload v${PKG_VERSION} in help output`);
  assert.match(help.stdout, /offload route \[low\|medium\|aggressive\]/);
  assert.match(help.stdout, /offload connect <harness\|all>/);
  assert.match(help.stdout, /--overwrite/);
  assert.match(help.stdout, /--dry-run/);

  const ver = runCli(["--version"]);
  assert.equal(ver.status, 0, ver.stderr);
  assert.equal(ver.stdout.trim(), `offload ${PKG_VERSION}`);
});

test("install --dry-run --role server --route aggressive outputs valid plan with zero disk mutations", () => {
  withTempDir((tmp) => {
    const stateDir = join(tmp, "isolated-state");
    const installDir = join(tmp, "isolated-install");
    const res = runCli(
      [
        "install",
        "--dry-run",
        "--role",
        "server",
        "--route",
        "aggressive",
        "--dir",
        installDir,
        "--no-launch",
        "--no-startup",
        "--yes",
      ],
      { LOCAL_AIDE_STATE_DIR: stateDir }
    );
    assert.equal(res.status, 0, res.stderr);

    const plan = JSON.parse(res.stdout);
    assert.equal(plan.ok, true);
    assert.equal(plan.mode, "dry-run");
    assert.equal(plan.action, "install");
    assert.equal(plan.role, "Host");
    assert.deepEqual(plan.routing, {
      mode: "aggressive",
      autoEscalateOnFailure: true,
      maxLocalRetries: 1,
      zeroLlmAlwaysOn: true,
    });
    assert.equal(plan.installDir, installDir);
    assert.equal(plan.stateDir, stateDir);
    assert.equal(plan.mutations, "none");
    assert.equal(plan.flags.noLaunch, true);
    assert.equal(plan.flags.noStartup, true);
    assert.equal(plan.flags.yes, true);
    assert.ok(Array.isArray(plan.steps) && plan.steps.length === 4);

    // Zero disk mutations
    assert.equal(existsSync(stateDir), false, "dry-run must not create stateDir");
    assert.equal(existsSync(installDir), false, "dry-run must not create installDir");
  });
});

test("default invocation with --dry-run and role/route validation work cleanly", () => {
  withTempDir((tmp) => {
    const stateDir = join(tmp, "state");
    const def = runCli(["--dry-run", "--role", "client", "--from-source"], {
      LOCAL_AIDE_STATE_DIR: stateDir,
    });
    assert.equal(def.status, 0, def.stderr);
    const plan = JSON.parse(def.stdout);
    assert.equal(plan.role, "Client");
    assert.equal(plan.routing.mode, "medium");
    assert.equal(plan.source, "source");
    assert.equal(existsSync(stateDir), false);

    const badRole = runCli(["install", "--dry-run", "--role", "wizard"], {
      LOCAL_AIDE_STATE_DIR: stateDir,
    });
    assert.notEqual(badRole.status, 0);
    assert.match(badRole.stderr, /Invalid --role/);

    const badRoute = runCli(["install", "--dry-run", "--route", "turbo"], {
      LOCAL_AIDE_STATE_DIR: stateDir,
    });
    assert.notEqual(badRoute.status, 0);
    assert.match(badRoute.stderr, /Invalid --route/);
  });
});

test("route defaults to medium, cycles low -> aggressive -> medium, preserves lanHost, and is idempotent", () => {
  withTempDir((tmp) => {
    const stateDir = join(tmp, "state");
    const env = { LOCAL_AIDE_STATE_DIR: stateDir };

    // 1. No config file yet -> reports default medium and does NOT mutate disk
    const initial = runCli(["route"], env);
    assert.equal(initial.status, 0, initial.stderr);
    assert.match(initial.stdout, /Offload Routing Mode:\s*medium/i);
    assert.match(initial.stdout, /LOW \(CLOUD-FIRST\)/);
    assert.match(initial.stdout, /MEDIUM \(RECOMMENDED DEFAULT\)/);
    assert.match(initial.stdout, /AGGRESSIVE \(MAX OFFLOAD\)/);
    assert.equal(existsSync(join(stateDir, "oflo-config.json")), false, "route read must not create config");

    // 2. Seed existing config with LAN pairing, harnesses, and training settings
    const configPath = join(stateDir, "oflo-config.json");
    const seededLanHost = {
      ip: "192.168.1.42",
      hostName: "GPU-HOST",
      routerPort: 11434,
      monitorPort: 11435,
      pairedAtUtc: "2026-12-22T00:00:00Z",
    };
    const seeded = {
      schemaVersion: 2,
      configVersion: 5,
      role: "Client",
      machineName: "LAPTOP-TEST",
      lanHost: seededLanHost,
      lastKnownLanHost: seededLanHost,
      connectedHarnesses: ["claude", "cursor", "codex"],
      training: {
        method: "Grpo",
        autoDatasetPacks: true,
      },
      updatedUtc: "2026-12-22T00:00:00Z",
    };
    // Ensure read-only JSON query returns default medium without writing config
    const prep = runCli(["route", "--json"], env);
    assert.equal(prep.status, 0);
    assert.equal(JSON.parse(prep.stdout).mode, "medium");

    // Write pre-seeded config directly
    mkdirSync(stateDir, { recursive: true });
    writeFileSync(configPath, JSON.stringify(seeded, null, 2) + "\n", "utf8");

    const readConfig = () => JSON.parse(readFileSync(configPath, "utf8"));

    // 3. Switch to low -> bumps configVersion 5 -> 6, preserves lanHost/harnesses/training
    const toLow = runCli(["route", "low"], env);
    assert.equal(toLow.status, 0, toLow.stderr);
    let cfg = readConfig();
    assert.equal(cfg.routing.mode, "low");
    assert.equal(cfg.routing.autoEscalateOnFailure, true);
    assert.equal(cfg.routing.maxLocalRetries, 1);
    assert.equal(cfg.routing.zeroLlmAlwaysOn, true);
    assert.equal(cfg.configVersion, 6);
    assert.deepEqual(cfg.lanHost, seededLanHost);
    assert.deepEqual(cfg.lastKnownLanHost, seededLanHost);
    assert.deepEqual(cfg.connectedHarnesses, ["claude", "cursor", "codex"]);
    assert.deepEqual(cfg.training, { method: "Grpo", autoDatasetPacks: true });

    // 4. Repeat low -> idempotent, configVersion stays 6!
    const lowAgain = runCli(["route", "low"], env);
    assert.equal(lowAgain.status, 0, lowAgain.stderr);
    assert.match(lowAgain.stdout, /unchanged/i);
    cfg = readConfig();
    assert.equal(cfg.configVersion, 6, "unchanged mode must not bump configVersion");

    // 5. Switch to aggressive -> bumps configVersion 6 -> 7
    const toAgg = runCli(["route", "aggressive"], env);
    assert.equal(toAgg.status, 0, toAgg.stderr);
    cfg = readConfig();
    assert.equal(cfg.routing.mode, "aggressive");
    assert.equal(cfg.configVersion, 7);
    assert.deepEqual(cfg.lanHost, seededLanHost);

    // 6. Switch to medium -> bumps configVersion 7 -> 8
    const toMed = runCli(["route", "medium"], env);
    assert.equal(toMed.status, 0, toMed.stderr);
    cfg = readConfig();
    assert.equal(cfg.routing.mode, "medium");
    assert.equal(cfg.configVersion, 8);
    assert.deepEqual(cfg.lanHost, seededLanHost);

    // 7. Repeat medium -> idempotent, configVersion stays 8!
    const medAgain = runCli(["route", "medium"], env);
    assert.equal(medAgain.status, 0, medAgain.stderr);
    assert.match(medAgain.stdout, /unchanged/i);
    cfg = readConfig();
    assert.equal(cfg.configVersion, 8, "unchanged medium must not bump configVersion");
  });
});

test("route invalid exits non-zero with clear error and does not mutate config", () => {
  withTempDir((tmp) => {
    const stateDir = join(tmp, "state");
    const res = runCli(["route", "invalid"], { LOCAL_AIDE_STATE_DIR: stateDir });
    assert.notEqual(res.status, 0);
    assert.match(res.stderr, /Invalid routing mode "invalid"/);
    assert.match(res.stderr, /low, medium, aggressive/);
    assert.equal(existsSync(join(stateDir, "oflo-config.json")), false);
  });
});

test("route pings local control plane /oflo/routing when OFLO_CONTROL_URL is configured", async () => {
  const dir = mkdtempSync(join(tmpdir(), "offload-cli-http-"));
  let received = null;

  const server = http.createServer((req, res) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      received = {
        method: req.method,
        url: req.url,
        auth: req.headers.authorization || "",
        body: JSON.parse(Buffer.concat(chunks).toString("utf8")),
      };
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: true }));
    });
  });

  await new Promise((resolveListen) => server.listen(0, "127.0.0.1", resolveListen));
  const { port } = server.address();

  try {
    writeFileSync(join(dir, "gateway-token.txt"), "test-bearer-token-1234567890abcdef", "utf8");
    const res = await runCliAsync(["route", "aggressive", "--json"], {
      LOCAL_AIDE_STATE_DIR: dir,
      OFLO_CONTROL_URL: `http://127.0.0.1:${port}`,
    });
    assert.equal(res.status, 0, res.stderr);
    const out = JSON.parse(res.stdout);
    assert.equal(out.mode, "aggressive");
    assert.equal(out.daemon.synced, true);
    assert.ok(received);
    assert.equal(received.method, "POST");
    assert.equal(received.url, "/oflo/routing");
    assert.equal(received.auth, "Bearer test-bearer-token-1234567890abcdef");
    assert.equal(received.body.mode, "aggressive");
    assert.equal(received.body.autoEscalateOnFailure, true);
  } finally {
    await new Promise((resolveClose) => server.close(resolveClose));
    rmSync(dir, { recursive: true, force: true });
  }
});

test("status and doctor fall back cleanly when oflo-mcp.exe is absent", () => {
  withTempDir((tmp) => {
    const stateDir = join(tmp, "state");
    const env = {
      LOCAL_AIDE_STATE_DIR: stateDir,
      OFLO_MCP_EXE: join(tmp, "nonexistent-oflo-mcp.exe"),
    };

    const status = runCli(["status", "--json"], env);
    assert.equal(status.status, 0, status.stderr);
    const statusJson = JSON.parse(status.stdout);
    assert.equal(statusJson.ok, true);
    assert.equal(statusJson.routing.mode, "medium");
    assert.equal(statusJson.stateDir, stateDir);

    const doctor = runCli(["doctor", "--json"], env);
    assert.equal(doctor.status, 0, doctor.stderr);
    const doctorJson = JSON.parse(doctor.stdout);
    assert.equal(doctorJson.ok, true);
    assert.ok(Array.isArray(doctorJson.checks) && doctorJson.checks.length >= 5);
  });
});

test("npm pack --dry-run succeeds and includes bin/offload.mjs", () => {
  const npmCmd = process.platform === "win32" ? "npm.cmd" : "npm";
  const res = spawnSync(npmCmd, ["pack", "--dry-run", "--json"], {
    cwd: REPO_ROOT,
    encoding: "utf8",
    shell: process.platform === "win32",
    windowsHide: true,
  });
  assert.equal(res.status, 0, `npm pack failed: ${res.stderr}\n${res.stdout}`);

  const parsed = JSON.parse(res.stdout);
  assert.ok(Array.isArray(parsed) && parsed.length === 1);
  const pkg = parsed[0];
  assert.equal(pkg.name, "offload-ai");
  assert.equal(pkg.version, PKG_VERSION);
  const packedPaths = pkg.files.map((f) => f.path);
  assert.ok(packedPaths.includes("bin/offload.mjs"), `bin/offload.mjs missing from pack: ${packedPaths.join(", ")}`);
  assert.ok(packedPaths.includes("harnesses.json"), "harnesses.json missing from pack");
  assert.ok(packedPaths.includes("scripts/build-oflo-node.ps1"), "scripts/build-oflo-node.ps1 missing from pack");
  assert.ok(packedPaths.includes("package.json"), "package.json missing from pack");
});

test("native Windows Search registration spec covers Start Menu, App Paths, and Uninstall entry", async () => {
  const { buildWindowsRegistrationSpec, buildInstallPlan } = await import("../bin/offload.mjs");
  withTempDir((tmp) => {
    const distDir = join(tmp, "dist");
    const exePath = join(distDir, "Oflo.exe");
    const bundledIcon = join(distDir, "app.ico");
    mkdirSync(distDir, { recursive: true });
    writeFileSync(bundledIcon, "ico-placeholder", "utf8");

    const spec = buildWindowsRegistrationSpec(exePath);
    assert.equal(spec.displayName, "Oflo");
    assert.equal(spec.displayVersion, PKG_VERSION);
    assert.equal(spec.publisher, "Oflo");
    assert.equal(spec.appUserModelId, "Oflo.Desktop");
    assert.equal(spec.description, "Oflo — Local GPU AI Offloading & Training");
    assert.equal(spec.iconPath, bundledIcon);
    assert.equal(spec.iconLocation, `${bundledIcon},0`);
    assert.match(spec.startMenuShortcut, /Microsoft[\\/]Windows[\\/]Start Menu[\\/]Programs[\\/]Oflo\.lnk$/i);
    assert.ok(spec.staleShortcuts.some((p) => /Oflo\.lnk$/i.test(p)));
    assert.deepEqual(spec.appPaths, [
      "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\App Paths\\Offload.exe",
      "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\App Paths\\Oflo.exe",
    ]);
    assert.equal(
      spec.uninstallKey,
      "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\Oflo"
    );
    assert.deepEqual(spec.uninstallValues, {
      DisplayName: "Oflo",
      DisplayIcon: `${exePath},0`,
      Publisher: "Oflo",
      DisplayVersion: PKG_VERSION,
      InstallLocation: distDir,
      NoModify: 1,
      NoRepair: 1,
    });

    // Fallback to Oflo.exe,0 when explicit missing icon not found and no bundled icon
    const fallbackSpec = buildWindowsRegistrationSpec(join(tmp, "other", "Oflo.exe"), "");
    assert.ok(fallbackSpec.iconLocation.endsWith(",0"));

    // Dry-run install plan exposes windowsRegistration metadata
    const plan = buildInstallPlan({ dir: tmp, role: "server", route: "medium" }, "install");
    const step4 = plan.steps.find((s) => s.id === "startup-and-launch");
    assert.ok(step4?.windowsRegistration);
    assert.equal(step4.windowsRegistration.displayName, "Oflo");
    assert.equal(step4.windowsRegistration.displayVersion, PKG_VERSION);
    assert.equal(step4.windowsRegistration.appUserModelId, "Oflo.Desktop");
  });
});

test("register-startup.ps1 and build-oflo.ps1 contain Offload Start Menu, App Paths, Uninstall, and icon bundling", () => {
  const regPs = readFileSync(join(REPO_ROOT, "scripts", "register-startup.ps1"), "utf8");
  assert.match(regPs, /Oflo\.lnk/);
  assert.match(regPs, /Oflo\.Desktop/);
  assert.match(regPs, /App Paths\\\$aliasExe/);
  assert.match(regPs, /Uninstall\\Oflo/);
  assert.match(regPs, /DisplayVersion.*5\.1\.0-test\.\d+|DisplayVersion = '5\.1\.0-test\.\d+'|DisplayVersion = \$DisplayVersion/);
  assert.match(regPs, /TaskBar/);
  assert.match(regPs, /NoModify/);
  assert.match(regPs, /NoRepair/);
  assert.match(regPs, /Remove-Item.*LocalAideMonitor/);

  const buildPs = readFileSync(join(REPO_ROOT, "scripts", "build-oflo.ps1"), "utf8");
  assert.match(buildPs, /Assets\\app\.ico/);
  assert.match(buildPs, /Join-Path \$targetDir 'app\.ico'/);
});

test("--node and --role node --dry-run produce dedicated OfloNode appliance plan with Aggressive + ClusterAppliance and zero harness bloat", () => {
  withTempDir((tmp) => {
    const stateDir = join(tmp, "node-state");
    const installDir = join(tmp, "node-install");

    for (const argv of [
      ["--node", "--dry-run", "--dir", installDir, "--yes"],
      ["install", "--role", "node", "--dry-run", "--dir", installDir, "--no-launch", "--no-startup"],
    ]) {
      const res = runCli(argv, { LOCAL_AIDE_STATE_DIR: stateDir });
      assert.equal(res.status, 0, res.stderr);

      const plan = JSON.parse(res.stdout);
      assert.equal(plan.ok, true);
      assert.equal(plan.mode, "dry-run");
      assert.equal(plan.applianceMode, true);
      assert.equal(plan.product, "OfloNode");
      assert.equal(plan.role, "Node");
      assert.equal(plan.harnessesWired, false);
      assert.equal(plan.mutations, "none");
      assert.equal(plan.installDir, installDir);
      assert.equal(plan.stateDir, stateDir);
      assert.deepEqual(plan.includedComponents, ["OfloNode.exe", "oflo-node.exe", "server-mode/"]);
      assert.ok(plan.excludedComponents.includes("harnesses.json"));
      assert.ok(plan.excludedComponents.includes("oflo-mcp.exe"));
      assert.ok(plan.excludedComponents.includes("Oflo.exe"));

      assert.equal(plan.serverMode.enabledByDefault, true);
      assert.equal(plan.serverMode.level, "Aggressive");
      assert.equal(plan.serverMode.profile, "DedicatedAI");
      assert.equal(plan.serverMode.clusterAppliance, true);
      assert.equal(plan.serverMode.allowThisHost, true);
      assert.deepEqual(plan.serverMode.firewallPorts, [11434, 11435, 11437, 11438, 11440, 11442, 29500, 50052]);
      assert.match(plan.serverMode.applyCommand, /-Level Aggressive -ClusterAppliance/);

      assert.ok(Array.isArray(plan.steps) && plan.steps.length === 4);
      const step4 = plan.steps.find((s) => s.id === "startup-and-launch-node");
      assert.equal(step4?.windowsRegistration?.displayName, "OfloNode");
      assert.equal(step4?.windowsRegistration?.appUserModelId, "Oflo.Node");

      // Zero disk mutations
      assert.equal(existsSync(stateDir), false, "node dry-run must not create stateDir");
      assert.equal(existsSync(installDir), false, "node dry-run must not create installDir");
    }

    // --node --from-source uses scripts/build-oflo-node.ps1 and --no-server-mode toggles enabledByDefault=false
    const srcRes = runCli(
      ["--node", "--from-source", "--no-server-mode", "--dry-run", "--dir", installDir],
      { LOCAL_AIDE_STATE_DIR: stateDir }
    );
    assert.equal(srcRes.status, 0, srcRes.stderr);
    const srcPlan = JSON.parse(srcRes.stdout);
    assert.equal(srcPlan.source, "source");
    assert.equal(srcPlan.serverMode.enabledByDefault, false);
    assert.match(srcPlan.steps[0].command, /build-oflo-node\.ps1/);

    // Invalid flag combinations fail fast with clear error
    const badCombo1 = runCli(["--node", "--role", "client", "--dry-run"], { LOCAL_AIDE_STATE_DIR: stateDir });
    assert.notEqual(badCombo1.status, 0);
    assert.match(badCombo1.stderr, /Cannot combine --node with --role/);

    const badCombo2 = runCli(["--node", "--connect-all", "--dry-run"], { LOCAL_AIDE_STATE_DIR: stateDir });
    assert.notEqual(badCombo2.status, 0);
    assert.match(badCombo2.stderr, /--connect-all is not supported/);
  });
});

test("scripts/build-oflo-node.ps1 and --help advertise OfloNode appliance build & installer", async () => {
  const { buildNodeWindowsRegistrationSpec, NODE_APP_DISPLAY_NAME, NODE_APP_USER_MODEL_ID } =
    await import("../bin/offload.mjs");

  const help = runCli(["--help"]);
  assert.equal(help.status, 0, help.stderr);
  assert.match(help.stdout, /--node/);
  assert.match(help.stdout, /build-oflo-node\.ps1/);

  const buildNodePs = readFileSync(join(REPO_ROOT, "scripts", "build-oflo-node.ps1"), "utf8");
  assert.match(buildNodePs, /\[switch\]\$StageOnly/);
  assert.match(buildNodePs, /\[switch\]\$SkipRustBuild/);
  assert.match(buildNodePs, /--self-test/);
  assert.match(buildNodePs, /dist-node/);
  assert.match(buildNodePs, /OfloNode\.exe/);
  assert.match(buildNodePs, /oflo-node\.exe/);
  assert.match(buildNodePs, /server-mode/);

  withTempDir((tmp) => {
    const exePath = join(tmp, "OfloNode.exe");
    const spec = buildNodeWindowsRegistrationSpec(exePath);
    assert.equal(spec.displayName, NODE_APP_DISPLAY_NAME);
    assert.equal(spec.appUserModelId, NODE_APP_USER_MODEL_ID);
    assert.match(spec.startMenuShortcut, /OfloNode\.lnk$/i);
    assert.equal(spec.startupRunKey, "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run\\OfloNode");
    assert.equal(spec.uninstallKey, "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\OfloNode");
  });
});

test("update --overwrite targets taskbar-pinned Oflo/OfloNode installs and bundles all cluster Rust binaries", async () => {
  const { RUST_BIN_NAMES, resolveInstallDirFromShortcutTarget } = await import("../bin/offload.mjs");

  assert.ok(RUST_BIN_NAMES.includes("oflo-verifyd.exe"), "RUST_BIN_NAMES must include oflo-verifyd.exe");
  assert.ok(RUST_BIN_NAMES.includes("oflo-node.exe"), "RUST_BIN_NAMES must include oflo-node.exe");

  const stdDist = resolveInstallDirFromShortcutTarget("C:\\Users\\alice\\CustomOflo\\dist\\Oflo.exe", "oflo");
  assert.equal(stdDist?.installDir, resolve("C:\\Users\\alice\\CustomOflo"));
  assert.equal(stdDist?.isMonitorDist, false);
  assert.equal(stdDist?.isFlat, false);

  const monDist = resolveInstallDirFromShortcutTarget(
    "C:\\Users\\alice\\Work\\Offload\\local-aide\\monitor\\dist\\Oflo.exe",
    "oflo"
  );
  assert.equal(monDist?.installDir, resolve("C:\\Users\\alice\\Work\\Offload"));
  assert.equal(monDist?.isMonitorDist, true);

  const nodePin = resolveInstallDirFromShortcutTarget("D:\\ClusterBox\\OfloNode.exe", "node");
  assert.equal(nodePin?.installDir, resolve("D:\\ClusterBox"));
  assert.equal(resolveInstallDirFromShortcutTarget("C:\\Windows\\notepad.exe", "oflo"), null);
  assert.equal(resolveInstallDirFromShortcutTarget("C:\\Users\\alice\\dist\\Oflo.exe", "node"), null);

  withTempDir((tmp) => {
    const stateDir = join(tmp, "state");
    const pinnedRoot = join(tmp, "PinnedOflo");
    const pinnedExe = join(pinnedRoot, "dist", "Oflo.exe");
    const explicitDir = join(tmp, "ExplicitDir");

    const upd = runCli(["update", "--overwrite", "--dry-run"], {
      LOCAL_AIDE_STATE_DIR: stateDir,
      OFLO_PINNED_TARGET_OVERRIDE: pinnedExe,
    });
    assert.equal(upd.status, 0, upd.stderr);
    const plan = JSON.parse(upd.stdout);
    assert.equal(plan.action, "update");
    assert.equal(plan.installDir, pinnedRoot);
    assert.equal(plan.detectedFrom, "env-override");
    assert.equal(plan.flags.overwrite, true);
    assert.ok(plan.steps[0].targets.binaries.includes("oflo-verifyd.exe"));
    assert.ok(plan.steps[0].targets.binaries.includes("oflo-node.exe"));

    // Explicit --dir overrides taskbar pin detection
    const explicit = runCli(["update", "--overwrite", "--dir", explicitDir, "--dry-run"], {
      LOCAL_AIDE_STATE_DIR: stateDir,
      OFLO_PINNED_TARGET_OVERRIDE: pinnedExe,
    });
    assert.equal(explicit.status, 0, explicit.stderr);
    const explicitPlan = JSON.parse(explicit.stdout);
    assert.equal(explicitPlan.installDir, explicitDir);
    assert.equal(explicitPlan.detectedFrom, null);

    // Dedicated OfloNode pin detection
    const pinnedNodeRoot = join(tmp, "PinnedNode");
    const nodeUpd = runCli(["update", "--node", "--overwrite", "--dry-run"], {
      LOCAL_AIDE_STATE_DIR: stateDir,
      OFLO_PINNED_TARGET_OVERRIDE: join(pinnedNodeRoot, "OfloNode.exe"),
    });
    assert.equal(nodeUpd.status, 0, nodeUpd.stderr);
    const nodePlan = JSON.parse(nodeUpd.stdout);
    assert.equal(nodePlan.action, "update");
    assert.equal(nodePlan.applianceMode, true);
    assert.equal(nodePlan.installDir, pinnedNodeRoot);
    assert.equal(nodePlan.detectedFrom, "env-override");
    assert.equal(nodePlan.flags.overwrite, true);
  });

  const pkg = JSON.parse(readFileSync(join(REPO_ROOT, "package.json"), "utf8"));
  assert.equal(pkg.version, PKG_VERSION);
  assert.match(pkg.scripts.update, /offload\.mjs update --overwrite/);
  assert.match(pkg.scripts["update:node"], /offload\.mjs update --node --overwrite/);
  assert.match(pkg.scripts["update:source"], /offload\.mjs update --from-source --overwrite/);
});

test("GitHub release dependency packager and install-dependencies.ps1 -CheckOnly pass AST & audit checks", () => {
  const pkg = JSON.parse(readFileSync(join(REPO_ROOT, "package.json"), "utf8"));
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

  // PowerShell 5.1 AST syntax verification across all dependency & packaging scripts
  const psAst = spawnSync(
    "powershell.exe",
    [
      "-NoProfile",
      "-Command",
      "$errs = @(); foreach ($f in @('scripts\\install-dependencies.ps1','scripts\\package-github-release.ps1','local-aide\\training-staging\\setup-venv.ps1')) { $tokens=$null; $parseErr=$null; [void][System.Management.Automation.Language.Parser]::ParseFile((Join-Path $env:REPO_ROOT $f), [ref]$tokens, [ref]$parseErr); if ($parseErr -and $parseErr.Count -gt 0) { $errs += \"$f : $($parseErr[0].Message)\" } }; if ($errs.Count -gt 0) { Write-Error ($errs -join '; '); exit 1 }",
    ],
    { encoding: "utf8", env: { ...process.env, REPO_ROOT } }
  );
  assert.equal(psAst.status, 0, `PS AST check failed: ${psAst.stderr || psAst.stdout}`);

  // Read-only -CheckOnly -Json execution verifies full dependency inventory with zero mutations
  const chk = spawnSync(
    "powershell.exe",
    [
      "-NoProfile",
      "-ExecutionPolicy",
      "Bypass",
      "-File",
      join(REPO_ROOT, "scripts", "install-dependencies.ps1"),
      "-CheckOnly",
      "-Json",
      "-InstallRoot",
      REPO_ROOT,
    ],
    { encoding: "utf8" }
  );
  assert.equal(chk.status, 0, `install-dependencies -CheckOnly failed: ${chk.stderr}`);
  const report = JSON.parse(chk.stdout);
  assert.equal(report.checkOnly, true);
  const ids = new Set(report.dependencies.map((d) => d.id));
  for (const expectedId of [
    "oflo_exe",
    "rust_bins",
    "server_mode",
    "training_scripts",
    "graphify_src",
    "vcredist_x64",
    "nodejs",
    "git",
    "ollama",
    "llama_cpp",
    "python312",
    "training_venv",
  ]) {
    assert.ok(ids.has(expectedId), `Missing dependency id in check report: ${expectedId}`);
  }
});

test("offload train <up|join|status|stop|doctor|export> forwards verbatim args to oflo-mcp train and validates subcommands", () => {
  const help = runCli(["--help"]);
  assert.equal(help.status, 0, help.stderr);
  assert.match(help.stdout, /offload train <up\|join\|status\|stop\|doctor\|export>/);

  const trainHelp = runCli(["train", "--help"]);
  assert.equal(trainHelp.status, 0, trainHelp.stderr);
  assert.match(trainHelp.stdout, /offload train up/);
  assert.match(trainHelp.stdout, /offload train doctor/);

  const badSub = runCli(["train", "bogus-subcmd"]);
  assert.equal(badSub.status, 2);
  assert.match(badSub.stderr, /Unknown train subcommand "bogus-subcmd"/);
  assert.match(badSub.stderr, /up, join, status, stop, doctor, export/);

  withTempDir((tmp) => {
    const stateDir = join(tmp, "state");
    // Missing binary fails loudly with exit 1
    const missingBin = runCli(["train", "doctor", "--json"], {
      LOCAL_AIDE_STATE_DIR: stateDir,
      OFLO_MCP_EXE: join(tmp, "missing-oflo-mcp.exe"),
    });
    assert.equal(missingBin.status, 1);
    assert.match(missingBin.stderr, /oflo-mcp\.exe not found/);

    // Mock oflo-mcp script to verify verbatim arg forwarding with zero shell injection
    const mockExe = join(tmp, "mock-oflo-mcp.mjs");
    writeFileSync(
      mockExe,
      'process.stdout.write(JSON.stringify({ argv: process.argv.slice(2), stateDir: process.env.LOCAL_AIDE_STATE_DIR || "" }));\n',
      "utf8"
    );

    const cases = [
      ["up", "--model", "Qwen/Qwen2.5-7B", "--workload", "grpo", "--trainer-backend", "trl", "--parallelism", "pipeline_1f1b", "--dry-run"],
      ["join", "--coordinator", "192.168.137.1:29500", "--native"],
      ["status", "--json"],
      ["stop", "--host", "127.0.0.1"],
      ["doctor", "--json"],
      ["export", "--format", "gguf", "--ollama-tag", "oflo-custom:latest"],
    ];
    for (const subArgs of cases) {
      const res = runCli(["train", ...subArgs], {
        LOCAL_AIDE_STATE_DIR: stateDir,
        OFLO_MCP_EXE: mockExe,
      });
      assert.equal(res.status, 0, `offload train ${subArgs[0]} failed: ${res.stderr}`);
      const captured = JSON.parse(res.stdout);
      assert.deepEqual(captured.argv, ["train", ...subArgs]);
      assert.equal(captured.stateDir, stateDir);
    }
  });
});

test("build-oflo.ps1 and build-oflo-node.ps1 pass PowerShell 5.1 AST parse and stage training-cluster/", () => {
  const buildOflo = readFileSync(join(REPO_ROOT, "scripts", "build-oflo.ps1"), "utf8");
  const buildNode = readFileSync(join(REPO_ROOT, "scripts", "build-oflo-node.ps1"), "utf8");
  for (const [name, txt] of [["build-oflo.ps1", buildOflo], ["build-oflo-node.ps1", buildNode]]) {
    assert.match(txt, /Copy-CleanTrainingClusterBundle/, `${name} must define Copy-CleanTrainingClusterBundle`);
    assert.match(txt, /training-cluster/, `${name} must stage training-cluster/`);
    assert.doesNotMatch(txt, /&&|\|\|/, `${name} must remain strict PowerShell 5.1 (no && or ||)`);
  }

  const psAst = spawnSync(
    "powershell.exe",
    [
      "-NoProfile",
      "-Command",
      "$errs = @(); foreach ($f in @('scripts\\build-oflo.ps1','scripts\\build-oflo-node.ps1')) { $tokens=$null; $parseErr=$null; [void][System.Management.Automation.Language.Parser]::ParseFile((Join-Path $env:REPO_ROOT $f), [ref]$tokens, [ref]$parseErr); if ($parseErr -and $parseErr.Count -gt 0) { $errs += \"$f : $($parseErr[0].Message)\" } }; if ($errs.Count -gt 0) { Write-Error ($errs -join '; '); exit 1 }",
    ],
    { encoding: "utf8", env: { ...process.env, REPO_ROOT } }
  );
  assert.equal(psAst.status, 0, `PS 5.1 AST check failed: ${psAst.stderr || psAst.stdout}`);
});
