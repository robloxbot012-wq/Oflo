#!/usr/bin/env node
// Offload (Oflo) thin delegation shim -> native Rust `oflo-mcp.exe`.
// All CLI, MCP, router, and cluster functionality is implemented natively in Rust (`oflo-mcp.exe`).

import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);
const PACKAGE_ROOT = resolve(__dirname, "..");

function binaryNames() {
  return process.platform === "win32" ? ["oflo-mcp.exe", "oflo-mcp"] : ["oflo-mcp", "oflo-mcp.exe"];
}

function resolveNativeBinary() {
  const home = (process.env.USERPROFILE || homedir() || "").trim();
  const envCandidates = [
    process.env.OFLO_MCP_BIN,
    process.env.OFLO_MCP_EXE,
  ]
    .map((v) => (v || "").trim())
    .filter(Boolean);

  const dirs = [
    join(PACKAGE_ROOT, "rust", "bin"),
    join(PACKAGE_ROOT, "rust", "target", "release"),
    join(PACKAGE_ROOT, "rust", "target", "debug"),
    PACKAGE_ROOT,
    home ? join(home, "local-aide", "bin") : "",
  ].filter(Boolean);

  const candidates = [...envCandidates];
  for (const dir of dirs) {
    for (const name of binaryNames()) {
      candidates.push(join(dir, name));
    }
  }

  for (const candidate of candidates) {
    if (existsSync(candidate)) {
      return candidate;
    }
  }
  return null;
}

const nativeBin = resolveNativeBinary();
if (!nativeBin) {
  console.error(
    "[offload] Native binary 'oflo-mcp.exe' was not found.\n" +
      "Build it with `scripts\\build-rust.ps1` or unpack `offload-win-x64.zip` from GitHub Releases."
  );
  process.exit(1);
}

const result = spawnSync(nativeBin, process.argv.slice(2), {
  stdio: "inherit",
  windowsHide: false,
});

if (result.error) {
  if (result.error.code === "ENOENT") {
    console.error(
      "[offload] Native binary 'oflo-mcp.exe' was not found.\n" +
        "Build it with `scripts\\build-rust.ps1` or unpack `offload-win-x64.zip` from GitHub Releases."
    );
  } else {
    console.error(`[offload] Failed to launch '${nativeBin}': ${result.error.message}`);
  }
  process.exit(1);
}

process.exit(typeof result.status === "number" ? result.status : 0);
