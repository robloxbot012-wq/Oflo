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

function resolveNativeBinary() {
  const home = (process.env.USERPROFILE || homedir() || "").trim();
  const candidates = [
    process.env.OFLO_MCP_BIN ? process.env.OFLO_MCP_BIN.trim() : "",
    join(PACKAGE_ROOT, "rust", "bin", "oflo-mcp.exe"),
    join(PACKAGE_ROOT, "oflo-mcp.exe"),
    home ? join(home, "local-aide", "bin", "oflo-mcp.exe") : "",
  ].filter(Boolean);

  for (const candidate of candidates) {
    if (existsSync(candidate)) {
      return candidate;
    }
  }
  return null;
}

const nativeBin = resolveNativeBinary() || "oflo-mcp.exe";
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

if (typeof result.status === "number") {
  process.exit(result.status);
}

if (result.signal) {
  console.error(`[offload] Native binary '${nativeBin}' terminated by signal ${result.signal}.`);
  process.exit(1);
}

console.error(`[offload] Native binary '${nativeBin}' exited without a status code.`);
process.exit(1);
