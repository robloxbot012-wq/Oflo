#!/usr/bin/env node
/**
 * verify-engine-args.mjs — Offline unit checks for switch-engine.mjs flag synthesis,
 * kv-unified per-slot cap, speculative decoding, idle slot KV caching, and non-blocking llama-router.mjs VRAM polling.
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { buildLlamaServerArgs } from "../engine/switch-engine.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));

// 1. Default logVerbosity is 1 (not hardcoded 4), kvUnifiedPerSlot defaults to 131072, and flags render cleanly
const cfg = {
  engineExe: "C:\\Ollama\\llama-server.exe",
  nParallel: 5,
  ctxTotal: 163840,
  batchSize: 2048,
  ubatchSize: 512,
  kvUnified: true,
  threads: 5,
  threadsBatch: 6,
  prio: 2,
  poll: 50,
  loadMode: "none",
  specType: "ngram-cache",
  specDraftNMax: 8,
  cacheRamMiB: 8192,
  cacheIdleSlots: true,
};

const argsProd = buildLlamaServerArgs(cfg, "127.0.0.1", 11436, "C:\\models\\qwen4.gguf");
assert.equal(argsProd[argsProd.indexOf("--log-verbosity") + 1], "1");
assert.equal(argsProd[argsProd.indexOf("--load-mode") + 1], "none");
assert.equal(argsProd[argsProd.indexOf("-t") + 1], "5");
assert.equal(argsProd[argsProd.indexOf("-tb") + 1], "6");
assert.equal(argsProd[argsProd.indexOf("-b") + 1], "2048");
assert.equal(argsProd[argsProd.indexOf("-ub") + 1], "512");
assert.equal(argsProd[argsProd.indexOf("--kv-unified-per-slot") + 1], "131072");
assert.equal(argsProd[argsProd.indexOf("--spec-type") + 1], "ngram-cache");
assert.equal(argsProd[argsProd.indexOf("--spec-draft-n-max") + 1], "8");
assert.equal(argsProd[argsProd.indexOf("-cram") + 1], "8192");
assert.equal(argsProd.includes("--no-cache-idle-slots"), false, "Must omit --no-cache-idle-slots when cacheIdleSlots && cacheRamMiB > 0");

// 2. Explicit logVerbosity & --no-cache-idle-slots when cacheRamMiB is 0
const argsNoCache = buildLlamaServerArgs(
  { ...cfg, logVerbosity: 2, cacheRamMiB: 0, cacheIdleSlots: false, specType: "none" },
  "127.0.0.1",
  11436,
  "C:\\models\\qwen4.gguf"
);
assert.equal(argsNoCache[argsNoCache.indexOf("--log-verbosity") + 1], "2");
assert.equal(argsNoCache.includes("--no-cache-idle-slots"), true, "Must include --no-cache-idle-slots when cacheRamMiB=0");
assert.equal(argsNoCache.includes("--spec-type"), false, "Must omit --spec-type when specType=none");

// 3. switch-engine.mjs sets GGML_CUDA_ENABLE_UNIFIED_MEMORY="0" and defaults routerImpl to rust
const switchSrc = readFileSync(join(__dirname, "..", "engine", "switch-engine.mjs"), "utf8");
assert.equal(switchSrc.includes('GGML_CUDA_ENABLE_UNIFIED_MEMORY: "0"'), true, "switch-engine.mjs must disable CUDA unified memory");
assert.equal(switchSrc.includes('cfg.routerImpl || "rust"'), true, "switch-engine.mjs must default routerImpl to rust");

// 4. Verify llama-router.mjs exposes enriched /router/health & /router/status without static quiet-hours blackout
const routerSrc = readFileSync(join(__dirname, "..", "engine", "llama-router.mjs"), "utf8");
assert.equal(routerSrc.includes("inQuietHours"), false, "llama-router.mjs must not have static quiet-hours blackout");
assert.equal(routerSrc.includes('router: "node"'), true, "llama-router.mjs must advertise router: 'node'");
assert.equal(routerSrc.includes("trainingPidAlive"), true, "llama-router.mjs must expose PID-verified trainingPidAlive");
assert.equal(routerSrc.includes("SLOT_CTX_CAP = Number(CFG.kvUnifiedPerSlot ?? 131072)"), true, "llama-router.mjs must default slotCtxCap to 131072");

console.log("verify-engine-args: ALL PASSED");
