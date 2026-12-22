#!/usr/bin/env node
/**
 * verify-engine-handoff.mjs — Offline tests for shard staging rollback & llama-router health/greedy/digest contract.
 */
import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync, readFileSync, existsSync, rmSync, mkdirSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { stageShardsFromManifest } from "../engine/switch-engine.mjs";

const ROOT = dirname(dirname(fileURLToPath(import.meta.url)));
const tmp = mkdtempSync(join(tmpdir(), "engine-handoff-"));
try {
  const blobs = join(tmp, "blobs");
  const base = join(tmp, "engine");
  mkdirSync(blobs, { recursive: true });
  mkdirSync(base, { recursive: true });
  writeFileSync(join(blobs, "sha256-aaa"), "shard-a-bytes");
  writeFileSync(join(blobs, "sha256-bbb"), "shard-b-bytes");

  const first = stageShardsFromManifest(blobs, [
    { digest: "sha256:aaa", size: 13 },
    { digest: "sha256:bbb", size: 13 },
  ], base, { model: "qwen4-35b-a3b:iq4xs", version: "v11", digest: "deadbeef" });
  assert.ok(existsSync(first), "first shard should exist");
  const man = JSON.parse(readFileSync(join(base, "active-shards.manifest.json"), "utf8"));
  assert.equal(man.digest, "deadbeef");
  assert.equal(man.shardCount, 2);
  assert.ok(!existsSync(join(base, "active-shards", "active-shards.manifest.json")), "manifest must live outside active-shards");

  // Missing second blob must throw while preserving prior active-shards intact!
  assert.throws(() => stageShardsFromManifest(blobs, [
    { digest: "sha256:aaa", size: 13 },
    { digest: "sha256:missing", size: 10 },
  ], base, { version: "v12", digest: "cafebabe" }), /Missing GGUF shard blob/);
  assert.equal(readFileSync(first, "utf8"), "shard-a-bytes", "existing shard must stay intact after failed staging");
  const manAfter = JSON.parse(readFileSync(join(base, "active-shards.manifest.json"), "utf8"));
  assert.equal(manAfter.digest, "deadbeef", "manifest must remain unchanged after failed staging");

  // Size mismatch must throw and preserve existing shard!
  assert.throws(() => stageShardsFromManifest(blobs, [
    { digest: "sha256:aaa", size: 999 },
  ], base, { version: "v13", digest: "badbad" }), /Shard size mismatch/);
  assert.equal(readFileSync(first, "utf8"), "shard-a-bytes");

  // Static contract checks on router & switch-engine
  const routerSrc = readFileSync(join(ROOT, "engine", "llama-router.mjs"), "utf8");
  assert.ok(routerSrc.includes('pathname === "/router/health"'), "router must expose /router/health");
  assert.ok(!routerSrc.includes("3d2a589b67bcec8216fc953b62f96eb44194e25aa7a4aa70a95157d18bc3a36f"), "hardcoded fallback digest must be gone");
  assert.ok(routerSrc.includes("active-shards.manifest.json"), "router must prefer loaded manifest digest");
  assert.ok(routerSrc.includes("payload.repeat_penalty = typeof opts.repeat_penalty"), "router must forward greedy repeat_penalty=1.0");
  assert.ok(routerSrc.includes("payload.min_p = typeof opts.min_p"), "router must forward greedy min_p=0.0");
  const switchSrc = readFileSync(join(ROOT, "engine", "switch-engine.mjs"), "utf8");
  assert.ok(switchSrc.includes("digestMatch"), "switch-engine --ensure must verify digest parity");
  console.log(JSON.stringify({ ok: true, checks: 10 }));
} finally {
  rmSync(tmp, { recursive: true, force: true });
}
