import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import {
  buildLlamaServerArgs,
  isPidAlive,
  readConfig,
  readJsonSafe,
  resolveModelBlobPath,
  stageShardsFromManifest,
  waitForUrlOrProcessExit,
  writeJsonAtomic,
} from "../local-aide/engine/switch-engine.mjs";

describe("Oflo switch-engine staging & capability gating", () => {
  it("resolves Ollama manifest blobs for arbitrary library tags including multi-shard GGUFs", () => {
    const root = mkdtempSync(join(tmpdir(), "oflo-switch-test-"));
    const stageBase = join(root, "stage");
    try {
      const blobsDir = join(root, "blobs");
      const manifestDir = join(root, "manifests", "registry.ollama.ai", "library", "deepseek-r1");
      mkdirSync(blobsDir, { recursive: true });
      mkdirSync(manifestDir, { recursive: true });
      mkdirSync(stageBase, { recursive: true });

      const shard1 = join(blobsDir, "sha256-aaaa");
      const shard2 = join(blobsDir, "sha256-bbbb");
      writeFileSync(shard1, Buffer.alloc(64));
      writeFileSync(shard2, Buffer.alloc(64));

      writeFileSync(
        join(manifestDir, "14b"),
        JSON.stringify({
          schemaVersion: 2,
          layers: [
            { mediaType: "application/vnd.ollama.image.model", digest: "sha256:aaaa", size: 64 },
            { mediaType: "application/vnd.ollama.image.model", digest: "sha256:bbbb", size: 64 },
          ],
        }),
        "utf8"
      );

      const resolved = resolveModelBlobPath(
        {
          modelTag: "deepseek-r1:14b",
          ollamaModelsDir: root,
        },
        false,
        stageBase
      );

      assert.equal(basename(resolved), "model-00001-of-00002.gguf");
      assert.ok(existsSync(resolved), "Staged shard 1 must exist");
      assert.ok(existsSync(join(stageBase, "active-shards", "model-00002-of-00002.gguf")), "Staged shard 2 must exist");
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it("gates --spec-type draft-mtp strictly on supportsDraftMtp and --lora-scaled strictly on matching base digest", () => {
    const root = mkdtempSync(join(tmpdir(), "oflo-args-test-"));
    try {
      const loraFile = join(root, "adapter.gguf");
      const modelFile = join(root, "model.gguf");
      writeFileSync(loraFile, "fake-lora");
      writeFileSync(modelFile, "fake-model");

      const argsPlain = buildLlamaServerArgs(
        {
          nParallel: 4,
          ctxTotal: 65536,
          kvType: "q8_0",
          specType: "draft-mtp",
          modelDigest: "sha256:newmodel",
          capabilities: { supportsDraftMtp: false },
          loraPath: loraFile,
          loraBaseDigest: "sha256:oldmodel",
        },
        "127.0.0.1",
        11436,
        modelFile
      );

      assert.ok(!argsPlain.includes("--spec-type"), "Plain non-MTP model must NOT receive --spec-type draft-mtp");
      assert.ok(!argsPlain.includes("--lora-scaled"), "Mismatched LoRA digest must NOT receive --lora-scaled");
      assert.ok(argsPlain.includes("-np"));
      assert.equal(argsPlain[argsPlain.indexOf("-np") + 1], "4");

      const argsMtpAndMatchingLora = buildLlamaServerArgs(
        {
          nParallel: 5,
          ctxTotal: 131072,
          kvType: "q8_0",
          specType: "draft-mtp",
          modelDigest: "sha256:match",
          capabilities: { supportsDraftMtp: true },
          loraPath: loraFile,
          loraBaseDigest: "sha256:match",
          loraScale: 0.75,
        },
        "127.0.0.1",
        11436,
        modelFile
      );

      assert.ok(argsMtpAndMatchingLora.includes("--spec-type"), "MTP model should enable draft-mtp");
      assert.equal(argsMtpAndMatchingLora[argsMtpAndMatchingLora.indexOf("--spec-type") + 1], "draft-mtp");
      assert.ok(argsMtpAndMatchingLora.includes("--lora-scaled"), "Digest-matched LoRA should attach");

      // Rust-solved Strata resolvedLlamaServerArgs pass-through preserves all Strata flags verbatim.
      const resolved = buildLlamaServerArgs(
        {
          resolvedLlamaServerArgs: [
            "--host", "127.0.0.1",
            "--port", "11436",
            "--model", "old.gguf",
            "-ngl", "999",
            "-cmoe",
            "--moe-cache-mib", "18773",
            "--moe-cache-cpu-share", "0.52",
            "--load-mode", "dio",
            "--fit", "off",
          ],
        },
        "127.0.0.1",
        11438,
        modelFile
      );
      assert.ok(resolved.includes("-cmoe"));
      assert.equal(resolved[resolved.indexOf("--moe-cache-mib") + 1], "18773");
      assert.equal(resolved[resolved.indexOf("--port") + 1], "11438");
      assert.equal(resolved[resolved.indexOf("--model") + 1], modelFile);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it("detects early process exit and fails fast (<2s) instead of waiting maxSec", async () => {
    const start = Date.now();
    const fakePid = 999999; // A PID that is almost certainly not running
    try {
      await waitForUrlOrProcessExit("http://127.0.0.1:12345/health", fakePid, 60);
      assert.fail("Should have thrown an error for premature exit");
    } catch (err) {
      const duration = Date.now() - start;
      assert.ok(duration < 2000, `Expected failure in <2s, but took ${duration}ms`);
      assert.ok(err.message.includes("exited prematurely"), "Error message should indicate premature exit");
    }
  });
});

describe("S6 fault-injection: atomic JSON durability & shard transition recovery", () => {
  it("writeJsonAtomic + readJsonSafe/readConfig recover corrupt primary from .bak, cap quarantine at 3, and leave zero .tmp files", () => {
    const root = mkdtempSync(join(tmpdir(), "oflo-atomic-test-"));
    try {
      const statePath = join(root, "state.json");
      const cfgPath = join(root, "switch-config.json");

      // 1. Atomic write rotation: v1 -> v2 rotates valid v1 to .bak with zero leftover .tmp files
      writeJsonAtomic(statePath, { version: 1, mode: "ollama" });
      assert.equal(existsSync(`${statePath}.bak`), false, "Initial write should not create .bak");
      writeJsonAtomic(statePath, { version: 2, mode: "llama" });
      assert.equal(existsSync(`${statePath}.bak`), true, "Overwrite should rotate valid primary to .bak");
      assert.deepEqual(readJsonSafe(statePath), { version: 2, mode: "llama" });
      assert.deepEqual(readJsonSafe(`${statePath}.bak`), { version: 1, mode: "ollama" });
      assert.deepEqual(
        readdirSync(root).filter((f) => f.includes(".tmp-")),
        [],
        "Zero leftover .tmp files after writeJsonAtomic"
      );

      // 2. Corrupt primary must NOT overwrite valid .bak on subsequent writeJsonAtomic
      writeFileSync(statePath, '{"version": 999, "truncated": ', "utf8");
      writeJsonAtomic(statePath, { version: 3, mode: "canary" });
      assert.deepEqual(readJsonSafe(statePath), { version: 3, mode: "canary" });
      assert.deepEqual(
        readJsonSafe(`${statePath}.bak`),
        { version: 1, mode: "ollama" },
        "Corrupt primary must NOT clobber prior valid .bak"
      );

      // 3. Repeated primary corruption (5x): readJsonSafe recovers .bak every time, heals primary, and caps quarantine at 3 files
      for (let i = 1; i <= 5; i++) {
        writeFileSync(statePath, `{corrupt-payload-${i}`, "utf8");
        const recovered = readJsonSafe(statePath);
        assert.deepEqual(recovered, { version: 1, mode: "ollama" }, `readJsonSafe must recover .bak on corruption #${i}`);
        assert.deepEqual(
          JSON.parse(readFileSync(statePath, "utf8")),
          { version: 1, mode: "ollama" },
          `readJsonSafe should heal primary from .bak on corruption #${i}`
        );
      }
      const stateQuarantined = readdirSync(root).filter((f) => f.startsWith("state.json.corrupt-"));
      assert.equal(stateQuarantined.length, 3, "Quarantine retention for state.json must be strictly capped at 3 files");
      assert.deepEqual(
        readdirSync(root).filter((f) => f.includes(".tmp-")),
        [],
        "Zero leftover .tmp files after repeated readJsonSafe recoveries"
      );

      // 4. readConfig: corrupt primary and non-object JSON recover from .bak and cap quarantine at 3
      writeJsonAtomic(cfgPath, { mode: "llama", modelTag: "qwen4:iq4xs" });
      writeJsonAtomic(cfgPath, { mode: "ollama", modelTag: "deepseek-r1:14b" });
      const badPayloads = ["{broken", "null", "12345", "[1,2,3]", '{"mode":'];
      for (let i = 0; i < badPayloads.length; i++) {
        writeFileSync(cfgPath, badPayloads[i], "utf8");
        const cfg = readConfig(cfgPath);
        assert.deepEqual(cfg, { mode: "llama", modelTag: "qwen4:iq4xs" }, `readConfig must recover .bak for bad payload #${i + 1}`);
      }
      const cfgQuarantined = readdirSync(root).filter((f) => f.startsWith("switch-config.json.corrupt-"));
      assert.equal(cfgQuarantined.length, 3, "Quarantine retention for switch-config.json must be strictly capped at 3 files");
      assert.deepEqual(
        readdirSync(root).filter((f) => f.includes(".tmp-")),
        [],
        "Zero leftover .tmp files after readConfig recoveries"
      );

      // 5. readConfig throws clearly when BOTH primary and .bak are corrupt
      writeFileSync(cfgPath, "{corrupt-primary", "utf8");
      writeFileSync(`${cfgPath}.bak`, "{corrupt-bak", "utf8");
      assert.throws(() => readConfig(cfgPath), /Failed to parse config/i);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it("stageShardsFromManifest retains active-shards.prev when keepPrev=true and restores via restorePrevShardsIfMissing() on interrupted transition", () => {
    const root = mkdtempSync(join(tmpdir(), "oflo-shards-recovery-"));
    const blobsDir = join(root, "blobs");
    const stageBase = join(root, "stage");
    try {
      mkdirSync(blobsDir, { recursive: true });
      mkdirSync(stageBase, { recursive: true });

      const v1a = Buffer.from("GGUF-V1-SHARD-A-PAYLOAD-0001");
      const v1b = Buffer.from("GGUF-V1-SHARD-B-PAYLOAD-0002");
      const v2a = Buffer.from("GGUF-V2-SHARD-A-PAYLOAD-9991");
      const v2b = Buffer.from("GGUF-V2-SHARD-B-PAYLOAD-9992");
      writeFileSync(join(blobsDir, "sha256-v1a"), v1a);
      writeFileSync(join(blobsDir, "sha256-v1b"), v1b);
      writeFileSync(join(blobsDir, "sha256-v2a"), v2a);
      writeFileSync(join(blobsDir, "sha256-v2b"), v2b);

      // Stage generation 1 (no prev yet)
      const firstV1 = stageShardsFromManifest(
        blobsDir,
        [
          { digest: "sha256:v1a", size: v1a.length },
          { digest: "sha256:v1b", size: v1b.length },
        ],
        stageBase,
        { model: "model-v1", digest: "v1a", keepPrev: false }
      );
      assert.equal(basename(firstV1), "model-00001-of-00002.gguf");
      assert.equal(readFileSync(firstV1, "utf8"), v1a.toString("utf8"));
      assert.equal(existsSync(join(stageBase, "active-shards.prev")), false, "keepPrev=false removes active-shards.prev");

      // Stage generation 2 with keepPrev=true -> retains active-shards.prev holding generation 1
      const firstV2 = stageShardsFromManifest(
        blobsDir,
        [
          { digest: "sha256:v2a", size: v2a.length },
          { digest: "sha256:v2b", size: v2b.length },
        ],
        stageBase,
        { model: "model-v2", digest: "v2a", keepPrev: true }
      );
      assert.equal(readFileSync(firstV2, "utf8"), v2a.toString("utf8"));
      assert.equal(existsSync(join(stageBase, "active-shards.prev")), true, "keepPrev=true must retain active-shards.prev");
      assert.equal(
        readFileSync(join(stageBase, "active-shards.prev", "model-00001-of-00002.gguf"), "utf8"),
        v1a.toString("utf8"),
        "active-shards.prev must preserve prior generation shard 1"
      );
      assert.equal(
        readFileSync(join(stageBase, "active-shards.prev", "model-00002-of-00002.gguf"), "utf8"),
        v1b.toString("utf8"),
        "active-shards.prev must preserve prior generation shard 2"
      );

      // Mid-staging failure (missing 2nd shard) must NOT clobber live active-shards and must leave zero tmp dirs
      assert.throws(
        () =>
          stageShardsFromManifest(
            blobsDir,
            [
              { digest: "sha256:v1a", size: v1a.length },
              { digest: "sha256:missing", size: 64 },
            ],
            stageBase,
            { model: "broken-v3", digest: "bad" }
          ),
        /Missing GGUF shard blob/
      );
      assert.equal(
        readFileSync(join(stageBase, "active-shards", "model-00001-of-00002.gguf"), "utf8"),
        v2a.toString("utf8"),
        "Failed staging must leave live active-shards untouched"
      );
      assert.deepEqual(
        readdirSync(stageBase).filter((f) => f.startsWith("active-shards.tmp-")),
        [],
        "Zero leftover active-shards.tmp-* directories after failed staging"
      );

      // Simulate crash/interrupted transition: active-shards is missing while active-shards.prev exists
      rmSync(join(stageBase, "active-shards"), { recursive: true, force: true });
      assert.equal(existsSync(join(stageBase, "active-shards")), false);
      assert.equal(existsSync(join(stageBase, "active-shards.prev")), true);

      // Next entry into stageShardsFromManifest triggers restorePrevShardsIfMissing() BEFORE attempting new staging
      assert.throws(
        () =>
          stageShardsFromManifest(
            blobsDir,
            [{ digest: "sha256:nonexistent", size: 16 }],
            stageBase,
            { model: "probe-restore" }
          ),
        /Missing GGUF shard blob/
      );
      assert.equal(existsSync(join(stageBase, "active-shards")), true, "restorePrevShardsIfMissing() must restore active-shards from active-shards.prev");
      assert.equal(existsSync(join(stageBase, "active-shards.prev")), false, "active-shards.prev should be moved back to active-shards");
      assert.equal(
        readFileSync(join(stageBase, "active-shards", "model-00001-of-00002.gguf"), "utf8"),
        v1a.toString("utf8"),
        "Restored active-shards must contain prior generation shard 1"
      );
      assert.equal(
        readFileSync(join(stageBase, "active-shards", "model-00002-of-00002.gguf"), "utf8"),
        v1b.toString("utf8"),
        "Restored active-shards must contain prior generation shard 2"
      );
      assert.deepEqual(
        readdirSync(stageBase).filter((f) => f.startsWith("active-shards.tmp-")),
        [],
        "Zero leftover active-shards.tmp-* directories after rollback recovery"
      );
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it("stageShardsFromManifest falls back cleanly on cross-volume EXDEV + EPERM symlink failure and rejects non-fallback ENOSPC", () => {
    const root = mkdtempSync(join(tmpdir(), "oflo-exdev-test-"));
    const blobsDir = join(root, "blobs");
    const stageBase = join(root, "stage");
    try {
      mkdirSync(blobsDir, { recursive: true });
      mkdirSync(stageBase, { recursive: true });

      const shard1 = Buffer.from("GGUF-EXDEV-SHARD-1-BYTES");
      const shard2 = Buffer.from("GGUF-EXDEV-SHARD-2-BYTES");
      writeFileSync(join(blobsDir, "sha256-ex1"), shard1);
      writeFileSync(join(blobsDir, "sha256-ex2"), shard2);

      const engineUrl = pathToFileURL(resolve("local-aide/engine/switch-engine.mjs")).href;

      // Subprocess fault injection via Node ESM module.register:
      // Case A: linkSync -> EXDEV, symlinkSync -> EPERM => copyFileSync fallback succeeds
      // Case B: linkSync -> ENOSPC => throws immediately, cleans tmp, preserves previous active-shards
      const harness = `
import { register } from "node:module";
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

const fakeFsSource = \`
import * as realFs from "node:fs";
export * from "node:fs";
export { default } from "node:fs";
export function linkSync(src, dest) {
  globalThis.__faultStats.linkCalls++;
  const mode = globalThis.__faultMode;
  if (mode === "EXDEV_EPERM") {
    const err = new Error("EXDEV: cross-device link not permitted");
    err.code = "EXDEV";
    throw err;
  }
  if (mode === "ENOSPC") {
    const err = new Error("ENOSPC: no space left on device");
    err.code = "ENOSPC";
    throw err;
  }
  return realFs.linkSync(src, dest);
}
export function symlinkSync(target, path, type) {
  globalThis.__faultStats.symlinkCalls++;
  if (globalThis.__faultMode === "EXDEV_EPERM") {
    const err = new Error("EPERM: operation not permitted, symlink");
    err.code = "EPERM";
    throw err;
  }
  return realFs.symlinkSync(target, path, type);
}
\`;

const loaderSource = \`
export async function resolve(specifier, context, nextResolve) {
  if (specifier === "node:fs" && !context.parentURL?.startsWith("data:")) {
    return {
      url: "data:text/javascript," + encodeURIComponent(\${JSON.stringify(fakeFsSource)}),
      shortCircuit: true
    };
  }
  return nextResolve(specifier, context);
}
\`;

globalThis.__faultStats = { linkCalls: 0, symlinkCalls: 0 };
globalThis.__faultMode = "EXDEV_EPERM";
register("data:text/javascript," + encodeURIComponent(loaderSource));

const { stageShardsFromManifest, readJsonSafe } = await import(${JSON.stringify(engineUrl)});
const blobsDir = ${JSON.stringify(blobsDir)};
const stageBase = ${JSON.stringify(stageBase)};
const layers = [
  { digest: "sha256:ex1", size: ${shard1.length} },
  { digest: "sha256:ex2", size: ${shard2.length} },
];

const firstShard = stageShardsFromManifest(blobsDir, layers, stageBase, { model: "cross-vol-model", digest: "ex1" });
assert.equal(globalThis.__faultStats.linkCalls, 2, "Expected hardlink attempt for each shard");
assert.equal(globalThis.__faultStats.symlinkCalls, 2, "Expected symlink fallback attempt after EXDEV");
assert.equal(readFileSync(firstShard, "utf8"), ${JSON.stringify(shard1.toString("utf8"))}, "Copy fallback shard 1 content must match");
assert.equal(
  readFileSync(join(stageBase, "active-shards", "model-00002-of-00002.gguf"), "utf8"),
  ${JSON.stringify(shard2.toString("utf8"))},
  "Copy fallback shard 2 content must match"
);
const manifest = readJsonSafe(join(stageBase, "active-shards.manifest.json"));
assert.equal(manifest.shardCount, 2);
assert.equal(manifest.model, "cross-vol-model");
assert.deepEqual(readdirSync(stageBase).filter((f) => f.startsWith("active-shards.tmp-")), []);

// Non-fallback error (ENOSPC) must propagate, remove tmp dir, and preserve live active-shards
globalThis.__faultMode = "ENOSPC";
assert.throws(
  () => stageShardsFromManifest(blobsDir, layers, stageBase, { model: "should-fail", digest: "ex1" }),
  (err) => err && err.code === "ENOSPC"
);
assert.equal(existsSync(firstShard), true, "Live active-shards must remain intact after ENOSPC staging failure");
assert.deepEqual(readdirSync(stageBase).filter((f) => f.startsWith("active-shards.tmp-")), []);
console.log("EXDEV_AND_ENOSPC_OK");
`;

      const res = spawnSync(process.execPath, ["--input-type=module"], {
        input: harness,
        encoding: "utf8",
      });
      assert.equal(res.status, 0, `Cross-volume fallback harness failed:\nSTDOUT:\n${res.stdout}\nSTDERR:\n${res.stderr}`);
      assert.ok(res.stdout.includes("EXDEV_AND_ENOSPC_OK"), "Expected EXDEV_AND_ENOSPC_OK marker");
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});
