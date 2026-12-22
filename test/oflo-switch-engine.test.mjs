import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { existsSync, mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";
import { buildLlamaServerArgs, resolveModelBlobPath, waitForUrlOrProcessExit, isPidAlive } from "../local-aide/engine/switch-engine.mjs";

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
