#!/usr/bin/env node
/**
 * verify-training-parity.mjs — Verify SHA-256 + UTF-8 no-BOM parity between local repo and ServerPC.
 * Usage: node scripts/verify-training-parity.mjs [--host serverpc] [--self-test]
 */
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = dirname(dirname(fileURLToPath(import.meta.url)));
const args = process.argv.slice(2);
const host = args.includes("--host") ? args[args.indexOf("--host") + 1] : "serverpc";
const remoteUser = args.includes("--user") ? args[args.indexOf("--user") + 1] : (process.env.LOCAL_AIDE_REMOTE_USER || "dev");
const FILES = [
  ...["adapter_state.py", "probe_grader.py", "status_writer.py", "eval_metrics.py", "export_adapter.py", "aa_intelligence_eval.py", "eval_and_promote.py", "train_lora.py", "continuous_trainer.py", "fit_control.py", "dataset_stream.py"]
    .map((f) => [join(ROOT, "training-staging", f), `A:\\qwen4-lora\\scripts\\${f}`]),
  ...["config.json", "run-training.ps1", "cleanup-storage.ps1"]
    .map((f) => [join(ROOT, "training-staging", f), `A:\\qwen4-lora\\${f}`]),
  ...["aa_intelligence_probes.jsonl", "aa_probe_fixtures.jsonl"]
    .map((f) => [join(ROOT, "training-staging", "benchmarks", f), `A:\\qwen4-lora\\benchmarks\\${f}`]),
  ...["switch-engine.mjs", "llama-router.mjs"]
    .map((f) => [join(ROOT, "engine", f), `C:\\Users\\${remoteUser}\\local-aide\\engine\\${f}`]),
];
function hashNormalized(buf) {
  const hasBom = buf.length >= 3 && buf[0] === 0xef && buf[1] === 0xbb && buf[2] === 0xbf;
  const text = (hasBom ? buf.subarray(3) : buf).toString("utf8").replace(/\r\n/g, "\n");
  return { hasBom, sha256: createHash("sha256").update(text, "utf8").digest("hex") };
}
if (args.includes("--self-test")) {
  const a = hashNormalized(Buffer.from("hello\r\nworld", "utf8"));
  const b = hashNormalized(Buffer.from("hello\nworld", "utf8"));
  const c = hashNormalized(Buffer.from([0xef, 0xbb, 0xbf, ...Buffer.from("hello\nworld")]));
  if (a.sha256 !== b.sha256 || !c.hasBom || c.sha256 !== b.sha256) throw new Error("Self-test hash check failed");
  console.log(JSON.stringify({ ok: true, selfTest: true, fileCount: FILES.length }));
  process.exit(0);
}
const psLines = FILES.map(([, r]) => r).map((r) => `'${r}'`).join(",");
const ps = `$paths = @(${psLines}); $out = foreach ($p in $paths) { if (-not (Test-Path -LiteralPath $p)) { [pscustomobject]@{path=$p;exists=$false;bom=$false;sha=''} } else { $b=[IO.File]::ReadAllBytes($p); $bom=($b.Length -ge 3 -and $b[0] -eq 239 -and $b[1] -eq 187 -and $b[2] -eq 191); $t=[Text.Encoding]::UTF8.GetString($(if($bom){$b[3..($b.Length-1)]}else{$b})) -replace "\`r\`n","\`n"; $h=[BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes($t))).Replace('-','').ToLower(); [pscustomobject]@{path=$p;exists=$true;bom=$bom;sha=$h} } }; $out | ConvertTo-Json -Compress`;
const encoded = Buffer.from(ps, "utf16le").toString("base64");
const raw = execFileSync("ssh", [host, "powershell", "-NoProfile", "-EncodedCommand", encoded], { encoding: "utf8", timeout: 30000 });
const remoteList = JSON.parse(raw.trim());
const rMap = new Map(remoteList.map((x) => [x.path, x]));
let missing = 0, drifted = 0, bomErrors = 0;
const details = [];
for (const [loc, rem] of FILES) {
  if (!existsSync(loc)) { missing++; details.push({ rem, status: "local_missing" }); continue; }
  const l = hashNormalized(readFileSync(loc));
  const r = rMap.get(rem);
  if (!r || !r.exists) { missing++; details.push({ rem, status: "remote_missing" }); continue; }
  if (r.bom) { bomErrors++; details.push({ rem, status: "remote_bom" }); }
  if (l.sha256 !== r.sha) { drifted++; details.push({ rem, status: "sha_mismatch", local: l.sha256.slice(0, 12), remote: String(r.sha).slice(0, 12) }); }
}
const ok = missing === 0 && drifted === 0 && bomErrors === 0;
console.log(JSON.stringify({ ok, missing, drifted, bomErrors, checked: FILES.length, details }, null, 2));
process.exit(ok ? 0 : 1);
