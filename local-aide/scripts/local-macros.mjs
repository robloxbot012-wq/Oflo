/**
 * local-macros.mjs — 4 high-leverage compound local macro workflows (100% async, 0-LLM first).
 *
 * Exports:
 *   queryGraphifyIndex    – mtime-cached 0-LLM lookup on .auto_symbol_index.json + trimmed graph.json
 *   syntaxCheck           – async syntax checker (JS/MJS/CJS, Python, JSON, PowerShell AST)
 *   runLocalInvestigate   – graphify-aware code investigation
 *   runLocalApplyPatch    – batched multi-file apply with 0-LLM exact-patch fast path + LLM instruction fallback
 *   runLocalTestFixLoop   – async closed-loop test-and-fix runner
 *   runLocalCodeReview    – async git diff review with optional auto-fix
 */

import {
  closeSync,
  existsSync,
  mkdirSync,
  openSync,
  readFileSync,
  readdirSync,
  readSync,
  statSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import { join, resolve, relative, basename, extname, isAbsolute } from "node:path";
import { execFileAsync, runShellAsync } from "./async-exec.mjs";
import { runLocalAide } from "./local-aide-client.mjs";
import { applyTextPatches } from "./patch-utils.mjs";

// ── Shared helpers ──────────────────────────────────────────────────────────

const SKIP_DIRS = new Set([
  "node_modules", ".git", "dist", "build", "out", ".next", ".venv", "venv",
  "__pycache__", "target", "bin", "obj", ".idea", ".vscode", ".cursor",
  "coverage", ".cache", ".turbo", "graphify-out",
]);

const SOURCE_EXTS = new Set([
  ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx",
  ".py", ".rs", ".go", ".java", ".c", ".cpp", ".h", ".hpp",
  ".cs", ".rb", ".php", ".swift", ".kt", ".scala",
  ".sh", ".ps1", ".psm1", ".psd1", ".bat", ".cmd",
  ".json", ".yaml", ".yml", ".toml", ".xml", ".html", ".css", ".scss",
  ".md", ".txt", ".sql", ".graphql", ".proto",
]);

const SENSITIVE_WRITE_PATH_RX =
  /(?:^|[\\/])(?:\.ssh|\.gnupg|\.aws|\.git[\\/]hooks)(?:[\\/]|$)|^[a-z]:[\\/]windows(?:[\\/]|$)|^\/(?:etc|bin|sbin|usr|boot|sys|proc)(?:\/|$)/i;

const NOISY_NODE_TYPES = new Set(["document", "rationale", "concept"]);

// Module-level mtime caches so repeated investigate / graphify_query calls never re-parse multi-MB JSON
const _symbolIndexCache = new Map();
const _graphTrimCache = new Map();

function isSensitiveWritePath(targetPath) {
  const abs = resolve(String(targetPath || ""));
  return SENSITIVE_WRITE_PATH_RX.test(abs);
}

/**
 * Extract keywords from a query string (lowercase, deduplicated, length >= 3).
 */
function extractKeywords(query) {
  const words = String(query || "")
    .toLowerCase()
    .replace(/[^a-z0-9\s._-]/g, " ")
    .split(/\s+/)
    .filter((w) => w.length >= 3);
  return [...new Set(words)];
}

/**
 * Walk a directory tree, skipping SKIP_DIRS, yielding { fullPath, relPath }.
 */
function walkDir(dir, maxDepth = 10) {
  const results = [];
  const walk = (d, depth) => {
    if (depth > maxDepth || results.length >= 500) return;
    let entries;
    try {
      entries = readdirSync(d, { withFileTypes: true });
    } catch {
      return;
    }
    for (const ent of entries) {
      if (results.length >= 500) break;
      const full = join(d, ent.name);
      if (ent.isDirectory()) {
        if (!SKIP_DIRS.has(ent.name)) walk(full, depth + 1);
      } else if (ent.isFile()) {
        const ext = extname(ent.name).toLowerCase();
        if (SOURCE_EXTS.has(ext)) {
          results.push({ fullPath: full, relPath: relative(dir, full) });
        }
      }
    }
  };
  walk(resolve(dir), 0);
  return results;
}

/**
 * Quick keyword grep on a file — returns number of hits.
 */
function countKeywordHits(filePath, keywords) {
  try {
    const st = statSync(filePath);
    if (st.size > 512 * 1024) return 0;
    const content = readFileSync(filePath, "utf8").toLowerCase();
    let hits = 0;
    for (const kw of keywords) {
      let idx = 0;
      while ((idx = content.indexOf(kw, idx)) !== -1) {
        hits++;
        idx += kw.length;
        if (hits > 50) return hits;
      }
    }
    return hits;
  } catch {
    return 0;
  }
}

/**
 * Score a file by filename match + keyword grep hits.
 */
function scoreFile(fileInfo, keywords) {
  let score = 0;
  const nameLower = basename(fileInfo.relPath).toLowerCase();
  const relLower = fileInfo.relPath.toLowerCase();

  for (const kw of keywords) {
    if (nameLower.includes(kw)) score += 10;
    if (relLower.includes(kw)) score += 5;
  }

  score += countKeywordHits(fileInfo.fullPath, keywords);
  return score;
}

/**
 * Read a bounded slice of a file (maxBytes).
 */
function readBounded(filePath, maxBytes = 12000) {
  try {
    const st = statSync(filePath);
    if (st.size <= maxBytes) return readFileSync(filePath, "utf8");
    const fd = openSync(filePath, "r");
    try {
      const buf = Buffer.alloc(maxBytes);
      const bytesRead = readSync(fd, buf, 0, maxBytes, 0);
      return buf.toString("utf8", 0, bytesRead);
    } finally {
      closeSync(fd);
    }
  } catch {
    return "";
  }
}

/**
 * Detect line ending style of a file.
 */
function detectEol(filePath) {
  try {
    const content = readFileSync(filePath, "utf8");
    return content.includes("\r\n") ? "\r\n" : "\n";
  } catch {
    return "\n";
  }
}

/**
 * Async syntax check supporting JS/MJS/CJS, Python, JSON, and PowerShell AST.
 *
 * @param {string} filePath
 * @returns {Promise<{ok: boolean, output: string}>}
 */
export async function syntaxCheck(filePath) {
  const ext = extname(filePath).toLowerCase();

  if (ext === ".json") {
    try {
      const raw = readFileSync(filePath, "utf8").replace(/^\uFEFF/, "");
      JSON.parse(raw);
      return { ok: true, output: "" };
    } catch (err) {
      return { ok: false, output: `JSON syntax error: ${err?.message || err}` };
    }
  }

  if (ext === ".js" || ext === ".mjs" || ext === ".cjs") {
    const res = await execFileAsync(process.execPath, ["--check", filePath], { timeoutMs: 10000 });
    return { ok: res.code === 0, output: (res.stderr || res.stdout || "").trim() };
  }

  if (ext === ".py") {
    const pyBins = process.platform === "win32" ? ["python", "python3"] : ["python3", "python"];
    for (const bin of pyBins) {
      const res = await execFileAsync(bin, ["-m", "py_compile", filePath], { timeoutMs: 10000 });
      if (res.error && res.error.code === "ENOENT") continue;
      return { ok: res.code === 0, output: (res.stderr || res.stdout || "").trim() };
    }
    return { ok: true, output: "" };
  }

  if ((ext === ".ps1" || ext === ".psm1" || ext === ".psd1") && process.platform === "win32") {
    const escapedPath = String(filePath).replace(/'/g, "''");
    const psScript =
      `$t = $null; $e = $null; ` +
      `[void][System.Management.Automation.Language.Parser]::ParseFile('${escapedPath}', [ref]$t, [ref]$e); ` +
      `if ($e -and $e.Count -gt 0) { $e | ForEach-Object { $_.Message }; exit 1 }`;
    const encoded = Buffer.from(psScript, "utf16le").toString("base64");
    const res = await execFileAsync(
      "powershell.exe",
      ["-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
      { timeoutMs: 12000 }
    );
    return { ok: res.code === 0, output: (res.stderr || res.stdout || "").trim() };
  }

  return { ok: true, output: "" };
}

/**
 * Parse a JSON response from the LLM, handling markdown code fences.
 */
function parseJsonResponse(text) {
  let cleaned = String(text || "").trim();
  const fenceMatch = cleaned.match(/```(?:json)?\s*\n?([\s\S]*?)\n?\s*```/);
  if (fenceMatch) cleaned = fenceMatch[1].trim();
  const objMatch = cleaned.match(/\{[\s\S]*\}/);
  if (objMatch) cleaned = objMatch[0];
  try {
    return JSON.parse(cleaned);
  } catch {
    return null;
  }
}

// ── 0. Graphify mtime-cached 0-LLM index lookup ─────────────────────────────

function loadSymbolIndexCached(symbolIndexPath) {
  try {
    if (!existsSync(symbolIndexPath)) return null;
    const st = statSync(symbolIndexPath);
    const sig = `${st.mtimeMs}:${st.size}`;
    const prev = _symbolIndexCache.get(symbolIndexPath);
    if (prev && prev.sig === sig) return prev.entries;

    const raw = JSON.parse(readFileSync(symbolIndexPath, "utf8").replace(/^\uFEFF/, ""));
    const filesObj = raw?.files;
    if (!filesObj || typeof filesObj !== "object") return null;

    const entries = [];
    for (const [relFile, symbols] of Object.entries(filesObj)) {
      if (!symbols || typeof symbols !== "object") continue;
      for (const [nodeId, sym] of Object.entries(symbols)) {
        if (!sym || typeof sym !== "object") continue;
        const kind = String(sym.kind || "").toLowerCase();
        if (NOISY_NODE_TYPES.has(kind)) continue;
        const label = String(sym.label || nodeId);
        const outs = Array.isArray(sym.outs) ? sym.outs.slice(0, 12) : [];
        entries.push({
          id: nodeId,
          label,
          labelLower: label.toLowerCase(),
          file: relFile,
          fileLower: relFile.toLowerCase(),
          line: Number(sym.line || 0),
          kind,
          outs,
          outsLower: outs.join(" ").toLowerCase(),
        });
      }
    }
    if (_symbolIndexCache.size > 12) _symbolIndexCache.clear();
    _symbolIndexCache.set(symbolIndexPath, { sig, entries });
    return entries;
  } catch {
    return null;
  }
}

function loadTrimmedGraphCached(graphJsonPath) {
  try {
    if (!existsSync(graphJsonPath)) return null;
    const st = statSync(graphJsonPath);
    const sig = `${st.mtimeMs}:${st.size}`;
    const prev = _graphTrimCache.get(graphJsonPath);
    if (prev && prev.sig === sig) return prev.data;

    const graphData = JSON.parse(readFileSync(graphJsonPath, "utf8").replace(/^\uFEFF/, ""));
    const rawNodes = graphData.nodes || graphData.graph?.nodes || [];
    // Graphify uses NetworkX node-link format (`links`); also accept `edges` for legacy/test fixtures
    const rawLinks = graphData.links || graphData.edges || graphData.graph?.links || graphData.graph?.edges || [];

    const nodes = [];
    const nodeIdToFile = new Map();
    const nodeIdToLabel = new Map();

    for (const node of rawNodes) {
      if (!node || typeof node !== "object") continue;
      const fileType = String(node.file_type || node.type || "").toLowerCase();
      if (NOISY_NODE_TYPES.has(fileType)) continue;
      const id = String(node.id || node.name || "");
      const label = String(node.name || node.label || id);
      const file = String(node.source_file || node.file || node.filePath || node.path || "");
      const loc = String(node.source_location || "");
      if (id && file) nodeIdToFile.set(id, file);
      if (id && label) nodeIdToLabel.set(id, label);
      nodes.push({
        id,
        label,
        searchText: `${label} ${node.norm_label || ""} ${id}`.toLowerCase(),
        file,
        loc,
        kind: String(node.label && node.name ? node.label : fileType || "symbol"),
      });
    }

    const links = [];
    for (const link of rawLinks) {
      if (!link || typeof link !== "object") continue;
      const srcId = String(link.source ?? link.from ?? "");
      const tgtId = String(link.target ?? link.to ?? "");
      if (!srcId && !tgtId) continue;
      const srcFile = String(link.sourceFile || link.fromFile || nodeIdToFile.get(srcId) || "");
      const tgtFile = String(link.targetFile || link.toFile || nodeIdToFile.get(tgtId) || "");
      const srcLabel = nodeIdToLabel.get(srcId) || srcId;
      const tgtLabel = nodeIdToLabel.get(tgtId) || tgtId;
      links.push({
        source: srcLabel,
        target: tgtLabel,
        relation: String(link.relation || link.label || "relates"),
        srcFile,
        tgtFile,
        searchText: `${srcId} ${tgtId} ${srcLabel} ${tgtLabel}`.toLowerCase(),
      });
    }

    const data = { nodes, links };
    if (_graphTrimCache.size > 6) _graphTrimCache.clear();
    _graphTrimCache.set(graphJsonPath, { sig, data });
    return data;
  } catch {
    return null;
  }
}

/**
 * 0-LLM Graphify lookup prioritizing .auto_symbol_index.json first, then mtime-cached trimmed graph.json (nodes + links + source_file).
 */
export function queryGraphifyIndex(rootDir, query, { maxHints = 25 } = {}) {
  const absRoot = resolve(rootDir);
  const keywords = extractKeywords(query);
  const hints = [];
  const graphFiles = new Set();
  const seen = new Set();
  let usedGraphify = false;

  const pushHint = (h) => {
    const key = `${h.name}:${h.file}:${h.line || ""}`;
    if (seen.has(key)) return;
    seen.add(key);
    hints.push(h);
    if (h.file) graphFiles.add(resolve(absRoot, h.file));
  };

  if (keywords.length === 0) {
    return { usedGraphify: false, hints: [], graphFiles, graphHintsText: "" };
  }

  // 1. Query compact .auto_symbol_index.json FIRST (fast, small, line-anchored)
  const symbolIndexPath = join(absRoot, "graphify-out", ".auto_symbol_index.json");
  const symEntries = loadSymbolIndexCached(symbolIndexPath);
  if (symEntries && symEntries.length > 0) {
    for (const entry of symEntries) {
      let score = 0;
      let matchedKw = "";
      for (const kw of keywords) {
        if (entry.labelLower === kw || entry.labelLower === `${kw}()`) {
          score += 12;
          matchedKw = matchedKw || kw;
        } else if (entry.labelLower.includes(kw)) {
          score += 6;
          matchedKw = matchedKw || kw;
        } else if (entry.fileLower.includes(kw)) {
          score += 3;
          matchedKw = matchedKw || kw;
        } else if (entry.outsLower.includes(kw)) {
          score += 2;
          matchedKw = matchedKw || kw;
        }
      }
      if (score > 0) {
        pushHint({
          name: entry.label,
          file: entry.file,
          line: entry.line,
          label: entry.kind || "symbol",
          outs: entry.outs.slice(0, 5),
          matchedKeyword: matchedKw,
          score,
        });
      }
    }
    if (hints.length > 0) usedGraphify = true;
  }

  // 2. Supplement or fallback with mtime-cached trimmed graph.json (reading `links` + `source_file`)
  if (hints.length < maxHints) {
    const graphJsonPath = join(absRoot, "graphify-out", "graph.json");
    const trimmed = loadTrimmedGraphCached(graphJsonPath);
    if (trimmed) {
      for (const node of trimmed.nodes) {
        for (const kw of keywords) {
          if (node.searchText.includes(kw)) {
            pushHint({
              name: node.label,
              file: node.file,
              line: node.loc ? Number(String(node.loc).replace(/^L/i, "")) || 0 : 0,
              label: node.kind,
              matchedKeyword: kw,
              score: node.label.toLowerCase().includes(kw) ? 8 : 4,
            });
            break;
          }
        }
        if (hints.length >= maxHints * 3) break;
      }

      for (const link of trimmed.links) {
        for (const kw of keywords) {
          if (link.searchText.includes(kw)) {
            if (link.srcFile) {
              pushHint({
                name: `${link.source} -[${link.relation}]-> ${link.target}`,
                file: link.srcFile,
                line: 0,
                label: "link-source",
                matchedKeyword: kw,
                score: 5,
              });
            }
            if (link.tgtFile && link.tgtFile !== link.srcFile) {
              pushHint({
                name: `${link.source} -[${link.relation}]-> ${link.target}`,
                file: link.tgtFile,
                line: 0,
                label: "link-target",
                matchedKeyword: kw,
                score: 5,
              });
            }
            break;
          }
        }
        if (hints.length >= maxHints * 4) break;
      }

      if (hints.length > 0) usedGraphify = true;
    }
  }

  hints.sort((a, b) => (b.score || 0) - (a.score || 0));
  const topHints = hints.slice(0, maxHints);

  let graphHintsText = "";
  if (topHints.length > 0) {
    graphHintsText = "\n\n=== GRAPHIFY HINTS (zero-LLM) ===\n";
    for (const h of topHints) {
      const locStr = h.line ? `:L${h.line}` : "";
      const outsStr = Array.isArray(h.outs) && h.outs.length > 0 ? ` -> [${h.outs.join(", ")}]` : "";
      graphHintsText += `- ${h.name} (${h.label}) in ${h.file}${locStr}${outsStr} [matched: ${h.matchedKeyword}]\n`;
    }
  }

  // 3. Optional bounded GRAPH_REPORT.md excerpts
  const graphReportPath = join(absRoot, "graphify-out", "GRAPH_REPORT.md");
  if (existsSync(graphReportPath)) {
    try {
      const report = readBounded(graphReportPath, 64 * 1024);
      const relevantLines = [];
      for (const line of report.split(/\r?\n/)) {
        const lineLower = line.toLowerCase();
        for (const kw of keywords) {
          if (lineLower.includes(kw)) {
            relevantLines.push(line.trim());
            break;
          }
        }
        if (relevantLines.length >= 12) break;
      }
      if (relevantLines.length > 0) {
        usedGraphify = true;
        graphHintsText += `\n=== GRAPH REPORT EXCERPTS ===\n${relevantLines.join("\n")}\n`;
      }
    } catch {}
  }

  return { usedGraphify, hints: topHints, graphFiles, graphHintsText };
}

// ── 1. runLocalInvestigate ──────────────────────────────────────────────────

/**
 * Graphify-aware code investigation.
 */
export async function runLocalInvestigate({
  query,
  goal,
  prompt: promptArg,
  dir,
  maxFiles = 6,
  timeoutMs = 17000,
} = {}) {
  const effectiveQuery = String(query || goal || promptArg || "").trim();
  if (!effectiveQuery || !dir) {
    return {
      isError: true,
      text: "runLocalInvestigate: query (or goal/prompt) and dir are required",
      filesAnalyzed: [],
      usedGraphify: false,
      graphBoosts: 0,
    };
  }

  const rootDir = resolve(dir);
  const keywords = extractKeywords(effectiveQuery);

  // Phase 1: 0-LLM graphify lookup (.auto_symbol_index.json first + mtime-cached trimmed graph.json)
  const { usedGraphify, graphFiles, graphHintsText } = queryGraphifyIndex(rootDir, effectiveQuery, { maxHints: 20 });

  // Phase 2: Walk directory and score files
  const allFiles = walkDir(rootDir);
  const scored = allFiles
    .map((f) => ({ ...f, score: scoreFile(f, keywords) }))
    .filter((f) => f.score > 0)
    .sort((a, b) => b.score - a.score);

  let graphBoosts = 0;
  for (const sf of scored) {
    if (graphFiles.has(sf.fullPath)) {
      sf.score += 20;
      graphBoosts++;
    }
  }

  for (const gf of graphFiles) {
    if (existsSync(gf) && !scored.find((s) => s.fullPath === gf)) {
      const rel = relative(rootDir, gf);
      scored.push({ fullPath: gf, relPath: rel, score: 25 });
      graphBoosts++;
    }
  }

  scored.sort((a, b) => b.score - a.score);
  const selectedFiles = scored.slice(0, maxFiles).map((f) => f.fullPath);

  if (selectedFiles.length === 0) {
    return {
      isError: false,
      text: `No files matching query keywords found in ${rootDir}.${graphHintsText ? "\n\nGraph hints:\n" + graphHintsText : ""}`,
      filesAnalyzed: [],
      usedGraphify,
      graphBoosts,
    };
  }

  // Phase 3: Call runLocalAide with selected files
  const prompt = "Question: " + effectiveQuery + graphHintsText;

  const result = await runLocalAide({
    files: selectedFiles,
    modeOverride: "investigate",
    timeoutMs,
    noAutoCompact: true,
    systemPrompt:
      "Answer with a tight <=1.5KB root-cause dossier citing exact file:line anchors and symbol names.",
    prompt,
  });

  return {
    ...result,
    filesAnalyzed: selectedFiles,
    usedGraphify,
    graphBoosts,
  };
}

// ── 2. runLocalApplyPatch ───────────────────────────────────────────────────

/**
 * Batched multi-file apply supporting BOTH:
 *   - 0-LLM exact-patch mode: { path, target, replacement } (zero network/LLM calls)
 *   - LLM instruction mode:   { path, instruction, startLine?, endLine?, contextFiles? }
 */
export async function runLocalApplyPatch({
  edits = [],
  syntaxCheck: enableSyntaxCheck = true,
  timeoutMs = 45000,
} = {}) {
  if (!Array.isArray(edits) || edits.length === 0) {
    return { isError: true, text: "runLocalApplyPatch: edits array is required and must not be empty" };
  }

  if (edits.length > 8) {
    return { isError: true, text: "runLocalApplyPatch: max 8 files per batch" };
  }

  const results = [];
  let anyError = false;
  let zeroLlmCount = 0;

  for (const edit of edits) {
    const filePath = String(edit?.path ?? edit?.filePath ?? edit?.file ?? "").trim();
    const rawTarget = edit?.target ?? edit?.oldText ?? edit?.oldString ?? edit?.old_string ?? edit?.old ?? edit?.search;
    const rawReplacement = edit?.replacement ?? edit?.newText ?? edit?.newString ?? edit?.new_string ?? edit?.new ?? edit?.replace ?? edit?.content;
    const instruction = String(edit?.instruction ?? edit?.prompt ?? "").trim();
    const isFullNewText = rawTarget === undefined && typeof rawReplacement === "string" && !instruction;
    const isExactMode = (typeof rawTarget === "string" && typeof rawReplacement === "string") || isFullNewText;
    const effectiveTarget = isFullNewText ? "" : rawTarget;

    if (!filePath || (!isExactMode && !instruction)) {
      results.push({ path: filePath || "(unknown)", status: "error", detail: "missing path or target/replacement or instruction" });
      anyError = true;
      continue;
    }

    if (isSensitiveWritePath(filePath)) {
      results.push({ path: filePath, status: "error", detail: "refused sensitive system/credential path" });
      anyError = true;
      continue;
    }

    const absPath = resolve(filePath);
    let originalContent = "";
    let eol = "\n";
    let fileExists = false;

    if (existsSync(absPath)) {
      fileExists = true;
      eol = detectEol(absPath);
      originalContent = readFileSync(absPath, "utf8");
    }

    let patchList = null;
    let patchSummary = "";

    if (isExactMode) {
      // 0-LLM exact-patch path!
      patchList = [{ target: effectiveTarget, replacement: rawReplacement }];
      patchSummary = isFullNewText ? "exact 0-LLM full-file write" : "exact 0-LLM patch";
      zeroLlmCount++;
    } else {
      const { startLine, endLine, contextFiles = [] } = edit;
      let contextBlock = "";
      for (const cf of contextFiles) {
        const cfAbs = resolve(cf);
        if (existsSync(cfAbs)) {
          const cfContent = readBounded(cfAbs, 4000);
          contextBlock += `\n=== CONTEXT FILE: ${cf} ===\n${cfContent}\n`;
        }
      }

      const lineRange = startLine && endLine
        ? `lines ${startLine}-${endLine}`
        : startLine
          ? `from line ${startLine}`
          : endLine
            ? `up to line ${endLine}`
            : "the full file";

      const originalSlice = fileExists
        ? (startLine || endLine
            ? originalContent.split(/\r?\n/).slice((startLine || 1) - 1, endLine || undefined).join("\n")
            : originalContent)
        : "(file does not exist yet)";

      const systemPrompt = `You are a precise code editor. Output ONLY valid JSON with this exact shape:
{"summary":"brief description of changes","edits":[{"target":"exact verbatim text to find in the file","replacement":"new text to replace it with"}]}
Rules:
- "target" must be an exact substring of the original file content (including whitespace/indentation)
- Each edit replaces exactly one occurrence of "target" with "replacement"
- If the file doesn't exist, use target="" and replacement=full file content
- Keep changes minimal and focused on the instruction
- Output ONLY the JSON object, no markdown fences, no explanation`;

      const userPrompt = `File: ${filePath} (${lineRange})
Instruction: ${instruction}
${contextBlock}
=== ORIGINAL CONTENT ===
${originalSlice.slice(0, 30000)}
=== END ORIGINAL ===

Apply the instruction. Output strict JSON.`;

      const llmResult = await runLocalAide({
        modeOverride: "edit",
        allowLongTimeout: true,
        timeoutMs,
        noAutoCompact: true,
        systemPrompt,
        prompt: userPrompt,
      });

      if (llmResult.isError) {
        results.push({ path: filePath, status: "error", detail: llmResult.text });
        anyError = true;
        continue;
      }

      const parsed = parseJsonResponse(llmResult.text);
      if (!parsed || !Array.isArray(parsed.edits)) {
        results.push({ path: filePath, status: "error", detail: "LLM returned invalid JSON or missing edits array" });
        anyError = true;
        continue;
      }
      patchList = parsed.edits;
      patchSummary = parsed.summary || "applied";
    }

    let finalContent = originalContent;
    let validationErrors = [];
    const fullReplaceIdx = patchList.findIndex((e) => e && typeof e.target === "string" && e.target === "");
    if (fullReplaceIdx >= 0) {
      const repl = patchList[fullReplaceIdx].replacement;
      if (typeof repl !== "string") {
        validationErrors.push(`edit[${fullReplaceIdx}]: replacement must be string`);
      } else {
        const rest = patchList.slice(fullReplaceIdx + 1);
        finalContent = eol === "\r\n"
          ? repl.replace(/\r\n/g, "\n").replace(/\n/g, "\r\n")
          : repl.replace(/\r\n/g, "\n");
        if (rest.length > 0) {
          const applied = applyTextPatches(finalContent, rest);
          if (!applied.ok) validationErrors = applied.errors;
          else finalContent = applied.content;
        }
      }
    } else {
      const applied = applyTextPatches(originalContent, patchList, { requireUnique: edit.requireUnique !== false });
      if (!applied.ok) validationErrors = applied.errors;
      else finalContent = applied.content;
    }

    if (validationErrors.length > 0) {
      results.push({
        path: filePath,
        status: "error",
        detail: `Target validation failed: ${validationErrors.join("; ")}`,
      });
      anyError = true;
      continue;
    }

    try {
      const dir = join(absPath, "..");
      if (!existsSync(dir)) mkdirSync(dir, { recursive: true });

      writeFileSync(absPath, finalContent, "utf8");

      const origLines = fileExists ? originalContent.split(/\r?\n/).length : 0;
      const newLines = finalContent.split(/\r?\n/).length;
      const added = Math.max(0, newLines - origLines);
      const removed = Math.max(0, origLines - newLines);

      let syntaxOk = true;
      let syntaxOutput = "";
      if (enableSyntaxCheck) {
        const check = await syntaxCheck(absPath);
        syntaxOk = check.ok;
        syntaxOutput = check.output;
      }

      if (!syntaxOk) {
        try {
          if (fileExists) writeFileSync(absPath, originalContent, "utf8");
          else unlinkSync(absPath);
        } catch {}
        results.push({
          path: filePath,
          status: "syntax-error",
          detail: `Syntax check failed (rolled back): ${syntaxOutput}`,
          added: 0,
          removed: 0,
        });
        anyError = true;
      } else {
        results.push({
          path: filePath,
          status: "patched",
          detail: patchSummary,
          added,
          removed,
        });
      }
    } catch (err) {
      results.push({
        path: filePath,
        status: "error",
        detail: `Write failed: ${err.message}`,
      });
      anyError = true;
    }
  }

  const patchedFiles = results.filter((r) => r.status === "patched");
  const errorFiles = results.filter((r) => r.status !== "patched");
  const tierTag = zeroLlmCount === edits.length && edits.length > 0 ? " (0-LLM)" : "";

  let summary = `PATCHED ${patchedFiles.length} file(s)${tierTag}: `;
  summary += patchedFiles.map((r) => `${basename(r.path)} +${r.added}/-${r.removed}`).join(", ");
  if (errorFiles.length > 0) {
    summary += ` | ERRORS: ${errorFiles.map((r) => `${basename(r.path)}: ${r.detail.slice(0, 80)}`).join("; ")}`;
  }

  if (Buffer.byteLength(summary, "utf8") > 600) {
    summary = summary.slice(0, 580) + "...";
  }

  return {
    isError: anyError,
    text: summary,
    tier: zeroLlmCount === edits.length ? "zero-llm" : "local-llm",
  };
}

// ── 3. runLocalTestFixLoop ──────────────────────────────────────────────────

/**
 * Async closed-loop local test-and-fix runner.
 */
export async function runLocalTestFixLoop({
  command,
  cwd,
  files = [],
  maxIters = 4,
  timeoutMs = 55000,
} = {}) {
  if (!command || !cwd) {
    return { isError: true, text: "runLocalTestFixLoop: command and cwd are required" };
  }

  const workDir = resolve(cwd);
  const normKey = (p) => (process.platform === "win32" ? resolve(workDir, p).toLowerCase() : resolve(workDir, p));
  const allowedFiles = new Set(files.map((f) => normKey(f)));

  const runCmd = async (cmd, dir) => {
    const res = await runShellAsync(cmd, { cwd: dir, timeoutMs: 45000, maxBytes: 2 * 1024 * 1024 });
    return { code: res.code, out: res.combined.trim() };
  };

  let { code, out } = await runCmd(command, workDir);

  if (code === 0) {
    return {
      isError: false,
      text: `PASS on iter 1 (0 edits needed). Command: ${command}`,
    };
  }

  let iterations = 0;
  const changedFiles = new Set();
  let lastError = out;

  while (iterations < maxIters && code !== 0) {
    iterations++;

    const fileBlocks = [];
    for (const f of files) {
      const absF = resolve(workDir, f);
      if (existsSync(absF)) {
        const content = readBounded(absF, 8000);
        fileBlocks.push(`=== FILE: ${f} ===\n${content}`);
      }
    }

    const errorTail = lastError.length > 6000
      ? "...(truncated)\n" + lastError.slice(-6000)
      : lastError;

    const systemPrompt = `You are a test-fix assistant. Output ONLY valid JSON:
{"summary":"brief description of the fix","fileEdits":[{"path":"relative/file/path","target":"exact verbatim text to find","replacement":"new text"}]}
Rules:
- "target" must be an exact substring of the file content
- Only edit files listed in the provided file list
- Keep changes minimal to fix the test failure
- Output ONLY the JSON object, no markdown fences`;

    const userPrompt = `Test command: ${command}
Exit code: ${code}
Error output (last 6KB):
${errorTail}

${fileBlocks.join("\n\n")}

Analyze the test failure and provide the minimal fix. Output strict JSON.`;

    const llmResult = await runLocalAide({
      modeOverride: "test-fix",
      timeoutMs,
      noAutoCompact: true,
      systemPrompt,
      prompt: userPrompt,
    });

    if (llmResult.isError) {
      return {
        isError: true,
        text: `FAIL after ${iterations} iteration(s): LLM error: ${llmResult.text}`,
      };
    }

    const parsed = parseJsonResponse(llmResult.text);
    if (!parsed || !Array.isArray(parsed.fileEdits)) {
      return {
        isError: true,
        text: `FAIL after ${iterations} iteration(s): LLM returned invalid JSON`,
      };
    }

    let editsApplied = 0;
    for (const fileEdit of parsed.fileEdits) {
      const { path: editPath, target, replacement } = fileEdit;
      if (!editPath || typeof target !== "string" || typeof replacement !== "string") continue;

      const absEditPath = resolve(workDir, editPath);
      const relToWork = relative(workDir, absEditPath);
      const insideWorkDir = Boolean(relToWork) && !relToWork.startsWith("..") && !isAbsolute(relToWork);

      const isAllowed = allowedFiles.size > 0
        ? allowedFiles.has(normKey(editPath))
        : insideWorkDir;

      if (!isAllowed) continue;
      if (!existsSync(absEditPath)) continue;

      const content = readFileSync(absEditPath, "utf8");
      const applied = applyTextPatches(content, [{ target, replacement }]);
      if (!applied.ok) continue;

      writeFileSync(absEditPath, applied.content, "utf8");
      const syn = await syntaxCheck(absEditPath);
      if (!syn.ok) {
        writeFileSync(absEditPath, content, "utf8");
        continue;
      }
      changedFiles.add(editPath);
      editsApplied++;
    }

    if (editsApplied === 0) {
      return {
        isError: true,
        text: `FAIL after ${iterations} iteration(s): no valid edits could be applied. Last error:\n${errorTail.slice(0, 500)}`,
      };
    }

    const rerun = await runCmd(command, workDir);
    code = rerun.code;
    lastError = rerun.out;
  }

  if (code === 0) {
    const filesList = [...changedFiles].join(", ");
    return {
      isError: false,
      text: `PASS after ${iterations} iteration(s). Files changed: ${filesList}. Command: ${command}`,
    };
  }

  const filesList = [...changedFiles].join(", ");
  return {
    isError: true,
    text: `FAIL after ${iterations} iteration(s) (max ${maxIters}). Files changed: ${filesList || "(none)"}. Last error:\n${lastError.slice(0, 800)}`,
  };
}

// ── 4. runLocalCodeReview ───────────────────────────────────────────────────

/**
 * Async git diff review with optional auto-fix.
 */
export async function runLocalCodeReview({
  repoDir,
  staged = false,
  autoFix = false,
  focus = "",
  timeoutMs = 17500,
} = {}) {
  if (!repoDir) {
    return { isError: true, text: "runLocalCodeReview: repoDir is required" };
  }

  const workDir = resolve(repoDir);
  if (!existsSync(workDir)) {
    return { isError: true, text: `runLocalCodeReview: directory does not exist: ${workDir}` };
  }

  const gitArgs = ["-C", workDir, "diff"];
  if (staged) gitArgs.push("--staged");

  let diffOutput = "";
  const gitRes = await execFileAsync("git", gitArgs, { timeoutMs: 20000, maxBytes: 4 * 1024 * 1024 });
  if (gitRes.error || (gitRes.code !== 0 && gitRes.code !== 1)) {
    const errMsg = gitRes.stderr || gitRes.error?.message || "git failed";
    return { isError: true, text: `runLocalCodeReview: git diff failed: ${errMsg}` };
  }
  diffOutput = (gitRes.stdout || "").trim();

  if (!diffOutput) {
    return {
      isError: false,
      text: `No ${staged ? "staged " : ""}changes to review in ${workDir}.`,
    };
  }

  const changedFiles = new Set();
  for (const line of diffOutput.split(/\r?\n/)) {
    const match = line.match(/^diff --git a\/(.+?) b\/(.+)$/);
    if (match) changedFiles.add(match[2]);
    const plusMatch = line.match(/^\+\+\+ b\/(.+)$/);
    if (plusMatch) changedFiles.add(plusMatch[1]);
  }

  let truncatedDiff = diffOutput;
  if (truncatedDiff.length > 20000) {
    truncatedDiff = truncatedDiff.slice(0, 20000) + "\n...(truncated)";
  }

  const focusNote = focus ? `\nFocus area: ${focus}` : "";
  const systemPrompt = `You are a senior code reviewer. Analyze the git diff for:
- Real bugs and logic errors
- Security vulnerabilities
- Regression risks
- Edge cases and error handling gaps
- Performance issues

Output findings as a concise list (<=1200 bytes total). For each finding, cite the exact file:line and describe the issue. If no issues found, say "No significant issues found."
${autoFix ? "After the review, if there are mechanical fixes (typos, missing null checks, etc.), output a JSON block at the end with: {\"fixes\":[{\"path\":\"...\",\"target\":\"...\",\"replacement\":\"...\"}]}" : ""}`;

  const userPrompt = `Review this ${staged ? "staged " : ""}git diff:${focusNote}

=== GIT DIFF ===
${truncatedDiff}
=== END DIFF ===

Changed files: ${[...changedFiles].join(", ") || "(unknown)"}`;

  const reviewResult = await runLocalAide({
    modeOverride: "review",
    timeoutMs,
    noAutoCompact: true,
    systemPrompt,
    prompt: userPrompt,
  });

  if (reviewResult.isError) {
    return reviewResult;
  }

  let finalText = reviewResult.text;

  if (autoFix) {
    const extractFixesJson = (text) => {
      const marker = text.indexOf('"fixes"');
      if (marker < 0) return null;
      const start = text.lastIndexOf("{", marker);
      if (start < 0) return null;
      let depth = 0;
      let inStr = false;
      let esc = false;
      for (let i = start; i < text.length; i++) {
        const ch = text[i];
        if (inStr) {
          if (esc) { esc = false; continue; }
          if (ch === "\\") { esc = true; continue; }
          if (ch === '"') inStr = false;
          continue;
        }
        if (ch === '"') { inStr = true; continue; }
        if (ch === "{") depth++;
        else if (ch === "}") {
          depth--;
          if (depth === 0) return text.slice(start, i + 1);
        }
      }
      return null;
    };
    const jsonBlock = extractFixesJson(finalText);
    if (jsonBlock) {
      try {
        const fixData = JSON.parse(jsonBlock);
        if (Array.isArray(fixData.fixes) && fixData.fixes.length > 0) {
          const rootAbs = resolve(workDir);
          const safeFixes = fixData.fixes.filter((f) => {
            if (!f || typeof f.path !== "string" || !f.path.trim()) return false;
            const rel = relative(rootAbs, resolve(rootAbs, f.path));
            return Boolean(rel) && !rel.startsWith("..") && !isAbsolute(rel);
          });
          if (safeFixes.length === 0) {
            finalText += "\n\n=== AUTO-FIX SKIPPED: no fixes with in-repo paths ===";
          } else {
            const directApplied = [];
            const fallbackEdits = [];
            for (const f of safeFixes) {
              const absTarget = resolve(rootAbs, f.path);
              if (
                existsSync(absTarget) &&
                typeof f.target === "string" &&
                f.target.length > 0 &&
                typeof f.replacement === "string"
              ) {
                const orig = readFileSync(absTarget, "utf8");
                const patched = applyTextPatches(orig, [{ target: f.target, replacement: f.replacement }]);
                if (patched.ok) {
                  writeFileSync(absTarget, patched.content, "utf8");
                  const syn = await syntaxCheck(absTarget);
                  if (!syn.ok) {
                    writeFileSync(absTarget, orig, "utf8");
                    directApplied.push(`${f.path}: syntax-error (rolled back)`);
                  } else {
                    directApplied.push(`${f.path}: patched`);
                  }
                  continue;
                }
              }
              fallbackEdits.push({
                path: absTarget,
                instruction: `Apply mechanical fix replacing ${JSON.stringify(String(f.target ?? "").slice(0, 120))} with ${JSON.stringify(String(f.replacement ?? "").slice(0, 120))}`,
              });
            }
            if (fallbackEdits.length > 0) {
              const patchResult = await runLocalApplyPatch({
                edits: fallbackEdits,
                syntaxCheck: true,
                timeoutMs,
              });
              directApplied.push(patchResult.text);
            }
            finalText += `\n\n=== AUTO-FIX RESULTS ===\n${directApplied.join("\n")}`;
          }
        }
      } catch {
        finalText += "\n\n=== AUTO-FIX SKIPPED: fixes JSON was malformed ===";
      }
    }
  }

  return {
    isError: false,
    text: finalText,
  };
}
