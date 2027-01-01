/**
 * Pure LF-normalized exact-patch engine with single-pass EOL restoration.
 * Eliminates CRLF offset skew and double \r\r\n corruption.
 */

export function detectEol(text) {
  return String(text || "").includes("\r\n") ? "\r\n" : "\n";
}

export function normalizeLf(text) {
  return String(text || "").replace(/\r\n/g, "\n").replace(/\r/g, "\n");
}

export function restoreEol(lfText, eol) {
  const normalized = normalizeLf(lfText);
  return eol === "\r\n" ? normalized.replace(/\n/g, "\r\n") : normalized;
}

/**
 * Apply an ordered list of `{ target, replacement }` edits to `originalContent`.
 *
 * Options:
 * - `requireUnique` (default false): fail if `target` appears more than once.
 * - `replaceAll` (default false): replace every occurrence of `target` (mutually exclusive with `requireUnique`).
 *
 * Returns `{ ok, content, eol, applied, errors }`.
 */
export function applyTextPatches(originalContent, edits, options = {}) {
  const raw = String(originalContent ?? "");
  const eol = detectEol(raw);
  const requireUnique = Boolean(options.requireUnique);
  const replaceAll = Boolean(options.replaceAll) && !requireUnique;

  if (!Array.isArray(edits) || edits.length === 0) {
    return { ok: false, content: raw, eol, applied: 0, errors: ["No edits provided"] };
  }

  let working = normalizeLf(raw);
  const errors = [];
  let applied = 0;

  for (let i = 0; i < edits.length; i++) {
    const edit = edits[i];
    const targetRaw = edit?.target ?? edit?.Target;
    const replacementRaw = edit?.replacement ?? edit?.Replacement ?? "";

    if (typeof targetRaw !== "string" || targetRaw.length === 0) {
      errors.push(`edit[${i}]: missing or empty target`);
      continue;
    }

    const target = normalizeLf(targetRaw);
    const replacement = normalizeLf(String(replacementRaw));

    const firstIdx = working.indexOf(target);
    if (firstIdx === -1) {
      errors.push(`edit[${i}]: target not found in file: "${target.slice(0, 80)}"`);
      continue;
    }

    if (requireUnique) {
      const secondIdx = working.indexOf(target, firstIdx + target.length);
      if (secondIdx !== -1) {
        errors.push(`edit[${i}]: target matched multiple times (provide more surrounding context): "${target.slice(0, 80)}"`);
        continue;
      }
    }

    if (replaceAll) {
      working = working.split(target).join(replacement);
    } else {
      working = working.slice(0, firstIdx) + replacement + working.slice(firstIdx + target.length);
    }
    applied++;
  }

  if (errors.length > 0) {
    return { ok: false, content: raw, eol, applied: 0, errors };
  }

  return {
    ok: true,
    content: restoreEol(working, eol),
    eol,
    applied,
    errors: [],
  };
}
