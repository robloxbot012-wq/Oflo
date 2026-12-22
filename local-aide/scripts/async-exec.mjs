/**
 * async-exec.mjs — Non-blocking subprocess execution with byte caps and Windows tree-kill on timeout.
 *
 * Replaces all spawnSync / execFileSync calls on the MCP request path so concurrent JSON-RPC
 * requests (e.g. local_agent(start) while run_triage is running) never freeze the event loop.
 */

import { spawn } from "node:child_process";

const DEFAULT_MAX_BYTES = 4 * 1024 * 1024;

function killProcessTree(child) {
  if (!child || child.killed || !child.pid) return;
  if (process.platform === "win32") {
    try {
      const killer = spawn("taskkill", ["/F", "/T", "/PID", String(child.pid)], {
        stdio: "ignore",
        windowsHide: true,
        detached: false,
      });
      killer.on("error", () => {
        try { child.kill("SIGKILL"); } catch {}
      });
    } catch {
      try { child.kill("SIGKILL"); } catch {}
    }
  } else {
    try { child.kill("SIGTERM"); } catch {}
    const t = setTimeout(() => {
      try { child.kill("SIGKILL"); } catch {}
    }, 500);
    if (typeof t.unref === "function") t.unref();
  }
}

/**
 * Spawn an executable asynchronously without blocking the Node event loop.
 *
 * @param {string} exe
 * @param {string[]} [args]
 * @param {object} [opts]
 * @returns {Promise<{ok: boolean, code: number, stdout: string, stderr: string, combined: string, timedOut: boolean, truncated: boolean, error: Error|null}>}
 */
export function spawnAsync(
  exe,
  args = [],
  {
    cwd = process.cwd(),
    env = process.env,
    timeoutMs = 60000,
    maxBytes = DEFAULT_MAX_BYTES,
    input = null,
    shell = false,
  } = {}
) {
  return new Promise((resolvePromise) => {
    let settled = false;
    let timedOut = false;
    let truncated = false;
    let timer = null;

    const stdoutChunks = [];
    const stderrChunks = [];
    let stdoutBytes = 0;
    let stderrBytes = 0;
    const cap = Math.max(1024, Number(maxBytes) || DEFAULT_MAX_BYTES);

    let child;
    try {
      child = spawn(exe, args, {
        cwd,
        env,
        shell,
        windowsHide: true,
        stdio: [input !== null ? "pipe" : "ignore", "pipe", "pipe"],
      });
    } catch (err) {
      return resolvePromise({
        ok: false,
        code: 127,
        stdout: "",
        stderr: err?.message || String(err),
        combined: err?.message || String(err),
        timedOut: false,
        truncated: false,
        error: err,
      });
    }

    const finish = (code, error = null) => {
      if (settled) return;
      settled = true;
      if (timer) clearTimeout(timer);
      const stdout = Buffer.concat(stdoutChunks).toString("utf8");
      const stderr = Buffer.concat(stderrChunks).toString("utf8");
      const combined = `${stdout}${stderr ? (stdout ? "\n" : "") + stderr : ""}`;
      resolvePromise({
        ok: !error && !timedOut && code === 0,
        code,
        stdout,
        stderr,
        combined,
        timedOut,
        truncated,
        error,
      });
    };

    const appendChunk = (chunks, currentBytes, buf) => {
      if (currentBytes >= cap) {
        truncated = true;
        return currentBytes;
      }
      const remaining = cap - currentBytes;
      if (buf.length <= remaining) {
        chunks.push(buf);
        return currentBytes + buf.length;
      }
      chunks.push(buf.subarray(0, remaining));
      truncated = true;
      return cap;
    };

    if (child.stdout) {
      child.stdout.on("data", (buf) => {
        stdoutBytes = appendChunk(stdoutChunks, stdoutBytes, Buffer.isBuffer(buf) ? buf : Buffer.from(buf));
      });
    }
    if (child.stderr) {
      child.stderr.on("data", (buf) => {
        stderrBytes = appendChunk(stderrChunks, stderrBytes, Buffer.isBuffer(buf) ? buf : Buffer.from(buf));
      });
    }

    if (Number.isFinite(Number(timeoutMs)) && Number(timeoutMs) > 0) {
      timer = setTimeout(() => {
        timedOut = true;
        killProcessTree(child);
        // Ensure promise resolves even if child ignores kill
        const grace = setTimeout(() => {
          finish(124, new Error(`Command timed out after ${timeoutMs}ms`));
        }, 1200);
        if (typeof grace.unref === "function") grace.unref();
      }, Number(timeoutMs));
      if (typeof timer.unref === "function") timer.unref();
    }

    child.on("error", (err) => {
      finish(127, err);
    });

    child.on("close", (code, signal) => {
      const exitCode = typeof code === "number" ? code : timedOut ? 124 : signal ? 1 : 0;
      finish(exitCode, timedOut ? new Error(`Command timed out after ${timeoutMs}ms`) : null);
    });

    if (input !== null && child.stdin) {
      child.stdin.on("error", () => {});
      child.stdin.end(input);
    }
  });
}

/**
 * Convenience alias matching execFileSync semantics asynchronously.
 */
export async function execFileAsync(exe, args = [], opts = {}) {
  const res = await spawnAsync(exe, args, { ...opts, shell: false });
  if (opts?.throwOnError && !res.ok) {
    const err = res.error || new Error(res.stderr || res.stdout || `Command failed (exit ${res.code})`);
    err.code = res.code;
    err.stdout = res.stdout;
    err.stderr = res.stderr;
    throw err;
  }
  return res;
}

/**
 * Run a shell command asynchronously using PowerShell on Windows or /bin/sh on POSIX.
 */
export function runShellAsync(command, opts = {}) {
  const isWin = process.platform === "win32";
  const shell = isWin ? "powershell.exe" : "/bin/sh";
  const shellArgs = isWin ? ["-NoProfile", "-NonInteractive", "-Command", String(command || "")] : ["-c", String(command || "")];
  return spawnAsync(shell, shellArgs, { ...opts, shell: false });
}
