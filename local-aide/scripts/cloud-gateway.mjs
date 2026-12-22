import crypto from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import http from "node:http";
import { join } from "node:path";
import { STATE_DIR } from "./runtime-config.mjs";
import { getLocalAiDisabledReason } from "./training-guard.mjs";

const LISTEN_HOST = process.env.LOCAL_AIDE_GATEWAY_HOST || "127.0.0.1";
const LISTEN_PORT = Number(process.env.LOCAL_AIDE_GATEWAY_PORT || 11437);
const OLLAMA_HOST = process.env.LOCAL_AIDE_OLLAMA_HOST || "127.0.0.1";
const OLLAMA_PORT = Number(process.env.LOCAL_AIDE_OLLAMA_PORT || 11434);
const MONITOR_HOST = process.env.LOCAL_AIDE_MONITOR_HOST || "127.0.0.1";
const MONITOR_PORT = Number(process.env.LOCAL_AIDE_MONITOR_PORT || 11435);
const TOKEN_FILE = join(STATE_DIR, "gateway-token.txt");
const MAX_OLLAMA_BODY_BYTES = 16 * 1024 * 1024;
const MAX_MONITOR_BODY_BYTES = 2 * 1024 * 1024;

function loadOrCreateToken() {
  const fromEnv = String(process.env.LOCAL_AIDE_GATEWAY_TOKEN || "").trim();
  if (fromEnv) return fromEnv;
  mkdirSync(STATE_DIR, { recursive: true });
  if (existsSync(TOKEN_FILE)) {
    const existing = readFileSync(TOKEN_FILE, "utf8").trim();
    if (existing.length >= 24) return existing;
  }
  const token = crypto.randomBytes(32).toString("hex");
  writeFileSync(TOKEN_FILE, token + "\n", { encoding: "utf8", mode: 0o600 });
  return token;
}

const EXPECTED_TOKEN = loadOrCreateToken();

function isAuthorized(req) {
  const auth = String(req.headers["authorization"] || "");
  if (!auth.startsWith("Bearer ")) return false;
  const provided = auth.slice(7).trim();
  const a = Buffer.from(provided, "utf8");
  const b = Buffer.from(EXPECTED_TOKEN, "utf8");
  if (a.length !== b.length) return false;
  return crypto.timingSafeEqual(a, b);
}

const ALLOWED_OLLAMA = new Set([
  "POST /api/chat",
  "POST /v1/chat/completions",
  "GET /api/tags",
  "GET /api/ps",
  "GET /router/status",
  "GET /router/health",
  "GET /slots",
]);

const ALLOWED_MONITOR = new Set([
  "GET /stats",
  "GET /train/loss-history",
  "POST /ingest/start",
  "POST /ingest/tick",
  "POST /ingest/finish",
  "POST /ingest/sample",
]);

function hasUnsafeUrlPath(rawUrl) {
  const s = String(rawUrl || "");
  if (/[\r\n\0]/.test(s)) return true;
  let decoded = s;
  try { decoded = decodeURIComponent(s); } catch { return true; }
  return /(?:^|\/)\.\.(?:\/|\?|$)/.test(decoded) || decoded.includes("\\");
}

function proxyRequest(req, res, targetHost, targetPort, maxBodyBytes) {
  const declaredLen = Number(req.headers["content-length"] || 0);
  if (Number.isFinite(declaredLen) && declaredLen > maxBodyBytes) {
    res.writeHead(413, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ error: "payload too large" }));
    req.resume();
    return;
  }

  const fwdHeaders = { ...req.headers };
  delete fwdHeaders.authorization;
  delete fwdHeaders.host;

  let finished = false;
  const upstream = http.request(
    {
      hostname: targetHost,
      port: targetPort,
      path: req.url,
      method: req.method,
      headers: fwdHeaders,
      timeout: 180000,
    },
    (upRes) => {
      if (finished) {
        upRes.resume();
        return;
      }
      res.writeHead(upRes.statusCode || 502, upRes.headers);
      upRes.pipe(res);
    }
  );
  upstream.on("timeout", () => {
    finished = true;
    upstream.destroy();
    if (!res.headersSent) {
      res.writeHead(504, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "upstream timeout" }));
    }
  });
  upstream.on("error", (err) => {
    finished = true;
    if (!res.headersSent) {
      res.writeHead(502, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: err?.message || "upstream unavailable" }));
    }
  });

  // Abort upstream generation immediately if client disconnects mid-request
  res.on("close", () => {
    if (!res.writableEnded) {
      finished = true;
      upstream.destroy();
    }
  });

  let received = 0;
  req.on("data", (chunk) => {
    received += chunk.length;
    if (received > maxBodyBytes) {
      finished = true;
      upstream.destroy();
      if (!res.headersSent) {
        res.writeHead(413, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ error: "payload too large" }));
      }
      req.destroy();
      return;
    }
    if (!finished) upstream.write(chunk);
  });
  req.on("end", () => {
    if (!finished) upstream.end();
  });
  req.on("aborted", () => {
    finished = true;
    upstream.destroy();
  });
}

const server = http.createServer(async (req, res) => {
  try {
    if (hasUnsafeUrlPath(req.url)) {
      res.writeHead(400, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "invalid url path" }));
      return;
    }
    const urlPath = (req.url || "/").split("?")[0];
    const key = `${req.method} ${urlPath}`;

    if (key === "GET /health") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: true }));
      return;
    }

    if (!isAuthorized(req)) {
      res.writeHead(401, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "unauthorized" }));
      return;
    }

    if (ALLOWED_OLLAMA.has(key)) {
      if (key === "POST /api/chat" || key === "POST /v1/chat/completions") {
        const disabled = await getLocalAiDisabledReason();
        if (disabled) {
          res.writeHead(503, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ error: `local-aide disabled: ${disabled}` }));
          return;
        }
      }
      proxyRequest(req, res, OLLAMA_HOST, OLLAMA_PORT, MAX_OLLAMA_BODY_BYTES);
      return;
    }

    if (ALLOWED_MONITOR.has(key)) {
      proxyRequest(req, res, MONITOR_HOST, MONITOR_PORT, MAX_MONITOR_BODY_BYTES);
      return;
    }

    res.writeHead(403, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ error: "endpoint not allowed" }));
  } catch (err) {
    if (!res.headersSent) {
      res.writeHead(500, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: err?.message || "internal gateway error" }));
    }
  }
});

server.listen(LISTEN_PORT, LISTEN_HOST, () => {
  process.stdout.write(
    `local-aide cloud-gateway listening on http://${LISTEN_HOST}:${LISTEN_PORT} (token file: ${TOKEN_FILE})\n`
  );
});
