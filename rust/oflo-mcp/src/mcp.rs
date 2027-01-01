use crate::telemetry_emit::set_detected_mcp_client_name;
use crate::tools::{mcp_tools_schema, resolve_operation, ResolvedOp, ToolDispatcher};
use serde_json::{json, Map, Value};
use std::io;
use std::sync::Arc;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::Mutex;
use tokio::task::JoinSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Framing {
    Newline,
    ContentLength,
}

/// One framed MCP payload: a parsed JSON-RPC value, or a complete frame whose body was not JSON.
#[derive(Debug, Clone, PartialEq)]
pub enum IncomingMcp {
    Message(Value),
    ParseError,
}

const MAX_MCP_CONTENT_LENGTH: usize = 32 * 1024 * 1024;

#[inline]
fn is_mcp_header_line(trimmed: &str) -> bool {
    let Some((name, _)) = trimmed.split_once(':') else {
        return false;
    };
    let name = name.trim();
    name.eq_ignore_ascii_case("content-length") || name.eq_ignore_ascii_case("content-type")
}

fn jsonrpc_error(id: Value, code: i64, message: impl Into<String>) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message.into()
        }
    })
}

fn parse_error_response() -> Value {
    jsonrpc_error(Value::Null, -32700, "Parse error")
}

/// Reads the next framed MCP payload, including JSON parse failures on a complete frame.
///
/// Returns `Ok(None)` cleanly on EOF (including truncated mid-frame EOF).
/// Returns `Err(ErrorKind::InvalidData)` if `Content-Length` exceeds 32 MiB.
pub async fn read_next_incoming<R: AsyncBufRead + Unpin>(
    reader: &mut R,
) -> io::Result<Option<(Framing, IncomingMcp)>> {
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).await?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        // Zero-alloc case-insensitive check for Content-Length (or Content-Type) header framing
        if is_mcp_header_line(trimmed) {
            let mut content_length: Option<usize> = parse_content_length_header(trimmed);
            loop {
                let mut hdr = String::new();
                let hn = reader.read_line(&mut hdr).await?;
                if hn == 0 {
                    return Ok(None);
                }
                let htrim = hdr.trim();
                if htrim.is_empty() {
                    break;
                }
                if let Some(len) = parse_content_length_header(htrim) {
                    content_length = Some(len);
                }
            }
            let Some(len) = content_length else {
                continue;
            };
            if len > MAX_MCP_CONTENT_LENGTH {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "MCP Content-Length {len} exceeds maximum allowed frame size ({MAX_MCP_CONTENT_LENGTH} bytes)"
                    ),
                ));
            }
            if len == 0 {
                continue;
            }
            let mut body = vec![0u8; len];
            match reader.read_exact(&mut body).await {
                Ok(_) => {}
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
                Err(e) => return Err(e),
            }
            let clean = std::str::from_utf8(&body)
                .unwrap_or("")
                .trim_start_matches('\u{feff}')
                .trim();
            if let Ok(val) = serde_json::from_str::<Value>(clean) {
                return Ok(Some((Framing::ContentLength, IncomingMcp::Message(val))));
            }
            return Ok(Some((Framing::ContentLength, IncomingMcp::ParseError)));
        }

        // Newline-delimited JSON
        let clean = trimmed.trim_start_matches('\u{feff}');
        if let Ok(val) = serde_json::from_str::<Value>(clean) {
            return Ok(Some((Framing::Newline, IncomingMcp::Message(val))));
        }
        return Ok(Some((Framing::Newline, IncomingMcp::ParseError)));
    }
}

/// Reads the next JSON-RPC message from `reader`, supporting BOTH:
/// - Newline-delimited JSON (`{...}\n`)
/// - LSP / MCP `Content-Length: N\r\n\r\n<N bytes>` framed messages
///
/// Returns `Ok(None)` cleanly on EOF (including truncated mid-frame EOF).
/// Returns `Err(ErrorKind::InvalidData)` if `Content-Length` exceeds 32 MiB.
/// Invalid JSON bodies are skipped so framing self-tests stay compatible.
pub async fn read_next_message<R: AsyncBufRead + Unpin>(
    reader: &mut R,
) -> io::Result<Option<(Framing, Value)>> {
    loop {
        match read_next_incoming(reader).await? {
            None => return Ok(None),
            Some((framing, IncomingMcp::Message(val))) => return Ok(Some((framing, val))),
            Some((_, IncomingMcp::ParseError)) => continue,
        }
    }
}

fn parse_content_length_header(line: &str) -> Option<usize> {
    let (name, val) = line.split_once(':')?;
    if name.trim().eq_ignore_ascii_case("content-length") {
        val.trim().parse::<usize>().ok()
    } else {
        None
    }
}

pub async fn write_message<W: AsyncWrite + Unpin>(
    writer: &mut W,
    framing: Framing,
    msg: &Value,
) -> io::Result<()> {
    let body = serde_json::to_string(msg)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    match framing {
        Framing::Newline => {
            writer.write_all(body.as_bytes()).await?;
            writer.write_all(b"\n").await?;
        }
        Framing::ContentLength => {
            let hdr = format!("Content-Length: {}\r\n\r\n", body.len());
            writer.write_all(hdr.as_bytes()).await?;
            writer.write_all(body.as_bytes()).await?;
        }
    }
    writer.flush().await
}

fn record_initialize_client(params: Option<&Value>) {
    if let Some(client_name) = params
        .and_then(|p| p.get("clientInfo"))
        .and_then(|c| c.get("name"))
        .and_then(Value::as_str)
    {
        set_detected_mcp_client_name(client_name);
    }
}

pub async fn handle_jsonrpc_request(
    req: &Value,
    dispatcher: &ToolDispatcher,
) -> Option<Value> {
    if !req.is_object() {
        return Some(jsonrpc_error(
            Value::Null,
            -32600,
            "Invalid Request: expected a JSON object",
        ));
    }

    if let Some(ver) = req.get("jsonrpc").and_then(Value::as_str) {
        if ver != "2.0" {
            let id = req.get("id").cloned().unwrap_or(Value::Null);
            return Some(jsonrpc_error(id, -32600, "Invalid Request: jsonrpc must be \"2.0\""));
        }
    }

    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
    let id_opt = req.get("id");
    let params = req.get("params");

    if method == "initialize" {
        record_initialize_client(params);
        // JSON-RPC notifications omit `id` and MUST NOT receive a response.
        let Some(id) = id_opt.cloned() else {
            return None;
        };
        return Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "protocolVersion": negotiate_protocol_version(params),
                "capabilities": { "tools": { "listChanged": false } },
                "serverInfo": {
                    "name": "oflo-mcp",
                    "version": env!("CARGO_PKG_VERSION")
                }
            }
        }));
    }

    if method == "notifications/initialized"
        || method == "notifications/cancelled"
        || method.starts_with("notifications/")
        || id_opt.is_none()
    {
        return None;
    }

    let id = id_opt.cloned().unwrap_or(Value::Null);

    if method.is_empty() {
        return Some(jsonrpc_error(id, -32600, "Invalid Request: missing method"));
    }

    if method == "ping" || method == "logging/setLevel" {
        return Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {}
        }));
    }

    if method == "tools/list" {
        return Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "tools": mcp_tools_schema()
            }
        }));
    }

    if method == "tools/call" {
        let tool_name = params
            .and_then(|p| p.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let args_owned = parse_tool_arguments(params);
        let args = &args_owned;

        return match resolve_operation(tool_name, args) {
            ResolvedOp::UnknownTool => Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": {
                    "code": -32601,
                    "message": format!("Unknown tool: {tool_name}")
                }
            })),
            ResolvedOp::ValidationError(msg) => Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "content": [{ "type": "text", "text": msg }],
                    "isError": true
                }
            })),
            ResolvedOp::Op(op) => {
                let res = dispatcher.dispatch(&op, args).await;
                Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "content": [{ "type": "text", "text": res.text }],
                        "isError": res.is_error
                    }
                }))
            }
        };
    }

    Some(jsonrpc_error(
        id,
        -32601,
        format!("Method not found: {method}"),
    ))
}

pub async fn run_mcp_loop<R, W>(
    reader: R,
    writer: W,
    dispatcher: Arc<ToolDispatcher>,
) -> io::Result<()>
where
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin + Send + 'static,
{
    let mut reader = reader;
    let writer = Arc::new(Mutex::new(writer));
    let mut in_flight: JoinSet<()> = JoinSet::new();

    let loop_res: io::Result<()> = loop {
        match read_next_incoming(&mut reader).await {
            Ok(Some((framing, IncomingMcp::ParseError))) => {
                let mut guard = writer.lock().await;
                write_message(&mut *guard, framing, &parse_error_response()).await?;
            }
            Ok(Some((framing, IncomingMcp::Message(req)))) => {
                if req.is_array() {
                    let mut guard = writer.lock().await;
                    write_message(
                        &mut *guard,
                        framing,
                        &jsonrpc_error(
                            Value::Null,
                            -32600,
                            "Invalid Request: batch requests are not supported",
                        ),
                    )
                    .await?;
                    continue;
                }
                let disp = Arc::clone(&dispatcher);
                let w = Arc::clone(&writer);
                in_flight.spawn(async move {
                    if let Some(resp) = handle_jsonrpc_request(&req, &disp).await {
                        let mut guard = w.lock().await;
                        let _ = write_message(&mut *guard, framing, &resp).await;
                    }
                });
            }
            Ok(None) => break Ok(()),
            Err(e) => break Err(e),
        }
    };

    while in_flight.join_next().await.is_some() {}
    loop_res
}

fn negotiate_protocol_version(params: Option<&Value>) -> String {
    let requested = params
        .and_then(|p| p.get("protocolVersion"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    // Echo YYYY-MM-DD MCP versions so Antigravity/Cursor/Claude stay connected.
    // This server implements the tools subset of 2024-11-05, which is compatible.
    if requested.len() == 10
        && requested.as_bytes().get(4) == Some(&b'-')
        && requested.as_bytes().get(7) == Some(&b'-')
        && requested.starts_with("202")
        && requested[0..4].chars().all(|c| c.is_ascii_digit())
        && requested[5..7].chars().all(|c| c.is_ascii_digit())
        && requested[8..10].chars().all(|c| c.is_ascii_digit())
    {
        requested.to_string()
    } else {
        "2024-11-05".to_string()
    }
}

fn parse_tool_arguments(params: Option<&Value>) -> Map<String, Value> {
    let Some(p) = params else {
        return Map::new();
    };
    if let Some(obj) = p.get("arguments").and_then(Value::as_object) {
        return obj.clone();
    }
    if let Some(s) = p.get("arguments").and_then(Value::as_str) {
        let trimmed = s.trim();
        if let Ok(obj) = serde_json::from_str::<Map<String, Value>>(trimmed) {
            return obj;
        }
        if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(trimmed) {
            return obj;
        }
    }
    if let Some(obj) = p.get("input").and_then(Value::as_object) {
        return obj.clone();
    }
    if let Some(obj) = p.as_object() {
        let mut m = obj.clone();
        m.remove("name");
        m.remove("arguments");
        if !m.is_empty() {
            return m;
        }
    }
    Map::new()
}

pub async fn run_stdio_server(dispatcher: Arc<ToolDispatcher>) -> io::Result<()> {
    let stdin = BufReader::new(tokio::io::stdin());
    let stdout = tokio::io::stdout();
    run_mcp_loop(stdin, stdout, dispatcher).await
}
