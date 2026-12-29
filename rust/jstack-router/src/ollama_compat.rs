//! Shared OpenAI SSE -> Ollama NDJSON stream translator for `jstack-router`.
//! Single owner used by both primary multi-node inference (`main.rs`) and
//! cluster fail-open fallback (`cluster_proxy.rs`).

use bytes::Bytes;
use chrono::Utc;
use futures_util::{Stream, StreamExt};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::time::Instant;
use tokio::sync::mpsc;

pub fn iso_now() -> String {
    Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

pub fn ollama_timing_fields(
    timings: Option<&Value>,
    usage: Option<&Value>,
    total_ns: u64,
) -> Map<String, Value> {
    let cached_prompt = timings
        .and_then(|t| t.get("cache_n"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let uncached_prompt = timings
        .and_then(|t| t.get("prompt_n"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let usage_prompt = usage
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let prompt_count = usage_prompt.max(cached_prompt + uncached_prompt);
    let eval_count = timings
        .and_then(|t| t.get("predicted_n"))
        .and_then(|v| v.as_u64())
        .or_else(|| {
            usage
                .and_then(|u| u.get("completion_tokens"))
                .and_then(|v| v.as_u64())
        })
        .unwrap_or(0);
    let prompt_ns = (timings
        .and_then(|t| t.get("prompt_ms"))
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0)
        * 1e6)
        .round() as u64;
    let eval_ns = (timings
        .and_then(|t| t.get("predicted_ms"))
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0)
        * 1e6)
        .round() as u64;

    let mut m = Map::new();
    m.insert(
        "total_duration".to_string(),
        json!(total_ns.max(prompt_ns + eval_ns)),
    );
    m.insert("load_duration".to_string(), json!(0));
    m.insert("prompt_eval_count".to_string(), json!(prompt_count));
    m.insert("prompt_cached_count".to_string(), json!(cached_prompt));
    m.insert("prompt_eval_duration".to_string(), json!(prompt_ns));
    m.insert("eval_count".to_string(), json!(eval_count));
    m.insert("eval_duration".to_string(), json!(eval_ns));
    m
}

pub fn convert_tool_calls_to_ollama(tool_calls: &[Value]) -> Option<Value> {
    if tool_calls.is_empty() {
        return None;
    }
    let out: Vec<Value> = tool_calls
        .iter()
        .map(|tc| {
            let func = tc.get("function");
            let name = func
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let args_val = match func.and_then(|f| f.get("arguments")) {
                Some(Value::String(s)) => {
                    serde_json::from_str::<Value>(s).unwrap_or_else(|_| json!({ "raw": s }))
                }
                Some(other) => other.clone(),
                None => json!({}),
            };
            json!({
                "id": tc.get("id").cloned().unwrap_or(Value::Null),
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": args_val
                }
            })
        })
        .collect();
    Some(Value::Array(out))
}

pub struct SseToOllamaStreamSummary {
    pub last_timings: Option<Value>,
    pub last_usage: Option<Value>,
    pub token_events: u64,
    pub stream_err: Option<String>,
    pub cached_bytes: Option<Vec<u8>>,
}

/// Translates an upstream OpenAI SSE byte stream into Ollama NDJSON lines sent over `tx`.
/// Preserves reasoning (`thinking`), tool-call accumulation, tool-token heartbeats, and
/// optional bounded response caching.
pub async fn translate_openai_sse_to_ollama_ndjson<S, E>(
    mut stream: S,
    mut first_chunk: Option<Bytes>,
    req_model: &str,
    is_generate: bool,
    t0: Instant,
    cache_max_bytes: Option<usize>,
    tx: &mpsc::Sender<Result<Bytes, std::io::Error>>,
) -> SseToOllamaStreamSummary
where
    S: Stream<Item = Result<Bytes, E>> + Unpin,
    E: ToString,
{
    let mut buf = String::new();
    let mut cache_buf: Vec<u8> = Vec::new();
    let mut cache_overflow = cache_max_bytes.is_none();
    let max_cache = cache_max_bytes.unwrap_or(0);
    let mut last_timings: Option<Value> = None;
    let mut last_usage: Option<Value> = None;
    let mut finish_reason = "stop".to_string();
    let mut tool_tok_pending: u32 = 0;
    let mut token_events: u64 = 0;
    let mut acc_tool_calls: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
    let mut stream_err: Option<String> = None;

    loop {
        let chunk = if let Some(first) = first_chunk.take() {
            first
        } else {
            match stream.next().await {
                Some(Ok(c)) => c,
                Some(Err(e)) => {
                    stream_err = Some(e.to_string());
                    break;
                }
                None => break,
            }
        };
        buf.push_str(&String::from_utf8_lossy(&chunk));
        let mut consumed = 0usize;
        while let Some(rel_nl) = buf[consumed..].find('\n') {
            let raw_line = buf[consumed..consumed + rel_nl].trim();
            consumed += rel_nl + 1;
            let Some(data) = raw_line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data.is_empty() || data == "[DONE]" {
                continue;
            }
            let Ok(evt) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            if let Some(t) = evt.get("timings") {
                last_timings = Some(t.clone());
            }
            if let Some(u) = evt.get("usage") {
                last_usage = Some(u.clone());
            }
            let Some(ch) = evt.get("choices").and_then(|c| c.get(0)) else {
                continue;
            };
            if let Some(fr) = ch.get("finish_reason").and_then(|v| v.as_str()) {
                if !fr.is_empty() {
                    finish_reason = fr.to_string();
                }
            }
            let delta = ch.get("delta");
            if let Some(tcs) = delta
                .and_then(|d| d.get("tool_calls"))
                .and_then(|v| v.as_array())
            {
                for tc in tcs {
                    let idx = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let entry = acc_tool_calls
                        .entry(idx)
                        .or_insert_with(|| (format!("call_{idx}"), String::new(), String::new()));
                    if let Some(id) = tc
                        .get("id")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                    {
                        entry.0 = id.to_string();
                    }
                    if let Some(f) = tc.get("function") {
                        if let Some(n) = f.get("name").and_then(|v| v.as_str()) {
                            entry.1.push_str(n);
                        }
                        if let Some(a) = f.get("arguments").and_then(|v| v.as_str()) {
                            entry.2.push_str(a);
                        }
                    }
                }
                tool_tok_pending += 1;
                token_events += 1;
            }
            let text_piece = delta
                .and_then(|d| d.get("content"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let think_piece = delta
                .and_then(|d| d.get("reasoning_content"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if !text_piece.is_empty() || !think_piece.is_empty() {
                token_events += 1;
                let out = if is_generate {
                    json!({
                        "model": req_model,
                        "created_at": iso_now(),
                        "response": text_piece,
                        "done": false
                    })
                } else {
                    let mut m = Map::new();
                    m.insert("role".to_string(), json!("assistant"));
                    m.insert("content".to_string(), json!(text_piece));
                    if !think_piece.is_empty() {
                        m.insert("thinking".to_string(), json!(think_piece));
                    }
                    json!({
                        "model": req_model,
                        "created_at": iso_now(),
                        "message": Value::Object(m),
                        "done": false
                    })
                };
                let mut line = serde_json::to_string(&out).unwrap_or_default();
                line.push('\n');
                if !cache_overflow {
                    if cache_buf.len() + line.len() <= max_cache {
                        cache_buf.extend_from_slice(line.as_bytes());
                    } else {
                        cache_overflow = true;
                        cache_buf.clear();
                    }
                }
                if tx.send(Ok(Bytes::from(line))).await.is_err() {
                    return SseToOllamaStreamSummary {
                        last_timings,
                        last_usage,
                        token_events,
                        stream_err: None,
                        cached_bytes: None,
                    };
                }
            } else if !is_generate && tool_tok_pending >= 4 {
                let hb = json!({
                    "model": req_model,
                    "created_at": iso_now(),
                    "message": { "role": "assistant", "content": "" },
                    "_tool_tokens": tool_tok_pending,
                    "done": false
                });
                tool_tok_pending = 0;
                let mut line = serde_json::to_string(&hb).unwrap_or_default();
                line.push('\n');
                if tx.send(Ok(Bytes::from(line))).await.is_err() {
                    return SseToOllamaStreamSummary {
                        last_timings,
                        last_usage,
                        token_events,
                        stream_err: None,
                        cached_bytes: None,
                    };
                }
            }
        }
        if consumed > 0 {
            buf.drain(..consumed);
        }
    }

    if stream_err.is_some() {
        return SseToOllamaStreamSummary {
            last_timings,
            last_usage,
            token_events,
            stream_err,
            cached_bytes: None,
        };
    }

    let total_ns = t0.elapsed().as_nanos() as u64;
    let mut done_obj = ollama_timing_fields(last_timings.as_ref(), last_usage.as_ref(), total_ns);
    done_obj.insert("model".to_string(), json!(req_model));
    done_obj.insert("created_at".to_string(), json!(iso_now()));
    done_obj.insert("done".to_string(), json!(true));
    done_obj.insert("done_reason".to_string(), json!(finish_reason));
    if is_generate {
        done_obj.insert("response".to_string(), json!(""));
    } else {
        let mut final_msg = Map::new();
        final_msg.insert("role".to_string(), json!("assistant"));
        final_msg.insert("content".to_string(), json!(""));
        if !acc_tool_calls.is_empty() {
            let raw_tcs: Vec<Value> = acc_tool_calls
                .into_values()
                .map(|(id, name, args)| {
                    json!({
                        "id": id,
                        "type": "function",
                        "function": { "name": name, "arguments": args }
                    })
                })
                .collect();
            if let Some(converted) = convert_tool_calls_to_ollama(&raw_tcs) {
                final_msg.insert("tool_calls".to_string(), converted);
            }
        }
        done_obj.insert("message".to_string(), Value::Object(final_msg));
    }
    let mut final_line = serde_json::to_string(&Value::Object(done_obj)).unwrap_or_default();
    final_line.push('\n');
    let cached_bytes = if !cache_overflow && cache_buf.len() + final_line.len() <= max_cache {
        cache_buf.extend_from_slice(final_line.as_bytes());
        Some(cache_buf)
    } else {
        None
    };
    let _ = tx.send(Ok(Bytes::from(final_line))).await;

    SseToOllamaStreamSummary {
        last_timings,
        last_usage,
        token_events,
        stream_err: None,
        cached_bytes,
    }
}
