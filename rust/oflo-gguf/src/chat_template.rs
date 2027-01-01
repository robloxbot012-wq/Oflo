//! Chat template formatters for ChatML / Qwen2-4, Llama-3/4, DeepSeek-V3/V4/V4.1,
//! Muse-Glimmer, GLM-4/4.5-Air, Gemma, Mistral/Mixtral, and arbitrary embedded GGUF
//! Jinja2 `tokenizer.chat_template` programs evaluated via pure-Rust `minijinja` with
//! strict fuel & recursion guards.

use crate::header::{GgufHeader, GgufValue};
use minijinja::value::{Kwargs, Rest, ValueKind};
use minijinja::{Environment, Error as MiniJinjaError, ErrorKind as MiniJinjaErrorKind, State, Value};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Default instruction-fuel cap guarding Jinja2 evaluation against infinite/malicious loops.
pub const DEFAULT_JINJA_FUEL: u64 = 200_000;
/// Default recursion depth cap guarding Jinja2 macros/includes against stack exhaustion.
pub const DEFAULT_JINJA_RECURSION_LIMIT: usize = 64;
/// Maximum accepted GGUF `tokenizer.chat_template` byte length (256 KiB).
pub const MAX_JINJA_TEMPLATE_BYTES: usize = 256 * 1024;
/// Maximum rendered prompt byte length accepted from Jinja2 evaluation (8 MiB).
pub const MAX_JINJA_OUTPUT_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Options controlling embedded GGUF Jinja2 (`tokenizer.chat_template`) evaluation and fallback.
#[derive(Debug, Clone, Default)]
pub struct ChatTemplateEvalOptions<'a> {
    pub add_generation_prompt: bool,
    pub bos_token: Option<&'a str>,
    pub eos_token: Option<&'a str>,
    /// Optional OpenAI-style tool definitions (`tools` variable inside HF Jinja2 chat templates).
    pub tools: Option<&'a [serde_json::Value]>,
    pub enable_thinking: Option<bool>,
    /// Optional reasoning effort hint (`"low"`, `"medium"`, `"high"`, `"max"`, `"none"`, etc.)
    /// consumed by templates such as DeepSeek-V4 / DeepSeek-V4.1.
    pub reasoning_effort: Option<&'a str>,
    /// Instruction fuel limit (`None` -> [`DEFAULT_JINJA_FUEL`]).
    pub max_fuel: Option<u64>,
    /// Recursion depth limit (`None` -> [`DEFAULT_JINJA_RECURSION_LIMIT`]).
    pub max_recursion_depth: Option<usize>,
}

/// Structured formatted chat prompt carrying its BOS invariant so downstream tokenizers
/// never emit duplicate leading BOS tokens (`[BOS, BOS, ...]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormattedPrompt {
    pub text: String,
    pub already_has_bos: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplateKind {
    ChatMl,
    Llama3,
    Llama4,
    DeepSeek,
    DeepSeekV4Think,
    MuseGlimmer,
    Glm4,
    Gemma,
    Mistral,
}

impl ChatTemplateKind {
    /// Auto-detects template family from GGUF `tokenizer.chat_template` and `general.architecture`.
    pub fn detect_from_header(header: &GgufHeader) -> Self {
        if let Some(tmpl) = header.get_str("tokenizer.chat_template") {
            if tmpl.contains("<|start|>") && tmpl.contains("<|message|>") {
                return Self::MuseGlimmer;
            }
            if tmpl.contains("<|header_start|>") {
                return Self::Llama4;
            }
            if tmpl.contains("[gMASK]") || tmpl.contains("<sop>") {
                return Self::Glm4;
            }
            if tmpl.contains("<start_of_turn>") {
                return Self::Gemma;
            }
            if tmpl.contains("<｜DSML｜>") || (tmpl.contains("<｜User｜>") && tmpl.contains("<think>")) {
                return Self::DeepSeekV4Think;
            }
            if tmpl.contains("<｜User｜>") || tmpl.contains("<|User|>") {
                return Self::DeepSeek;
            }
            if tmpl.contains("<|start_header_id|>") {
                return Self::Llama3;
            }
            if tmpl.contains("<|im_start|>") {
                return Self::ChatMl;
            }
            if tmpl.contains("[INST]") {
                return Self::Mistral;
            }
        }
        let arch = header
            .get_str("general.architecture")
            .unwrap_or("")
            .to_ascii_lowercase();
        if arch.starts_with("muse") {
            Self::MuseGlimmer
        } else if arch.starts_with("deepseek41") || arch.starts_with("deepseek_v41") {
            Self::DeepSeekV4Think
        } else if arch.contains("deepseek") {
            Self::DeepSeek
        } else if arch.starts_with("glm") || arch.starts_with("chatglm") {
            Self::Glm4
        } else if arch.starts_with("llama4") || arch.starts_with("llama-4") || arch.starts_with("llama_4") {
            Self::Llama4
        } else if arch.starts_with("gemma") {
            Self::Gemma
        } else if arch.contains("mistral") || arch.contains("mixtral") {
            Self::Mistral
        } else if arch.contains("llama") {
            Self::Llama3
        } else {
            Self::ChatMl
        }
    }
}

/// Formats chat messages into a structured [`FormattedPrompt`] carrying the exact BOS invariant.
pub fn format_chat_prompt_with_options(
    kind: ChatTemplateKind,
    messages: &[ChatMessage],
    add_generation_prompt: bool,
    enable_thinking: Option<bool>,
) -> FormattedPrompt {
    let mut out = String::new();
    let mut already_has_bos = false;
    match kind {
        ChatTemplateKind::ChatMl => {
            for msg in messages {
                out.push_str("<|im_start|>");
                out.push_str(&msg.role);
                out.push('\n');
                out.push_str(&msg.content);
                out.push_str("<|im_end|>\n");
            }
            if add_generation_prompt {
                out.push_str("<|im_start|>assistant\n");
                if enable_thinking == Some(false) {
                    out.push_str("<think>\n\n</think>\n\n");
                }
            }
        }
        ChatTemplateKind::Llama3 => {
            out.push_str("<|begin_of_text|>");
            already_has_bos = true;
            for msg in messages {
                out.push_str("<|start_header_id|>");
                out.push_str(&msg.role);
                out.push_str("<|end_header_id|>\n\n");
                out.push_str(&msg.content);
                out.push_str("<|eot_id|>");
            }
            if add_generation_prompt {
                out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
        }
        ChatTemplateKind::Llama4 => {
            out.push_str("<|begin_of_text|>");
            already_has_bos = true;
            for msg in messages {
                out.push_str("<|header_start|>");
                out.push_str(&msg.role);
                out.push_str("<|header_end|>\n\n");
                out.push_str(&msg.content);
                out.push_str("<|eot|>");
            }
            if add_generation_prompt {
                out.push_str("<|header_start|>assistant<|header_end|>\n\n");
            }
        }
        ChatTemplateKind::DeepSeek => {
            out.push_str("<｜begin▁of▁sentence｜>");
            already_has_bos = true;
            for msg in messages {
                match msg.role.as_str() {
                    "system" => {
                        out.push_str(&msg.content);
                        out.push_str("\n\n");
                    }
                    "user" => {
                        out.push_str("<｜User｜>");
                        out.push_str(&msg.content);
                    }
                    "assistant" => {
                        out.push_str("<｜Assistant｜>");
                        out.push_str(&msg.content);
                        out.push_str("<｜end▁of▁sentence｜>");
                    }
                    _ => {
                        out.push_str(&msg.content);
                        out.push('\n');
                    }
                }
            }
            if add_generation_prompt {
                out.push_str("<｜Assistant｜>");
            }
        }
        ChatTemplateKind::DeepSeekV4Think => {
            out.push_str("<｜begin▁of▁sentence｜>");
            already_has_bos = true;
            let thinking = enable_thinking.unwrap_or(true);
            for msg in messages {
                match msg.role.as_str() {
                    "system" => {
                        out.push_str(&msg.content);
                        out.push_str("\n\n");
                    }
                    "user" => {
                        out.push_str("<｜User｜>");
                        out.push_str(&msg.content);
                    }
                    "assistant" => {
                        out.push_str("<｜Assistant｜></think>");
                        out.push_str(&msg.content);
                        out.push_str("<｜end▁of▁sentence｜>");
                    }
                    _ => {
                        out.push_str(&msg.content);
                        out.push('\n');
                    }
                }
            }
            if add_generation_prompt {
                out.push_str("<｜Assistant｜>");
                if thinking {
                    out.push_str("<think>");
                } else {
                    out.push_str("</think>");
                }
            }
        }
        ChatTemplateKind::MuseGlimmer => {
            for msg in messages {
                match msg.role.as_str() {
                    "system" => {
                        out.push_str("<|start|>system<|message|>");
                        out.push_str(&msg.content);
                        out.push_str("<|eot|>");
                    }
                    "user" => {
                        out.push_str("<|start|>user<|message|>");
                        out.push_str(&msg.content);
                        out.push_str("<|eot|>");
                    }
                    "assistant" => {
                        out.push_str("<|start|>assistant to=user<|message|>");
                        out.push_str(&msg.content);
                        out.push_str("<|eot|>");
                    }
                    _ => {
                        out.push_str("<|start|>");
                        out.push_str(&msg.role);
                        out.push_str("<|message|>");
                        out.push_str(&msg.content);
                        out.push_str("<|eot|>");
                    }
                }
            }
            if add_generation_prompt {
                out.push_str("<|start|>assistant");
                if enable_thinking == Some(false) {
                    out.push_str(" to=user<|message|>");
                }
            }
        }
        ChatTemplateKind::Glm4 => {
            out.push_str("[gMASK]<sop>");
            already_has_bos = true;
            for msg in messages {
                out.push_str("<|");
                out.push_str(&msg.role);
                out.push_str("|>\n");
                out.push_str(&msg.content);
            }
            if add_generation_prompt {
                out.push_str("<|assistant|>\n");
            }
        }
        ChatTemplateKind::Gemma => {
            let mut sys_prefix = String::new();
            for msg in messages {
                match msg.role.as_str() {
                    "system" => {
                        sys_prefix.push_str(&msg.content);
                        sys_prefix.push_str("\n\n");
                    }
                    "user" => {
                        out.push_str("<start_of_turn>user\n");
                        if !sys_prefix.is_empty() {
                            out.push_str(&sys_prefix);
                            sys_prefix.clear();
                        }
                        out.push_str(&msg.content);
                        out.push_str("<end_of_turn>\n");
                    }
                    "assistant" => {
                        out.push_str("<start_of_turn>model\n");
                        out.push_str(&msg.content);
                        out.push_str("<end_of_turn>\n");
                    }
                    _ => {}
                }
            }
            if add_generation_prompt {
                out.push_str("<start_of_turn>model\n");
            }
        }
        ChatTemplateKind::Mistral => {
            let mut sys_prefix = String::new();
            for msg in messages {
                match msg.role.as_str() {
                    "system" => {
                        sys_prefix.push_str(&msg.content);
                        sys_prefix.push_str("\n\n");
                    }
                    "user" => {
                        out.push_str("[INST] ");
                        if !sys_prefix.is_empty() {
                            out.push_str(&sys_prefix);
                            sys_prefix.clear();
                        }
                        out.push_str(&msg.content);
                        out.push_str(" [/INST]");
                    }
                    "assistant" => {
                        out.push(' ');
                        out.push_str(&msg.content);
                        out.push_str("</s>");
                    }
                    _ => {}
                }
            }
        }
    }
    FormattedPrompt {
        text: out,
        already_has_bos,
    }
}

/// Formats a list of chat messages into a model-ready prompt string.
pub fn format_chat_prompt(
    kind: ChatTemplateKind,
    messages: &[ChatMessage],
    add_generation_prompt: bool,
) -> String {
    format_chat_prompt_with_options(kind, messages, add_generation_prompt, None).text
}

/// Extracts literal `(bos_token, eos_token)` strings from a parsed [`GgufHeader`] by resolving
/// `tokenizer.ggml.bos_token_id` and `tokenizer.ggml.eos_token_id` against `tokenizer.ggml.tokens`
/// (or optional explicit string keys if present).
pub fn extract_bos_eos_tokens(header: &GgufHeader) -> (Option<String>, Option<String>) {
    let vocab = header
        .metadata
        .get("tokenizer.ggml.tokens")
        .and_then(GgufValue::as_array);
    let lookup = |id_key: &str, str_key: &str| -> Option<String> {
        if let Some(s) = header.get_str(str_key) {
            if !s.is_empty() {
                return Some(s.to_string());
            }
        }
        let id = header.get_u32(id_key)? as usize;
        vocab
            .and_then(|arr| arr.get(id))
            .and_then(GgufValue::as_str)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
    };
    (
        lookup("tokenizer.ggml.bos_token_id", "tokenizer.ggml.bos_token"),
        lookup("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eos_token"),
    )
}

fn rendered_prompt_has_bos(text: &str, bos_token: Option<&str>) -> bool {
    if let Some(bos) = bos_token {
        if !bos.is_empty() && text.starts_with(bos) {
            return true;
        }
    }
    const KNOWN_BOS_PREFIXES: &[&str] = &[
        "<|begin_of_text|>",
        "<｜begin▁of▁sentence｜>",
        "<|begin_of_sentence|>",
        "[gMASK]<sop>",
        "<s>",
        "<bos>",
    ];
    KNOWN_BOS_PREFIXES.iter().any(|pfx| text.starts_with(pfx))
}

/// Pure-Rust Python method compatibility callback for Hugging Face Jinja2 chat templates
/// (`.strip()`, `.lstrip()`, `.rstrip()`, `.startswith()`, `.endswith()`, `.split()`,
/// `.rsplit()`, `.replace()`, `.lower()`, `.upper()`, `.title()`, `.join()`, `.find()`,
/// `.count()`, `.get()`, `.keys()`, `.values()`, `.items()`).
fn pycompat_unknown_method(
    _state: &State,
    value: &Value,
    method: &str,
    args: &[Value],
) -> Result<Value, MiniJinjaError> {
    if let Some(s) = value.as_str() {
        match method {
            "strip" => {
                if let Some(chars) = args.first().and_then(Value::as_str) {
                    let set: Vec<char> = chars.chars().collect();
                    return Ok(Value::from(s.trim_matches(set.as_slice())));
                }
                return Ok(Value::from(s.trim()));
            }
            "lstrip" => {
                if let Some(chars) = args.first().and_then(Value::as_str) {
                    let set: Vec<char> = chars.chars().collect();
                    return Ok(Value::from(s.trim_start_matches(set.as_slice())));
                }
                return Ok(Value::from(s.trim_start()));
            }
            "rstrip" => {
                if let Some(chars) = args.first().and_then(Value::as_str) {
                    let set: Vec<char> = chars.chars().collect();
                    return Ok(Value::from(s.trim_end_matches(set.as_slice())));
                }
                return Ok(Value::from(s.trim_end()));
            }
            "startswith" => {
                let Some(arg) = args.first() else {
                    return Err(MiniJinjaError::new(
                        MiniJinjaErrorKind::MissingArgument,
                        "startswith() requires 1 argument",
                    ));
                };
                if let Some(pfx) = arg.as_str() {
                    return Ok(Value::from(s.starts_with(pfx)));
                }
                if let Ok(iter) = arg.try_iter() {
                    for item in iter {
                        if let Some(pfx) = item.as_str() {
                            if s.starts_with(pfx) {
                                return Ok(Value::from(true));
                            }
                        }
                    }
                    return Ok(Value::from(false));
                }
                return Ok(Value::from(false));
            }
            "endswith" => {
                let Some(arg) = args.first() else {
                    return Err(MiniJinjaError::new(
                        MiniJinjaErrorKind::MissingArgument,
                        "endswith() requires 1 argument",
                    ));
                };
                if let Some(sfx) = arg.as_str() {
                    return Ok(Value::from(s.ends_with(sfx)));
                }
                if let Ok(iter) = arg.try_iter() {
                    for item in iter {
                        if let Some(sfx) = item.as_str() {
                            if s.ends_with(sfx) {
                                return Ok(Value::from(true));
                            }
                        }
                    }
                    return Ok(Value::from(false));
                }
                return Ok(Value::from(false));
            }
            "split" => {
                let sep = args.first().and_then(Value::as_str);
                let maxsplit = args.get(1).and_then(|v| v.as_i64()).filter(|&n| n >= 0);
                let parts: Vec<Value> = match (sep, maxsplit) {
                    (Some(pat), Some(max)) => s
                        .splitn((max as usize).saturating_add(1), pat)
                        .map(Value::from)
                        .collect(),
                    (Some(pat), None) => s.split(pat).map(Value::from).collect(),
                    (None, Some(max)) => {
                        let mut out = Vec::new();
                        let mut rest = s.trim_start();
                        for _ in 0..max {
                            if rest.is_empty() {
                                break;
                            }
                            if let Some(idx) = rest.find(char::is_whitespace) {
                                out.push(Value::from(&rest[..idx]));
                                rest = rest[idx..].trim_start();
                            } else {
                                out.push(Value::from(rest));
                                rest = "";
                                break;
                            }
                        }
                        if !rest.is_empty() {
                            out.push(Value::from(rest));
                        }
                        out
                    }
                    (None, None) => s.split_whitespace().map(Value::from).collect(),
                };
                return Ok(Value::from(parts));
            }
            "rsplit" => {
                let sep = args.first().and_then(Value::as_str);
                let maxsplit = args.get(1).and_then(|v| v.as_i64()).filter(|&n| n >= 0);
                let mut parts: Vec<Value> = match (sep, maxsplit) {
                    (Some(pat), Some(max)) => s
                        .rsplitn((max as usize).saturating_add(1), pat)
                        .map(Value::from)
                        .collect(),
                    (Some(pat), None) => s.rsplit(pat).map(Value::from).collect(),
                    (None, _) => s.split_whitespace().rev().map(Value::from).collect(),
                };
                parts.reverse();
                return Ok(Value::from(parts));
            }
            "replace" => {
                let Some(from) = args.first().and_then(Value::as_str) else {
                    return Err(MiniJinjaError::new(
                        MiniJinjaErrorKind::MissingArgument,
                        "replace() requires old and new arguments",
                    ));
                };
                let Some(to) = args.get(1).and_then(Value::as_str) else {
                    return Err(MiniJinjaError::new(
                        MiniJinjaErrorKind::MissingArgument,
                        "replace() requires new argument",
                    ));
                };
                let out = if let Some(cnt) = args.get(2).and_then(|v| v.as_i64()) {
                    if cnt <= 0 {
                        s.to_string()
                    } else {
                        s.replacen(from, to, cnt as usize)
                    }
                } else {
                    s.replace(from, to)
                };
                return Ok(Value::from(out));
            }
            "lower" => return Ok(Value::from(s.to_lowercase())),
            "upper" => return Ok(Value::from(s.to_uppercase())),
            "title" => {
                let mut out = String::with_capacity(s.len());
                let mut new_word = true;
                for c in s.chars() {
                    if c.is_alphanumeric() {
                        if new_word {
                            for uc in c.to_uppercase() {
                                out.push(uc);
                            }
                            new_word = false;
                        } else {
                            for lc in c.to_lowercase() {
                                out.push(lc);
                            }
                        }
                    } else {
                        out.push(c);
                        new_word = true;
                    }
                }
                return Ok(Value::from(out));
            }
            "join" => {
                let Some(iter_val) = args.first() else {
                    return Err(MiniJinjaError::new(
                        MiniJinjaErrorKind::MissingArgument,
                        "join() requires an iterable",
                    ));
                };
                let iter = iter_val.try_iter()?;
                let mut joined = String::new();
                for (idx, item) in iter.enumerate() {
                    if idx > 0 {
                        joined.push_str(s);
                    }
                    if let Some(piece) = item.as_str() {
                        joined.push_str(piece);
                    } else {
                        joined.push_str(&item.to_string());
                    }
                }
                return Ok(Value::from(joined));
            }
            "find" => {
                let Some(needle) = args.first().and_then(Value::as_str) else {
                    return Ok(Value::from(-1i64));
                };
                return Ok(Value::from(
                    s.find(needle).map(|i| i as i64).unwrap_or(-1i64),
                ));
            }
            "count" => {
                let Some(needle) = args.first().and_then(Value::as_str) else {
                    return Ok(Value::from(0i64));
                };
                return Ok(Value::from(s.matches(needle).count() as i64));
            }
            _ => {}
        }
    }

    if value.kind() == minijinja::value::ValueKind::Map {
        match method {
            "get" => {
                let Some(key) = args.first() else {
                    return Ok(Value::from(()));
                };
                let default = args.get(1).cloned().unwrap_or_else(|| Value::from(()));
                let found = value.get_item(key).unwrap_or(Value::UNDEFINED);
                return Ok(if found.is_undefined() { default } else { found });
            }
            "keys" => {
                let keys: Vec<Value> = value.try_iter()?.collect();
                return Ok(Value::from(keys));
            }
            "values" => {
                let mut vals = Vec::new();
                for k in value.try_iter()? {
                    vals.push(value.get_item(&k).unwrap_or(Value::UNDEFINED));
                }
                return Ok(Value::from(vals));
            }
            "items" => {
                let mut pairs = Vec::new();
                for k in value.try_iter()? {
                    let v = value.get_item(&k).unwrap_or(Value::UNDEFINED);
                    pairs.push(Value::from(vec![k, v]));
                }
                return Ok(Value::from(pairs));
            }
            _ => {}
        }
    }

    Err(MiniJinjaError::new(
        MiniJinjaErrorKind::UnknownMethod,
        format!("object has no method named '{method}'"),
    ))
}

/// Evaluates an embedded GGUF Jinja2 `tokenizer.chat_template` safely via pure-Rust `minijinja`
/// with strict fuel and recursion guards.
///
/// Supports `messages`, `add_generation_prompt`, `bos_token`, `eos_token`, `tools`, and optional
/// `enable_thinking`, plus Hugging Face helper functions (`raise_exception`, `strftime_now`) and
/// Python string/mapping methods.
pub fn render_jinja_chat_template(
    template: &str,
    messages: &[ChatMessage],
    opts: &ChatTemplateEvalOptions<'_>,
) -> Result<FormattedPrompt, String> {
    let trimmed = template.trim();
    if trimmed.is_empty() {
        return Err("empty tokenizer.chat_template".to_string());
    }
    if template.len() > MAX_JINJA_TEMPLATE_BYTES {
        return Err(format!(
            "tokenizer.chat_template length {} exceeds safety cap {MAX_JINJA_TEMPLATE_BYTES}",
            template.len()
        ));
    }

    let fuel = opts.max_fuel.unwrap_or(DEFAULT_JINJA_FUEL).max(1);
    let recursion_limit = opts
        .max_recursion_depth
        .unwrap_or(DEFAULT_JINJA_RECURSION_LIMIT)
        .clamp(4, 256);

    let mut env = Environment::new();
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    env.set_fuel(Some(fuel));
    env.set_recursion_limit(recursion_limit);
    env.set_unknown_method_callback(pycompat_unknown_method);
    env.add_function("raise_exception", |msg: String| -> Result<String, MiniJinjaError> {
        Err(MiniJinjaError::new(
            MiniJinjaErrorKind::InvalidOperation,
            msg,
        ))
    });
    env.add_function("strftime_now", |_fmt: String| -> String {
        // Deterministic safe date string without pulling external datetime crates into leaf oflo-gguf.
        "1970-01-01".to_string()
    });
    env.add_function(
        "dict",
        |args: Rest<Value>, kwargs: Kwargs| -> Result<Value, MiniJinjaError> {
            let mut map: BTreeMap<String, Value> = BTreeMap::new();
            for arg in args.iter() {
                if arg.kind() == ValueKind::Map {
                    for k in arg.try_iter()? {
                        if let Some(ks) = k.as_str() {
                            let v = arg.get_item(&k).unwrap_or(Value::UNDEFINED);
                            map.insert(ks.to_string(), v);
                        }
                    }
                }
            }
            for k in kwargs.args() {
                let v: Value = kwargs.get(k)?;
                map.insert(k.to_string(), v);
            }
            Ok(Value::from(map))
        },
    );
    env.add_filter("from_json", |s: String| -> Result<Value, MiniJinjaError> {
        let parsed: serde_json::Value = serde_json::from_str(&s).map_err(|e| {
            MiniJinjaError::new(
                MiniJinjaErrorKind::InvalidOperation,
                format!("from_json parse error: {e}"),
            )
        })?;
        Ok(Value::from_serialize(&parsed))
    });

    env.add_template("chat", template)
        .map_err(|e| format!("jinja template syntax error: {e}"))?;
    let tmpl = env
        .get_template("chat")
        .map_err(|e| format!("jinja template lookup error: {e}"))?;

    let mut ctx: BTreeMap<&str, Value> = BTreeMap::new();
    ctx.insert("messages", Value::from_serialize(messages));
    ctx.insert(
        "add_generation_prompt",
        Value::from(opts.add_generation_prompt),
    );
    ctx.insert("bos_token", Value::from(opts.bos_token.unwrap_or("")));
    ctx.insert("eos_token", Value::from(opts.eos_token.unwrap_or("")));
    match opts.tools {
        Some(tools) if !tools.is_empty() => {
            ctx.insert("tools", Value::from_serialize(tools));
        }
        _ => {
            ctx.insert("tools", Value::from(()));
        }
    }
    if let Some(thinking) = opts.enable_thinking {
        ctx.insert("enable_thinking", Value::from(thinking));
    }
    if let Some(effort) = opts.reasoning_effort {
        ctx.insert("reasoning_effort", Value::from(effort));
    }

    let rendered = tmpl
        .render(Value::from(ctx))
        .map_err(|e| format!("jinja template render error: {e}"))?;
    if rendered.len() > MAX_JINJA_OUTPUT_BYTES {
        return Err(format!(
            "rendered chat prompt length {} exceeds safety cap {MAX_JINJA_OUTPUT_BYTES}",
            rendered.len()
        ));
    }

    let already_has_bos = rendered_prompt_has_bos(&rendered, opts.bos_token);
    Ok(FormattedPrompt {
        text: rendered,
        already_has_bos,
    })
}

/// Evaluates an optional raw GGUF `tokenizer.chat_template` via [`render_jinja_chat_template`],
/// falling back to `fallback_kind` ONLY when `template` is absent/empty or Jinja evaluation fails.
pub fn format_chat_prompt_with_template(
    template: Option<&str>,
    fallback_kind: ChatTemplateKind,
    messages: &[ChatMessage],
    opts: &ChatTemplateEvalOptions<'_>,
) -> FormattedPrompt {
    if let Some(tmpl) = template {
        if !tmpl.trim().is_empty() {
            if let Ok(prompt) = render_jinja_chat_template(tmpl, messages, opts) {
                return prompt;
            }
        }
    }
    format_chat_prompt_with_options(
        fallback_kind,
        messages,
        opts.add_generation_prompt,
        opts.enable_thinking,
    )
}

/// Evaluates the embedded `tokenizer.chat_template` from a parsed [`GgufHeader`] via pure-Rust
/// `minijinja` (populating `bos_token` / `eos_token` automatically from the header when not
/// overridden in `opts`), falling back cleanly to [`ChatTemplateKind::detect_from_header`] ONLY
/// when the GGUF omits `tokenizer.chat_template` or evaluation returns an error.
pub fn format_chat_prompt_from_header(
    header: &GgufHeader,
    messages: &[ChatMessage],
    opts: &ChatTemplateEvalOptions<'_>,
) -> FormattedPrompt {
    let fallback_kind = ChatTemplateKind::detect_from_header(header);
    let (hdr_bos, hdr_eos) = extract_bos_eos_tokens(header);
    let effective_opts = ChatTemplateEvalOptions {
        add_generation_prompt: opts.add_generation_prompt,
        bos_token: opts.bos_token.or(hdr_bos.as_deref()),
        eos_token: opts.eos_token.or(hdr_eos.as_deref()),
        tools: opts.tools,
        enable_thinking: opts.enable_thinking,
        reasoning_effort: opts.reasoning_effort,
        max_fuel: opts.max_fuel,
        max_recursion_depth: opts.max_recursion_depth,
    };
    format_chat_prompt_with_template(
        header.get_str("tokenizer.chat_template"),
        fallback_kind,
        messages,
        &effective_opts,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_templates_format_all_target_families() {
        let msgs = vec![
            ChatMessage {
                role: "system".to_string(),
                content: "Be concise.".to_string(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: "2+2?".to_string(),
            },
        ];
        let qwen = format_chat_prompt(ChatTemplateKind::ChatMl, &msgs, true);
        assert_eq!(
            qwen,
            "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n"
        );
        let llama = format_chat_prompt_with_options(ChatTemplateKind::Llama3, &msgs, true, None);
        assert!(llama.already_has_bos);
        assert!(llama.text.starts_with("<|begin_of_text|><|start_header_id|>system"));
        assert!(llama.text.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));
        let llama4 = format_chat_prompt_with_options(ChatTemplateKind::Llama4, &msgs, true, None);
        assert!(llama4.already_has_bos);
        assert!(llama4.text.contains("<|header_start|>user<|header_end|>\n\n2+2?<|eot|>"));
        let ds = format_chat_prompt_with_options(ChatTemplateKind::DeepSeek, &msgs, true, None);
        assert!(ds.already_has_bos);
        assert!(ds.text.contains("<｜User｜>2+2?<｜Assistant｜>"));
        let ds41 = format_chat_prompt_with_options(
            ChatTemplateKind::DeepSeekV4Think,
            &msgs,
            true,
            Some(false),
        );
        assert!(ds41.already_has_bos);
        assert!(ds41.text.ends_with("<｜Assistant｜></think>"));
        let glm = format_chat_prompt_with_options(ChatTemplateKind::Glm4, &msgs, true, None);
        assert!(glm.already_has_bos);
        assert!(glm.text.starts_with("[gMASK]<sop>"));
        assert!(glm.text.ends_with("<|assistant|>\n"));
        let muse = format_chat_prompt_with_options(ChatTemplateKind::MuseGlimmer, &msgs, true, None);
        assert!(!muse.already_has_bos);
        assert!(muse.text.contains("<|start|>user<|message|>2+2?<|eot|><|start|>assistant"));
    }

    #[test]
    fn detects_chat_template_for_deepseek41_mistral_and_llama() {
        use crate::header::{GgufHeader, GgufValue};
        use rustc_hash::FxHashMap;

        let make_hdr = |arch: &str| {
            let mut metadata = FxHashMap::default();
            metadata.insert(
                "general.architecture".to_string(),
                GgufValue::String(arch.to_string()),
            );
            GgufHeader {
                version: 3,
                alignment: 32,
                data_offset: 32,
                metadata,
                tensors: Vec::new(),
            }
        };

        assert_eq!(
            ChatTemplateKind::detect_from_header(&make_hdr("deepseek41")),
            ChatTemplateKind::DeepSeekV4Think
        );
        assert_eq!(
            ChatTemplateKind::detect_from_header(&make_hdr("DeepSeek41")),
            ChatTemplateKind::DeepSeekV4Think
        );
        assert_eq!(
            ChatTemplateKind::detect_from_header(&make_hdr("deepseek2")),
            ChatTemplateKind::DeepSeek
        );
        assert_eq!(
            ChatTemplateKind::detect_from_header(&make_hdr("muse-glimmer")),
            ChatTemplateKind::MuseGlimmer
        );
        assert_eq!(
            ChatTemplateKind::detect_from_header(&make_hdr("glm4moe")),
            ChatTemplateKind::Glm4
        );
        assert_eq!(
            ChatTemplateKind::detect_from_header(&make_hdr("mistral3")),
            ChatTemplateKind::Mistral
        );
        assert_eq!(
            ChatTemplateKind::detect_from_header(&make_hdr("mixtral")),
            ChatTemplateKind::Mistral
        );
        assert_eq!(
            ChatTemplateKind::detect_from_header(&make_hdr("llama4")),
            ChatTemplateKind::Llama4
        );
        assert_eq!(
            ChatTemplateKind::detect_from_header(&make_hdr("llama")),
            ChatTemplateKind::Llama3
        );
        assert_eq!(
            ChatTemplateKind::detect_from_header(&make_hdr("qwen3moe")),
            ChatTemplateKind::ChatMl
        );
    }

    #[test]
    fn evaluates_embedded_jinja2_chat_template_with_tools_bos_eos_and_pycompat() {
        use crate::header::{GgufHeader, GgufValue};
        use rustc_hash::FxHashMap;

        let tmpl = r#"{{ bos_token }}{% if tools %}<|tools|>{{ tools | tojson }}<|/tools|>{% endif %}{% for m in messages %}<|{{ m.role }}|>{{ m.content.strip() }}{{ eos_token }}{% endfor %}{% if add_generation_prompt %}<|assistant|>{% if enable_thinking is defined and enable_thinking is false %}<think></think>{% endif %}{% endif %}"#;

        let mut metadata = FxHashMap::default();
        metadata.insert(
            "general.architecture".to_string(),
            GgufValue::String("custom_novel_arch".to_string()),
        );
        metadata.insert(
            "tokenizer.chat_template".to_string(),
            GgufValue::String(tmpl.to_string()),
        );
        metadata.insert(
            "tokenizer.ggml.bos_token_id".to_string(),
            GgufValue::Uint32(0),
        );
        metadata.insert(
            "tokenizer.ggml.eos_token_id".to_string(),
            GgufValue::Uint32(1),
        );
        metadata.insert(
            "tokenizer.ggml.tokens".to_string(),
            GgufValue::Array(vec![
                GgufValue::String("<|bos|>".to_string()),
                GgufValue::String("<|eos|>".to_string()),
            ]),
        );
        let header = GgufHeader {
            version: 3,
            alignment: 32,
            data_offset: 32,
            metadata,
            tensors: Vec::new(),
        };

        let msgs = vec![ChatMessage {
            role: "user".to_string(),
            content: "  hello world  ".to_string(),
        }];
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": { "name": "get_weather" }
        })];
        let prompt = format_chat_prompt_from_header(
            &header,
            &msgs,
            &ChatTemplateEvalOptions {
                add_generation_prompt: true,
                tools: Some(&tools),
                enable_thinking: Some(false),
                ..ChatTemplateEvalOptions::default()
            },
        );
        assert!(prompt.already_has_bos);
        assert!(prompt.text.starts_with("<|bos|><|tools|>"));
        assert!(prompt.text.contains("get_weather"));
        assert!(prompt
            .text
            .ends_with("<|user|>hello world<|eos|><|assistant|><think></think>"));
    }

    #[test]
    fn jinja2_enforces_fuel_and_recursion_guards_and_falls_back_cleanly() {
        use crate::header::{GgufHeader, GgufValue};
        use rustc_hash::FxHashMap;

        let msgs = vec![ChatMessage {
            role: "user".to_string(),
            content: "ping".to_string(),
        }];

        // 1. Fuel exhaustion guard blocks runaway loops
        let runaway = "{% for i in range(10000) %}{% for j in range(10000) %}x{% endfor %}{% endfor %}";
        let err = render_jinja_chat_template(
            runaway,
            &msgs,
            &ChatTemplateEvalOptions {
                add_generation_prompt: true,
                max_fuel: Some(500),
                ..ChatTemplateEvalOptions::default()
            },
        )
        .unwrap_err();
        assert!(
            err.to_ascii_lowercase().contains("fuel") || err.to_ascii_lowercase().contains("out of"),
            "expected fuel error, got: {err}"
        );

        // 2. Recursion limit guard blocks infinite macro recursion
        let recursive = "{% macro rec(n) %}{{ rec(n + 1) }}{% endmacro %}{{ rec(0) }}";
        let rec_err = render_jinja_chat_template(
            recursive,
            &msgs,
            &ChatTemplateEvalOptions {
                add_generation_prompt: true,
                max_recursion_depth: Some(8),
                ..ChatTemplateEvalOptions::default()
            },
        )
        .unwrap_err();
        assert!(
            rec_err.to_ascii_lowercase().contains("recursion")
                || rec_err.to_ascii_lowercase().contains("limit")
                || rec_err.to_ascii_lowercase().contains("fuel"),
            "expected recursion guard error, got: {rec_err}"
        );

        // 3. Header with broken Jinja template falls back cleanly to detected family template
        let mut metadata = FxHashMap::default();
        metadata.insert(
            "general.architecture".to_string(),
            GgufValue::String("llama".to_string()),
        );
        metadata.insert(
            "tokenizer.chat_template".to_string(),
            GgufValue::String("{% if broken syntax".to_string()),
        );
        let broken_hdr = GgufHeader {
            version: 3,
            alignment: 32,
            data_offset: 32,
            metadata,
            tensors: Vec::new(),
        };
        let fb = format_chat_prompt_from_header(
            &broken_hdr,
            &msgs,
            &ChatTemplateEvalOptions {
                add_generation_prompt: true,
                ..ChatTemplateEvalOptions::default()
            },
        );
        assert!(fb.already_has_bos);
        assert!(fb.text.starts_with("<|begin_of_text|>"));

        // 4. Header omitting tokenizer.chat_template falls back cleanly to family template
        let mut no_tmpl_meta = FxHashMap::default();
        no_tmpl_meta.insert(
            "general.architecture".to_string(),
            GgufValue::String("qwen3".to_string()),
        );
        let no_tmpl_hdr = GgufHeader {
            version: 3,
            alignment: 32,
            data_offset: 32,
            metadata: no_tmpl_meta,
            tensors: Vec::new(),
        };
        let fb2 = format_chat_prompt_from_header(
            &no_tmpl_hdr,
            &msgs,
            &ChatTemplateEvalOptions {
                add_generation_prompt: true,
                ..ChatTemplateEvalOptions::default()
            },
        );
        assert_eq!(
            fb2.text,
            "<|im_start|>user\nping<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn jinja2_renders_deepseek_v41_dict_and_reasoning_effort_template() {
        // Exercises the exact Jinja2 idioms used by official `DeepSeek-V4.1-Flash-1214/chat_template.jinja`:
        // `dict(base, key=val)`, `reasoning_effort` effort_map, `enable_thinking`, `drop_thinking`,
        // `namespace(...)`, `m.get(...)`, and multi-turn assistant `</think>` / `<｜end▁of▁sentence｜>`.
        let tmpl = r#"{%- if enable_thinking is defined and enable_thinking is not none -%}
{%- set thinking_mode = "thinking" if enable_thinking else "chat" -%}
{%- else -%}
{%- set thinking_mode = "chat" if (reasoning_effort is defined and reasoning_effort == "none") else "thinking" -%}
{%- endif -%}
{%- if reasoning_effort is not defined or reasoning_effort is none -%}{%- set reasoning_effort = "high" -%}{%- endif -%}
{%- set effort_map = {"none": 75, "minimal": 50, "low": 50, "medium": 75, "high": 75, "xhigh": 75, "max": 100} -%}
{%- set budget = effort_map[reasoning_effort] -%}
{%- set mns = namespace(list=[]) -%}
{%- for msg in messages -%}
{%- if msg.role == "user" -%}
{%- set mns.list = mns.list + [dict(msg, content_blocks=[{"type": "text", "text": msg.content}])] -%}
{%- else -%}
{%- set mns.list = mns.list + [msg] -%}
{%- endif -%}
{%- endfor -%}
{%- set thinking = thinking_mode == "thinking" -%}
{{- "<｜begin▁of▁sentence｜>" -}}
{%- for m in mns.list -%}
{%- set idx = loop.index0 -%}
{%- if idx == 0 -%}
{%- if thinking or m.role == "system" -%}{{- "<｜System｜>" -}}{%- endif -%}
{%- if thinking -%}{{- "Reasoning Effort: " ~ budget ~ " (range 1-100, the higher the value, the more thorough the reasoning)\n\n" -}}{%- endif -%}
{%- endif -%}
{%- if m.role == "system" -%}
{{- m.content -}}
{%- elif m.role == "user" -%}
{{- "<｜User｜>" ~ m.content_blocks[0].text -}}
{%- elif m.role == "assistant" -%}
{{- m.content ~ "<｜end▁of▁sentence｜>" -}}
{%- endif -%}
{%- if loop.last and m.role == "user" and add_generation_prompt -%}
{{- "<｜Assistant｜>" ~ ("<think>" if thinking else "</think>") -}}
{%- elif not loop.last and m.role == "user" and mns.list[idx + 1].role == "assistant" -%}
{{- "<｜Assistant｜></think>" -}}
{%- endif -%}
{%- endfor -%}"#;

        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: "Hi".into(),
            },
            ChatMessage {
                role: "assistant".into(),
                content: "Hello!".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "What is 37 * 43?".into(),
            },
        ];

        let low = render_jinja_chat_template(
            tmpl,
            &msgs,
            &ChatTemplateEvalOptions {
                add_generation_prompt: true,
                bos_token: Some("<｜begin▁of▁sentence｜>"),
                eos_token: Some("<｜end▁of▁sentence｜>"),
                enable_thinking: Some(true),
                reasoning_effort: Some("low"),
                ..ChatTemplateEvalOptions::default()
            },
        )
        .expect("DeepSeek-V4.1 Jinja2 template with dict() and reasoning_effort must render");
        assert!(low.already_has_bos);
        assert_eq!(
            low.text,
            "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 50 (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>Hi<｜Assistant｜></think>Hello!<｜end▁of▁sentence｜><｜User｜>What is 37 * 43?<｜Assistant｜><think>"
        );

        let no_think = render_jinja_chat_template(
            tmpl,
            &msgs,
            &ChatTemplateEvalOptions {
                add_generation_prompt: true,
                bos_token: Some("<｜begin▁of▁sentence｜>"),
                eos_token: Some("<｜end▁of▁sentence｜>"),
                enable_thinking: Some(false),
                reasoning_effort: Some("none"),
                ..ChatTemplateEvalOptions::default()
            },
        )
        .expect("non-thinking mode must render");
        assert_eq!(
            no_think.text,
            "<｜begin▁of▁sentence｜><｜User｜>Hi<｜Assistant｜></think>Hello!<｜end▁of▁sentence｜><｜User｜>What is 37 * 43?<｜Assistant｜></think>"
        );

        // Optional local verification against real upstream DeepSeek-V4.1 & DeepSeek-V4 Jinja
        // templates when present in scratch/env during development.
        if let Ok(path) = std::env::var("OFLO_TEST_JINJA_PATH") {
            let real_tmpl = std::fs::read_to_string(&path).expect("read OFLO_TEST_JINJA_PATH");
            let out = render_jinja_chat_template(
                &real_tmpl,
                &msgs,
                &ChatTemplateEvalOptions {
                    add_generation_prompt: true,
                    bos_token: Some("<｜begin▁of▁sentence｜>"),
                    eos_token: Some("<｜end▁of▁sentence｜>"),
                    enable_thinking: Some(true),
                    reasoning_effort: Some("low"),
                    ..ChatTemplateEvalOptions::default()
                },
            )
            .expect("real upstream Jinja template must render without error");
            eprintln!("RENDERED({path}):\n{}", out.text);
            assert!(out.already_has_bos);
            assert!(out.text.ends_with("<｜Assistant｜><think>"));
        }
    }
}
