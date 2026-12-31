//! Chat template formatters for ChatML / Qwen3 / Qwen4, Llama-3/4, DeepSeek-V3/V4, and Mistral.

use crate::header::GgufHeader;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplateKind {
    ChatMl,
    Llama3,
    DeepSeek,
    Mistral,
}

impl ChatTemplateKind {
    /// Auto-detects template family from GGUF `tokenizer.chat_template` and `general.architecture`.
    pub fn detect_from_header(header: &GgufHeader) -> Self {
        if let Some(tmpl) = header.get_str("tokenizer.chat_template") {
            if tmpl.contains("<|im_start|>") {
                return Self::ChatMl;
            }
            if tmpl.contains("<|start_header_id|>") {
                return Self::Llama3;
            }
            if tmpl.contains("<｜User｜>") || tmpl.contains("<|User|>") {
                return Self::DeepSeek;
            }
            if tmpl.contains("[INST]") {
                return Self::Mistral;
            }
        }
        let arch = header
            .get_str("general.architecture")
            .unwrap_or("")
            .to_ascii_lowercase();
        if arch.contains("qwen") || arch.contains("glm") {
            Self::ChatMl
        } else if arch.contains("deepseek") {
            Self::DeepSeek
        } else if arch.contains("mistral") || arch.contains("mixtral") {
            Self::Mistral
        } else if arch.contains("llama") {
            Self::Llama3
        } else {
            Self::ChatMl
        }
    }
}

/// Formats a list of chat messages into a model-ready prompt string.
pub fn format_chat_prompt(
    kind: ChatTemplateKind,
    messages: &[ChatMessage],
    add_generation_prompt: bool,
) -> String {
    let mut out = String::new();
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
            }
        }
        ChatTemplateKind::Llama3 => {
            out.push_str("<|begin_of_text|>");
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
        ChatTemplateKind::DeepSeek => {
            out.push_str("<｜begin▁of▁sentence｜>");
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
    out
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
        let llama = format_chat_prompt(ChatTemplateKind::Llama3, &msgs, true);
        assert!(llama.starts_with("<|begin_of_text|><|start_header_id|>system"));
        assert!(llama.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));
        let ds = format_chat_prompt(ChatTemplateKind::DeepSeek, &msgs, true);
        assert!(ds.contains("<｜User｜>2+2?<｜Assistant｜>"));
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
            ChatTemplateKind::DeepSeek
        );
        assert_eq!(
            ChatTemplateKind::detect_from_header(&make_hdr("DeepSeek41")),
            ChatTemplateKind::DeepSeek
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
            ChatTemplateKind::Llama3
        );
        assert_eq!(
            ChatTemplateKind::detect_from_header(&make_hdr("qwen3moe")),
            ChatTemplateKind::ChatMl
        );
    }
}
