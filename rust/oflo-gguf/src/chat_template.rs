//! Chat template formatters for ChatML / Qwen2-4, Llama-3/4, DeepSeek-V3/V4/V4.1,
//! Muse-Glimmer, GLM-4/4.5-Air, Gemma, and Mistral/Mixtral.

use crate::header::GgufHeader;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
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
}
