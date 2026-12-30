//! Fast BPE / SentencePiece tokenizer built directly from GGUF metadata, plus
//! zero-corruption [`StreamingUtf8Detokenizer`] for incremental token streaming.

use crate::header::{GgufHeader, GgufValue};
use crate::GgufError;
use rustc_hash::FxHashMap;
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerModelKind {
    /// Byte-level BPE (`gpt2`, Qwen3/Qwen4, Llama-3, DeepSeek-V3/V4).
    ByteLevelBpe,
    /// SentencePiece / Unigram (`llama`, Mixtral).
    SentencePiece,
}

/// Fast BPE / SPM tokenizer loaded straight from GGUF metadata.
#[derive(Debug, Clone)]
pub struct GgufTokenizer {
    pub kind: TokenizerModelKind,
    pub vocab: Vec<String>,
    pub scores: Vec<f32>,
    pub token_to_id: FxHashMap<String, i32>,
    pub merge_ranks: FxHashMap<(String, String), u32>,
    pub special_tokens: Vec<(String, i32)>,
    pub bos_token_id: Option<i32>,
    pub eos_token_id: i32,
    pub add_bos_token: bool,
    pub tokenizer_sha256: String,
    byte_to_unicode: [char; 256],
    unicode_to_byte: FxHashMap<char, u8>,
}

impl GgufTokenizer {
    /// Constructs a tokenizer from parsed GGUF header metadata.
    pub fn from_gguf_header(header: &GgufHeader) -> Result<Self, GgufError> {
        let model_str = header.get_str("tokenizer.ggml.model").unwrap_or("gpt2");
        let kind = if model_str.eq_ignore_ascii_case("llama") {
            TokenizerModelKind::SentencePiece
        } else {
            TokenizerModelKind::ByteLevelBpe
        };

        let raw_tokens = header
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_array)
            .ok_or_else(|| GgufError::Tokenizer("missing tokenizer.ggml.tokens".to_string()))?;

        let mut vocab = Vec::with_capacity(raw_tokens.len());
        let mut token_to_id =
            FxHashMap::with_capacity_and_hasher(raw_tokens.len(), Default::default());
        for (idx, val) in raw_tokens.iter().enumerate() {
            let s = val.as_str().unwrap_or("").to_string();
            token_to_id.entry(s.clone()).or_insert(idx as i32);
            vocab.push(s);
        }

        let scores: Vec<f32> = header
            .metadata
            .get("tokenizer.ggml.scores")
            .and_then(GgufValue::as_array)
            .map(|arr| arr.iter().map(|v| v.as_f32().unwrap_or(0.0)).collect())
            .unwrap_or_else(|| vec![0.0; vocab.len()]);

        let mut merge_ranks = FxHashMap::default();
        if let Some(merges) = header
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(GgufValue::as_array)
        {
            merge_ranks.reserve(merges.len());
            for (rank, m) in merges.iter().enumerate() {
                if let Some(s) = m.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        merge_ranks.insert((a.to_string(), b.to_string()), rank as u32);
                    }
                }
            }
        }

        let mut special_tokens = Vec::new();
        if let Some(types) = header
            .metadata
            .get("tokenizer.ggml.token_type")
            .and_then(GgufValue::as_array)
        {
            for (idx, tv) in types.iter().enumerate() {
                let t = tv.as_u32().unwrap_or(1);
                // GGML token_type 3 = CONTROL, 4 = USER_DEFINED
                if (t == 3 || t == 4) && !vocab[idx].is_empty() {
                    special_tokens.push((vocab[idx].clone(), idx as i32));
                }
            }
        }
        // Longest special tokens matched first
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let bos_token_id = header.get_u32("tokenizer.ggml.bos_token_id").map(|v| v as i32);
        let eos_token_id = header
            .get_u32("tokenizer.ggml.eos_token_id")
            .map(|v| v as i32)
            .unwrap_or(2);
        let add_bos_token = header
            .get_bool("tokenizer.ggml.add_bos_token")
            .unwrap_or(kind == TokenizerModelKind::SentencePiece);

        let tokenizer_sha256 = compute_vocab_sha256(&vocab, eos_token_id);
        let (byte_to_unicode, unicode_to_byte) = build_gpt2_byte_maps();

        Ok(Self {
            kind,
            vocab,
            scores,
            token_to_id,
            merge_ranks,
            special_tokens,
            bos_token_id,
            eos_token_id,
            add_bos_token,
            tokenizer_sha256,
            byte_to_unicode,
            unicode_to_byte,
        })
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Encodes `text` into token IDs (splitting on special control tokens first, then BPE/SPM).
    pub fn encode(&self, text: &str, add_special: bool) -> Vec<i32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        if add_special && self.add_bos_token {
            if let Some(bos) = self.bos_token_id {
                out.push(bos);
            }
        }
        if text.is_empty() {
            return out;
        }

        // Partition input around special tokens (e.g. <|im_start|>, <|im_end|>)
        let mut cursor = 0usize;
        while cursor < text.len() {
            if let Some((tok_len, tok_id)) = self.match_special_at(&text[cursor..]) {
                out.push(tok_id);
                cursor += tok_len;
                continue;
            }
            // Scan forward until next potential special token start
            let mut next = cursor + text[cursor..].chars().next().map_or(1, char::len_utf8);
            while next < text.len() && self.match_special_at(&text[next..]).is_none() {
                next += text[next..].chars().next().map_or(1, char::len_utf8);
            }
            let chunk = &text[cursor..next];
            match self.kind {
                TokenizerModelKind::ByteLevelBpe => self.encode_bpe_chunk(chunk, &mut out),
                TokenizerModelKind::SentencePiece => {
                    self.encode_spm_chunk(chunk, cursor == 0, &mut out);
                }
            }
            cursor = next;
        }

        out
    }

    /// Decodes a full token ID slice into a UTF-8 `String`.
    pub fn decode(&self, tokens: &[i32]) -> String {
        let mut detok = StreamingUtf8Detokenizer::new();
        let mut out = String::new();
        for &tok in tokens {
            out.push_str(&detok.push_token(self, tok));
        }
        out.push_str(&detok.flush_lossy());
        out
    }

    /// Appends raw decoded bytes of a single token ID into `buf`.
    pub fn token_to_bytes(&self, token_id: i32, buf: &mut Vec<u8>) {
        let Some(piece) = self.vocab.get(token_id as usize) else {
            return;
        };
        match self.kind {
            TokenizerModelKind::ByteLevelBpe => {
                // Control/special tokens emit literal UTF-8
                if self.special_tokens.iter().any(|(_, id)| *id == token_id) {
                    buf.extend_from_slice(piece.as_bytes());
                    return;
                }
                for ch in piece.chars() {
                    if let Some(&b) = self.unicode_to_byte.get(&ch) {
                        buf.push(b);
                    } else {
                        let mut tmp = [0u8; 4];
                        buf.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                    }
                }
            }
            TokenizerModelKind::SentencePiece => {
                if piece.starts_with("<0x") && piece.ends_with('>') && piece.len() == 6 {
                    if let Ok(b) = u8::from_str_radix(&piece[3..5], 16) {
                        buf.push(b);
                        return;
                    }
                }
                let replaced = piece.replace('\u{2581}', " ");
                buf.extend_from_slice(replaced.as_bytes());
            }
        }
    }

    fn match_special_at(&self, s: &str) -> Option<(usize, i32)> {
        // Fast reject: standard special tokens start with '<' or '['
        let first = s.as_bytes().first().copied()?;
        if first != b'<' && first != b'[' {
            return None;
        }
        for (tok, id) in &self.special_tokens {
            if s.starts_with(tok.as_str()) {
                return Some((tok.len(), *id));
            }
        }
        None
    }

    fn encode_bpe_chunk(&self, chunk: &str, out: &mut Vec<i32>) {
        // Split on whitespace boundaries keeping leading space attached (GPT-2/Qwen pre-tokenization)
        let bytes = chunk.as_bytes();
        let mut start = 0usize;
        while start < bytes.len() {
            let mut end = start + 1;
            if bytes[start] == b' ' {
                while end < bytes.len() && !bytes[end].is_ascii_whitespace() {
                    end += 1;
                }
            } else if bytes[start].is_ascii_whitespace() {
                while end < bytes.len() && bytes[end].is_ascii_whitespace() {
                    end += 1;
                }
            } else {
                while end < bytes.len() && !bytes[end].is_ascii_whitespace() {
                    end += 1;
                }
            }
            self.bpe_word(&bytes[start..end], out);
            start = end;
        }
    }

    fn bpe_word(&self, word_bytes: &[u8], out: &mut Vec<i32>) {
        let mut syms: Vec<String> = word_bytes
            .iter()
            .map(|&b| self.byte_to_unicode[b as usize].to_string())
            .collect();

        if !self.merge_ranks.is_empty() {
            while syms.len() >= 2 {
                let mut best_rank = u32::MAX;
                let mut best_pos = usize::MAX;
                for i in 0..syms.len() - 1 {
                    if let Some(&rank) = self
                        .merge_ranks
                        .get(&(syms[i].clone(), syms[i + 1].clone()))
                    {
                        if rank < best_rank {
                            best_rank = rank;
                            best_pos = i;
                        }
                    }
                }
                if best_pos == usize::MAX {
                    break;
                }
                let right = syms.remove(best_pos + 1);
                syms[best_pos].push_str(&right);
            }
        } else {
            // Greedy longest-match fallback when merges table is omitted
            let mut i = 0;
            while i < syms.len() {
                let mut best_end = i + 1;
                let mut cand = String::new();
                for (j, sym) in syms.iter().enumerate().skip(i) {
                    cand.push_str(sym);
                    if self.token_to_id.contains_key(&cand) {
                        best_end = j + 1;
                    }
                }
                let merged: String = syms[i..best_end].concat();
                if let Some(&id) = self.token_to_id.get(&merged) {
                    out.push(id);
                }
                i = best_end;
            }
            return;
        }

        for sym in syms {
            if let Some(&id) = self.token_to_id.get(&sym) {
                out.push(id);
            } else {
                // Byte fallback
                for ch in sym.chars() {
                    let s = ch.to_string();
                    if let Some(&id) = self.token_to_id.get(&s) {
                        out.push(id);
                    }
                }
            }
        }
    }

    fn encode_spm_chunk(&self, chunk: &str, is_start: bool, out: &mut Vec<i32>) {
        let mut normalized = String::with_capacity(chunk.len() + 3);
        if is_start && !chunk.starts_with(' ') {
            normalized.push('\u{2581}');
        }
        for ch in chunk.chars() {
            if ch == ' ' {
                normalized.push('\u{2581}');
            } else {
                normalized.push(ch);
            }
        }

        let mut syms: Vec<String> = normalized.chars().map(|c| c.to_string()).collect();
        while syms.len() >= 2 {
            let mut best_score = f32::NEG_INFINITY;
            let mut best_pos = usize::MAX;
            for i in 0..syms.len() - 1 {
                let mut merged = String::with_capacity(syms[i].len() + syms[i + 1].len());
                merged.push_str(&syms[i]);
                merged.push_str(&syms[i + 1]);
                if let Some(&id) = self.token_to_id.get(&merged) {
                    let sc = self.scores.get(id as usize).copied().unwrap_or(0.0);
                    if sc > best_score {
                        best_score = sc;
                        best_pos = i;
                    }
                }
            }
            if best_pos == usize::MAX {
                break;
            }
            let right = syms.remove(best_pos + 1);
            syms[best_pos].push_str(&right);
        }

        for sym in syms {
            if let Some(&id) = self.token_to_id.get(&sym) {
                out.push(id);
            } else {
                for &b in sym.as_bytes() {
                    let hex_tok = format!("<0x{b:02X}>");
                    if let Some(&id) = self.token_to_id.get(&hex_tok) {
                        out.push(id);
                    }
                }
            }
        }
    }
}

/// Zero-corruption incremental UTF-8 detokenizer buffering incomplete multi-byte
/// UTF-8 sequences across token boundaries.
#[derive(Debug, Default, Clone)]
pub struct StreamingUtf8Detokenizer {
    pending: Vec<u8>,
}

impl StreamingUtf8Detokenizer {
    pub fn new() -> Self {
        Self {
            pending: Vec::with_capacity(16),
        }
    }

    /// Appends one generated token and returns the longest complete valid UTF-8 prefix.
    pub fn push_token(&mut self, tokenizer: &GgufTokenizer, token_id: i32) -> String {
        tokenizer.token_to_bytes(token_id, &mut self.pending);
        self.drain_valid_utf8()
    }

    /// Flushes any trailing bytes at end-of-stream (lossy if truncated).
    pub fn flush_lossy(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }

    fn drain_valid_utf8(&mut self) -> String {
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid_up_to = e.valid_up_to();
                    if valid_up_to > 0 {
                        out.push_str(
                            std::str::from_utf8(&self.pending[..valid_up_to]).unwrap_or(""),
                        );
                        self.pending.drain(..valid_up_to);
                    }
                    match e.error_len() {
                        None => {
                            // Incomplete trailing multi-byte UTF-8 sequence: wait for next token!
                            break;
                        }
                        Some(invalid_len) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..invalid_len);
                        }
                    }
                }
            }
        }
        out
    }
}

fn compute_vocab_sha256(vocab: &[String], eos_token_id: i32) -> String {
    let mut h = Sha256::new();
    h.update((vocab.len() as u64).to_le_bytes());
    h.update(eos_token_id.to_le_bytes());
    for piece in vocab {
        h.update(piece.as_bytes());
        h.update([0xFF]);
    }
    let digest = h.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

fn build_gpt2_byte_maps() -> ([char; 256], FxHashMap<char, u8>) {
    let mut is_printable = [false; 256];
    for p in &mut is_printable[33..=126] {
        *p = true;
    }
    for p in &mut is_printable[161..=172] {
        *p = true;
    }
    for p in &mut is_printable[174..=255] {
        *p = true;
    }

    let mut b2u = ['\0'; 256];
    let mut u2b = FxHashMap::with_capacity_and_hasher(256, Default::default());
    let mut next_extra = 256u32;
    for b in 0..256usize {
        let ch = if is_printable[b] {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(next_extra).unwrap();
            next_extra += 1;
            c
        };
        b2u[b] = ch;
        u2b.insert(ch, b as u8);
    }
    (b2u, u2b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shards::GgufModel;
    use std::path::Path;

    #[test]
    fn streaming_utf8_detokenizer_handles_split_emoji() {
        let (b2u, u2b) = build_gpt2_byte_maps();
        // Split 4-byte UTF-8 rocket emoji 🚀 (F0 9F 9A 80) across two tokens
        let t0: String = [0xF0u8, 0x9F].iter().map(|&b| b2u[b as usize]).collect();
        let t1: String = [0x9Au8, 0x80].iter().map(|&b| b2u[b as usize]).collect();
        let vocab = vec![t0, t1];
        let tok = GgufTokenizer {
            kind: TokenizerModelKind::ByteLevelBpe,
            token_to_id: vocab
                .iter()
                .enumerate()
                .map(|(i, s)| (s.clone(), i as i32))
                .collect(),
            vocab,
            scores: vec![0.0; 2],
            merge_ranks: FxHashMap::default(),
            special_tokens: Vec::new(),
            bos_token_id: None,
            eos_token_id: 0,
            add_bos_token: false,
            tokenizer_sha256: String::new(),
            byte_to_unicode: b2u,
            unicode_to_byte: u2b,
        };

        let mut detok = StreamingUtf8Detokenizer::new();
        assert_eq!(detok.push_token(&tok, 0), ""); // Buffered cleanly, no replacement char!
        assert_eq!(detok.push_token(&tok, 1), "🚀");
        assert_eq!(detok.flush_lossy(), "");
    }

    #[test]
    fn live_qwen4_bpe_tokenizer_roundtrips_prompt() {
        let path = Path::new(
            r"D:\OfloClusterWorker\model-cache\sha2567ba9983ad09ee581bd1bd2722d915570b0b1639bf0034cfdbcae944c17f04265",
        );
        if !path.exists() {
            return;
        }
        let model = GgufModel::open(path).unwrap();
        let tok = GgufTokenizer::from_gguf_header(&model.primary_header).unwrap();
        assert!(tok.vocab_size() > 100_000);
        let text = "Hello world! fn main() { println!(\"Oflo v8\"); }";
        let ids = tok.encode(text, false);
        assert!(!ids.is_empty());
        let decoded = tok.decode(&ids);
        assert_eq!(decoded, text);
    }
}
