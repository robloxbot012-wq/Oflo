//! Sub-millisecond Double-Array Trie / flat `PairMergeTable` BPE & SentencePiece
//! tokenizer built directly from GGUF metadata, plus zero-allocation
//! [`StreamingUtf8Detokenizer`] for incremental token streaming.

use crate::header::{GgufHeader, GgufValue};
use crate::GgufError;
use rustc_hash::FxHashMap;
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerModelKind {
    /// Byte-level BPE (`gpt2`, Qwen2/3/4, Llama-3, DeepSeek-V3/V4).
    ByteLevelBpe,
    /// SentencePiece / Unigram (`llama`, Mixtral).
    SentencePiece,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreTokenizerKind {
    /// Qwen2 / Qwen3 / Qwen4 / DeepSeek-R1-Qwen (`\p{N}` single-digit split).
    Qwen2,
    /// Llama-3 / GLM-4 (`\p{N}{1,3}` up to 3-digit split).
    Llama3,
    /// DeepSeek-V3 / V3.1 / V3.2 / V4 / V4.1 (`LLAMA_VOCAB_PRE_TYPE_DEEPSEEK3_LLM`):
    /// isolated `\p{N}{1,3}`, isolated `[一-龥぀-ゟ゠-ヿ]+`, then ASCII-punct+ASCII-alpha,
    /// optional-non-punct-prefix+letters, optional-space+punct+crlf, and whitespace rules.
    DeepSeek3,
    /// Classic GPT-2 (`'s|'t|...| ?\p{L}+| ?\p{N}+|...`).
    Gpt2,
}

/// Sentinel for an empty slot in [`PairMergeTable`].
const PAIR_EMPTY_KEY: u64 = u64::MAX;

/// Sentinel for an unoccupied slot in [`DoubleArrayTrie::check`].
const DAT_FREE_CHECK: i32 = i32::MIN;

/// Threshold (in bytes/symbols) above which BPE switches from L1-resident
/// cached-neighbor linear scan to `O(m log m)` doubly-linked-list + min-heap.
const BPE_HEAP_THRESHOLD: usize = 64;

/// Maximum entries retained in the per-call pre-tokenization piece cache so it
/// stays L1/L2 resident even on 32K–128K prompts.
const PIECE_CACHE_MAX_ENTRIES: usize = 16_384;

/// Flat open-addressed power-of-2 hash table mapping `(left_id, right_id)` to
/// `(rank, merged_id)` with interleaved 16-byte cache-line-friendly entries.
#[derive(Debug, Clone, Default)]
struct PairMergeTable {
    /// `(key, val)` where `key = (left << 32) | right` and `val = (rank << 32) | merged`.
    entries: Vec<(u64, u64)>,
    mask: usize,
    shift: u32,
    len: usize,
}

impl PairMergeTable {
    fn with_expected_len(expected: usize) -> Self {
        if expected == 0 {
            return Self::default();
        }
        // Keep load factor <= 0.50 (average probe ~1.45) for single-cache-line hits.
        let cap = (expected.saturating_mul(2)).next_power_of_two().max(16);
        let shift = 64 - cap.trailing_zeros();
        Self {
            entries: vec![(PAIR_EMPTY_KEY, 0); cap],
            mask: cap - 1,
            shift,
            len: 0,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    fn slot_index(&self, key: u64) -> usize {
        // Fibonacci / golden-ratio 64-bit multiplicative hash (2 cycles on Zen 5).
        ((key.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> self.shift) as usize
    }

    #[inline]
    fn insert(&mut self, left: u32, right: u32, rank: u32, merged: u32) {
        if self.entries.is_empty() {
            return;
        }
        let key = ((left as u64) << 32) | (right as u64);
        let val = ((rank as u64) << 32) | (merged as u64);
        let mut idx = self.slot_index(key);
        loop {
            let entry_key = self.entries[idx].0;
            if entry_key == PAIR_EMPTY_KEY {
                self.entries[idx] = (key, val);
                self.len += 1;
                return;
            }
            if entry_key == key {
                // Keep the earliest (lowest-rank) merge entry on duplicates.
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn get(&self, left: u32, right: u32) -> Option<(u32, u32)> {
        if self.entries.is_empty() {
            return None;
        }
        let key = ((left as u64) << 32) | (right as u64);
        let mut idx = self.slot_index(key);
        loop {
            let (entry_key, entry_val) = self.entries[idx];
            if entry_key == key {
                return Some(((entry_val >> 32) as u32, entry_val as u32));
            }
            if entry_key == PAIR_EMPTY_KEY {
                return None;
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

/// Compact Double-Array Trie for O(len) longest-match special token recognition
/// plus 256-bit first-byte filter and single-byte SWAR scan acceleration.
#[derive(Debug, Clone, Default)]
struct DoubleArrayTrie {
    base: Vec<i32>,
    check: Vec<i32>,
    value: Vec<i32>,
    first_byte_mask: [u64; 4],
    single_first_byte: Option<u8>,
}

struct TempTrieNode {
    value: i32,
    children: Vec<(u8, usize)>,
}

impl DoubleArrayTrie {
    fn build(entries: &[(String, i32)]) -> Self {
        let mut first_byte_mask = [0u64; 4];
        let mut temp: Vec<TempTrieNode> = vec![TempTrieNode {
            value: -1,
            children: Vec::new(),
        }];
        let mut inserted = 0usize;

        for (tok, id) in entries {
            let bytes = tok.as_bytes();
            if bytes.is_empty() {
                continue;
            }
            inserted += 1;
            let fb = bytes[0];
            first_byte_mask[(fb >> 6) as usize] |= 1u64 << (fb & 63);
            let mut cur = 0usize;
            for &b in bytes {
                if let Some(&(_, next)) = temp[cur].children.iter().find(|&&(c, _)| c == b) {
                    cur = next;
                } else {
                    let next = temp.len();
                    temp.push(TempTrieNode {
                        value: -1,
                        children: Vec::new(),
                    });
                    temp[cur].children.push((b, next));
                    cur = next;
                }
            }
            if temp[cur].value < 0 {
                temp[cur].value = *id;
            }
        }

        if inserted == 0 {
            return Self::default();
        }

        for node in &mut temp {
            node.children.sort_unstable_by_key(|&(c, _)| c);
        }

        // Determine if all special tokens share one leading byte (e.g. `<` on Qwen4/Llama3).
        let mut single_first_byte = None;
        let total_bits: u32 = first_byte_mask.iter().map(|w| w.count_ones()).sum();
        if total_bits == 1 {
            for (word_idx, &w) in first_byte_mask.iter().enumerate() {
                if w != 0 {
                    single_first_byte = Some((word_idx * 64 + w.trailing_zeros() as usize) as u8);
                    break;
                }
            }
        }

        let init_cap = (temp.len() * 2 + 256).max(512);
        let mut base = vec![-1i32; init_cap];
        let mut check = vec![DAT_FREE_CHECK; init_cap];
        let mut value = vec![-1i32; init_cap];
        // Root state 0 is permanently occupied.
        check[0] = -1;
        value[0] = temp[0].value;

        let mut first_free = 1usize;
        let mut queue = std::collections::VecDeque::with_capacity(temp.len());
        queue.push_back((0usize, 0usize));

        while let Some((t_idx, state)) = queue.pop_front() {
            let children = &temp[t_idx].children;
            if children.is_empty() {
                continue;
            }
            let first_c = children[0].0 as usize;
            let last_c = children[children.len() - 1].0 as usize;

            // Require b >= 1 so `b + c >= 1` never collides with root state 0.
            let mut b = first_free.saturating_sub(first_c).max(1);
            loop {
                let needed = b + last_c + 1;
                if needed > check.len() {
                    let new_len = needed.next_power_of_two();
                    base.resize(new_len, -1);
                    check.resize(new_len, DAT_FREE_CHECK);
                    value.resize(new_len, -1);
                }
                let mut fits = true;
                for &(c, _) in children {
                    if check[b + c as usize] != DAT_FREE_CHECK {
                        fits = false;
                        break;
                    }
                }
                if fits {
                    break;
                }
                b += 1;
            }

            base[state] = b as i32;
            for &(c, child_t_idx) in children {
                let next = b + c as usize;
                check[next] = state as i32;
                value[next] = temp[child_t_idx].value;
                queue.push_back((child_t_idx, next));
            }
            while first_free < check.len() && check[first_free] != DAT_FREE_CHECK {
                first_free += 1;
            }
        }

        // Trim trailing free slots for compact L1 residency.
        let mut used_len = check.len();
        while used_len > 1 && check[used_len - 1] == DAT_FREE_CHECK {
            used_len -= 1;
        }
        base.truncate(used_len);
        check.truncate(used_len);
        value.truncate(used_len);

        Self {
            base,
            check,
            value,
            first_byte_mask,
            single_first_byte,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.base.is_empty()
    }

    #[inline(always)]
    fn could_start(&self, b: u8) -> bool {
        (self.first_byte_mask[(b >> 6) as usize] & (1u64 << (b & 63))) != 0
    }

    #[inline]
    fn find_next_candidate(&self, bytes: &[u8], start: usize) -> Option<usize> {
        if let Some(fb) = self.single_first_byte {
            return find_byte(&bytes[start..], fb).map(|rel| start + rel);
        }
        for (rel, &b) in bytes[start..].iter().enumerate() {
            if self.could_start(b) {
                return Some(start + rel);
            }
        }
        None
    }

    #[inline]
    fn longest_match(&self, bytes: &[u8]) -> Option<(usize, i32)> {
        if self.base.is_empty() || bytes.is_empty() || !self.could_start(bytes[0]) {
            return None;
        }
        let mut state = 0usize;
        let mut best: Option<(usize, i32)> = None;
        for (i, &c) in bytes.iter().enumerate() {
            let b = self.base[state];
            if b < 0 {
                break;
            }
            let next = (b as usize) + (c as usize);
            if next >= self.check.len() || self.check[next] != state as i32 {
                break;
            }
            state = next;
            let val = self.value[state];
            if val >= 0 {
                best = Some((i + 1, val));
            }
        }
        best
    }
}

/// Safe SWAR 8-byte-at-a-time byte search for single-prefix special token scanning.
#[inline]
fn find_byte(haystack: &[u8], needle: u8) -> Option<usize> {
    let len = haystack.len();
    let mut i = 0usize;
    if len >= 8 {
        let splat = u64::from_ne_bytes([needle; 8]);
        const LO: u64 = 0x0101_0101_0101_0101;
        const HI: u64 = 0x8080_8080_8080_8080;
        while i + 8 <= len {
            let chunk = u64::from_ne_bytes([
                haystack[i],
                haystack[i + 1],
                haystack[i + 2],
                haystack[i + 3],
                haystack[i + 4],
                haystack[i + 5],
                haystack[i + 6],
                haystack[i + 7],
            ]);
            let x = chunk ^ splat;
            if (x.wrapping_sub(LO) & !x & HI) != 0 {
                for (off, &b) in haystack[i..i + 8].iter().enumerate() {
                    if b == needle {
                        return Some(i + off);
                    }
                }
            }
            i += 8;
        }
    }
    while i < len {
        if haystack[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

// ASCII character classes for branch-minimal Qwen2/Qwen4/Llama3/GPT-2 pre-tokenization.
const CLS_PUNCT: u8 = 0;
const CLS_LETTER: u8 = 1;
const CLS_DIGIT: u8 = 2;
const CLS_SPACE: u8 = 3;
const CLS_NEWLINE: u8 = 4;
const CLS_OTHER_WS: u8 = 5;

const ASCII_CLASS: [u8; 128] = {
    let mut lut = [CLS_PUNCT; 128];
    let mut i = 0usize;
    while i < 128 {
        let b = i as u8;
        lut[i] = if (b >= b'A' && b <= b'Z') || (b >= b'a' && b <= b'z') {
            CLS_LETTER
        } else if b >= b'0' && b <= b'9' {
            CLS_DIGIT
        } else if b == b' ' {
            CLS_SPACE
        } else if b == b'\r' || b == b'\n' {
            CLS_NEWLINE
        } else if b == b'\t' || b == 0x0B || b == 0x0C {
            CLS_OTHER_WS
        } else {
            CLS_PUNCT
        };
        i += 1;
    }
    lut
};

#[inline(always)]
fn is_ascii_ws(cls: u8) -> bool {
    cls >= CLS_SPACE
}

#[inline(always)]
fn is_unicode_letter(ch: char) -> bool {
    ch.is_alphabetic() && !ch.is_numeric()
}

#[inline(always)]
fn is_unicode_number(ch: char) -> bool {
    ch.is_numeric()
}

#[inline(always)]
fn is_unicode_punct(ch: char) -> bool {
    !ch.is_whitespace() && !is_unicode_letter(ch) && !is_unicode_number(ch)
}

#[inline(always)]
fn is_dsv3_cjk(ch: char) -> bool {
    matches!(ch, '\u{4E00}'..='\u{9FA5}' | '\u{3040}'..='\u{309F}' | '\u{30A0}'..='\u{30FF}')
}

#[inline(always)]
fn is_unicode_combining_mark(ch: char) -> bool {
    matches!(
        ch,
        '\u{0300}'..='\u{036F}'
            | '\u{0483}'..='\u{0489}'
            | '\u{0591}'..='\u{05BD}'
            | '\u{05BF}'
            | '\u{05C1}'..='\u{05C2}'
            | '\u{05C4}'..='\u{05C5}'
            | '\u{05C7}'
            | '\u{0610}'..='\u{061A}'
            | '\u{064B}'..='\u{065F}'
            | '\u{0670}'
            | '\u{06D6}'..='\u{06DC}'
            | '\u{06DF}'..='\u{06E4}'
            | '\u{06E7}'..='\u{06E8}'
            | '\u{06EA}'..='\u{06ED}'
            | '\u{1AB0}'..='\u{1AFF}'
            | '\u{1DC0}'..='\u{1DFF}'
            | '\u{20D0}'..='\u{20FF}'
            | '\u{FE00}'..='\u{FE0F}'
            | '\u{FE20}'..='\u{FE2F}'
    )
}

#[inline(always)]
fn is_dsv3_letter_or_mark(ch: char) -> bool {
    !is_dsv3_cjk(ch) && (is_unicode_letter(ch) || is_unicode_combining_mark(ch))
}

#[inline(always)]
fn is_dsv3_punct_or_symbol(ch: char) -> bool {
    if ch.is_ascii() {
        (ch as u8).is_ascii_punctuation()
    } else {
        !ch.is_whitespace()
            && !ch.is_control()
            && !is_unicode_letter(ch)
            && !is_unicode_combining_mark(ch)
            && !is_unicode_number(ch)
    }
}

#[inline]
fn next_pretoken_end_deepseek3(s: &str, bytes: &[u8], i: usize) -> usize {
    let len = bytes.len();
    let b = bytes[i];

    // Stage 1 (Isolated): \p{N}{1,3}
    if b < 128 {
        if ASCII_CLASS[b as usize] == CLS_DIGIT {
            return scan_digits(s, bytes, i + 1, 2);
        }
    } else {
        let (ch, clen) = decode_char_at(s, i);
        if is_unicode_number(ch) {
            return scan_digits(s, bytes, i + clen, 2);
        }
        // Stage 2 (Isolated): [一-龥぀-ゟ゠-ヿ]+
        if is_dsv3_cjk(ch) {
            let mut j = i + clen;
            while j < len && bytes[j] >= 128 {
                let (c2, l2) = decode_char_at(s, j);
                if is_dsv3_cjk(c2) {
                    j += l2;
                } else {
                    break;
                }
            }
            return j;
        }
    }

    // Helper: check whether `pos` hits a Stage 1 (digit) or Stage 2 (CJK) boundary.
    let is_stage12_boundary = |pos: usize| -> bool {
        if pos >= len {
            return true;
        }
        let cb = bytes[pos];
        if cb < 128 {
            ASCII_CLASS[cb as usize] == CLS_DIGIT
        } else {
            let (c2, _) = decode_char_at(s, pos);
            is_unicode_number(c2) || is_dsv3_cjk(c2)
        }
    };

    // Stage 3 Branch 1: [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
    if b.is_ascii_punctuation() && i + 1 < len && bytes[i + 1].is_ascii_alphabetic() {
        let mut j = i + 2;
        while j < len && bytes[j].is_ascii_alphabetic() {
            j += 1;
        }
        return j;
    }

    let scan_dsv3_letters = |mut j: usize| -> usize {
        while j < len {
            let cb = bytes[j];
            if cb < 128 {
                if ASCII_CLASS[cb as usize] == CLS_LETTER {
                    j += 1;
                } else {
                    break;
                }
            } else {
                let (c2, l2) = decode_char_at(s, j);
                if is_dsv3_letter_or_mark(c2) {
                    j += l2;
                } else {
                    break;
                }
            }
        }
        j
    };

    let scan_dsv3_punct = |mut j: usize| -> usize {
        while j < len {
            let cb = bytes[j];
            if cb < 128 {
                if cb.is_ascii_punctuation() {
                    j += 1;
                } else {
                    break;
                }
            } else {
                let (c2, l2) = decode_char_at(s, j);
                if is_dsv3_punct_or_symbol(c2) {
                    j += l2;
                } else {
                    break;
                }
            }
        }
        while j < len && (bytes[j] == b'\r' || bytes[j] == b'\n') {
            j += 1;
        }
        j
    };

    // Stage 3 Branch 2: [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
    let (ch0, clen0) = if b < 128 {
        (b as char, 1usize)
    } else {
        decode_char_at(s, i)
    };
    if is_dsv3_letter_or_mark(ch0) {
        return scan_dsv3_letters(i + clen0);
    }
    if ch0 != '\r'
        && ch0 != '\n'
        && !is_dsv3_punct_or_symbol(ch0)
        && i + clen0 < len
        && !is_stage12_boundary(i + clen0)
    {
        let nb = bytes[i + clen0];
        if nb < 128 {
            if ASCII_CLASS[nb as usize] == CLS_LETTER {
                return scan_dsv3_letters(i + clen0 + 1);
            }
        } else {
            let (nch, nlen) = decode_char_at(s, i + clen0);
            if is_dsv3_letter_or_mark(nch) {
                return scan_dsv3_letters(i + clen0 + nlen);
            }
        }
    }

    // Stage 3 Branch 3: ` ?[\p{P}\p{S}]+[\r\n]*`
    if is_dsv3_punct_or_symbol(ch0) {
        return scan_dsv3_punct(i + clen0);
    }
    if b == b' ' && i + 1 < len && !is_stage12_boundary(i + 1) {
        let nb = bytes[i + 1];
        let next_is_ps = if nb < 128 {
            nb.is_ascii_punctuation()
        } else {
            is_dsv3_punct_or_symbol(decode_char_at(s, i + 1).0)
        };
        if next_is_ps {
            return scan_dsv3_punct(i + 1);
        }
    }

    // Stage 3 Branch 4: `\s*[\r\n]+|\s+(?!\S)|\s+` (bounded by Stage 1/2 isolated segment!)
    if ch0.is_whitespace() {
        let mut j = i;
        let mut last_nl_end = i;
        let mut prev_ws_start = i;
        while j < len {
            let cb = bytes[j];
            if cb < 128 {
                let ccls = ASCII_CLASS[cb as usize];
                if !is_ascii_ws(ccls) {
                    break;
                }
                prev_ws_start = j;
                j += 1;
                if ccls == CLS_NEWLINE {
                    last_nl_end = j;
                }
            } else {
                let (wch, wlen) = decode_char_at(s, j);
                if !wch.is_whitespace() {
                    break;
                }
                prev_ws_start = j;
                j += wlen;
            }
        }
        if last_nl_end > i {
            return last_nl_end;
        }
        // Only split off the trailing whitespace char if the next char is in the SAME Stage 3
        // subslice (not EOF and not a Stage 1 digit or Stage 2 CJK boundary!).
        if !is_stage12_boundary(j) && prev_ws_start > i {
            return prev_ws_start;
        }
        return j;
    }

    i + clen0
}

#[inline(always)]
fn decode_char_at(s: &str, idx: usize) -> (char, usize) {
    let ch = s[idx..].chars().next().unwrap_or('\0');
    (ch, ch.len_utf8())
}

#[inline]
fn scan_letters(s: &str, bytes: &[u8], mut j: usize) -> usize {
    let len = bytes.len();
    while j < len {
        let b = bytes[j];
        if b < 128 {
            if ASCII_CLASS[b as usize] == CLS_LETTER {
                j += 1;
            } else {
                break;
            }
        } else {
            let (ch, clen) = decode_char_at(s, j);
            if is_unicode_letter(ch) {
                j += clen;
            } else {
                break;
            }
        }
    }
    j
}

#[inline]
fn scan_digits(s: &str, bytes: &[u8], mut j: usize, max_count: usize) -> usize {
    let len = bytes.len();
    let mut count = 0usize;
    while j < len && count < max_count {
        let b = bytes[j];
        if b < 128 {
            if ASCII_CLASS[b as usize] == CLS_DIGIT {
                j += 1;
                count += 1;
            } else {
                break;
            }
        } else {
            let (ch, clen) = decode_char_at(s, j);
            if is_unicode_number(ch) {
                j += clen;
                count += 1;
            } else {
                break;
            }
        }
    }
    j
}

#[inline]
fn scan_punct(s: &str, bytes: &[u8], mut j: usize) -> usize {
    let len = bytes.len();
    while j < len {
        let b = bytes[j];
        if b < 128 {
            if ASCII_CLASS[b as usize] == CLS_PUNCT {
                j += 1;
            } else {
                break;
            }
        } else {
            let (ch, clen) = decode_char_at(s, j);
            if is_unicode_punct(ch) {
                j += clen;
            } else {
                break;
            }
        }
    }
    j
}

#[inline]
fn match_contraction(bytes: &[u8], i: usize, case_insensitive: bool) -> usize {
    let rem = bytes.len() - i;
    if rem < 2 || bytes[i] != b'\'' {
        return 0;
    }
    let b1 = if case_insensitive {
        bytes[i + 1].to_ascii_lowercase()
    } else {
        bytes[i + 1]
    };
    if matches!(b1, b's' | b't' | b'm' | b'd') {
        return 2;
    }
    if rem >= 3 {
        let b2 = if case_insensitive {
            bytes[i + 2].to_ascii_lowercase()
        } else {
            bytes[i + 2]
        };
        if matches!((b1, b2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
            return 3;
        }
    }
    0
}

#[inline]
fn next_pretoken_end(s: &str, bytes: &[u8], i: usize, kind: PreTokenizerKind) -> usize {
    let len = bytes.len();
    let b = bytes[i];

    match kind {
        PreTokenizerKind::DeepSeek3 => next_pretoken_end_deepseek3(s, bytes, i),
        PreTokenizerKind::Qwen2 | PreTokenizerKind::Llama3 => {
            let max_digits = if kind == PreTokenizerKind::Qwen2 {
                1
            } else {
                3
            };

            // 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if b == b'\'' {
                let clen = match_contraction(bytes, i, true);
                if clen > 0 {
                    return i + clen;
                }
            }

            if b < 128 {
                let cls = ASCII_CLASS[b as usize];

                // 2. [^\r\n\p{L}\p{N}]?\p{L}+
                if cls == CLS_LETTER {
                    return scan_letters(s, bytes, i + 1);
                }
                if cls != CLS_NEWLINE && cls != CLS_DIGIT && i + 1 < len {
                    let nb = bytes[i + 1];
                    if nb < 128 {
                        if ASCII_CLASS[nb as usize] == CLS_LETTER {
                            return scan_letters(s, bytes, i + 2);
                        }
                    } else {
                        let (nch, nlen) = decode_char_at(s, i + 1);
                        if is_unicode_letter(nch) {
                            return scan_letters(s, bytes, i + 1 + nlen);
                        }
                    }
                }

                // 3. \p{N} (Qwen2/Qwen4) or \p{N}{1,3} (Llama3)
                if cls == CLS_DIGIT {
                    if max_digits == 1 {
                        return i + 1;
                    }
                    return scan_digits(s, bytes, i + 1, max_digits - 1);
                }

                // 4. ` ?[^\s\p{L}\p{N}]+[\r\n]*`
                if cls == CLS_PUNCT {
                    let mut j = scan_punct(s, bytes, i + 1);
                    while j < len && (bytes[j] == b'\r' || bytes[j] == b'\n') {
                        j += 1;
                    }
                    return j;
                }
                if cls == CLS_SPACE && i + 1 < len {
                    let nb = bytes[i + 1];
                    let next_is_punct = if nb < 128 {
                        ASCII_CLASS[nb as usize] == CLS_PUNCT
                    } else {
                        is_unicode_punct(decode_char_at(s, i + 1).0)
                    };
                    if next_is_punct {
                        let mut j = scan_punct(s, bytes, i + 1);
                        while j < len && (bytes[j] == b'\r' || bytes[j] == b'\n') {
                            j += 1;
                        }
                        return j;
                    }
                }

                // 5/6/7. `\s*[\r\n]+|\s+(?!\S)|\s+`
                let mut j = i;
                let mut last_nl_end = i;
                let mut prev_ws_start = i;
                while j < len {
                    let cb = bytes[j];
                    if cb < 128 {
                        let ccls = ASCII_CLASS[cb as usize];
                        if !is_ascii_ws(ccls) {
                            break;
                        }
                        prev_ws_start = j;
                        j += 1;
                        if ccls == CLS_NEWLINE {
                            last_nl_end = j;
                        }
                    } else {
                        let (ch, clen) = decode_char_at(s, j);
                        if !ch.is_whitespace() {
                            break;
                        }
                        prev_ws_start = j;
                        j += clen;
                    }
                }
                if last_nl_end > i {
                    return last_nl_end;
                }
                if j < len && prev_ws_start > i {
                    return prev_ws_start;
                }
                return j;
            }

            // Non-ASCII leading byte path.
            let (ch, clen) = decode_char_at(s, i);
            if is_unicode_letter(ch) {
                return scan_letters(s, bytes, i + clen);
            }
            if !is_unicode_number(ch) && i + clen < len {
                let nb = bytes[i + clen];
                if nb < 128 {
                    if ASCII_CLASS[nb as usize] == CLS_LETTER {
                        return scan_letters(s, bytes, i + clen + 1);
                    }
                } else {
                    let (nch, nlen) = decode_char_at(s, i + clen);
                    if is_unicode_letter(nch) {
                        return scan_letters(s, bytes, i + clen + nlen);
                    }
                }
            }
            if is_unicode_number(ch) {
                if max_digits == 1 {
                    return i + clen;
                }
                return scan_digits(s, bytes, i + clen, max_digits - 1);
            }
            if !ch.is_whitespace() {
                let mut j = scan_punct(s, bytes, i + clen);
                while j < len && (bytes[j] == b'\r' || bytes[j] == b'\n') {
                    j += 1;
                }
                return j;
            }
            // Non-ASCII whitespace run
            let mut j = i;
            let mut last_nl_end = i;
            let mut prev_ws_start = i;
            while j < len {
                let cb = bytes[j];
                if cb < 128 {
                    let ccls = ASCII_CLASS[cb as usize];
                    if !is_ascii_ws(ccls) {
                        break;
                    }
                    prev_ws_start = j;
                    j += 1;
                    if ccls == CLS_NEWLINE {
                        last_nl_end = j;
                    }
                } else {
                    let (wch, wlen) = decode_char_at(s, j);
                    if !wch.is_whitespace() {
                        break;
                    }
                    prev_ws_start = j;
                    j += wlen;
                }
            }
            if last_nl_end > i {
                return last_nl_end;
            }
            if j < len && prev_ws_start > i {
                return prev_ws_start;
            }
            j
        }
        PreTokenizerKind::Gpt2 => {
            if b == b'\'' {
                let clen = match_contraction(bytes, i, false);
                if clen > 0 {
                    return i + clen;
                }
            }
            let start = if b == b' ' && i + 1 < len { i + 1 } else { i };
            let sb = bytes[start];
            let (is_l, is_n, is_p, slen) = if sb < 128 {
                let c = ASCII_CLASS[sb as usize];
                (c == CLS_LETTER, c == CLS_DIGIT, c == CLS_PUNCT, 1)
            } else {
                let (ch, clen) = decode_char_at(s, start);
                (
                    is_unicode_letter(ch),
                    is_unicode_number(ch),
                    is_unicode_punct(ch),
                    clen,
                )
            };
            if is_l {
                return scan_letters(s, bytes, start + slen);
            }
            if is_n {
                return scan_digits(s, bytes, start + slen, usize::MAX);
            }
            if is_p {
                return scan_punct(s, bytes, start + slen);
            }
            let mut j = i;
            let mut prev_ws_start = i;
            while j < len {
                let cb = bytes[j];
                if cb < 128 {
                    if !is_ascii_ws(ASCII_CLASS[cb as usize]) {
                        break;
                    }
                    prev_ws_start = j;
                    j += 1;
                } else {
                    let (wch, wlen) = decode_char_at(s, j);
                    if !wch.is_whitespace() {
                        break;
                    }
                    prev_ws_start = j;
                    j += wlen;
                }
            }
            if j < len && prev_ws_start > i {
                prev_ws_start
            } else {
                j.max(i + 1)
            }
        }
    }
}

#[derive(Clone, Copy)]
struct BpeNode {
    tok: u32,
    prev: u32,
    next: u32,
    alive: bool,
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct BpeHeapEntry {
    rank: u32,
    left: u32,
    right: u32,
    left_tok: u32,
    right_tok: u32,
    merged_tok: u32,
}

impl Ord for BpeHeapEntry {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap on (rank, leftmost_position) to match exact textbook BPE tie-breaking.
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.left.cmp(&self.left))
    }
}

impl PartialOrd for BpeHeapEntry {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Reusable zero-alloc-per-word scratch buffers + L1/L2 pre-tokenization cache
/// scoped to a single [`GgufTokenizer::encode_into`] call (lock-free & thread-safe).
struct BpeScratch<'a> {
    syms: Vec<u32>,
    ranks: Vec<u32>,
    merged: Vec<u32>,
    nodes: Vec<BpeNode>,
    heap: BinaryHeap<BpeHeapEntry>,
    piece_cache: FxHashMap<&'a [u8], (u32, u16)>,
    use_cache: bool,
}

impl<'a> BpeScratch<'a> {
    fn new(text_len: usize) -> Self {
        let use_cache = text_len >= 96;
        let cache_cap = if use_cache {
            (text_len / 20).clamp(64, 4096)
        } else {
            0
        };
        Self {
            syms: Vec::with_capacity(64),
            ranks: Vec::with_capacity(64),
            merged: Vec::with_capacity(64),
            nodes: Vec::new(),
            heap: BinaryHeap::new(),
            piece_cache: FxHashMap::with_capacity_and_hasher(cache_cap, Default::default()),
            use_cache,
        }
    }
}

/// Fast BPE / SPM tokenizer loaded straight from GGUF metadata.
#[derive(Debug, Clone)]
pub struct GgufTokenizer {
    pub kind: TokenizerModelKind,
    pub vocab: Vec<String>,
    pub scores: Vec<f32>,
    pub token_to_id: FxHashMap<String, i32>,
    pub special_tokens: Vec<(String, i32)>,
    pub bos_token_id: Option<i32>,
    pub eos_token_id: i32,
    pub eot_token_id: Option<i32>,
    pub eog_tokens: Vec<i32>,
    pub add_bos_token: bool,
    pub add_space_prefix: bool,
    pub tokenizer_sha256: String,
    pre_kind: PreTokenizerKind,
    byte_to_unicode: [char; 256],
    byte_to_token: [i32; 256],
    all_bytes_mapped: bool,
    ascii_pair_token: Box<[i32; 16384]>,
    pair_merges: PairMergeTable,
    special_trie: DoubleArrayTrie,
    spm_byte_to_token: [i32; 256],
    token_bytes_data: Vec<u8>,
    token_bytes_offsets: Vec<u32>,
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

        let pre_str = header.get_str("tokenizer.ggml.pre").unwrap_or("qwen4");
        let pre_kind = classify_pre_tokenizer(pre_str);

        let raw_tokens = header
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_array)
            .ok_or_else(|| GgufError::Tokenizer("missing tokenizer.ggml.tokens".to_string()))?;

        let vocab_len = raw_tokens.len();
        let mut vocab = Vec::with_capacity(vocab_len);
        let mut token_to_id =
            FxHashMap::with_capacity_and_hasher(vocab_len, Default::default());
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

        // Build flat pre-compiled pair-merge rank table directly with ZERO per-merge String allocs.
        let mut pair_merges = PairMergeTable::default();
        if let Some(merges) = header
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(GgufValue::as_array)
        {
            pair_merges = PairMergeTable::with_expected_len(merges.len());
            let mut merged_buf = String::with_capacity(64);
            for (rank, m) in merges.iter().enumerate() {
                if let Some(s) = m.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        if let (Some(&left_id), Some(&right_id)) =
                            (token_to_id.get(a), token_to_id.get(b))
                        {
                            merged_buf.clear();
                            merged_buf.push_str(a);
                            merged_buf.push_str(b);
                            if let Some(&merged_id) = token_to_id.get(merged_buf.as_str()) {
                                pair_merges.insert(
                                    left_id as u32,
                                    right_id as u32,
                                    rank as u32,
                                    merged_id as u32,
                                );
                            }
                        }
                    }
                }
            }
        }

        let mut is_special = vec![false; vocab.len()];
        let mut special_tokens = Vec::new();
        if let Some(types) = header
            .metadata
            .get("tokenizer.ggml.token_type")
            .and_then(GgufValue::as_array)
        {
            for (idx, tv) in types.iter().enumerate() {
                let t = tv.as_u32().unwrap_or(1);
                // GGML token_type 3 = CONTROL, 4 = USER_DEFINED
                if (t == 3 || t == 4) && idx < vocab.len() && !vocab[idx].is_empty() {
                    is_special[idx] = true;
                    special_tokens.push((vocab[idx].clone(), idx as i32));
                }
            }
        }
        // Longest special tokens first for deterministic priority.
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let bos_token_id = header.get_u32("tokenizer.ggml.bos_token_id").map(|v| v as i32);
        let eos_token_id = header
            .get_u32("tokenizer.ggml.eos_token_id")
            .map(|v| v as i32)
            .unwrap_or(2);
        let eot_token_id = header
            .get_u32("tokenizer.ggml.eot_token_id")
            .map(|v| v as i32);
        let eom_token_id = header
            .get_u32("tokenizer.ggml.eom_token_id")
            .map(|v| v as i32);
        let add_bos_token = header
            .get_bool("tokenizer.ggml.add_bos_token")
            .unwrap_or(kind == TokenizerModelKind::SentencePiece);
        let add_space_prefix = header
            .get_bool("tokenizer.ggml.add_space_prefix")
            .unwrap_or(true);

        let mut eog_tokens = Vec::with_capacity(8);
        let mut push_eog = |id: i32| {
            if id >= 0 && !eog_tokens.contains(&id) {
                eog_tokens.push(id);
            }
        };
        push_eog(eos_token_id);
        if let Some(id) = eot_token_id {
            push_eog(id);
        }
        if let Some(id) = eom_token_id {
            push_eog(id);
        }
        for piece in [
            "<|eot_id|>",
            "<|im_end|>",
            "<|eot|>",
            "<|eom|>",
            "<end_of_turn>",
            "<turn|>",
            "<|end_of_turn|>",
            "<|observation|>",
            "<|return|>",
            "<｜end▁of▁sentence｜>",
            "<|endoftext|>",
            "<|user|>",
            "</s>",
        ] {
            if let Some(&id) = token_to_id.get(piece) {
                push_eog(id);
            }
        }

        Ok(Self::finish_build(
            kind,
            pre_kind,
            vocab,
            scores,
            token_to_id,
            pair_merges,
            special_tokens,
            &is_special,
            bos_token_id,
            eos_token_id,
            eot_token_id,
            eog_tokens,
            add_bos_token,
            add_space_prefix,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_build(
        kind: TokenizerModelKind,
        pre_kind: PreTokenizerKind,
        vocab: Vec<String>,
        scores: Vec<f32>,
        token_to_id: FxHashMap<String, i32>,
        pair_merges: PairMergeTable,
        special_tokens: Vec<(String, i32)>,
        is_special: &[bool],
        bos_token_id: Option<i32>,
        eos_token_id: i32,
        eot_token_id: Option<i32>,
        eog_tokens: Vec<i32>,
        add_bos_token: bool,
        add_space_prefix: bool,
    ) -> Self {
        let tokenizer_sha256 = compute_vocab_sha256(&vocab, eos_token_id);
        let (byte_to_unicode, unicode_to_byte_lut) = build_gpt2_byte_tables();

        // Direct UTF-8 byte -> single-byte BPE vocab token ID table (256 entries, L1 resident).
        let mut byte_to_token = [-1i32; 256];
        let mut all_bytes_mapped = true;
        let mut tmp_ch = [0u8; 4];
        for b in 0..256usize {
            let s = byte_to_unicode[b].encode_utf8(&mut tmp_ch);
            if let Some(&id) = token_to_id.get(s) {
                byte_to_token[b] = id;
            } else {
                all_bytes_mapped = false;
            }
        }

        // Direct 2-byte ASCII pair -> merged token ID table (128x128 = 64 KiB, L2 resident).
        let mut ascii_pair_token = Box::new([-1i32; 16384]);
        if kind == TokenizerModelKind::ByteLevelBpe && !pair_merges.is_empty() {
            for b0 in 0..128usize {
                let t0 = byte_to_token[b0];
                if t0 < 0 {
                    continue;
                }
                let row = b0 << 7;
                for b1 in 0..128usize {
                    let t1 = byte_to_token[b1];
                    if t1 >= 0 {
                        if let Some((_, merged)) = pair_merges.get(t0 as u32, t1 as u32) {
                            ascii_pair_token[row | b1] = merged as i32;
                        }
                    }
                }
            }
        }

        // SentencePiece `<0x00>`..`<0xFF>` direct byte-fallback table (eliminates `format!` per byte).
        let mut spm_byte_to_token = [-1i32; 256];
        if kind == TokenizerModelKind::SentencePiece {
            const HEX: &[u8; 16] = b"0123456789ABCDEF";
            let mut buf = *b"<0x00>";
            for (b, slot) in spm_byte_to_token.iter_mut().enumerate() {
                buf[3] = HEX[b >> 4];
                buf[4] = HEX[b & 0xF];
                if let Ok(key) = std::str::from_utf8(&buf) {
                    if let Some(&id) = token_to_id.get(key) {
                        *slot = id;
                    }
                }
            }
        }

        // Pre-decode every token's raw bytes into a contiguous flat arena for O(1) zero-alloc detok.
        let mut token_bytes_data = Vec::with_capacity(vocab.len().saturating_mul(6));
        let mut token_bytes_offsets = Vec::with_capacity(vocab.len() + 1);
        for (idx, piece) in vocab.iter().enumerate() {
            token_bytes_offsets.push(token_bytes_data.len() as u32);
            match kind {
                TokenizerModelKind::ByteLevelBpe => {
                    if is_special.get(idx).copied().unwrap_or(false) {
                        token_bytes_data.extend_from_slice(piece.as_bytes());
                    } else {
                        for ch in piece.chars() {
                            let cp = ch as usize;
                            if cp < unicode_to_byte_lut.len() && unicode_to_byte_lut[cp] != u16::MAX
                            {
                                token_bytes_data.push(unicode_to_byte_lut[cp] as u8);
                            } else {
                                let mut utf8 = [0u8; 4];
                                token_bytes_data
                                    .extend_from_slice(ch.encode_utf8(&mut utf8).as_bytes());
                            }
                        }
                    }
                }
                TokenizerModelKind::SentencePiece => {
                    if piece.starts_with("<0x") && piece.ends_with('>') && piece.len() == 6 {
                        if let Ok(b) = u8::from_str_radix(&piece[3..5], 16) {
                            token_bytes_data.push(b);
                            continue;
                        }
                    }
                    if piece.contains('\u{2581}') {
                        for ch in piece.chars() {
                            if ch == '\u{2581}' {
                                token_bytes_data.push(b' ');
                            } else {
                                let mut utf8 = [0u8; 4];
                                token_bytes_data
                                    .extend_from_slice(ch.encode_utf8(&mut utf8).as_bytes());
                            }
                        }
                    } else {
                        token_bytes_data.extend_from_slice(piece.as_bytes());
                    }
                }
            }
        }
        token_bytes_offsets.push(token_bytes_data.len() as u32);

        let special_trie = DoubleArrayTrie::build(&special_tokens);

        Self {
            kind,
            vocab,
            scores,
            token_to_id,
            special_tokens,
            bos_token_id,
            eos_token_id,
            eot_token_id,
            eog_tokens,
            add_bos_token,
            add_space_prefix,
            tokenizer_sha256,
            pre_kind,
            byte_to_unicode,
            byte_to_token,
            all_bytes_mapped,
            ascii_pair_token,
            pair_merges,
            special_trie,
            spm_byte_to_token,
            token_bytes_data,
            token_bytes_offsets,
        }
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Number of pre-compiled BPE pair merges in the flat rank table.
    #[inline]
    pub fn merge_count(&self) -> usize {
        self.pair_merges.len()
    }

    /// Looks up the pre-compiled BPE merge rank for `(left_id, right_id)` in O(1).
    #[inline]
    pub fn merge_rank(&self, left_id: i32, right_id: i32) -> Option<u32> {
        let l = u32::try_from(left_id).ok()?;
        let r = u32::try_from(right_id).ok()?;
        self.pair_merges.get(l, r).map(|(rank, _)| rank)
    }

    /// Encodes `text` into token IDs (splitting on special control tokens first, then BPE/SPM).
    pub fn encode(&self, text: &str, add_special: bool) -> Vec<i32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        self.encode_into(text, add_special, &mut out);
        out
    }

    /// Encodes a [`crate::chat_template::FormattedPrompt`], structurally preventing Double-BOS.
    pub fn encode_formatted(&self, prompt: &crate::chat_template::FormattedPrompt) -> Vec<i32> {
        self.encode(&prompt.text, !prompt.already_has_bos)
    }

    /// Returns all known End-Of-Generation token IDs (`eos`, `eot`, `eom`, control stops).
    pub fn eog_token_ids_u32(&self) -> Vec<u32> {
        self.eog_tokens
            .iter()
            .filter_map(|&id| u32::try_from(id).ok())
            .collect()
    }

    /// Encodes `text` directly into caller-owned `out` buffer, avoiding output allocation.
    pub fn encode_into(&self, text: &str, add_special: bool, out: &mut Vec<i32>) {
        if add_special && self.add_bos_token {
            if let Some(bos) = self.bos_token_id {
                let already_starts_with_bos = usize::try_from(bos)
                    .ok()
                    .and_then(|idx| self.vocab.get(idx))
                    .is_some_and(|tok| !tok.is_empty() && text.starts_with(tok.as_str()));
                if !already_starts_with_bos {
                    out.push(bos);
                }
            }
        }
        if text.is_empty() {
            return;
        }

        let bytes = text.as_bytes();
        let mut scratch = BpeScratch::new(bytes.len());

        if self.special_trie.is_empty() {
            match self.kind {
                TokenizerModelKind::ByteLevelBpe => {
                    self.encode_bpe_chunk(text, &mut scratch, out);
                }
                TokenizerModelKind::SentencePiece => {
                    self.encode_spm_chunk(text, true, out);
                }
            }
            return;
        }

        // Partition input around special tokens via SWAR candidate scan + Double-Array Trie.
        let mut cursor = 0usize;
        while cursor < bytes.len() {
            if let Some((tok_len, tok_id)) = self.special_trie.longest_match(&bytes[cursor..]) {
                out.push(tok_id);
                cursor += tok_len;
                continue;
            }
            let mut scan = cursor + 1;
            let mut next_special: Option<(usize, usize, i32)> = None;
            while scan < bytes.len() {
                let Some(cand) = self.special_trie.find_next_candidate(bytes, scan) else {
                    break;
                };
                if let Some((tok_len, tok_id)) = self.special_trie.longest_match(&bytes[cand..]) {
                    next_special = Some((cand, tok_len, tok_id));
                    break;
                }
                scan = cand + 1;
            }
            let chunk_end = next_special.map_or(bytes.len(), |(pos, _, _)| pos);
            let chunk = &text[cursor..chunk_end];
            match self.kind {
                TokenizerModelKind::ByteLevelBpe => {
                    self.encode_bpe_chunk(chunk, &mut scratch, out);
                }
                TokenizerModelKind::SentencePiece => {
                    self.encode_spm_chunk(chunk, cursor == 0, out);
                }
            }
            if let Some((pos, tok_len, tok_id)) = next_special {
                out.push(tok_id);
                cursor = pos + tok_len;
            } else {
                break;
            }
        }
    }

    /// Decodes a full token ID slice into a UTF-8 `String` in a single output allocation.
    pub fn decode(&self, tokens: &[i32]) -> String {
        let mut detok = StreamingUtf8Detokenizer::new();
        let mut out = String::with_capacity(tokens.len().saturating_mul(4));
        for &tok in tokens {
            detok.push_token_into(self, tok, &mut out);
        }
        detok.flush_lossy_into(&mut out);
        out
    }

    /// Returns the pre-decoded raw byte slice for `token_id` in O(1) with zero allocation.
    #[inline]
    pub fn token_bytes(&self, token_id: i32) -> &[u8] {
        let Ok(idx) = usize::try_from(token_id) else {
            return &[];
        };
        if idx + 1 >= self.token_bytes_offsets.len() {
            return &[];
        }
        let start = self.token_bytes_offsets[idx] as usize;
        let end = self.token_bytes_offsets[idx + 1] as usize;
        &self.token_bytes_data[start..end]
    }

    /// Appends raw decoded bytes of a single token ID into `buf`.
    #[inline]
    pub fn token_to_bytes(&self, token_id: i32, buf: &mut Vec<u8>) {
        buf.extend_from_slice(self.token_bytes(token_id));
    }

    fn encode_bpe_chunk<'a>(
        &self,
        chunk: &'a str,
        scratch: &mut BpeScratch<'a>,
        out: &mut Vec<i32>,
    ) {
        let bytes = chunk.as_bytes();
        let mut start = 0usize;
        while start < bytes.len() {
            let end = next_pretoken_end(chunk, bytes, start, self.pre_kind);
            self.bpe_word(&bytes[start..end], scratch, out);
            start = end;
        }
    }

    #[inline]
    fn bpe_word<'a>(&self, word_bytes: &'a [u8], scratch: &mut BpeScratch<'a>, out: &mut Vec<i32>) {
        let len = word_bytes.len();
        if len == 0 {
            return;
        }

        // Fast path 1: single raw UTF-8 byte -> single direct LUT load (~0.5 ns).
        if len == 1 {
            let tok = self.byte_to_token[word_bytes[0] as usize];
            if tok >= 0 {
                out.push(tok);
                return;
            }
        }

        if self.pair_merges.is_empty() {
            self.bpe_word_greedy_fallback(word_bytes, out);
            return;
        }

        // Fast path 2: 2-byte piece -> single ASCII LUT load or 1 pair lookup (~1–8 ns).
        if len == 2 {
            let b0 = word_bytes[0];
            let b1 = word_bytes[1];
            if (b0 | b1) < 128 {
                let merged = self.ascii_pair_token[((b0 as usize) << 7) | (b1 as usize)];
                if merged >= 0 {
                    out.push(merged);
                    return;
                }
                let t0 = self.byte_to_token[b0 as usize];
                let t1 = self.byte_to_token[b1 as usize];
                if t0 >= 0 && t1 >= 0 {
                    out.push(t0);
                    out.push(t1);
                    return;
                }
            } else {
                let t0 = self.byte_to_token[b0 as usize];
                let t1 = self.byte_to_token[b1 as usize];
                if t0 >= 0 && t1 >= 0 {
                    if let Some((_, merged)) = self.pair_merges.get(t0 as u32, t1 as u32) {
                        out.push(merged as i32);
                    } else {
                        out.push(t0);
                        out.push(t1);
                    }
                    return;
                }
            }
        }

        // Fast path 3: per-encode L1/L2 pre-tokenization piece cache (zero-alloc &[u8] key).
        if scratch.use_cache {
            if let Some(&(start, tok_len)) = scratch.piece_cache.get(word_bytes) {
                let s = start as usize;
                out.extend_from_within(s..s + tok_len as usize);
                return;
            }
        }

        let out_start = out.len();

        // Map raw bytes -> initial token IDs without allocating any `String`.
        scratch.syms.clear();
        if self.all_bytes_mapped {
            scratch.syms.reserve(len);
            for &b in word_bytes {
                scratch.syms.push(self.byte_to_token[b as usize] as u32);
            }
        } else {
            for &b in word_bytes {
                let tok = self.byte_to_token[b as usize];
                if tok >= 0 {
                    scratch.syms.push(tok as u32);
                }
            }
            if scratch.syms.is_empty() {
                return;
            }
        }

        if scratch.syms.len() <= BPE_HEAP_THRESHOLD {
            self.bpe_merge_cached_short(scratch, out);
        } else {
            self.bpe_merge_heap_long(scratch, out);
        }

        if scratch.use_cache && scratch.piece_cache.len() < PIECE_CACHE_MAX_ENTRIES {
            let emitted = out.len() - out_start;
            if let (Ok(s32), Ok(l16)) = (u32::try_from(out_start), u16::try_from(emitted)) {
                scratch.piece_cache.insert(word_bytes, (s32, l16));
            }
        }
    }

    /// Cached-neighbor BPE merge for standard pieces (`<= 64` bytes):
    /// recomputes at most 2 pair ranks per merge, zero heap allocations.
    #[inline]
    fn bpe_merge_cached_short(&self, scratch: &mut BpeScratch<'_>, out: &mut Vec<i32>) {
        let syms = &mut scratch.syms;
        let ranks = &mut scratch.ranks;
        let merged = &mut scratch.merged;

        let mut n = syms.len();
        if n == 1 {
            out.push(syms[0] as i32);
            return;
        }

        ranks.clear();
        merged.clear();
        for i in 0..n - 1 {
            if let Some((r, m)) = self.pair_merges.get(syms[i], syms[i + 1]) {
                ranks.push(r);
                merged.push(m);
            } else {
                ranks.push(u32::MAX);
                merged.push(0);
            }
        }

        while n >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_pos = usize::MAX;
            for (i, &r) in ranks[..n - 1].iter().enumerate() {
                if r < best_rank {
                    best_rank = r;
                    best_pos = i;
                }
            }
            if best_pos == usize::MAX {
                break;
            }

            syms[best_pos] = merged[best_pos];
            syms.copy_within(best_pos + 2..n, best_pos + 1);
            ranks.copy_within(best_pos + 1..n - 1, best_pos);
            merged.copy_within(best_pos + 1..n - 1, best_pos);
            n -= 1;

            if best_pos > 0 {
                let p = best_pos - 1;
                if let Some((r, m)) = self.pair_merges.get(syms[p], syms[p + 1]) {
                    ranks[p] = r;
                    merged[p] = m;
                } else {
                    ranks[p] = u32::MAX;
                }
            }
            if best_pos + 1 < n {
                if let Some((r, m)) = self.pair_merges.get(syms[best_pos], syms[best_pos + 1]) {
                    ranks[best_pos] = r;
                    merged[best_pos] = m;
                } else {
                    ranks[best_pos] = u32::MAX;
                }
            }
        }

        out.extend(syms[..n].iter().map(|&id| id as i32));
    }

    /// `O(m log m)` intrusive doubly-linked-list + min-heap BPE merge for long
    /// unbroken pieces (`> 64` bytes, e.g. base64/hex blobs/minified lines).
    fn bpe_merge_heap_long(&self, scratch: &mut BpeScratch<'_>, out: &mut Vec<i32>) {
        let m = scratch.syms.len();
        let nodes = &mut scratch.nodes;
        let heap = &mut scratch.heap;
        nodes.clear();
        nodes.reserve(m);
        heap.clear();

        for (i, &tok) in scratch.syms.iter().enumerate() {
            nodes.push(BpeNode {
                tok,
                prev: if i == 0 { u32::MAX } else { (i - 1) as u32 },
                next: if i + 1 == m {
                    u32::MAX
                } else {
                    (i + 1) as u32
                },
                alive: true,
            });
        }

        for i in 0..m - 1 {
            let lt = nodes[i].tok;
            let rt = nodes[i + 1].tok;
            if let Some((rank, merged_tok)) = self.pair_merges.get(lt, rt) {
                heap.push(BpeHeapEntry {
                    rank,
                    left: i as u32,
                    right: (i + 1) as u32,
                    left_tok: lt,
                    right_tok: rt,
                    merged_tok,
                });
            }
        }

        while let Some(e) = heap.pop() {
            let l = e.left as usize;
            let r = e.right as usize;
            if !nodes[l].alive
                || !nodes[r].alive
                || nodes[l].next != e.right
                || nodes[l].tok != e.left_tok
                || nodes[r].tok != e.right_tok
            {
                continue;
            }

            nodes[l].tok = e.merged_tok;
            let next = nodes[r].next;
            nodes[l].next = next;
            if next != u32::MAX {
                nodes[next as usize].prev = e.left;
            }
            nodes[r].alive = false;

            let prev = nodes[l].prev;
            if prev != u32::MAX {
                let pt = nodes[prev as usize].tok;
                if let Some((rank, merged_tok)) = self.pair_merges.get(pt, e.merged_tok) {
                    heap.push(BpeHeapEntry {
                        rank,
                        left: prev,
                        right: e.left,
                        left_tok: pt,
                        right_tok: e.merged_tok,
                        merged_tok,
                    });
                }
            }
            if next != u32::MAX {
                let nt = nodes[next as usize].tok;
                if let Some((rank, merged_tok)) = self.pair_merges.get(e.merged_tok, nt) {
                    heap.push(BpeHeapEntry {
                        rank,
                        left: e.left,
                        right: next,
                        left_tok: e.merged_tok,
                        right_tok: nt,
                        merged_tok,
                    });
                }
            }
        }

        // Node 0 is always alive and always the head (merges always write left, delete right).
        let mut idx = 0u32;
        while idx != u32::MAX {
            let node = nodes[idx as usize];
            out.push(node.tok as i32);
            idx = node.next;
        }
    }

    /// Greedy longest-match fallback when a BPE GGUF omits `tokenizer.ggml.merges`.
    fn bpe_word_greedy_fallback(&self, word_bytes: &[u8], out: &mut Vec<i32>) {
        let mut mapped = String::with_capacity(word_bytes.len() * 2);
        let mut offsets = Vec::with_capacity(word_bytes.len() + 1);
        for &b in word_bytes {
            offsets.push(mapped.len());
            mapped.push(self.byte_to_unicode[b as usize]);
        }
        offsets.push(mapped.len());

        let mut i = 0usize;
        let n = word_bytes.len();
        while i < n {
            let mut best_end = i + 1;
            let mut best_id = None;
            let start_byte = offsets[i];
            for j in i + 1..=n {
                let cand = &mapped[start_byte..offsets[j]];
                if let Some(&id) = self.token_to_id.get(cand) {
                    best_end = j;
                    best_id = Some(id);
                }
            }
            if let Some(id) = best_id {
                out.push(id);
            }
            i = best_end;
        }
    }

    /// Zero-per-merge-String-allocation SentencePiece encoder operating on byte spans
    /// inside a single normalized buffer with cached neighbor merge scores.
    fn encode_spm_chunk(&self, chunk: &str, is_start: bool, out: &mut Vec<i32>) {
        let mut normalized = String::with_capacity(chunk.len() + 3);
        if is_start && self.add_space_prefix && !chunk.starts_with(' ') {
            normalized.push('\u{2581}');
        }
        for ch in chunk.chars() {
            if ch == ' ' {
                normalized.push('\u{2581}');
            } else {
                normalized.push(ch);
            }
        }

        let mut spans: Vec<(usize, usize)> = Vec::with_capacity(normalized.len());
        let mut off = 0usize;
        for ch in normalized.chars() {
            let next = off + ch.len_utf8();
            spans.push((off, next));
            off = next;
        }

        let mut n = spans.len();
        if n >= 2 {
            let mut pair_scores: Vec<f32> = Vec::with_capacity(n - 1);
            for i in 0..n - 1 {
                let slice = &normalized[spans[i].0..spans[i + 1].1];
                let sc = self
                    .token_to_id
                    .get(slice)
                    .map(|&id| self.scores.get(id as usize).copied().unwrap_or(0.0))
                    .unwrap_or(f32::NEG_INFINITY);
                pair_scores.push(sc);
            }

            while n >= 2 {
                let mut best_score = f32::NEG_INFINITY;
                let mut best_pos = usize::MAX;
                for (i, &sc) in pair_scores[..n - 1].iter().enumerate() {
                    if sc > best_score {
                        best_score = sc;
                        best_pos = i;
                    }
                }
                if best_pos == usize::MAX {
                    break;
                }
                spans[best_pos].1 = spans[best_pos + 1].1;
                spans.copy_within(best_pos + 2..n, best_pos + 1);
                pair_scores.copy_within(best_pos + 1..n - 1, best_pos);
                n -= 1;

                if best_pos > 0 {
                    let p = best_pos - 1;
                    let slice = &normalized[spans[p].0..spans[p + 1].1];
                    pair_scores[p] = self
                        .token_to_id
                        .get(slice)
                        .map(|&id| self.scores.get(id as usize).copied().unwrap_or(0.0))
                        .unwrap_or(f32::NEG_INFINITY);
                }
                if best_pos + 1 < n {
                    let slice = &normalized[spans[best_pos].0..spans[best_pos + 1].1];
                    pair_scores[best_pos] = self
                        .token_to_id
                        .get(slice)
                        .map(|&id| self.scores.get(id as usize).copied().unwrap_or(0.0))
                        .unwrap_or(f32::NEG_INFINITY);
                }
            }
        }

        for &(s, e) in &spans[..n] {
            let sym = &normalized[s..e];
            if let Some(&id) = self.token_to_id.get(sym) {
                out.push(id);
            } else {
                for &b in sym.as_bytes() {
                    let id = self.spm_byte_to_token[b as usize];
                    if id >= 0 {
                        out.push(id);
                    }
                }
            }
        }
    }
}

/// Inline stack scratch capacity for zero-allocation split-UTF-8 reassembly.
const DETOK_INLINE_CAP: usize = 128;

/// Zero-allocation incremental UTF-8 streaming detokenizer cleanly buffering
/// incomplete multi-byte UTF-8 sequences (`1..=3` trailing bytes) across arbitrary
/// token boundaries without heap allocations on the steady-state hot path.
#[derive(Debug, Clone)]
pub struct StreamingUtf8Detokenizer {
    pending: [u8; 4],
    pending_len: u8,
    inline_buf: [u8; DETOK_INLINE_CAP],
    overflow: String,
}

impl Default for StreamingUtf8Detokenizer {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl StreamingUtf8Detokenizer {
    /// Creates a new streaming detokenizer with zero heap allocations.
    #[inline]
    pub const fn new() -> Self {
        Self {
            pending: [0u8; 4],
            pending_len: 0,
            inline_buf: [0u8; DETOK_INLINE_CAP],
            overflow: String::new(),
        }
    }

    /// Resets any buffered incomplete UTF-8 carry bytes.
    #[inline]
    pub fn reset(&mut self) {
        self.pending_len = 0;
        self.overflow.clear();
    }

    /// Returns `true` if `1..=3` incomplete trailing UTF-8 bytes are buffered.
    #[inline]
    pub const fn has_pending(&self) -> bool {
        self.pending_len > 0
    }

    /// Zero-alloc streaming hot path: appends one generated token and returns the
    /// longest complete valid UTF-8 slice (borrowing directly from the tokenizer's
    /// pre-decoded arena on the 99.5% valid-UTF-8 fast path, or from the inline
    /// stack buffer when stitching split multi-byte emojis across chunk boundaries).
    #[inline]
    pub fn push_token_str<'a>(
        &'a mut self,
        tokenizer: &'a GgufTokenizer,
        token_id: i32,
    ) -> &'a str {
        self.push_bytes_str(tokenizer.token_bytes(token_id))
    }

    /// Zero-alloc byte-chunk streaming hot path returning the completed valid UTF-8 `&str`.
    #[inline]
    pub fn push_bytes_str<'a>(&'a mut self, bytes: &'a [u8]) -> &'a str {
        if bytes.is_empty() {
            return "";
        }
        // 99.5% fast path: no pending carry AND token bytes are already valid UTF-8 ->
        // ZERO copies and ZERO heap allocations!
        if self.pending_len == 0 {
            if let Ok(valid) = std::str::from_utf8(bytes) {
                return valid;
            }
        }

        // Slow path: stitch pending 1..=3 bytes and/or split trailing incomplete UTF-8.
        // Uses inline stack buffer for all standard tokens (<= 128 B) -> ZERO heap allocs!
        let mut inline_len = 0usize;
        let mut use_overflow = false;
        self.overflow.clear();

        let pending = &mut self.pending;
        let pending_len = &mut self.pending_len;
        let inline_buf = &mut self.inline_buf;
        let overflow = &mut self.overflow;

        process_utf8_stream_bytes(pending, pending_len, bytes, |piece| {
            let pbytes = piece.as_bytes();
            if !use_overflow && inline_len + pbytes.len() <= DETOK_INLINE_CAP {
                inline_buf[inline_len..inline_len + pbytes.len()].copy_from_slice(pbytes);
                inline_len += pbytes.len();
            } else {
                if !use_overflow {
                    if let Ok(prev) = std::str::from_utf8(&inline_buf[..inline_len]) {
                        overflow.push_str(prev);
                    }
                    use_overflow = true;
                }
                overflow.push_str(piece);
            }
        });

        if use_overflow {
            overflow.as_str()
        } else {
            std::str::from_utf8(&inline_buf[..inline_len]).unwrap_or("")
        }
    }

    /// Zero-alloc append into a caller-owned `String` buffer.
    #[inline]
    pub fn push_token_into(
        &mut self,
        tokenizer: &GgufTokenizer,
        token_id: i32,
        out: &mut String,
    ) {
        self.push_bytes_into(tokenizer.token_bytes(token_id), out);
    }

    /// Zero-alloc byte-chunk append into a caller-owned `String` buffer.
    #[inline]
    pub fn push_bytes_into(&mut self, bytes: &[u8], out: &mut String) {
        if bytes.is_empty() {
            return;
        }
        if self.pending_len == 0 {
            if let Ok(valid) = std::str::from_utf8(bytes) {
                out.push_str(valid);
                return;
            }
        }
        process_utf8_stream_bytes(&mut self.pending, &mut self.pending_len, bytes, |piece| {
            out.push_str(piece);
        });
    }

    /// Appends one generated token and returns the longest complete valid UTF-8 prefix.
    #[inline]
    pub fn push_token(&mut self, tokenizer: &GgufTokenizer, token_id: i32) -> String {
        let s = self.push_token_str(tokenizer, token_id);
        if s.is_empty() {
            String::new()
        } else {
            s.to_owned()
        }
    }

    /// Zero-alloc end-of-stream flush (`"\u{FFFD}"` if truncated trailing bytes remain, else `""`).
    #[inline]
    pub fn flush_lossy_str(&mut self) -> &'static str {
        if self.pending_len == 0 {
            ""
        } else {
            self.pending_len = 0;
            "\u{FFFD}"
        }
    }

    /// Zero-alloc end-of-stream flush appending directly into `out`.
    #[inline]
    pub fn flush_lossy_into(&mut self, out: &mut String) {
        if self.pending_len > 0 {
            self.pending_len = 0;
            out.push('\u{FFFD}');
        }
    }

    /// Flushes any trailing bytes at end-of-stream (lossy if truncated).
    #[inline]
    pub fn flush_lossy(&mut self) -> String {
        let s = self.flush_lossy_str();
        if s.is_empty() {
            String::new()
        } else {
            s.to_owned()
        }
    }
}

/// Core zero-allocation UTF-8 boundary reassembler handling arbitrary splits
/// (1+1+1+1, 2+2, 1+3, 3+1, invalid mid-stream bytes, and consecutive split emojis).
fn process_utf8_stream_bytes<F: FnMut(&str)>(
    pending: &mut [u8; 4],
    pending_len: &mut u8,
    bytes: &[u8],
    mut emit: F,
) {
    let mut rest = bytes;
    let plen = *pending_len as usize;

    if plen > 0 {
        // Stitch `pending[..plen]` (1..=3 bytes) with up to 4 bytes from `bytes`.
        // Since any UTF-8 scalar value is <= 4 bytes, 4 lookahead bytes always
        // resolve every byte starting inside `pending[..plen]` unless `bytes` ends first.
        let take = bytes.len().min(4);
        let mut stitch = [0u8; 8];
        stitch[..plen].copy_from_slice(&pending[..plen]);
        stitch[plen..plen + take].copy_from_slice(&bytes[..take]);
        let total = plen + take;
        let mut pos = 0usize;

        while pos < plen {
            match std::str::from_utf8(&stitch[pos..total]) {
                Ok(valid) => {
                    for ch in valid.chars() {
                        if pos >= plen {
                            break;
                        }
                        let clen = ch.len_utf8();
                        if let Ok(piece) = std::str::from_utf8(&stitch[pos..pos + clen]) {
                            emit(piece);
                        }
                        pos += clen;
                    }
                }
                Err(e) => {
                    let valid_up_to = e.valid_up_to();
                    if valid_up_to > 0 {
                        if let Ok(valid) = std::str::from_utf8(&stitch[pos..pos + valid_up_to]) {
                            for ch in valid.chars() {
                                if pos >= plen {
                                    break;
                                }
                                let clen = ch.len_utf8();
                                if let Ok(piece) = std::str::from_utf8(&stitch[pos..pos + clen]) {
                                    emit(piece);
                                }
                                pos += clen;
                            }
                        }
                        if pos >= plen {
                            break;
                        }
                    }
                    match e.error_len() {
                        None => {
                            // Still incomplete at end of `stitch` (only possible when `take == bytes.len()`).
                            let tail = &stitch[pos..total];
                            let copy_len = tail.len().min(3);
                            pending[..copy_len].copy_from_slice(&tail[..copy_len]);
                            *pending_len = copy_len as u8;
                            return;
                        }
                        Some(invalid_len) => {
                            emit("\u{FFFD}");
                            pos += invalid_len;
                        }
                    }
                }
            }
        }

        *pending_len = 0;
        let consumed = pos - plen;
        rest = &bytes[consumed..];
    }

    // Drain remaining bytes in `rest` directly without copying.
    while !rest.is_empty() {
        match std::str::from_utf8(rest) {
            Ok(valid) => {
                emit(valid);
                break;
            }
            Err(e) => {
                let valid_up_to = e.valid_up_to();
                if valid_up_to > 0 {
                    if let Ok(valid) = std::str::from_utf8(&rest[..valid_up_to]) {
                        emit(valid);
                    }
                }
                match e.error_len() {
                    None => {
                        let tail = &rest[valid_up_to..];
                        let copy_len = tail.len().min(3);
                        pending[..copy_len].copy_from_slice(&tail[..copy_len]);
                        *pending_len = copy_len as u8;
                        break;
                    }
                    Some(invalid_len) => {
                        emit("\u{FFFD}");
                        rest = &rest[valid_up_to + invalid_len..];
                    }
                }
            }
        }
    }
}

fn classify_pre_tokenizer(pre: &str) -> PreTokenizerKind {
    if pre.eq_ignore_ascii_case("deepseek-v3")
        || pre.eq_ignore_ascii_case("deepseek-v3.1")
        || pre.eq_ignore_ascii_case("deepseek-v3.2")
        || pre.eq_ignore_ascii_case("deepseek-v4")
        || pre.eq_ignore_ascii_case("deepseek-v4.1")
        || pre.eq_ignore_ascii_case("deepseek-v41")
        || pre.eq_ignore_ascii_case("deepseek41")
        || pre.eq_ignore_ascii_case("joyai-llm")
        || pre.eq_ignore_ascii_case("hunyuan-dense")
    {
        PreTokenizerKind::DeepSeek3
    } else if pre.eq_ignore_ascii_case("llama3")
        || pre.eq_ignore_ascii_case("llama4")
        || pre.eq_ignore_ascii_case("llama-bpe")
        || pre.eq_ignore_ascii_case("falcon3")
        || pre.eq_ignore_ascii_case("pixtral")
        || pre.eq_ignore_ascii_case("tekken")
        || pre.eq_ignore_ascii_case("dbrx")
        || pre.eq_ignore_ascii_case("smaug-bpe")
        || pre.eq_ignore_ascii_case("deepseek-llm")
        || pre.eq_ignore_ascii_case("glm4")
        || pre.eq_ignore_ascii_case("kimi-k2")
    {
        PreTokenizerKind::Llama3
    } else if pre.eq_ignore_ascii_case("gpt-2")
        || pre.eq_ignore_ascii_case("gpt2")
        || pre.eq_ignore_ascii_case("mpt")
        || pre.eq_ignore_ascii_case("refact")
        || pre.eq_ignore_ascii_case("command-r")
        || pre.eq_ignore_ascii_case("starcoder")
    {
        PreTokenizerKind::Gpt2
    } else {
        PreTokenizerKind::Qwen2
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

fn build_gpt2_byte_tables() -> ([char; 256], [u16; 324]) {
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
    let mut u2b = [u16::MAX; 324];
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
        u2b[ch as usize] = b as u16;
    }
    (b2u, u2b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shards::GgufModel;
    use std::path::PathBuf;
    use std::time::Instant;

    const QWEN4_EXPECTED_SHA256: &str =
        "aa1916148a7cce199170cbdcda2c8ae5af247bcaea271e01332c727d2980d2dd";

    fn opt_in_qwen4_model_dir() -> Option<PathBuf> {
        std::env::var_os("OFLO_TEST_QWEN4_DIR")
            .map(PathBuf::from)
            .filter(|p| p.exists())
    }

    fn build_synthetic_bpe(
        vocab: Vec<String>,
        merges: &[(&str, &str)],
        special_ids: &[usize],
    ) -> GgufTokenizer {
        let mut token_to_id =
            FxHashMap::with_capacity_and_hasher(vocab.len(), Default::default());
        for (i, s) in vocab.iter().enumerate() {
            token_to_id.entry(s.clone()).or_insert(i as i32);
        }
        let mut pair_merges = PairMergeTable::with_expected_len(merges.len());
        for (rank, &(a, b)) in merges.iter().enumerate() {
            if let (Some(&la), Some(&rb), Some(&mab)) = (
                token_to_id.get(a),
                token_to_id.get(b),
                token_to_id.get(&format!("{a}{b}")),
            ) {
                pair_merges.insert(la as u32, rb as u32, rank as u32, mab as u32);
            }
        }
        let mut is_special = vec![false; vocab.len()];
        let mut special_tokens = Vec::new();
        for &id in special_ids {
            is_special[id] = true;
            special_tokens.push((vocab[id].clone(), id as i32));
        }
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
        GgufTokenizer::finish_build(
            TokenizerModelKind::ByteLevelBpe,
            PreTokenizerKind::Qwen2,
            vocab,
            vec![0.0; token_to_id.len()],
            token_to_id,
            pair_merges,
            special_tokens,
            &is_special,
            None,
            0,
            None,
            vec![0],
            false,
            true,
        )
    }

    /// Reference textbook String-allocating BPE merge (pre-W5-S05 algorithm) for
    /// exact bit-parity and apples-to-apples speedup verification.
    fn legacy_bpe_encode_chunk(
        tok: &GgufTokenizer,
        legacy_ranks: &FxHashMap<(String, String), u32>,
        text: &str,
    ) -> Vec<i32> {
        let mut out = Vec::new();
        let bytes = text.as_bytes();
        let mut start = 0usize;
        while start < bytes.len() {
            let end = next_pretoken_end(text, bytes, start, tok.pre_kind);
            let mut syms: Vec<String> = bytes[start..end]
                .iter()
                .map(|&b| tok.byte_to_unicode[b as usize].to_string())
                .collect();
            while syms.len() >= 2 {
                let mut best_rank = u32::MAX;
                let mut best_pos = usize::MAX;
                for i in 0..syms.len() - 1 {
                    if let Some(&rank) = legacy_ranks.get(&(syms[i].clone(), syms[i + 1].clone())) {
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
            for sym in syms {
                if let Some(&id) = tok.token_to_id.get(&sym) {
                    out.push(id);
                }
            }
            start = end;
        }
        out
    }

    fn build_coding_prompt(repeat_blocks: usize) -> String {
        const DOMAINS: [&str; 8] = [
            "blackwell_gemv",
            "paged_kv_radix",
            "deltanet_ssm",
            "ofrp_cluster_hop",
            "lfu_crf_router",
            "iq4xs_dequant",
            "cuda_graph_capture",
            "streaming_sse_ring",
        ];
        const BLOCK: &str = r#"pub fn dispatch_moe_routed_gemv(
    hidden: &[f32],
    weights_q4: &[u8],
    scales: &[u16],
    top_k_experts: &[u32; 8],
    out: &mut [f32],
) -> Result<usize, &'static str> {
    assert_eq!(hidden.len() % 128, 0, "hidden dim must align to OfloTile128");
    let mut active_bytes = 0usize;
    for (slot, &expert_id) in top_k_experts.iter().enumerate() {
        let base = (expert_id as usize) * 2048;
        if base + 2048 > weights_q4.len() {
            return Err("expert slab out of bounds");
        }
        let mut acc = 0.0_f32;
        for i in 0..64 {
            let q = weights_q4[base + i];
            let lo = (q & 0x0F) as f32 - 8.0;
            let hi = ((q >> 4) & 0x0F) as f32 - 8.0;
            acc += lo * hidden[i * 2] + hi * hidden[i * 2 + 1];
        }
        out[slot] = acc * (scales[expert_id as usize] as f32) * 0.0009765625;
        active_bytes += 2048;
    }
    Ok(active_bytes)
}

"#;
        let mut prompt = String::with_capacity((BLOCK.len() + 140) * repeat_blocks + 256);
        prompt.push_str("<|im_start|>system\nYou are an expert Rust/CUDA kernel engineer.<|im_end|>\n<|im_start|>user\nOptimize the following kernel modules:\n\n");
        for idx in 0..repeat_blocks {
            let dom = DOMAINS[idx % DOMAINS.len()];
            let stride = 128 + idx * 17;
            prompt.push_str(&format!(
                "// Module #{idx} ({dom}_{idx}): Vec<f32> < HashMap<u32, f32>, stride={stride}, tile_id=0x{:04X}\n",
                0xA100 + idx * 13
            ));
            prompt.push_str(BLOCK);
        }
        prompt.push_str("<|im_end|>\n<|im_start|>assistant\n<think>");
        prompt
    }

    fn build_high_entropy_4k_prompt() -> String {
        // Low-repeat ~4K-token coding prompt with hundreds of unique composite
        // identifiers, hex literals, and prose to stress piece-cache misses.
        const PREFIXES: [&str; 24] = [
            "async", "batched", "cached", "dense", "eager", "fused", "gated", "hybrid",
            "inline", "jagged", "kernel", "linear", "masked", "native", "offset", "packed",
            "quant", "routed", "sparse", "tiled", "unroll", "vector", "warped", "zeroed",
        ];
        const ROOTS: [&str; 28] = [
            "allocator", "bandwidth", "calibrate", "deltanet", "envelope", "fragment",
            "gradient", "histogram", "indexer", "jacobian", "kvcache", "launcher",
            "manifold", "normfuse", "occupancy", "prefetch", "quotient", "residual",
            "scheduler", "topology", "unigram", "verifier", "workload", "xbarlink",
            "yielder", "zipstream", "matvec", "softmax",
        ];
        const SUFFIXES: [&str; 16] = [
            "alpha", "beta", "gamma", "delta", "epoch", "frame", "graph", "index",
            "lanes", "micro", "nodes", "order", "phase", "queue", "ranks", "stage",
        ];
        let mut s = String::with_capacity(14_000);
        for i in 0..76usize {
            let p = PREFIXES[i % PREFIXES.len()];
            let r = ROOTS[(i * 5 + 3) % ROOTS.len()];
            let sf = SUFFIXES[(i * 7 + 1) % SUFFIXES.len()];
            let p2 = PREFIXES[(i * 11 + 5) % PREFIXES.len()];
            let r2 = ROOTS[(i * 13 + 7) % ROOTS.len()];
            s.push_str(&format!(
                "pub fn {p}{r}{sf}_{i}({p2}{r2}: &mut [f32], k: u32) -> u64 {{ let v = 0x{:08X}u64 ^ (k as u64 * {}); v.rotate_left({}) }}\n",
                (i as u32).wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A,
                i * 41 + 17,
                (i % 29) + 1
            ));
        }
        s
    }

    #[test]
    fn streaming_utf8_detokenizer_handles_split_emoji() {
        let (b2u, _) = build_gpt2_byte_tables();
        // Split 4-byte UTF-8 rocket emoji 🚀 (F0 9F 9A 80) across two tokens
        let t0: String = [0xF0u8, 0x9F].iter().map(|&b| b2u[b as usize]).collect();
        let t1: String = [0x9Au8, 0x80].iter().map(|&b| b2u[b as usize]).collect();
        let tok = build_synthetic_bpe(vec![t0, t1], &[], &[]);

        let mut detok = StreamingUtf8Detokenizer::new();
        assert_eq!(detok.push_token(&tok, 0), ""); // Buffered cleanly, no replacement char!
        assert!(detok.has_pending());
        assert_eq!(detok.push_token(&tok, 1), "🚀");
        assert!(!detok.has_pending());
        assert_eq!(detok.flush_lossy(), "");
    }

    #[test]
    fn streaming_utf8_detokenizer_zero_alloc_split_boundaries() {
        let (b2u, _) = build_gpt2_byte_tables();
        let mk = |bs: &[u8]| -> String { bs.iter().map(|&b| b2u[b as usize]).collect() };

        // 🚀 = F0 9F 9A 80, 中 = E4 B8 AD, × = C3 97, invalid byte = FF
        let vocab = vec![
            mk(&[0xF0]),                         // 0: 1/4 of 🚀
            mk(&[0x9F]),                         // 1: 2/4 of 🚀
            mk(&[0x9A]),                         // 2: 3/4 of 🚀
            mk(&[0x80]),                         // 3: 4/4 of 🚀
            mk(b"hi\xF0\x9F"),                   // 4: ascii + 2/4 🚀
            mk(b"\x9A\x80!\xE4\xB8"),            // 5: 2/4 🚀 + '!' + 2/3 中
            mk(b"\xAD\xC3"),                     // 6: 1/3 中 + 1/2 ×
            mk(b"\x97ok"),                       // 7: 1/2 × + "ok"
            mk(&[0xF0, 0x9F]),                   // 8: incomplete prefix followed by invalid break
            mk(b"A\xF0\x9F\x9A\x80"),            // 9: breaks pending -> emits \u{FFFD}A🚀
            mk(&[0xE4, 0xB8]),                   // 10: truncated at EOF
        ];
        let tok = build_synthetic_bpe(vocab, &[], &[]);

        // Test 1: 1+1+1+1 split emoji via zero-alloc `push_token_str`
        let mut d = StreamingUtf8Detokenizer::new();
        assert_eq!(d.push_token_str(&tok, 0), "");
        assert_eq!(d.push_token_str(&tok, 1), "");
        assert_eq!(d.push_token_str(&tok, 2), "");
        assert_eq!(d.push_token_str(&tok, 3), "🚀");
        assert_eq!(d.flush_lossy_str(), "");

        // Test 2: Back-to-back mixed ASCII + split 4-byte + split 3-byte + split 2-byte
        let mut acc = String::new();
        let seq = [4, 5, 6, 7];
        for &id in &seq {
            let piece = d.push_token_str(&tok, id);
            acc.push_str(piece);
        }
        assert_eq!(acc, "hi🚀!中×ok");
        assert!(!d.has_pending());

        // Test 3: Broken pending sequence followed by valid emoji matches `from_utf8_lossy`
        assert_eq!(d.push_token_str(&tok, 8), "");
        assert_eq!(d.push_token_str(&tok, 9), "\u{FFFD}A🚀");
        assert!(!d.has_pending());

        // Test 4: Truncated trailing sequence at EOF
        assert_eq!(d.push_token_str(&tok, 10), "");
        assert!(d.has_pending());
        assert_eq!(d.flush_lossy_str(), "\u{FFFD}");
        assert!(!d.has_pending());
        // Prove zero heap allocations inside `StreamingUtf8Detokenizer` across all split boundaries!
        assert_eq!(d.overflow.capacity(), 0);

        // Test 5: `decode` matches `String::from_utf8_lossy` across all concatenated bytes
        let all_ids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let mut raw = Vec::new();
        for &id in &all_ids {
            tok.token_to_bytes(id, &mut raw);
        }
        assert_eq!(tok.decode(&all_ids), String::from_utf8_lossy(&raw));
    }

    #[test]
    fn pre_tokenizer_qwen2_llama3_gpt2_digit_and_contraction_rules() {
        fn split_all(s: &str, kind: PreTokenizerKind) -> Vec<&str> {
            let bytes = s.as_bytes();
            let mut out = Vec::new();
            let mut i = 0;
            while i < bytes.len() {
                let end = next_pretoken_end(s, bytes, i, kind);
                assert!(end > i, "pre-tokenizer must always advance");
                out.push(&s[i..end]);
                i = end;
            }
            out
        }

        // Qwen2/Qwen4: single-digit split, case-insensitive contractions, space+punct+nl
        assert_eq!(
            split_all("It'S 12345 &[f32]\n   hi", PreTokenizerKind::Qwen2),
            vec!["It", "'S", " ", "1", "2", "3", "4", "5", " &[", "f", "3", "2", "]\n", "  ", " hi"]
        );
        // Llama3: up to 3-digit split
        assert_eq!(
            split_all("val=12345", PreTokenizerKind::Llama3),
            vec!["val", "=", "123", "45"]
        );
        // GPT-2: multi-digit runs + optional space before digits
        assert_eq!(
            split_all("sum 12345's", PreTokenizerKind::Gpt2),
            vec!["sum", " 12345", "'s"]
        );
        // DeepSeek3 (DeepSeek-V3 / V4 / V4.1): isolated \p{N}{1,3}, isolated CJK/Kana,
        // ASCII punct + ASCII alpha, optional non-punct prefix + letters, space+punct+nl
        assert_eq!(
            classify_pre_tokenizer("deepseek-v3"),
            PreTokenizerKind::DeepSeek3
        );
        assert_eq!(
            classify_pre_tokenizer("deepseek41"),
            PreTokenizerKind::DeepSeek3
        );
        assert_eq!(
            split_all(
                "What is 37 * 43? Show one short line of work.",
                PreTokenizerKind::DeepSeek3
            ),
            vec![
                "What", " is", " ", "37", " *", " ", "43", "?", " Show", " one", " short",
                " line", " of", " work", "."
            ]
        );
        assert_eq!(
            split_all("   123   世界 hello世界! \"hi\" (foo) val=12345", PreTokenizerKind::DeepSeek3),
            vec![
                "   ", "123", "   ", "世界", " hello", "世界", "!", " \"", "hi", "\"", " (",
                "foo", ")", " val", "=", "123", "45"
            ]
        );
        assert_eq!(
            split_all("def foo(a, b):\n    return a + b\n", PreTokenizerKind::DeepSeek3),
            vec![
                "def", " foo", "(a", ",", " b", "):\n", "   ", " return", " a", " +", " b", "\n"
            ]
        );
    }

    #[test]
    fn double_array_trie_longest_match_and_false_positives() {
        let (b2u, _) = build_gpt2_byte_tables();
        let mut vocab: Vec<String> = (0..256).map(|b| b2u[b].to_string()).collect();
        let id_short = vocab.len();
        vocab.push("<|".to_string());
        let id_start = vocab.len();
        vocab.push("<|im_start|>".to_string());
        let id_end = vocab.len();
        vocab.push("<|im_end|>".to_string());
        let id_inst = vocab.len();
        vocab.push("[INST]".to_string());

        let tok = build_synthetic_bpe(vocab, &[], &[id_short, id_start, id_end, id_inst]);

        // Longest match wins (`<|im_start|>` over `<|`), false positives (`Vec<i32>`, `[0]`) pass cleanly
        let prompt = "<|im_start|>Vec<i32>[0]<|im_end|>[INST]<|";
        let ids = tok.encode(prompt, false);
        assert_eq!(ids[0], id_start as i32);
        assert!(ids.contains(&(id_end as i32)));
        assert!(ids.contains(&(id_inst as i32)));
        assert_eq!(*ids.last().unwrap(), id_short as i32);
        assert_eq!(tok.decode(&ids), prompt);
    }

    #[test]
    fn bpe_short_cached_and_long_heap_paths_are_bit_identical() {
        let (b2u, _) = build_gpt2_byte_tables();
        let mut vocab: Vec<String> = (0..256).map(|b| b2u[b].to_string()).collect();
        let extra = [
            "aa", "aaaa", "aaaaaaaa", "ab", "ba", "aba", "baba", "abab", "ababa",
        ];
        for s in extra {
            vocab.push(s.to_string());
        }
        let merges = [
            ("a", "a"),
            ("a", "b"),
            ("b", "a"),
            ("aa", "aa"),
            ("ab", "a"),
            ("ba", "ba"),
            ("ab", "ab"),
            ("aaaa", "aaaa"),
            ("aba", "ba"),
        ];
        let tok = build_synthetic_bpe(vocab, &merges, &[]);

        // Build a 130-byte unbroken alphabetic word (> BPE_HEAP_THRESHOLD = 64)
        let long_word = "a".repeat(37) + &"ababa".repeat(15) + &"ba".repeat(9);
        assert!(long_word.len() > BPE_HEAP_THRESHOLD);

        let mut scratch_short = BpeScratch::new(0);
        let mut scratch_heap = BpeScratch::new(0);
        for &b in long_word.as_bytes() {
            let tid = tok.byte_to_token[b as usize] as u32;
            scratch_short.syms.push(tid);
            scratch_heap.syms.push(tid);
        }

        let mut out_short = Vec::new();
        let mut out_heap = Vec::new();
        tok.bpe_merge_cached_short(&mut scratch_short, &mut out_short);
        tok.bpe_merge_heap_long(&mut scratch_heap, &mut out_heap);

        assert_eq!(out_short, out_heap);
        assert_eq!(tok.decode(&out_heap), long_word);
    }

    #[test]
    fn sentencepiece_zero_alloc_merges_and_byte_fallback() {
        let mut vocab = vec![
            "\u{2581}".to_string(),
            "h".to_string(),
            "e".to_string(),
            "l".to_string(),
            "o".to_string(),
            "\u{2581}h".to_string(),
            "ll".to_string(),
            "lo".to_string(),
            "\u{2581}he".to_string(),
            "\u{2581}hello".to_string(),
            "he".to_string(),
            "llo".to_string(),
            "<0x21>".to_string(), // '!'
        ];
        let scores = vec![
            -5.0, -4.0, -4.0, -4.0, -4.0, -3.0, -2.5, -2.8, -2.0, -0.5, -3.2, -1.5, -10.0,
        ];
        let mut token_to_id = FxHashMap::default();
        for (i, s) in vocab.iter().enumerate() {
            token_to_id.insert(s.clone(), i as i32);
        }
        let is_special = vec![false; vocab.len()];
        let tok = GgufTokenizer::finish_build(
            TokenizerModelKind::SentencePiece,
            PreTokenizerKind::Qwen2,
            std::mem::take(&mut vocab),
            scores,
            token_to_id,
            PairMergeTable::default(),
            Vec::new(),
            &is_special,
            None,
            0,
            None,
            vec![0],
            false,
            true,
        );

        let ids = tok.encode("hello!", false);
        assert_eq!(ids, vec![9, 12]); // "▁hello" + "<0x21>"
        assert_eq!(tok.decode(&ids), " hello!");
    }

    #[test]
    fn encode_suppresses_double_bos_on_prefixed_chat_prompts() {
        let vocab: Vec<String> = vec![
            "<｜begin▁of▁sentence｜>".into(),
            "<｜end▁of▁sentence｜>".into(),
            "<｜User｜>".into(),
            "H".into(),
            "i".into(),
        ];
        let mut token_to_id = FxHashMap::default();
        for (i, s) in vocab.iter().enumerate() {
            token_to_id.insert(s.clone(), i as i32);
        }
        let is_special = vec![true, true, true, false, false];
        let special_tokens = vec![
            ("<｜begin▁of▁sentence｜>".to_string(), 0),
            ("<｜end▁of▁sentence｜>".to_string(), 1),
            ("<｜User｜>".to_string(), 2),
        ];
        let tok = GgufTokenizer::finish_build(
            TokenizerModelKind::ByteLevelBpe,
            PreTokenizerKind::Llama3,
            vocab,
            vec![0.0; 5],
            token_to_id,
            PairMergeTable::default(),
            special_tokens,
            &is_special,
            Some(0),
            1,
            None,
            vec![1],
            true,
            true,
        );
        let ids = tok.encode("<｜begin▁of▁sentence｜><｜User｜>Hi", true);
        assert_eq!(ids, vec![0, 2, 3, 4], "must never emit duplicate BOS [0, 0, ...]");
        let raw_ids = tok.encode("Hi", true);
        assert_eq!(raw_ids, vec![0, 3, 4], "raw text without BOS still gets single BOS");
    }

    #[test]
    fn live_qwen4_bpe_tokenizer_roundtrips_prompt() {
        let Some(path) = opt_in_qwen4_model_dir() else {
            return;
        };
        let model = GgufModel::open(path).unwrap();
        let tok = GgufTokenizer::from_gguf_header(&model.primary_header).unwrap();
        assert!(tok.vocab_size() > 100_000);
        assert_eq!(tok.tokenizer_sha256, QWEN4_EXPECTED_SHA256);
        let text = "Hello world! fn main() { println!(\"Oflo v8 🚀\"); }";
        let ids = tok.encode(text, false);
        assert!(!ids.is_empty());
        let decoded = tok.decode(&ids);
        assert_eq!(decoded, text);
    }

    #[test]
    fn live_qwen4_p1_p2_p3_exact_baseline_parity() {
        let Some(path) = opt_in_qwen4_model_dir() else {
            return;
        };
        let model = GgufModel::open(path).unwrap();
        let tok = GgufTokenizer::from_gguf_header(&model.primary_header).unwrap();

        // 1. Exact SHA-256 parity
        assert_eq!(tok.tokenizer_sha256, QWEN4_EXPECTED_SHA256);

        // 2. Exact bit-identical token IDs vs `benchmarks/baseline_b13642.json` (`stock_b13642`)
        let p1 = "Solve step by step and give the final integer answer: If a GPU has 84 streaming multiprocessors and each runs 4 warps of 32 threads, how many threads run concurrently? Answer:";
        let p1_exp: Vec<i32> = vec![
            50, 3815, 2923, 539, 2923, 321, 2873, 279, 1534, 7308, 4087, 25, 1368, 264, 21966, 682,
            220, 23, 19, 16350, 12197, 39499, 1052, 321, 1754, 8213, 220, 19, 3980, 1630, 314, 220,
            18, 17, 14145, 11, 1204, 1599, 14145, 1542, 75352, 30, 21134, 25,
        ];
        assert_eq!(tok.encode(p1, false), p1_exp, "p1_math_blackwell parity");
        assert_eq!(tok.decode(&p1_exp), p1);

        let p2 = "Write a concise Rust function pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 that computes the exact dot product with an assertion that lengths match:\n```rust\n";
        let p2_exp: Vec<i32> = vec![
            7734, 264, 61446, 32671, 709, 6466, 5003, 12391, 736, 18, 17, 2784, 25, 43112, 69, 18,
            17, 1089, 292, 25, 43112, 69, 18, 17, 2387, 1411, 281, 18, 17, 421, 55288, 279, 4581,
            12391, 1918, 440, 449, 26532, 421, 27396, 2353, 25, 198, 71093, 34602, 198,
        ];
        assert_eq!(tok.encode(p2, false), p2_exp, "p2_rust_dot_f32 parity");
        assert_eq!(tok.decode(&p2_exp), p2);

        let p3 = "Explain in three numbered bullet points why paged KV caching reduces GPU memory fragmentation during variable-length LLM serving:\n1.";
        let p3_exp: Vec<i32> = vec![
            814, 20139, 303, 2250, 47193, 16916, 3387, 3069, 280, 3173, 81726, 45850, 24469, 21966,
            4779, 84338, 2261, 3759, 28365, 436, 10673, 13092, 25, 198, 16, 13,
        ];
        assert_eq!(tok.encode(p3, false), p3_exp, "p3_paged_kv parity");
        assert_eq!(tok.decode(&p3_exp), p3);

        // 3. Verify baseline generated texts (Unicode `×`, Rust indentation/code, Markdown)
        let p1_gen = " 84 × 4 × 32 = 10752.\n\nThe calculation is performed as follows: 84 streaming multiprocessors × 4 warps per multiprocessor × 32 threads per warp = 10752 threads running concurrently. The final integer answer is 10752.";
        let p1_gen_ids = tok.encode(p1_gen, false);
        assert_eq!(p1_gen_ids.len(), 72);
        assert_eq!(&p1_gen_ids[..6], &[220, 23, 19, 23985, 220, 19]);
        assert_eq!(tok.decode(&p1_gen_ids), p1_gen);

        let p2_gen = "pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {\n    assert_eq!(a.len(), b.len());\n    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()\n}\n```\nThen write a second function pub fn dot_f32_simd(a: &[f32], b: &[f32]) -> f32 that uses the portable_simd crate to process 8 elements at a time, with a scalar tail loop for remaining elements. The SIMD version should use f32x";
        let p2_gen_ids = tok.encode(p2_gen, false);
        assert_eq!(p2_gen_ids.len(), 128);
        assert_eq!(tok.decode(&p2_gen_ids), p2_gen);

        let p3_gen = " \n2. \n3.\n\n1. **Eliminates Contiguous Memory Requirements**: Traditional KV caching requires allocating large, contiguous blocks of GPU memory for each request, which is difficult to predict and manage for variable-length sequences. Paged KV caching removes this requirement by dividing the KV cache into fixed-size, non-contiguous blocks (pages), allowing the system to allocate memory dynamically without needing large, continuous chunks.\n2. **Enables Efficient Memory Reuse and Compaction**: Because the KV cache is stored in discrete pages, the system can easily reuse freed pages for new requests or different sequences. This prevents the accumulation of small,";
        let p3_gen_ids = tok.encode(p3_gen, false);
        assert_eq!(p3_gen_ids.len(), 128);
        assert_eq!(tok.decode(&p3_gen_ids), p3_gen);

        // 4. Streaming zero-alloc detokenization across all 3 prompts + emojis + ChatML specials
        let chat = format!("<|im_start|>user\n{p1}\n🚀🦀中文\n<|im_end|>\n<|im_start|>assistant\n");
        let chat_ids = tok.encode(&chat, false);
        assert_eq!(chat_ids[0], 248_045); // <|im_start|>
        let mut detok = StreamingUtf8Detokenizer::new();
        let mut streamed = String::new();
        for &id in &chat_ids {
            streamed.push_str(detok.push_token_str(&tok, id));
        }
        streamed.push_str(detok.flush_lossy_str());
        assert_eq!(streamed, chat);
        assert_eq!(detok.overflow.capacity(), 0);
    }

    #[test]
    fn live_qwen4_4k_8k_coding_prompt_benchmark_and_parity() {
        let Some(path) = opt_in_qwen4_model_dir() else {
            return;
        };
        let model = GgufModel::open(path).unwrap();
        let t_load = Instant::now();
        let tok = GgufTokenizer::from_gguf_header(&model.primary_header).unwrap();
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

        // Construct ~4K-token, ~8K-token, and ~16K-token realistic Rust/CUDA coding prompts,
        // plus a high-entropy unrepeated ~4K coding prompt (worst-case piece cache miss stress).
        let prompt_4k = build_coding_prompt(10);
        let prompt_8k = build_coding_prompt(20);
        let prompt_16k = build_coding_prompt(40);
        let prompt_4k_hi_ent = build_high_entropy_4k_prompt();

        let ids_4k = tok.encode(&prompt_4k, false);
        let ids_8k = tok.encode(&prompt_8k, false);
        let ids_16k = tok.encode(&prompt_16k, false);
        let ids_hi_ent = tok.encode(&prompt_4k_hi_ent, false);
        assert!(
            ids_4k.len() >= 3800 && ids_4k.len() <= 4800,
            "expected ~4K tokens, got {}",
            ids_4k.len()
        );
        assert!(
            ids_8k.len() >= 7600 && ids_8k.len() <= 9600,
            "expected ~8K tokens, got {}",
            ids_8k.len()
        );
        assert!(
            ids_16k.len() >= 15_000 && ids_16k.len() <= 19_200,
            "expected ~16K tokens, got {}",
            ids_16k.len()
        );
        assert_eq!(tok.decode(&ids_4k), prompt_4k);
        assert_eq!(tok.decode(&ids_8k), prompt_8k);
        assert_eq!(tok.decode(&ids_hi_ent), prompt_4k_hi_ent);

        // Build legacy String-keyed merge map and verify 100% bit-identical parity + speedup.
        let mut legacy_ranks: FxHashMap<(String, String), u32> = FxHashMap::default();
        if let Some(merges) = model
            .primary_header
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(GgufValue::as_array)
        {
            legacy_ranks.reserve(merges.len());
            for (rank, m) in merges.iter().enumerate() {
                if let Some(s) = m.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        legacy_ranks.insert((a.to_string(), b.to_string()), rank as u32);
                    }
                }
            }
        }

        // Verify bit-identical parity against legacy String-allocating BPE on 4K coding chunk
        // AND high-entropy 4K chunk.
        let parity_chunk = prompt_4k
            .replace("<|im_start|>", "")
            .replace("<|im_end|>", "")
            .replace("<think>", "");
        let t_legacy = Instant::now();
        let legacy_ids = legacy_bpe_encode_chunk(&tok, &legacy_ranks, &parity_chunk);
        let legacy_ms = t_legacy.elapsed().as_secs_f64() * 1000.0;
        let fast_parity_ids = tok.encode(&parity_chunk, false);
        assert_eq!(
            fast_parity_ids, legacy_ids,
            "fast PairMergeTable BPE must be 100% bit-identical to legacy String BPE on 4K coding prompt"
        );

        let t_legacy_hi = Instant::now();
        let legacy_hi_ids = legacy_bpe_encode_chunk(&tok, &legacy_ranks, &prompt_4k_hi_ent);
        let legacy_hi_ms = t_legacy_hi.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(
            ids_hi_ent, legacy_hi_ids,
            "fast PairMergeTable BPE must be 100% bit-identical on high-entropy 4K prompt"
        );

        // Timed runs (median of 15 iterations in release, 5 in debug).
        let iters = if cfg!(debug_assertions) { 5 } else { 15 };
        let bench_encode = |prompt: &str| -> f64 {
            let mut times = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                let res = tok.encode(prompt, false);
                std::hint::black_box(&res);
                times.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            times.sort_by(|a, b| a.total_cmp(b));
            times[times.len() / 2]
        };

        let med_4k_ms = bench_encode(&prompt_4k);
        let med_8k_ms = bench_encode(&prompt_8k);
        let med_16k_ms = bench_encode(&prompt_16k);
        let med_hi_ent_ms = bench_encode(&prompt_4k_hi_ent);
        let speedup_4k = legacy_ms / med_4k_ms.max(1e-6);
        let speedup_hi = legacy_hi_ms / med_hi_ent_ms.max(1e-6);

        // Measure zero-alloc streaming detokenizer throughput on the 4K token stream.
        let mut detok = StreamingUtf8Detokenizer::new();
        let mut detok_bytes = 0usize;
        let t_detok = Instant::now();
        for &id in &ids_4k {
            detok_bytes += detok.push_token_str(&tok, id).len();
        }
        detok_bytes += detok.flush_lossy_str().len();
        let detok_us = t_detok.elapsed().as_secs_f64() * 1_000_000.0;
        let detok_ns_per_tok = (detok_us * 1000.0) / (ids_4k.len() as f64);
        assert_eq!(detok_bytes, prompt_4k.len());
        assert_eq!(detok.overflow.capacity(), 0);

        eprintln!(
            "[W5-S05 Qwen4 BPE] load={load_ms:.2}ms | 4K ({} tok): {med_4k_ms:.3}ms ({:.1}us, {speedup_4k:.1}x vs legacy {legacy_ms:.2}ms) | 4K-hi-ent ({} tok): {med_hi_ent_ms:.3}ms ({:.1}us, {speedup_hi:.1}x vs legacy {legacy_hi_ms:.2}ms) | 8K ({} tok): {med_8k_ms:.3}ms ({:.1}us) | 16K ({} tok): {med_16k_ms:.3}ms ({:.1}us) | detok={detok_us:.1}us ({detok_ns_per_tok:.1} ns/tok, 0 heap allocs)",
            ids_4k.len(),
            med_4k_ms * 1000.0,
            ids_hi_ent.len(),
            med_hi_ent_ms * 1000.0,
            ids_8k.len(),
            med_8k_ms * 1000.0,
            ids_16k.len(),
            med_16k_ms * 1000.0,
        );

        assert!(
            speedup_4k >= 5.0,
            "expected >= 5x speedup vs legacy String BPE on 4K coding prompt, got {speedup_4k:.2}x (fast={med_4k_ms:.3}ms, legacy={legacy_ms:.2}ms)"
        );
        assert!(
            speedup_hi >= 5.0,
            "expected >= 5x speedup vs legacy String BPE on high-entropy 4K prompt, got {speedup_hi:.2}x (fast={med_hi_ent_ms:.3}ms, legacy={legacy_hi_ms:.2}ms)"
        );
        #[cfg(not(debug_assertions))]
        {
            assert!(
                med_4k_ms < 1.5,
                "expected 4K prompt tokenization < 1.5 ms in release, got {med_4k_ms:.3} ms"
            );
            assert!(
                med_hi_ent_ms < 1.5,
                "expected high-entropy 4K prompt tokenization < 1.5 ms in release, got {med_hi_ent_ms:.3} ms"
            );
            assert!(
                med_8k_ms < 1.5,
                "expected 8K prompt tokenization < 1.5 ms in release, got {med_8k_ms:.3} ms"
            );
        }
    }
}
