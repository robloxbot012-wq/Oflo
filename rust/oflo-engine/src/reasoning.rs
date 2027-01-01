//! Pure-Rust reasoning stream parser, prompt-effort classifier, and loop/budget guard.
//!
//! Separates chain-of-thought (`<think>...</think>`) from final answer content across arbitrary
//! UTF-8 token chunk boundaries while preserving unconstrained reasoning depth by default and
//! preventing runaway repetition loops or `max_tokens` starvation.

/// Streaming thinking-channel framing mode for a model/request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningMode {
    /// Prompt template already opened `<think>`; generated tokens start in the reasoning channel
    /// until `</think>` is emitted.
    ImplicitOpenThink,
    /// Generated tokens start in the content channel and enter/exit reasoning on explicit
    /// `<think>` and `</think>` tags.
    ExplicitThinkTags,
    /// Reasoning extraction disabled; all text passes straight through to `content`.
    Disabled,
}

/// Reasoning depth / budget policy for a generation request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReasoningEffort {
    /// Unconstrained depth by default unless the prompt carries an explicit brevity cue.
    #[default]
    Auto,
    /// Compact thinking budget suited for brief answers and routine extraction.
    Low,
    /// Moderate thinking budget for multi-step analysis and editing.
    Medium,
    /// Unconstrained thinking depth with relaxed `4x` (`>=16`-token) loop detection.
    High,
    /// Thinking disabled; close thinking immediately if the model enters it.
    Off,
}

/// Explicit brevity / anti-elaboration phrases that opt an `Auto` request into compact reasoning.
/// Deliberately excludes generic task verbs or terse math/coding syntax so hard prompts are never
/// lobotomized.
const BREVITY_PHRASES: &[&str] = &[
    "one short line",
    "short line of work",
    "single short line",
    "in one line",
    "one line only",
    "single line only",
    "in one sentence",
    "one sentence only",
    "just the answer",
    "only the answer",
    "answer only",
    "final answer only",
    "no explanation",
    "without explanation",
    "do not explain",
    "don't explain",
    "be brief",
    "keep it brief",
    "keep it short",
    "short answer",
    "concise answer",
    "in a few words",
    "just the number",
    "number only",
];

/// Whole-word brevity cues checked with ASCII word boundaries.
const BREVITY_WORDS: &[&str] = &["briefly", "tldr", "tl;dr"];

impl ReasoningEffort {
    /// Loosely parses a caller-provided effort label (case/whitespace insensitive).
    pub fn parse_loose(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" | "default" | "adaptive" => Some(Self::Auto),
            "low" | "minimal" | "brief" | "short" | "fast" => Some(Self::Low),
            "medium" | "med" | "moderate" | "balanced" | "normal" => Some(Self::Medium),
            "high" | "max" | "deep" | "unconstrained" | "thorough" => Some(Self::High),
            "off" | "none" | "disabled" | "false" | "0" | "no" => Some(Self::Off),
            _ => None,
        }
    }

    /// Returns the canonical lowercase string name for this effort tier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Off => "off",
        }
    }

    /// Returns `true` when `prompt_text` contains an explicit brevity cue.
    pub fn has_brevity_cue(prompt_text: &str) -> bool {
        if prompt_text.trim().is_empty() {
            return false;
        }
        let normalized = normalize_ascii_whitespace_lower(prompt_text);
        if BREVITY_PHRASES
            .iter()
            .any(|phrase| contains_with_word_boundaries(&normalized, phrase))
        {
            return true;
        }
        BREVITY_WORDS
            .iter()
            .any(|word| contains_with_word_boundaries(&normalized, word))
    }

    /// Resolves effective reasoning effort for a prompt.
    ///
    /// - Explicit non-`Auto` values are honored verbatim.
    /// - In `Auto` (or `None`), defaults to unconstrained depth (`Auto`) unless explicit brevity
    ///   cues like `"one short line"`, `"just the answer"`, `"briefly"`, or `"no explanation"`
    ///   appear, in which case it returns `Low`. Terse-but-hard math or coding prompts without
    ///   brevity cues remain `Auto`.
    pub fn infer_for_prompt(prompt_text: &str, explicit: Option<Self>) -> Self {
        if let Some(eff) = explicit {
            if eff != Self::Auto {
                return eff;
            }
        }
        if Self::has_brevity_cue(prompt_text) {
            Self::Low
        } else {
            Self::Auto
        }
    }
}

fn normalize_ascii_whitespace_lower(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_space = true;
    for ch in input.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn contains_with_word_boundaries(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    let hb = haystack.as_bytes();
    let nb = needle.as_bytes();
    let mut search_from = 0usize;
    while let Some(rel) = haystack[search_from..].find(needle) {
        let start = search_from + rel;
        let end = start + nb.len();
        let left_ok = start == 0 || !is_word_byte(hb[start - 1]);
        let right_ok = end == hb.len() || !is_word_byte(hb[end]);
        if left_ok && right_ok {
            return true;
        }
        search_from = start + 1;
        while search_from < haystack.len() && !haystack.is_char_boundary(search_from) {
            search_from += 1;
        }
    }
    false
}

/// Incremental split of a decoded text piece into `reasoning` and `content` channels.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ReasoningDelta {
    pub reasoning: String,
    pub content: String,
}

impl ReasoningDelta {
    /// Returns `true` when both `reasoning` and `content` are empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.reasoning.is_empty() && self.content.is_empty()
    }
}

const OPEN_THINK_TAG: &str = "<think>";
const CLOSE_THINK_TAG: &str = "</think>";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserState {
    Disabled,
    WaitOpenTag,
    InThinking,
    TrimAfterClose {
        newlines_remaining: u8,
        pending_cr: bool,
    },
    ContentPassthrough,
}

/// Streaming UTF-8-safe `<think>` / `</think>` splitter with a bounded 7-byte partial-tag buffer.
///
/// - Buffers at most 6 bytes for a partial `<think>` prefix or 7 bytes for a partial `</think>`
///   prefix, so non-tag text flushes immediately.
/// - Strips up to two leading line breaks (`\n\n` or `\r\n\r\n`) immediately following `</think>`.
/// - Guaranteed UTF-8 safe because every buffered partial-tag byte is 7-bit ASCII.
#[derive(Debug, Clone)]
pub struct ReasoningStreamParser {
    mode: ReasoningMode,
    state: ParserState,
    /// Bounded partial-tag tail buffer (strictly `<= 7` ASCII bytes between `push` calls).
    pending: String,
}

impl ReasoningStreamParser {
    /// Creates a new stream parser in the given [`ReasoningMode`].
    pub fn new(mode: ReasoningMode) -> Self {
        let state = match mode {
            ReasoningMode::ImplicitOpenThink => ParserState::InThinking,
            ReasoningMode::ExplicitThinkTags => ParserState::WaitOpenTag,
            ReasoningMode::Disabled => ParserState::Disabled,
        };
        Self {
            mode,
            state,
            pending: String::with_capacity(CLOSE_THINK_TAG.len()),
        }
    }

    /// Returns `true` while the parser is currently inside a reasoning block.
    #[inline]
    pub fn is_in_thinking(&self) -> bool {
        matches!(self.state, ParserState::InThinking)
    }

    /// Feeds the next decoded UTF-8 piece and returns any immediately emit-ready delta.
    pub fn push(&mut self, piece: &str) -> ReasoningDelta {
        let mut out = ReasoningDelta::default();
        if piece.is_empty() {
            return out;
        }
        if matches!(self.state, ParserState::Disabled | ParserState::ContentPassthrough) {
            out.content.push_str(piece);
            return out;
        }

        let mut buf = if self.pending.is_empty() {
            piece.to_owned()
        } else {
            let mut combined = String::with_capacity(self.pending.len() + piece.len());
            combined.push_str(&self.pending);
            self.pending.clear();
            combined.push_str(piece);
            combined
        };
        let mut cursor = 0usize;

        while cursor < buf.len() {
            match self.state {
                ParserState::Disabled | ParserState::ContentPassthrough => {
                    out.content.push_str(&buf[cursor..]);
                    cursor = buf.len();
                }
                ParserState::WaitOpenTag => {
                    let rest = &buf[cursor..];
                    if let Some(pos) = rest.find(OPEN_THINK_TAG) {
                        out.content.push_str(&rest[..pos]);
                        cursor += pos + OPEN_THINK_TAG.len();
                        self.state = ParserState::InThinking;
                    } else {
                        let hold = longest_proper_prefix_suffix(rest, OPEN_THINK_TAG);
                        let emit_len = rest.len() - hold;
                        out.content.push_str(&rest[..emit_len]);
                        self.pending.push_str(&rest[emit_len..]);
                        cursor = buf.len();
                    }
                }
                ParserState::InThinking => {
                    let rest = &buf[cursor..];
                    if let Some(pos) = rest.find(CLOSE_THINK_TAG) {
                        out.reasoning.push_str(&rest[..pos]);
                        cursor += pos + CLOSE_THINK_TAG.len();
                        self.state = ParserState::TrimAfterClose {
                            newlines_remaining: 2,
                            pending_cr: false,
                        };
                    } else {
                        let hold = longest_proper_prefix_suffix(rest, CLOSE_THINK_TAG);
                        let emit_len = rest.len() - hold;
                        out.reasoning.push_str(&rest[..emit_len]);
                        self.pending.push_str(&rest[emit_len..]);
                        cursor = buf.len();
                    }
                }
                ParserState::TrimAfterClose {
                    mut newlines_remaining,
                    mut pending_cr,
                } => {
                    let bytes = buf.as_bytes();
                    let mut exited = false;
                    while cursor < bytes.len() && newlines_remaining > 0 {
                        let b = bytes[cursor];
                        if pending_cr {
                            pending_cr = false;
                            if b == b'\n' {
                                cursor += 1;
                                newlines_remaining -= 1;
                                continue;
                            } else {
                                // Lone '\r' was not part of "\r\n"; restore it to content stream.
                                let tail = buf[cursor..].to_owned();
                                buf.clear();
                                buf.push('\r');
                                buf.push_str(&tail);
                                cursor = 0;
                                exited = true;
                                break;
                            }
                        }
                        if b == b'\n' {
                            cursor += 1;
                            newlines_remaining -= 1;
                        } else if b == b'\r' {
                            cursor += 1;
                            pending_cr = true;
                        } else {
                            exited = true;
                            break;
                        }
                    }

                    if exited || newlines_remaining == 0 {
                        self.state = match self.mode {
                            ReasoningMode::ImplicitOpenThink => ParserState::ContentPassthrough,
                            ReasoningMode::ExplicitThinkTags => ParserState::WaitOpenTag,
                            ReasoningMode::Disabled => ParserState::Disabled,
                        };
                    } else {
                        self.state = ParserState::TrimAfterClose {
                            newlines_remaining,
                            pending_cr,
                        };
                    }
                }
            }
        }

        debug_assert!(self.pending.len() < CLOSE_THINK_TAG.len());
        out
    }

    /// Flushes any buffered partial-tag tail at end-of-stream so no characters are dropped.
    pub fn finish(&mut self) -> ReasoningDelta {
        let mut out = ReasoningDelta::default();
        if !self.pending.is_empty() {
            match self.state {
                ParserState::InThinking => out.reasoning.push_str(&self.pending),
                ParserState::WaitOpenTag
                | ParserState::Disabled
                | ParserState::ContentPassthrough
                | ParserState::TrimAfterClose { .. } => out.content.push_str(&self.pending),
            }
            self.pending.clear();
        }
        if let ParserState::TrimAfterClose { pending_cr, .. } = &mut self.state {
            *pending_cr = false;
        }
        out
    }
}

/// Returns the length (`0..tag.len()`) of the longest suffix of `text` that matches a non-empty
/// proper prefix of ASCII `tag`. Because `tag` is pure 7-bit ASCII, `text.len() - ret` is always
/// a valid UTF-8 char boundary.
#[inline]
fn longest_proper_prefix_suffix(text: &str, tag: &str) -> usize {
    let tb = text.as_bytes();
    let nb = tag.as_bytes();
    let max_len = tb.len().min(nb.len().saturating_sub(1));
    for len in (1..=max_len).rev() {
        if tb[tb.len() - len..] == nb[..len] {
            return len;
        }
    }
    0
}

/// Control contract passed from the HTTP layer into `OfloEngine`'s token decode loop so
/// `ReasoningBudgetAndLoopGuard` can genuinely inject `</think>` tokens into the model's KV cache
/// (forcing the model out of thinking mode and into its final answer) rather than only flipping
/// the HTTP egress parser.
#[derive(Debug, Clone)]
pub struct ReasoningDecodeControl {
    pub effort: ReasoningEffort,
    pub brevity_cue: bool,
    pub mode: ReasoningMode,
    pub close_think_tokens: Vec<u32>,
}

/// Action returned by [`ReasoningBudgetAndLoopGuard::observe_token`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardAction {
    /// Continue normal token generation.
    Continue,
    /// Terminate the thinking phase cleanly (inject `</think>\n` or `close_think_token_id`).
    InjectCloseThink,
}

const MAX_THINK_WINDOW_TOKENS: usize = 512;
const COMPACT_TRIGGER_TOKENS: usize = 1024;
const LOW_EFFORT_SOFT_CAP: usize = 256;
const MEDIUM_EFFORT_SOFT_CAP: usize = 1024;

/// Token-level reasoning budget & rolling n-gram repetition guard.
///
/// - Reserves `answer_reserve_tokens` in `64..=128` whenever `max_tokens > 0` so thinking cannot
///   starve the final answer.
/// - Applies a soft thinking token budget **only** for `Low`, `Medium`, or brevity-cued `Auto`;
///   default `Auto` and `High` preserve unconstrained reasoning depth.
/// - Detects degenerate loops via `3x` rolling n-gram repeats on `8..=24` tokens in
///   `Auto`/`Low`/`Medium`, and `4x` repeats on `>=16` tokens in `High`.
#[derive(Debug, Clone)]
pub struct ReasoningBudgetAndLoopGuard {
    effort: ReasoningEffort,
    max_tokens: usize,
    close_think_token_id: Option<u32>,
    answer_reserve_tokens: usize,
    soft_think_budget: Option<usize>,
    total_tokens_seen: usize,
    thinking_tokens_seen: usize,
    injected_close_think: bool,
    think_tokens: Vec<u32>,
}

impl ReasoningBudgetAndLoopGuard {
    /// Creates a new guard for a generation request.
    pub fn new(
        effort: ReasoningEffort,
        max_tokens: usize,
        close_think_token_id: Option<u32>,
    ) -> Self {
        let answer_reserve_tokens = if max_tokens == 0 {
            0
        } else {
            (max_tokens / 8).clamp(64, 128)
        };
        let soft_think_budget = compute_soft_budget(effort, max_tokens, answer_reserve_tokens);
        Self {
            effort,
            max_tokens,
            close_think_token_id,
            answer_reserve_tokens,
            soft_think_budget,
            total_tokens_seen: 0,
            thinking_tokens_seen: 0,
            injected_close_think: false,
            think_tokens: Vec::with_capacity(256),
        }
    }

    /// Optionally marks an `Auto`-effort guard as brevity-cued, enabling the `Low` soft budget
    /// while preserving `Auto` loop-detection settings.
    pub fn with_brevity_cue(mut self, brevity_cued: bool) -> Self {
        if brevity_cued && self.effort == ReasoningEffort::Auto {
            self.soft_think_budget = compute_soft_budget(
                ReasoningEffort::Low,
                self.max_tokens,
                self.answer_reserve_tokens,
            );
        }
        self
    }

    /// Returns the effective token reserve kept for the final answer (`64..=128` when bounded).
    #[inline]
    pub const fn answer_reserve_tokens(&self) -> usize {
        self.answer_reserve_tokens
    }

    /// Returns the soft thinking token budget, if enabled for this effort tier.
    #[inline]
    pub const fn soft_think_budget(&self) -> Option<usize> {
        self.soft_think_budget
    }

    /// Returns the number of tokens observed while inside thinking.
    #[inline]
    pub const fn thinking_tokens_seen(&self) -> usize {
        self.thinking_tokens_seen
    }

    /// Returns the configured `</think>` token ID, if known to the tokenizer.
    #[inline]
    pub const fn close_think_token_id(&self) -> Option<u32> {
        self.close_think_token_id
    }

    /// Returns the configured [`ReasoningEffort`].
    #[inline]
    pub const fn effort(&self) -> ReasoningEffort {
        self.effort
    }

    /// Observes one generated token and decides whether the engine should continue or inject
    /// `</think>` to transition cleanly into the final answer.
    pub fn observe_token(&mut self, token_id: u32, still_thinking: bool) -> GuardAction {
        self.total_tokens_seen = self.total_tokens_seen.saturating_add(1);

        if !still_thinking {
            self.injected_close_think = false;
            self.think_tokens.clear();
            return GuardAction::Continue;
        }

        if self.close_think_token_id == Some(token_id) {
            self.injected_close_think = false;
            self.think_tokens.clear();
            return GuardAction::Continue;
        }

        if self.injected_close_think {
            return GuardAction::Continue;
        }

        self.thinking_tokens_seen = self.thinking_tokens_seen.saturating_add(1);
        self.think_tokens.push(token_id);
        if self.think_tokens.len() > COMPACT_TRIGGER_TOKENS {
            let drain_count = self.think_tokens.len() - MAX_THINK_WINDOW_TOKENS;
            self.think_tokens.drain(..drain_count);
        }

        if self.effort == ReasoningEffort::Off {
            self.injected_close_think = true;
            return GuardAction::InjectCloseThink;
        }

        if self.max_tokens > 0 {
            let hard_think_limit = self.max_tokens.saturating_sub(self.answer_reserve_tokens);
            if self.total_tokens_seen >= hard_think_limit {
                self.injected_close_think = true;
                return GuardAction::InjectCloseThink;
            }
        }

        if let Some(soft) = self.soft_think_budget {
            if self.thinking_tokens_seen >= soft {
                self.injected_close_think = true;
                return GuardAction::InjectCloseThink;
            }
        }

        if self.detect_thinking_loop() {
            self.injected_close_think = true;
            return GuardAction::InjectCloseThink;
        }

        GuardAction::Continue
    }

    fn detect_thinking_loop(&self) -> bool {
        let win = &self.think_tokens;
        let len = win.len();
        let (min_n, max_drifting_n, max_contiguous_n, required) = match self.effort {
            ReasoningEffort::High => (16usize, 32usize, len / 4, 4usize),
            ReasoningEffort::Auto | ReasoningEffort::Low | ReasoningEffort::Medium => {
                // min_n = 5 catches short looping clauses like `"What is 37 * 42?"` (6 BPE tokens)
                // repeated 3x even when interleaved with short filler phrases ("Wait user wrote:").
                (5usize, 24usize, 24usize, 3usize)
            }
            ReasoningEffort::Off => return true,
        };

        if len < min_n * required {
            return false;
        }

        // 1. Fast exact contiguous periodic loop check.
        let cont_hi = max_contiguous_n.min(len / required);
        for n in min_n..=cont_hi {
            if has_contiguous_repeat(win, n, required) {
                return true;
            }
        }

        // 2. Rolling near-contiguous (drifting) non-overlapping n-gram check.
        let drift_hi = max_drifting_n.min(len / required);
        for n in min_n..=drift_hi {
            let max_span = (required * n + (required - 1) * (n + 16)).min(len);
            if has_rolling_repeat(&win[len - max_span..], n, required) {
                return true;
            }
        }

        false
    }
}

fn compute_soft_budget(
    effort: ReasoningEffort,
    max_tokens: usize,
    answer_reserve_tokens: usize,
) -> Option<usize> {
    let hard_cap = if max_tokens == 0 {
        usize::MAX
    } else {
        max_tokens.saturating_sub(answer_reserve_tokens)
    };
    match effort {
        ReasoningEffort::Off => Some(0),
        ReasoningEffort::Low => {
            let raw = if max_tokens == 0 {
                LOW_EFFORT_SOFT_CAP
            } else if max_tokens <= 256 {
                // On tight token budgets (e.g. 128-token quick prompts with brevity cues),
                // cap thinking at ~1/3 of max_tokens so >=2/3 remains for a complete final answer.
                (max_tokens / 3).clamp(24, LOW_EFFORT_SOFT_CAP)
            } else {
                (max_tokens / 4).clamp(64, LOW_EFFORT_SOFT_CAP)
            };
            Some(raw.min(hard_cap))
        }
        ReasoningEffort::Medium => {
            let raw = if max_tokens == 0 {
                MEDIUM_EFFORT_SOFT_CAP
            } else {
                (max_tokens / 2).clamp(256, MEDIUM_EFFORT_SOFT_CAP)
            };
            Some(raw.min(hard_cap))
        }
        ReasoningEffort::Auto | ReasoningEffort::High => None,
    }
}

#[inline]
fn has_contiguous_repeat(win: &[u32], n: usize, required: usize) -> bool {
    let len = win.len();
    if len < n * required {
        return false;
    }
    let tail = &win[len - n..len];
    let last = tail[n - 1];
    let first = tail[0];
    for r in 1..required {
        let start = len - (r + 1) * n;
        if win[start] != first || win[start + n - 1] != last {
            return false;
        }
        if &win[start..start + n] != tail {
            return false;
        }
    }
    true
}

/// Counts non-overlapping occurrences of the trailing `n`-gram scanning right-to-left inside `slice`.
#[inline]
fn has_rolling_repeat(slice: &[u32], n: usize, required: usize) -> bool {
    let len = slice.len();
    if len < n * required {
        return false;
    }
    let needle = &slice[len - n..len];
    let first = needle[0];
    let last = needle[n - 1];
    let mut count = 1usize;
    let mut search_end = len - n;
    while search_end >= n {
        let mut pos = search_end - n;
        let mut found = None;
        loop {
            if slice[pos] == first && slice[pos + n - 1] == last && &slice[pos..pos + n] == needle
            {
                found = Some(pos);
                break;
            }
            if pos == 0 {
                break;
            }
            pos -= 1;
        }
        match found {
            Some(match_pos) => {
                count += 1;
                if count >= required {
                    return true;
                }
                search_end = match_pos;
            }
            None => break,
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_loose_handles_variants_and_rejects_unknown() {
        assert_eq!(
            ReasoningEffort::parse_loose(" AUTO "),
            Some(ReasoningEffort::Auto)
        );
        assert_eq!(
            ReasoningEffort::parse_loose("low"),
            Some(ReasoningEffort::Low)
        );
        assert_eq!(
            ReasoningEffort::parse_loose("brief"),
            Some(ReasoningEffort::Low)
        );
        assert_eq!(
            ReasoningEffort::parse_loose("Medium"),
            Some(ReasoningEffort::Medium)
        );
        assert_eq!(
            ReasoningEffort::parse_loose("HIGH"),
            Some(ReasoningEffort::High)
        );
        assert_eq!(
            ReasoningEffort::parse_loose("off"),
            Some(ReasoningEffort::Off)
        );
        assert_eq!(
            ReasoningEffort::parse_loose("none"),
            Some(ReasoningEffort::Off)
        );
        assert_eq!(ReasoningEffort::parse_loose(""), None);
        assert_eq!(ReasoningEffort::parse_loose("ultra-turbo"), None);
    }

    #[test]
    fn infer_for_prompt_preserves_depth_on_terse_hard_prompts_and_respects_brevity_cues() {
        // Explicit non-Auto overrides everything.
        assert_eq!(
            ReasoningEffort::infer_for_prompt("Just the answer.", Some(ReasoningEffort::High)),
            ReasoningEffort::High
        );
        assert_eq!(
            ReasoningEffort::infer_for_prompt("Prove Riemann hypothesis.", Some(ReasoningEffort::Low)),
            ReasoningEffort::Low
        );
        assert_eq!(
            ReasoningEffort::infer_for_prompt("2+2", Some(ReasoningEffort::Off)),
            ReasoningEffort::Off
        );

        // Terse-but-hard math/coding prompts MUST stay Auto (unconstrained depth).
        for hard_prompt in [
            "Prove that sqrt(2) is irrational.",
            "Solve x^3 + y^3 + z^3 = 42.",
            "Write a lock-free SPSC ring buffer in Rust.",
            "Find the bug in this Red-Black tree deletion.",
            "37 * 43",
        ] {
            assert_eq!(
                ReasoningEffort::infer_for_prompt(hard_prompt, None),
                ReasoningEffort::Auto,
                "prompt should not be lobotomized: {hard_prompt}"
            );
            assert_eq!(
                ReasoningEffort::infer_for_prompt(hard_prompt, Some(ReasoningEffort::Auto)),
                ReasoningEffort::Auto
            );
        }

        // Explicit brevity cues switch Auto -> Low.
        for brief_prompt in [
            "What is 37 * 43? Show one short line of work.",
            "What is 2^10? Just the answer.",
            "Explain TCP handshake briefly.",
            "Capital of Japan, no explanation.",
            "Give me the final answer only.",
            "TL;DR of this diff",
        ] {
            assert_eq!(
                ReasoningEffort::infer_for_prompt(brief_prompt, None),
                ReasoningEffort::Low,
                "brevity cue should trigger Low: {brief_prompt}"
            );
            assert_eq!(
                ReasoningEffort::infer_for_prompt(brief_prompt, Some(ReasoningEffort::Auto)),
                ReasoningEffort::Low
            );
        }
    }

    #[test]
    fn parser_disabled_passes_all_tokens_through_without_buffering() {
        let mut p = ReasoningStreamParser::new(ReasoningMode::Disabled);
        assert!(!p.is_in_thinking());
        let d1 = p.push("<think>abc</think>\n\nxyz");
        assert_eq!(d1.reasoning, "");
        assert_eq!(d1.content, "<think>abc</think>\n\nxyz");
        assert!(!p.is_in_thinking());
        assert!(p.finish().is_empty());
    }

    #[test]
    fn parser_implicit_open_think_splits_and_strips_leading_double_newline() {
        let mut p = ReasoningStreamParser::new(ReasoningMode::ImplicitOpenThink);
        assert!(p.is_in_thinking());

        let d1 = p.push("37 * 40 = 1480; 37 * 3 = 111.");
        assert_eq!(d1.reasoning, "37 * 40 = 1480; 37 * 3 = 111.");
        assert_eq!(d1.content, "");
        assert!(p.is_in_thinking());

        let d2 = p.push("</think>\n\n37 * 43 = 1591");
        assert_eq!(d2.reasoning, "");
        assert_eq!(d2.content, "37 * 43 = 1591");
        assert!(!p.is_in_thinking());

        assert!(p.finish().is_empty());
    }

    #[test]
    fn parser_handles_byte_by_byte_split_tags_and_utf8_boundaries() {
        // ExplicitThinkTags with multibyte UTF-8 right before/inside/after tags, fed 1 char at a time.
        let full = "前置<think>思考中🚀</think>\n\n結果✅";
        let mut p = ReasoningStreamParser::new(ReasoningMode::ExplicitThinkTags);
        let mut reasoning = String::new();
        let mut content = String::new();
        for ch in full.chars() {
            let mut tmp = [0u8; 4];
            let piece = ch.encode_utf8(&mut tmp);
            let d = p.push(piece);
            reasoning.push_str(&d.reasoning);
            content.push_str(&d.content);
        }
        let tail = p.finish();
        reasoning.push_str(&tail.reasoning);
        content.push_str(&tail.content);

        assert_eq!(reasoning, "思考中🚀");
        assert_eq!(content, "前置結果✅");
        assert!(!p.is_in_thinking());
    }

    #[test]
    fn parser_handles_partial_tag_false_alarms_and_7_byte_boundary() {
        let mut p = ReasoningStreamParser::new(ReasoningMode::ImplicitOpenThink);

        // Hold exact 7-byte prefix "</think" across chunk boundary, then mismatch with 's'.
        let d1 = p.push("step 1 </think");
        assert_eq!(d1.reasoning, "step 1 ");
        assert_eq!(d1.content, "");
        assert!(p.is_in_thinking());

        let d2 = p.push("s about it</thi");
        assert_eq!(d2.reasoning, "</thinks about it");
        assert_eq!(d2.content, "");
        assert!(p.is_in_thinking());

        let d3 = p.push("nk>\r\n\r\nDone!");
        assert_eq!(d3.reasoning, "");
        assert_eq!(d3.content, "Done!");
        assert!(!p.is_in_thinking());
        assert!(p.finish().is_empty());
    }

    #[test]
    fn parser_strips_at_most_two_leading_newlines_across_chunks() {
        let mut p = ReasoningStreamParser::new(ReasoningMode::ImplicitOpenThink);
        let _ = p.push("thought</think>");
        assert!(!p.is_in_thinking());
        let d1 = p.push("\n");
        assert_eq!(d1.content, "");
        let d2 = p.push("\n");
        assert_eq!(d2.content, "");
        // Third newline is preserved.
        let d3 = p.push("\nline");
        assert_eq!(d3.content, "\nline");
        assert!(p.finish().is_empty());
    }

    #[test]
    fn parser_finish_flushes_incomplete_partial_tag_without_dropping_text() {
        let mut p_think = ReasoningStreamParser::new(ReasoningMode::ImplicitOpenThink);
        let d1 = p_think.push("still going </thi");
        assert_eq!(d1.reasoning, "still going ");
        let fin = p_think.finish();
        assert_eq!(fin.reasoning, "</thi");
        assert_eq!(fin.content, "");

        let mut p_content = ReasoningStreamParser::new(ReasoningMode::ExplicitThinkTags);
        let c1 = p_content.push("x <thi");
        assert_eq!(c1.content, "x ");
        let cfin = p_content.finish();
        assert_eq!(cfin.content, "<thi");
        assert_eq!(cfin.reasoning, "");
    }

    #[test]
    fn parser_explicit_mode_supports_multiple_think_blocks_and_nested_angle_brackets() {
        let mut p = ReasoningStreamParser::new(ReasoningMode::ExplicitThinkTags);
        let d = p.push("a<b<think>t1</think>\n\nmid<think>t2</think>\nend");
        assert_eq!(d.reasoning, "t1t2");
        assert_eq!(d.content, "a<bmidend");
        assert!(p.finish().is_empty());
    }

    #[test]
    fn guard_reserves_answer_tokens_within_64_to_128_and_only_soft_caps_low_medium() {
        let g_auto = ReasoningBudgetAndLoopGuard::new(ReasoningEffort::Auto, 2048, Some(999));
        assert_eq!(g_auto.answer_reserve_tokens(), 128);
        assert_eq!(g_auto.soft_think_budget(), None);

        let g_high = ReasoningBudgetAndLoopGuard::new(ReasoningEffort::High, 512, Some(999));
        assert_eq!(g_high.answer_reserve_tokens(), 64);
        assert_eq!(g_high.soft_think_budget(), None);

        let g_low = ReasoningBudgetAndLoopGuard::new(ReasoningEffort::Low, 2048, Some(999));
        assert_eq!(g_low.answer_reserve_tokens(), 128);
        assert_eq!(g_low.soft_think_budget(), Some(256));

        let g_med = ReasoningBudgetAndLoopGuard::new(ReasoningEffort::Medium, 2048, Some(999));
        assert_eq!(g_med.answer_reserve_tokens(), 128);
        assert_eq!(g_med.soft_think_budget(), Some(1024));

        let g_brevity_auto = ReasoningBudgetAndLoopGuard::new(ReasoningEffort::Auto, 2048, None)
            .with_brevity_cue(true);
        assert_eq!(g_brevity_auto.soft_think_budget(), Some(256));
    }

    #[test]
    fn guard_enforces_hard_answer_reserve_on_auto_and_high() {
        let mut guard = ReasoningBudgetAndLoopGuard::new(ReasoningEffort::Auto, 256, Some(5000));
        // Reserve = 64 => hard limit = 192.
        for tok in 1..192u32 {
            assert_eq!(
                guard.observe_token(tok, true),
                GuardAction::Continue,
                "unexpected early stop at tok {tok}"
            );
        }
        assert_eq!(guard.observe_token(192, true), GuardAction::InjectCloseThink);
        // Does not spam InjectCloseThink on subsequent observation before close transitions.
        assert_eq!(guard.observe_token(193, true), GuardAction::Continue);
        // Once thinking closes, continues normally.
        assert_eq!(guard.observe_token(194, false), GuardAction::Continue);
    }

    #[test]
    fn guard_detects_3x_repeat_8_to_24_in_auto_and_4x_ge_16_in_high() {
        // 5-token pattern repeated 3x in Auto triggers on final token of 3rd repeat.
        let mut auto_5 = ReasoningBudgetAndLoopGuard::new(ReasoningEffort::Auto, 4096, None);
        let pat5: Vec<u32> = (100..105).collect();
        let mut triggered_5 = false;
        for rep in 0..3 {
            for (i, &tok) in pat5.iter().enumerate() {
                let act = auto_5.observe_token(tok, true);
                if rep == 2 && i == pat5.len() - 1 {
                    assert_eq!(act, GuardAction::InjectCloseThink);
                    triggered_5 = true;
                } else {
                    assert_eq!(act, GuardAction::Continue);
                }
            }
        }
        assert!(triggered_5);

        // 8-token pattern repeated 3x in Auto triggers cleanly once the 5-token prefix repeats 3x.
        let mut auto_8 = ReasoningBudgetAndLoopGuard::new(ReasoningEffort::Auto, 4096, None);
        let pat8: Vec<u32> = (100..108).collect();
        let mut triggered = false;
        for _ in 0..3 {
            for &tok in &pat8 {
                if auto_8.observe_token(tok, true) == GuardAction::InjectCloseThink {
                    triggered = true;
                }
            }
        }
        assert!(triggered);

        // 24-token pattern repeated 3x in Auto triggers cleanly.
        let mut auto_24 = ReasoningBudgetAndLoopGuard::new(ReasoningEffort::Auto, 4096, None);
        let pat24: Vec<u32> = (200..224).collect();
        let mut triggered_24 = false;
        for _ in 0..3 {
            for &tok in &pat24 {
                if auto_24.observe_token(tok, true) == GuardAction::InjectCloseThink {
                    triggered_24 = true;
                }
            }
        }
        assert!(triggered_24);

        // 6-token drifting phrase (e.g. `"What is 37 * 42?"`) separated by 8-token filler
        // phrases repeated 3x must trigger InjectCloseThink immediately on the 3rd repeat.
        let mut auto_drift6 = ReasoningBudgetAndLoopGuard::new(ReasoningEffort::Auto, 4096, None);
        let phrase6: [u32; 6] = [501, 502, 503, 504, 505, 506];
        let filler1: [u32; 7] = [701, 702, 703, 704, 705, 706, 707];
        let filler2: [u32; 8] = [801, 802, 803, 804, 805, 806, 807, 808];
        let mut stream = Vec::new();
        stream.extend_from_slice(&phrase6);
        stream.extend_from_slice(&filler1);
        stream.extend_from_slice(&phrase6);
        stream.extend_from_slice(&filler2);
        stream.extend_from_slice(&phrase6);
        let mut triggered_drift6 = false;
        for &tok in &stream {
            if auto_drift6.observe_token(tok, true) == GuardAction::InjectCloseThink {
                triggered_drift6 = true;
            }
        }
        assert!(triggered_drift6, "expected 6-token drifting 3x repeat to trigger InjectCloseThink");

        // Compact 128-token budget with brevity cue caps thinking at ~42 tokens so final answer fits.
        let g_short_low = ReasoningBudgetAndLoopGuard::new(ReasoningEffort::Low, 128, None);
        assert_eq!(g_short_low.soft_think_budget(), Some(42));

        // Drifting 10-token loop with short unique filler between repeats triggers in Auto.
        let mut auto_drift = ReasoningBudgetAndLoopGuard::new(ReasoningEffort::Auto, 4096, None);
        let pat10: Vec<u32> = (300..310).collect();
        let mut drift_triggered = false;
        for rep in 0..3u32 {
            for &tok in &pat10 {
                if auto_drift.observe_token(tok, true) == GuardAction::InjectCloseThink {
                    drift_triggered = true;
                }
            }
            if rep < 2 {
                // 3-token unique filler
                let _ = auto_drift.observe_token(9000 + rep * 10, true);
                let _ = auto_drift.observe_token(9001 + rep * 10, true);
                let _ = auto_drift.observe_token(9002 + rep * 10, true);
            }
        }
        assert!(drift_triggered);

        // In High mode, a 16-token pattern repeated ONLY 3x must NOT trigger; 4th repeat MUST trigger.
        let mut high_16 = ReasoningBudgetAndLoopGuard::new(ReasoningEffort::High, 4096, None);
        let pat16: Vec<u32> = (400..416).collect();
        for rep in 0..4 {
            for (i, &tok) in pat16.iter().enumerate() {
                let act = high_16.observe_token(tok, true);
                if rep == 3 && i == pat16.len() - 1 {
                    assert_eq!(act, GuardAction::InjectCloseThink);
                } else {
                    assert_eq!(
                        act,
                        GuardAction::Continue,
                        "High mode triggered too early at rep={rep}, i={i}"
                    );
                }
            }
        }

        // In High mode, an 8-token pattern repeated 3x must NOT trigger.
        let mut high_8 = ReasoningBudgetAndLoopGuard::new(ReasoningEffort::High, 4096, None);
        for _ in 0..3 {
            for &tok in &pat8 {
                assert_eq!(high_8.observe_token(tok, true), GuardAction::Continue);
            }
        }
    }

    #[test]
    fn guard_honors_natural_close_think_token_and_off_mode() {
        let mut guard = ReasoningBudgetAndLoopGuard::new(ReasoningEffort::Off, 1024, Some(777));
        // Natural </think> token never triggers duplicate injection.
        assert_eq!(guard.observe_token(777, true), GuardAction::Continue);
        // Any other token while still thinking in Off mode triggers immediate close.
        assert_eq!(guard.observe_token(42, true), GuardAction::InjectCloseThink);
    }
}
