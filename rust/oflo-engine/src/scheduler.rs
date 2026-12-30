//! TTFT-priority chunked prefill & continuous multi-slot batching scheduler (`scheduler`).
//!
//! Designed to hit minimal end-to-end prompt-to-first-token latency (TTFT) AND `>= 2.0x`
//! prompt prefill throughput:
//! - Prioritizes pending prefill chunks (`ubatch 2048..4096`) ahead of decode-only tails so new
//!   interactive requests never stall behind long generation streams.
//! - Uses 1-sweep chunked prefill bounds (`ubatch_size`) so oversized dense/MoE layers are
//!   loaded ONCE per chunk across the whole prompt sweep.
//! - Tracks Radix Prefix Tree hit counts (`cached_prefix_tokens`) so warm coding-harness turns
//!   skip already-cached prompt prefixes immediately.

use crate::sampler::SamplerConfig;
use std::collections::VecDeque;
use std::time::Instant;

/// Scheduler configuration tuning chunked prefill (`ubatch 2048..4096`) and slot concurrency.
#[derive(Debug, Clone, Copy)]
pub struct SchedulerConfig {
    pub max_slots: usize,
    /// Target prefill micro-batch token count (`2048..=4096` for 1-sweep oversized prefill).
    pub prefill_ubatch_tokens: usize,
    /// Maximum total tokens (prefill + decode) packed into a single forward step.
    pub max_batch_tokens: usize,
    /// Prioritize TTFT by admitting prefill chunks before decode continuations.
    pub ttft_priority: bool,
    /// Maximum tokens generated per request if caller omits `max_tokens`.
    pub default_max_tokens: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_slots: 8,
            prefill_ubatch_tokens: 2048,
            max_batch_tokens: 4096,
            ttft_priority: true,
            default_max_tokens: 4096,
        }
    }
}

/// Lifecycle phase of a single active sequence slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotPhase {
    Prefilling,
    Decoding,
    Finished,
}

/// Per-request sequence state held by [`ContinuousBatchScheduler`].
#[derive(Debug, Clone)]
pub struct SequenceSlot {
    pub seq_id: u32,
    pub prompt_tokens: Vec<u32>,
    /// Number of leading prompt tokens already resident via Radix Prefix Tree reuse.
    pub cached_prefix_tokens: usize,
    /// Number of prompt tokens whose KV/SSM state has been computed so far.
    pub prefilled_tokens: usize,
    pub generated_tokens: Vec<u32>,
    pub max_new_tokens: usize,
    pub sampler_cfg: SamplerConfig,
    pub phase: SlotPhase,
    pub enqueued_at: Instant,
    pub first_token_at: Option<Instant>,
}

impl SequenceSlot {
    pub fn remaining_prefill(&self) -> usize {
        self.prompt_tokens.len().saturating_sub(self.prefilled_tokens)
    }

    pub fn kv_len(&self) -> usize {
        self.prefilled_tokens + self.generated_tokens.len().saturating_sub(1)
    }

    pub fn ttft_ms(&self) -> Option<f64> {
        self.first_token_at
            .map(|t| t.duration_since(self.enqueued_at).as_secs_f64() * 1000.0)
    }
}

/// A scheduled prefill slice (`[start_pos .. start_pos + tokens.len()]`) for one sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefillWorkItem {
    pub seq_id: u32,
    pub start_pos: usize,
    pub tokens: Vec<u32>,
    pub is_final_chunk: bool,
}

/// A scheduled decode (or speculative verify) item for one sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeWorkItem {
    pub seq_id: u32,
    pub start_pos: usize,
    pub anchor_token: u32,
    pub draft_tokens: Vec<u32>,
}

/// One unified step batch emitted by [`ContinuousBatchScheduler::plan_next_step`].
#[derive(Debug, Clone, Default)]
pub struct ScheduledStepBatch {
    pub prefills: Vec<PrefillWorkItem>,
    pub decodes: Vec<DecodeWorkItem>,
    pub total_tokens: usize,
}

impl ScheduledStepBatch {
    pub fn is_empty(&self) -> bool {
        self.prefills.is_empty() && self.decodes.is_empty()
    }
}

/// Continuous batching scheduler with TTFT-first chunked prefill admission.
pub struct ContinuousBatchScheduler {
    cfg: SchedulerConfig,
    next_seq_id: u32,
    waiting: VecDeque<SequenceSlot>,
    active: Vec<SequenceSlot>,
}

impl ContinuousBatchScheduler {
    pub fn new(cfg: SchedulerConfig) -> Self {
        Self {
            cfg,
            next_seq_id: 1,
            waiting: VecDeque::new(),
            active: Vec::new(),
        }
    }

    pub fn config(&self) -> SchedulerConfig {
        self.cfg
    }

    pub fn active_count(&self) -> usize {
        self.active.len()
    }

    pub fn waiting_count(&self) -> usize {
        self.waiting.len()
    }

    /// Enqueues a new sequence with optional Radix-cached prefix length (`cached_prefix_tokens`).
    pub fn enqueue(
        &mut self,
        prompt_tokens: Vec<u32>,
        cached_prefix_tokens: usize,
        max_new_tokens: Option<usize>,
        sampler_cfg: SamplerConfig,
    ) -> u32 {
        let seq_id = self.next_seq_id;
        self.next_seq_id = self.next_seq_id.wrapping_add(1).max(1);
        // Never skip the very last prompt token so logits for the first generated token are produced.
        let safe_cached = cached_prefix_tokens.min(prompt_tokens.len().saturating_sub(1));
        let slot = SequenceSlot {
            seq_id,
            prompt_tokens,
            cached_prefix_tokens: safe_cached,
            prefilled_tokens: safe_cached,
            generated_tokens: Vec::new(),
            max_new_tokens: max_new_tokens.unwrap_or(self.cfg.default_max_tokens),
            sampler_cfg,
            phase: SlotPhase::Prefilling,
            enqueued_at: Instant::now(),
            first_token_at: None,
        };
        self.waiting.push_back(slot);
        seq_id
    }

    /// Admits waiting requests up to `max_slots` and builds the next TTFT-priority step batch.
    pub fn plan_next_step(&mut self, draft_k_for_seq: impl Fn(u32) -> Vec<u32>) -> ScheduledStepBatch {
        while self.active.len() < self.cfg.max_slots {
            if let Some(slot) = self.waiting.pop_front() {
                self.active.push(slot);
            } else {
                break;
            }
        }

        let mut batch = ScheduledStepBatch::default();
        let mut budget = self.cfg.max_batch_tokens;

        // Phase 1 (TTFT priority): schedule prefill chunks first (shortest-remaining-prefill-first
        // for fast interactive turns, bounded by prefill_ubatch_tokens for 1-sweep weight reuse).
        if self.cfg.ttft_priority {
            self.schedule_prefills(&mut batch, &mut budget);
            self.schedule_decodes(&mut batch, &mut budget, &draft_k_for_seq);
        } else {
            self.schedule_decodes(&mut batch, &mut budget, &draft_k_for_seq);
            self.schedule_prefills(&mut batch, &mut budget);
        }

        batch
    }

    fn schedule_prefills(&mut self, batch: &mut ScheduledStepBatch, budget: &mut usize) {
        let mut prefill_indices: Vec<(usize, usize)> = self
            .active
            .iter()
            .enumerate()
            .filter(|(_, s)| s.phase == SlotPhase::Prefilling && s.remaining_prefill() > 0)
            .map(|(idx, s)| (idx, s.remaining_prefill()))
            .collect();
        // Shortest-remaining-prefill first minimizes p50/p95 TTFT under concurrent load.
        prefill_indices.sort_by_key(|&(_, rem)| rem);

        for (idx, rem) in prefill_indices {
            if *budget == 0 {
                break;
            }
            let chunk_len = rem.min(self.cfg.prefill_ubatch_tokens).min(*budget);
            let slot = &self.active[idx];
            let start = slot.prefilled_tokens;
            let tokens = slot.prompt_tokens[start..start + chunk_len].to_vec();
            let is_final_chunk = start + chunk_len >= slot.prompt_tokens.len();
            batch.prefills.push(PrefillWorkItem {
                seq_id: slot.seq_id,
                start_pos: start,
                tokens,
                is_final_chunk,
            });
            batch.total_tokens += chunk_len;
            *budget -= chunk_len;
        }
    }

    fn schedule_decodes(
        &mut self,
        batch: &mut ScheduledStepBatch,
        budget: &mut usize,
        draft_k_for_seq: &impl Fn(u32) -> Vec<u32>,
    ) {
        for slot in &self.active {
            if slot.phase != SlotPhase::Decoding || *budget == 0 {
                continue;
            }
            let Some(&anchor_token) = slot.generated_tokens.last() else {
                continue;
            };
            let mut drafts = draft_k_for_seq(slot.seq_id);
            let max_draft = budget.saturating_sub(1);
            if drafts.len() > max_draft {
                drafts.truncate(max_draft);
            }
            let step_tokens = 1 + drafts.len();
            batch.decodes.push(DecodeWorkItem {
                seq_id: slot.seq_id,
                start_pos: slot.kv_len(),
                anchor_token,
                draft_tokens: drafts,
            });
            batch.total_tokens += step_tokens;
            *budget -= step_tokens;
        }
    }

    /// Commits a finished prefill chunk (and optional first emitted token if `is_final_chunk`).
    pub fn commit_prefill(
        &mut self,
        seq_id: u32,
        chunk_len: usize,
        first_token: Option<u32>,
        eog: bool,
    ) {
        if let Some(slot) = self.active.iter_mut().find(|s| s.seq_id == seq_id) {
            slot.prefilled_tokens = (slot.prefilled_tokens + chunk_len).min(slot.prompt_tokens.len());
            if let Some(tok) = first_token {
                slot.first_token_at.get_or_insert_with(Instant::now);
                slot.generated_tokens.push(tok);
                if eog || slot.generated_tokens.len() >= slot.max_new_tokens {
                    slot.phase = SlotPhase::Finished;
                } else {
                    slot.phase = SlotPhase::Decoding;
                }
            }
        }
    }

    /// Commits newly verified/sampled tokens for a decoding slot.
    pub fn commit_decode(&mut self, seq_id: u32, committed_tokens: &[u32], eog: bool) {
        if let Some(slot) = self.active.iter_mut().find(|s| s.seq_id == seq_id) {
            slot.generated_tokens.extend_from_slice(committed_tokens);
            if eog || slot.generated_tokens.len() >= slot.max_new_tokens {
                slot.phase = SlotPhase::Finished;
            }
        }
    }

    /// Drains completed slots and returns them to the caller.
    pub fn drain_finished(&mut self) -> Vec<SequenceSlot> {
        let mut done = Vec::new();
        let mut keep = Vec::with_capacity(self.active.len());
        for slot in self.active.drain(..) {
            if slot.phase == SlotPhase::Finished {
                done.push(slot);
            } else {
                keep.push(slot);
            }
        }
        self.active = keep;
        done
    }

    pub fn slot(&self, seq_id: u32) -> Option<&SequenceSlot> {
        self.active.iter().find(|s| s.seq_id == seq_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ttft_priority_schedules_short_prefill_ahead_of_long_and_decodes() {
        let mut sched = ContinuousBatchScheduler::new(SchedulerConfig {
            max_slots: 4,
            prefill_ubatch_tokens: 2048,
            max_batch_tokens: 2048,
            ttft_priority: true,
            default_max_tokens: 32,
        });

        let long_id = sched.enqueue(vec![1; 4096], 0, Some(16), SamplerConfig::greedy());
        let short_id = sched.enqueue(vec![2; 64], 48, Some(16), SamplerConfig::greedy());

        let step1 = sched.plan_next_step(|_| Vec::new());
        // Short prompt with 48 radix-cached tokens needs only 16 tokens -> goes FIRST for minimal TTFT!
        assert_eq!(step1.prefills.len(), 2);
        assert_eq!(step1.prefills[0].seq_id, short_id);
        assert_eq!(step1.prefills[0].start_pos, 48);
        assert_eq!(step1.prefills[0].tokens.len(), 16);
        assert!(step1.prefills[0].is_final_chunk);

        assert_eq!(step1.prefills[1].seq_id, long_id);
        assert_eq!(step1.prefills[1].tokens.len(), 2032);
        assert!(!step1.prefills[1].is_final_chunk);
    }
}
