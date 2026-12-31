pub mod controller;
pub mod engram_prefetch;
pub mod prespec;
pub mod rejection;
pub mod state;
pub mod transport;

use crate::cluster::models::{NetcodeTelemetry, SessionPhase};
use crate::cluster::netcode::controller::{
    adaptive_helper_timeout_ms, HelperCircuitBreaker, OnlineKController,
};
use crate::cluster::netcode::engram_prefetch::EngramPrefetchHook;
use crate::cluster::netcode::prespec::{plan_saguaro_fanout, PreSpecCache};
use crate::cluster::netcode::state::{
    ActiveSamplerState, DraftChain, PrefixCommitmentHash, SamplerConfig,
};
use crate::cluster::netcode::transport::{
    DraftBackend, DraftRequest, NetcodeError, SpecVerifyRequest, VerifyBackend,
};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Configuration for `NetcodeCoordinator`.
#[derive(Debug, Clone)]
pub struct NetcodeCoordinatorConfig {
    pub cluster_epoch: u64,
    pub initial_k: usize,
    pub max_k: usize,
    pub manual_k_override: Option<usize>,
    pub enable_speculation: bool,
    pub enable_saguaro_prespec: bool,
    pub max_new_tokens: usize,
    pub prespec_cache_capacity: usize,
    pub helper_circuit_threshold: u32,
    pub helper_circuit_cooldown: Duration,
    pub predicted_tps: f64,
}

impl Default for NetcodeCoordinatorConfig {
    fn default() -> Self {
        Self {
            cluster_epoch: 1,
            initial_k: 5,
            max_k: 10,
            manual_k_override: None,
            enable_speculation: true,
            enable_saguaro_prespec: true,
            max_new_tokens: 128,
            prespec_cache_capacity: 256,
            helper_circuit_threshold: 1,
            helper_circuit_cooldown: Duration::from_secs(5),
            predicted_tps: 0.0,
        }
    }
}

/// Complete generation output and live netcode telemetry snapshot.
#[derive(Debug, Clone)]
pub struct NetcodeGenerationResult {
    pub generated_tokens: Vec<u32>,
    pub committed_tokens: Vec<u32>,
    pub backbone_kv_len: usize,
    pub eog_hit: bool,
    pub elapsed_ms: f64,
    pub tokens_per_sec: f64,
    pub k_history: Vec<usize>,
    pub telemetry: NetcodeTelemetry,
}

/// Strictly lossless game-netcode-style asynchronous speculative rollback coordinator.
///
/// Core invariants enforced on every step:
/// 1. `committed_tokens.len() == backbone_kv_len + 1` (checked before & after every verification step).
/// 2. Exact per-position `ActiveSamplerState` penalty tracking and ordered EOG/stop truncation.
/// 3. Saguaro geometric fan-out `PreSpecCache` overlaps Helper drafting + LAN/Wi-Fi RTT behind
///    Backbone verification so cache hits expose ~0 ms wait.
/// 4. Adaptive Helper timeout `clamp(0.85 * ema_verify_ms, 25ms, 120ms)` + circuit breaker +
///    zero-error hot-swap across surviving Helpers -> `LocalNgramDraftBackend` -> direct `k=0`.
/// 5. Non-blocking Engram lookahead prefetch triggered from speculative token IDs.
pub struct NetcodeCoordinator {
    cfg: NetcodeCoordinatorConfig,
}

impl NetcodeCoordinator {
    pub fn new(cfg: NetcodeCoordinatorConfig) -> Self {
        Self { cfg }
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn generate(
        &self,
        session_id: &str,
        prompt_tokens: &[u32],
        sampler_cfg: &SamplerConfig,
        verify: Arc<dyn VerifyBackend>,
        helpers: Vec<Arc<dyn DraftBackend>>,
        fallback_ngram: Arc<dyn DraftBackend>,
        engram_hook: Arc<dyn EngramPrefetchHook>,
    ) -> Result<NetcodeGenerationResult, NetcodeError> {
        if prompt_tokens.is_empty() {
            return Err(NetcodeError::InvariantViolation(
                "prompt_tokens must be non-empty".to_string(),
            ));
        }

        let session_start = Instant::now();
        let mut controller = OnlineKController::new(self.cfg.initial_k, self.cfg.max_k);
        let mut breaker = HelperCircuitBreaker::new(
            self.cfg.helper_circuit_threshold,
            self.cfg.helper_circuit_cooldown,
        );
        let prespec_cache = Arc::new(Mutex::new(PreSpecCache::new(
            self.cfg.prespec_cache_capacity,
        )));

        let mut telemetry = NetcodeTelemetry {
            active: true,
            cluster_epoch: self.cfg.cluster_epoch,
            phase: SessionPhase::Prefill,
            verify_backend: verify.backend_name().to_string(),
            active_backbone_nodes: 1,
            active_helper_nodes: helpers.len(),
            current_k: if self.cfg.enable_speculation {
                self.cfg.manual_k_override.unwrap_or(self.cfg.initial_k)
            } else {
                0
            },
            ema_acceptance_alpha: controller.ema_acceptance_alpha(),
            ema_verify_ms: controller.ema_verify_ms(),
            helper_timeout_ms: controller.helper_timeout_ms(),
            predicted_tps: self.cfg.predicted_tps,
            ..NetcodeTelemetry::default()
        };

        // 1. Prefill prompt -> kv holds prompt[0..P], anchor = first generated token.
        let prefill = verify
            .prefill(session_id, prompt_tokens, sampler_cfg)
            .await?;
        let mut backbone_kv_len = prefill.kv_len;
        let mut committed_tokens = Vec::with_capacity(prompt_tokens.len() + self.cfg.max_new_tokens);
        committed_tokens.extend_from_slice(prompt_tokens);
        committed_tokens.push(prefill.first_token);

        // Enforce core invariant: committed_tokens.len() == backbone_kv_len + 1
        if committed_tokens.len() != backbone_kv_len + 1 {
            return Err(NetcodeError::InvariantViolation(format!(
                "post-prefill invariant broken: committed={} != kv_len+1 ({})",
                committed_tokens.len(),
                backbone_kv_len + 1
            )));
        }

        let mut sampler_state = ActiveSamplerState::from_tokens(&committed_tokens);
        let mut generated_tokens = vec![prefill.first_token];
        let mut k_history = Vec::new();
        let mut eog_hit = sampler_state.check_stop_after_push(sampler_cfg, prefill.first_token);
        let mut round_robin_idx = 0usize;
        let mut step_counter = 0u64;

        // Track in-flight Saguaro background tasks from the previous verification step.
        // Wrapped in an abort-on-drop guard so early returns or cancellation never leak tasks.
        type InflightPrespec = (
            PrefixCommitmentHash,
            String,
            tokio::task::JoinHandle<Result<DraftChain, NetcodeError>>,
        );
        struct InflightPrespecGuard(Vec<InflightPrespec>);
        impl Drop for InflightPrespecGuard {
            fn drop(&mut self) {
                for (_, _, h) in self.0.drain(..) {
                    h.abort();
                }
            }
        }
        let mut inflight_prespec = InflightPrespecGuard(Vec::new());

        // 2. Main strictly lossless speculative verification & rollback loop
        while !eog_hit && generated_tokens.len() < self.cfg.max_new_tokens {
            step_counter += 1;
            let now = Instant::now();
            let remaining_budget = self.cfg.max_new_tokens - generated_tokens.len();

            let healthy_helpers: Vec<Arc<dyn DraftBackend>> = helpers
                .iter()
                .filter(|h| h.is_healthy() && breaker.can_attempt(h.helper_id(), now))
                .cloned()
                .collect();
            telemetry.active_helper_nodes = healthy_helpers.len();

            let target_k = if !self.cfg.enable_speculation {
                0
            } else {
                let drafter_count = healthy_helpers.len().max(1); // LocalNgram fallback always available
                let rec = controller.recommend_k(drafter_count, self.cfg.manual_k_override);
                rec.min(remaining_budget.saturating_sub(1).max(1))
            };
            k_history.push(target_k);
            telemetry.current_k = target_k;
            let base_timeout_ms = adaptive_helper_timeout_ms(controller.ema_verify_ms());
            let has_remote_http = healthy_helpers.iter().any(|h| h.is_remote_http());
            let timeout_ms = if has_remote_http {
                if step_counter == 1 {
                    base_timeout_ms.max(1500)
                } else {
                    base_timeout_ms.max(180)
                }
            } else {
                base_timeout_ms
            };
            telemetry.helper_timeout_ms = timeout_ms;

            let prefix_hash = PrefixCommitmentHash::compute(&committed_tokens);
            let mut prespec_hit = false;
            let mut active_chain: Option<DraftChain> = None;

            if target_k > 0 {
                telemetry.phase = SessionPhase::Speculating;

                // 2a. Check Saguaro PreSpecCache (and any matching in-flight branch!)
                if self.cfg.enable_saguaro_prespec {
                    // Drain finished in-flight tasks into PreSpecCache first.
                    let mut still_running = Vec::new();
                    for (ph, hid, handle) in inflight_prespec.0.drain(..) {
                        if handle.is_finished() {
                            match handle.await {
                                Ok(Ok(chain)) => {
                                    breaker.record_success(&hid);
                                    prespec_cache
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                        .insert(chain);
                                }
                                Ok(Err(err)) => {
                                    let is_to = matches!(err, NetcodeError::Timeout);
                                    if breaker.record_failure(&hid, is_to, Instant::now()) {
                                        telemetry.helper_failovers += 1;
                                    }
                                    if is_to {
                                        telemetry.helper_timeouts += 1;
                                    }
                                }
                                Err(_) => {
                                    breaker.cancel_probe(&hid);
                                }
                            }
                        } else {
                            still_running.push((ph, hid, handle));
                        }
                    }

                    // Check cache hit first (bind to local so MutexGuard drops BEFORE any .await!)
                    let cached_opt = prespec_cache
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take_if_present(&prefix_hash);
                    if let Some(cached) = cached_opt {
                        prespec_hit = true;
                        active_chain = Some(cached);
                        // Abort stale sibling branches now that the true branch is known
                        for (_, hid, h) in still_running {
                            h.abort();
                            breaker.cancel_probe(&hid);
                        }
                    } else {
                        // Check if an in-flight Saguaro branch matches our exact prefix_hash!
                        let mut matching: Option<(
                            String,
                            tokio::task::JoinHandle<Result<DraftChain, NetcodeError>>,
                        )> = None;
                        for (ph, hid, h) in still_running {
                            if ph == prefix_hash && matching.is_none() {
                                matching = Some((hid, h));
                            } else {
                                h.abort();
                                breaker.cancel_probe(&hid);
                            }
                        }
                        if let Some((hid, mut handle)) = matching {
                            match tokio::time::timeout(
                                Duration::from_millis(timeout_ms),
                                &mut handle,
                            )
                            .await
                            {
                                Ok(Ok(Ok(chain))) => {
                                    breaker.record_success(&hid);
                                    // Record as PreSpec hit since it was pre-launched during verify!
                                    {
                                        let mut cache = prespec_cache
                                            .lock()
                                            .unwrap_or_else(|e| e.into_inner());
                                        cache.insert(chain);
                                        active_chain = cache.take_if_present(&prefix_hash);
                                    }
                                    prespec_hit = active_chain.is_some();
                                }
                                Ok(Ok(Err(err))) => {
                                    let is_to = matches!(err, NetcodeError::Timeout);
                                    if breaker.record_failure(&hid, is_to, Instant::now()) {
                                        telemetry.helper_failovers += 1;
                                    }
                                    if is_to {
                                        telemetry.helper_timeouts += 1;
                                    }
                                }
                                Err(_) => {
                                    handle.abort();
                                    telemetry.helper_timeouts += 1;
                                    if breaker.record_failure(&hid, true, Instant::now()) {
                                        telemetry.helper_failovers += 1;
                                    }
                                }
                                Ok(Err(_)) => {
                                    breaker.cancel_probe(&hid);
                                }
                            }
                        }
                        if !prespec_hit && step_counter > 1 {
                            prespec_cache
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .record_miss();
                        }
                    }
                } else {
                    for (_, hid, h) in inflight_prespec.0.drain(..) {
                        h.abort();
                        breaker.cancel_probe(&hid);
                    }
                }

                // 2b. On cache miss, query surviving Elastic Helpers under adaptive deadline,
                // then fail over cleanly to LocalNgramDraftBackend with ZERO caller errors.
                if active_chain.is_none() {
                    let req = DraftRequest {
                        prefix_tokens: committed_tokens.clone(),
                        prefix_hash,
                        k: target_k,
                        sampler_cfg: sampler_cfg.clone(),
                        seed: sampler_cfg
                            .seed
                            .wrapping_add(step_counter.wrapping_mul(0x9E37_79B9)),
                    };

                    if !healthy_helpers.is_empty() {
                        let start = round_robin_idx % healthy_helpers.len();
                        round_robin_idx = round_robin_idx.wrapping_add(1);
                        for offset in 0..healthy_helpers.len() {
                            let helper = &healthy_helpers[(start + offset) % healthy_helpers.len()];
                            let hid = helper.helper_id().to_string();
                            if !breaker.allow_request(&hid, Instant::now()) {
                                continue;
                            }
                            match tokio::time::timeout(
                                Duration::from_millis(timeout_ms),
                                helper.draft_speculate(req.clone()),
                            )
                            .await
                            {
                                Ok(Ok(chain)) => {
                                    breaker.record_success(&hid);
                                    active_chain = Some(chain);
                                    break;
                                }
                                Ok(Err(_)) => {
                                    if breaker.record_failure(&hid, false, Instant::now()) {
                                        telemetry.helper_failovers += 1;
                                    }
                                }
                                Err(_) => {
                                    telemetry.helper_timeouts += 1;
                                    if breaker.record_failure(&hid, true, Instant::now()) {
                                        telemetry.helper_failovers += 1;
                                    }
                                }
                            }
                        }
                    }

                    // All remote helpers unavailable / killed -> transparent local N-gram fallback!
                    if active_chain.is_none() {
                        if !helpers.is_empty() {
                            telemetry.degraded_reason =
                                Some("All remote Elastic Helpers unavailable; using local N-gram fallback".into());
                        }
                        if let Ok(chain) = fallback_ngram.draft_speculate(req).await {
                            active_chain = Some(chain);
                        }
                    }
                }
            }

            // Trim draft length cleanly to remaining token budget
            let mut draft_tokens = Vec::new();
            let mut draft_dists = Vec::new();
            let mut draft_alts = Vec::new();
            let mut draft_bonus_cands = Vec::new();
            let mut draft_ms = 0.0;

            if let Some(chain) = active_chain {
                let max_draft = remaining_budget.saturating_sub(1);
                let take_n = chain.tokens.len().min(max_draft);
                draft_tokens = chain.tokens[..take_n].to_vec();
                draft_dists = chain.dists[..take_n.min(chain.dists.len())].to_vec();
                draft_alts = chain.alt_tokens[..take_n.min(chain.alt_tokens.len())].to_vec();
                draft_bonus_cands = chain.predicted_bonus_candidates;
                draft_ms = chain.draft_latency_ms;
            }

            // 2c. Trigger non-blocking Engram prefetch from speculative token IDs
            if !draft_tokens.is_empty() {
                let hinted = engram_hook.prefetch_for_tokens(&draft_tokens);
                if hinted > 0 {
                    telemetry.engram_prefetches = engram_hook.total_prefetches();
                }
            }

            // 2d. Launch Saguaro async pre-speculation concurrently WITH Backbone verification!
            if self.cfg.enable_saguaro_prespec && !draft_tokens.is_empty() {
                let live_helpers: Vec<Arc<dyn DraftBackend>> = helpers
                    .iter()
                    .filter(|h| h.is_healthy() && breaker.can_attempt(h.helper_id(), Instant::now()))
                    .cloned()
                    .collect();
                if !live_helpers.is_empty() {
                    // For live single-slot HTTP helpers, restrict fanout to 1 per helper so
                    // Saguaro overlaps ONLY the highest-priority all-accepted branch without
                    // queueing stale sibling requests behind a single llama-server slot!
                    let all_remote_http = live_helpers.iter().all(|h| h.is_remote_http());
                    let fanout_budget = if all_remote_http {
                        live_helpers.len().clamp(1, 4)
                    } else {
                        (live_helpers.len() * 3).clamp(3, 12)
                    };
                    let plan = plan_saguaro_fanout(
                        &committed_tokens,
                        &draft_tokens,
                        &draft_bonus_cands,
                        &draft_alts,
                        fanout_budget,
                        live_helpers.len(),
                    );
                    let next_k = target_k.max(1);
                    for (helper_idx, target) in plan {
                        let helper = Arc::clone(&live_helpers[helper_idx]);
                        let hid = helper.helper_id().to_string();
                        if !breaker.allow_request(&hid, Instant::now()) {
                            continue;
                        }
                        let ph = target.prefix_hash;
                        let req = DraftRequest {
                            prefix_tokens: target.prefix_tokens,
                            prefix_hash: ph,
                            k: next_k,
                            sampler_cfg: sampler_cfg.clone(),
                            seed: sampler_cfg
                                .seed
                                .wrapping_add((step_counter + 1).wrapping_mul(0x9E37_79B9))
                                .wrapping_add(target.priority_rank as u64),
                        };
                        let handle = tokio::spawn(async move { helper.draft_speculate(req).await });
                        inflight_prespec.0.push((ph, hid, handle));
                    }
                }
            }

            // 3. Execute 1-pass batched lossless Backbone verification
            telemetry.phase = SessionPhase::Verifying;
            let Some(&anchor_token) = committed_tokens.last() else {
                return Err(NetcodeError::InvariantViolation(
                    "committed_tokens unexpectedly empty before verification".into(),
                ));
            };
            let verify_req = SpecVerifyRequest {
                session_id: session_id.to_string(),
                kv_pos: backbone_kv_len,
                anchor_token,
                draft_tokens: draft_tokens.clone(),
                draft_dists,
                sampler_cfg: sampler_cfg.clone(),
                sampler_state_tokens: committed_tokens.clone(),
                seed: sampler_cfg
                    .seed
                    .wrapping_add(step_counter.wrapping_mul(0xBF58_476D)),
            };

            let verdict = verify.spec_verify(verify_req).await?;

            // 4. Commit exact delta & verify loop invariant
            let drafted_len = draft_tokens.len();
            if verdict.rolled_back {
                telemetry.phase = SessionPhase::Rollback;
                telemetry.rollbacks += 1;
            }
            telemetry.accepted_draft_tokens += verdict.accepted_len as u64;
            telemetry.rejected_draft_tokens += drafted_len.saturating_sub(verdict.accepted_len) as u64;

            for &tok in &verdict.committed_delta {
                if generated_tokens.len() < self.cfg.max_new_tokens {
                    committed_tokens.push(tok);
                    generated_tokens.push(tok);
                    sampler_state.push(tok);
                }
            }

            backbone_kv_len = verdict.new_kv_len;
            eog_hit = verdict.eog_hit;

            if !eog_hit
                && generated_tokens.len() < self.cfg.max_new_tokens
                && committed_tokens.len() != backbone_kv_len + 1
            {
                return Err(NetcodeError::InvariantViolation(format!(
                    "loop invariant broken after step {step_counter}: committed={} != backbone_kv_len+1 ({})",
                    committed_tokens.len(),
                    backbone_kv_len + 1
                )));
            }

            // 5. Update online EWMA k* controller & telemetry
            controller.observe_step(
                drafted_len,
                verdict.accepted_len,
                verdict.verify_latency_ms,
                draft_ms,
                prespec_hit,
            );
            telemetry.ema_acceptance_alpha = controller.ema_acceptance_alpha();
            telemetry.ema_verify_ms = controller.ema_verify_ms();
            telemetry.committed_tokens = generated_tokens.len() as u64;
            {
                let cache = prespec_cache.lock().unwrap_or_else(|e| e.into_inner());
                telemetry.prespec_hits = cache.hits();
                telemetry.prespec_misses = cache.misses();
                telemetry.prespec_hit_rate = cache.hit_rate();
            }
        }

        // Clean up any remaining in-flight background pre-spec tasks (also enforced on Drop).
        drop(inflight_prespec);

        let elapsed_ms = session_start.elapsed().as_secs_f64() * 1000.0;
        let tps = if elapsed_ms > 0.0 {
            (generated_tokens.len() as f64) / (elapsed_ms / 1000.0)
        } else {
            0.0
        };
        telemetry.phase = SessionPhase::Complete;
        telemetry.live_tps = tps;
        telemetry.committed_tokens = generated_tokens.len() as u64;
        telemetry.engram_prefetches = engram_hook.total_prefetches();

        Ok(NetcodeGenerationResult {
            generated_tokens,
            committed_tokens,
            backbone_kv_len,
            eog_hit,
            elapsed_ms,
            tokens_per_sec: tps,
            k_history,
            telemetry,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::netcode::engram_prefetch::{NoopEngramPrefetcher, OsEngramPrefetcher};
    use crate::cluster::netcode::rejection::{
        compute_target_probs, sample_categorical_f32, verify_single_stochastic_step,
    };
    use crate::cluster::netcode::state::DraftTokenDist;
    use crate::cluster::netcode::transport::{
        verify_tokenizer_parity, LocalNgramDraftBackend, SimRttDraftBackend, SimRttProfile,
        SimRttVerifyBackend, SimTargetModel,
    };
    use axum::{routing::post, Json, Router};
    use rand::rngs::StdRng;
    use rand::SeedableRng;
    use std::sync::atomic::Ordering;

    #[tokio::test]
    async fn greedy_256_token_bit_identity_and_kv_match_across_alphas_penalties_and_eog() {
        let prompt = vec![1u32, 7, 13, 21, 5, 3, 19, 42];
        let mut sampler_cfg = SamplerConfig::greedy();
        sampler_cfg.repeat_penalty = 1.15;
        sampler_cfg.frequency_penalty = 0.04;
        sampler_cfg.presence_penalty = 0.02;
        sampler_cfg.repeat_last_n = 64;

        let model = SimTargetModel::new(64, 0xCAFE_BABE_1234);
        let (ref_tokens, ref_kv) = model.generate_reference_greedy(&prompt, 256, &sampler_cfg);
        assert_eq!(ref_tokens.len(), 256);

        for alpha in [0.30_f64, 0.70, 0.92] {
            let verify = Arc::new(SimRttVerifyBackend::new(
                model.clone(),
                SimRttProfile::zero_latency(),
            ));
            let helper = Arc::new(SimRttDraftBackend::new(
                "sim-helper",
                model.clone(),
                SimRttProfile::zero_latency(),
                alpha,
            ));
            let fallback = Arc::new(LocalNgramDraftBackend::new(64, "sim-tok-v1"));
            let engram = Arc::new(NoopEngramPrefetcher);

            let coord = NetcodeCoordinator::new(NetcodeCoordinatorConfig {
                max_new_tokens: 256,
                initial_k: 5,
                max_k: 8,
                ..NetcodeCoordinatorConfig::default()
            });

            let res = coord
                .generate(
                    "sess-greedy",
                    &prompt,
                    &sampler_cfg,
                    Arc::clone(&verify) as Arc<dyn VerifyBackend>,
                    vec![helper as Arc<dyn DraftBackend>],
                    fallback as Arc<dyn DraftBackend>,
                    engram,
                )
                .await
                .unwrap();

            assert_eq!(
                res.generated_tokens, ref_tokens,
                "Greedy 256-token bit-identity violated at alpha={alpha}"
            );
            assert_eq!(
                res.committed_tokens.len(),
                res.backbone_kv_len + 1,
                "Loop invariant committed_tokens.len() == backbone_kv_len + 1 broken"
            );
            assert_eq!(
                verify.kv_snapshot("sess-greedy"),
                Some(ref_kv.clone()),
                "Exact KV cache contents must match target-only decode at alpha={alpha}"
            );
        }

        // Mid-chunk EOG truncation test: EOG token 2 forced at position prompt.len() + 37
        let eog_model = SimTargetModel::new(64, 0xE060_1234).with_eog_at(2, prompt.len() + 37);
        let mut eog_cfg = sampler_cfg.clone();
        eog_cfg.eog_tokens = vec![2];
        let (ref_eog_tokens, ref_eog_kv) =
            eog_model.generate_reference_greedy(&prompt, 128, &eog_cfg);
        assert_eq!(*ref_eog_tokens.last().unwrap(), 2);
        assert_eq!(ref_eog_tokens.len(), 38);

        let verify_eog = Arc::new(SimRttVerifyBackend::new(
            eog_model.clone(),
            SimRttProfile::zero_latency(),
        ));
        let helper_eog = Arc::new(SimRttDraftBackend::new(
            "eog-helper",
            eog_model,
            SimRttProfile::zero_latency(),
            0.95,
        ));
        let coord = NetcodeCoordinator::new(NetcodeCoordinatorConfig {
            max_new_tokens: 128,
            initial_k: 6,
            manual_k_override: Some(6),
            ..NetcodeCoordinatorConfig::default()
        });
        let res_eog = coord
            .generate(
                "sess-eog",
                &prompt,
                &eog_cfg,
                Arc::clone(&verify_eog) as Arc<dyn VerifyBackend>,
                vec![helper_eog as Arc<dyn DraftBackend>],
                Arc::new(LocalNgramDraftBackend::new(64, "sim-tok-v1")),
                Arc::new(NoopEngramPrefetcher),
            )
            .await
            .unwrap();

        assert!(res_eog.eog_hit);
        assert_eq!(
            res_eog.generated_tokens, ref_eog_tokens,
            "Mid-chunk EOG must truncate cleanly with zero tokens emitted after EOG"
        );
        assert_eq!(
            verify_eog.kv_snapshot("sess-eog"),
            Some(ref_eog_kv),
            "Mid-chunk EOG KV rollback must match target-only KV state"
        );
    }

    /// Wilson-Hilferty approximation of chi-square 99th percentile critical value (p = 0.01).
    fn chi_square_critical_p01(df: usize) -> f64 {
        let k = df.max(1) as f64;
        let z = 2.326_347_874;
        let term = 1.0 - 2.0 / (9.0 * k) + z * (2.0 / (9.0 * k)).sqrt();
        k * term.powi(3)
    }

    #[test]
    fn stochastic_n20000_exact_tvd_and_chi_square_with_q0_and_top_m_tail_guards() {
        const VOCAB: usize = 64;
        const N: usize = 20_000;

        // Realistic peaked LLM logit distribution (top-10 hold ~80% mass, long tail across all 60
        // active bins, exact p == 0 on bins 60..64) with unbounded top_k = 0!
        let mut raw_logits = vec![0.0_f32; VOCAB];
        for (i, slot) in raw_logits.iter_mut().enumerate() {
            if i < 60 {
                *slot = 4.2 - (i as f32) * 0.14 + if i % 5 == 0 { 0.35 } else { 0.0 };
            } else {
                *slot = f32::NEG_INFINITY;
            }
        }
        let cfg = SamplerConfig {
            temperature: 0.85,
            top_k: 0, // Unbounded full vocabulary!
            ..SamplerConfig::default()
        };
        let p = compute_target_probs(&raw_logits, &ActiveSamplerState::default(), &cfg);
        for &prob in p.iter().take(VOCAB).skip(60) {
            assert_eq!(prob, 0.0);
        }

        // Mismatched draft distribution q != p INCLUDING q == 0 where p > 0 (bins 0, 2, 5, 9)
        // AND q > 0 where p == 0 (bins 60..64)!
        let zero_q_bins = [0usize, 2, 5, 9];
        let mut q = vec![0.0_f32; VOCAB];
        let mut q_sum = 0.0_f32;
        for (i, slot) in q.iter_mut().enumerate() {
            if !zero_q_bins.contains(&i) {
                let val = (3.4 - ((i as f32) * 0.08)).max(0.15).exp();
                *slot = val;
                q_sum += val;
            }
        }
        for slot in &mut q {
            *slot /= q_sum;
        }
        let q_dist = DraftTokenDist::Full { probs: q.clone() };

        let mut rng = StdRng::seed_from_u64(0x570C_A571_2026);
        let mut counts = vec![0usize; VOCAB];
        for _ in 0..N {
            let d = sample_categorical_f32(&q, &mut rng);
            let (_accepted, emitted) = verify_single_stochastic_step(&p, d, &q_dist, &mut rng);
            counts[emitted as usize] += 1;
        }

        // Zero emissions on p == 0 support
        for (v, &cnt) in counts.iter().enumerate().take(VOCAB).skip(60) {
            assert_eq!(cnt, 0, "p[{v}]==0 must never be emitted");
        }
        // Bins where q == 0 and p > 0 MUST still be sampled via exact residual!
        for v in zero_q_bins {
            assert!(counts[v] > 0, "q[{v}]==0 && p[{v}]>0 must be emitted via exact residual");
        }

        // Total Variation Distance < 0.015
        let tvd: f64 = 0.5
            * (0..VOCAB)
                .map(|v| {
                    let emp = counts[v] as f64 / N as f64;
                    (emp - p[v] as f64).abs()
                })
                .sum::<f64>();
        assert!(tvd < 0.015, "Stochastic TVD must be < 0.015, got {tvd:.5}");

        // Pearson chi-square goodness-of-fit test (p > 0.01)
        let mut chi2 = 0.0_f64;
        let mut active_bins = 0usize;
        for v in 0..VOCAB {
            let expected = (N as f64) * (p[v] as f64);
            if expected >= 5.0 {
                active_bins += 1;
                let diff = (counts[v] as f64) - expected;
                chi2 += (diff * diff) / expected;
            }
        }
        let df = active_bins.saturating_sub(1);
        let crit_p01 = chi_square_critical_p01(df);
        assert!(
            chi2 < crit_p01,
            "Pearson chi-square failed (p <= 0.01): chi2={chi2:.2} >= crit={crit_p01:.2} (df={df})"
        );

        // Explicit q == 0 guard on a malformed draft token (no NaN/Inf, always rejects cleanly)
        let (acc_q0, tok_q0) = verify_single_stochastic_step(&p, 0, &q_dist, &mut rng);
        assert!(!acc_q0, "Draft token with q==0 must never be accepted via p/0");
        assert!(p[tok_q0 as usize] > 0.0);

        // Top-M unrepresented tail guard: truncated wire distribution (tail_mass = 0.30)
        // must reject safely and preserve exact target p distribution (TVD < 0.015)!
        let sparse_truncated = DraftTokenDist::SparseTopM {
            entries: vec![(3, 0.40), (10, 0.30)],
            tail_mass: 0.30,
        };
        let mut counts_tm = vec![0usize; VOCAB];
        for _ in 0..N {
            let (acc, tok) = verify_single_stochastic_step(&p, 3, &sparse_truncated, &mut rng);
            assert!(!acc, "Unrepresented top-M tail must trigger lossless rejection guard");
            counts_tm[tok as usize] += 1;
        }
        let tvd_tm: f64 = 0.5
            * (0..VOCAB)
                .map(|v| (counts_tm[v] as f64 / N as f64 - p[v] as f64).abs())
                .sum::<f64>();
        assert!(tvd_tm < 0.015, "Top-M tail guard TVD must be < 0.015, got {tvd_tm:.5}");
    }

    #[tokio::test]
    async fn sim_rtt_transport_proves_netcode_speedup_and_prespec_hit_rate() {
        let prompt = vec![4u32, 9, 15, 22, 31, 8];
        let model = SimTargetModel::new(64, 0x5A60_A801);
        let sampler_cfg = SamplerConfig::greedy();
        let max_tokens = 60;

        // Realistic wired Backbone verify latency (~45 ms/batch) + Wi-Fi 15 ms RTT Elastic Helpers
        // (draft chain ~30 ms fits completely inside the 45 ms Backbone verify window!)
        let verify_profile = SimRttProfile {
            rtt_ms: 1.0,
            jitter_ms: 0.2,
            compute_base_ms: 34.0,
            compute_per_tok_ms: 1.6,
        };
        let wifi_helper_profile = SimRttProfile {
            rtt_ms: 15.0,
            jitter_ms: 1.5,
            compute_base_ms: 1.0,
            compute_per_tok_ms: 2.8,
        };

        // 1. Naive 1-token sync RPC (k = 0)
        let v_naive = Arc::new(SimRttVerifyBackend::new(model.clone(), verify_profile));
        let naive = NetcodeCoordinator::new(NetcodeCoordinatorConfig {
            max_new_tokens: max_tokens,
            enable_speculation: false,
            enable_saguaro_prespec: false,
            ..NetcodeCoordinatorConfig::default()
        })
        .generate(
            "bench-naive",
            &prompt,
            &sampler_cfg,
            v_naive,
            Vec::new(),
            Arc::new(LocalNgramDraftBackend::new(64, "sim-tok-v1")),
            Arc::new(NoopEngramPrefetcher),
        )
        .await
        .unwrap();

        // 2. Synchronous speculation (serial Wi-Fi RTT + draft before verify)
        let v_sync = Arc::new(SimRttVerifyBackend::new(model.clone(), verify_profile));
        let h_sync = Arc::new(SimRttDraftBackend::new(
            "wifi-sync",
            model.clone(),
            wifi_helper_profile,
            0.90,
        ));
        let sync_spec = NetcodeCoordinator::new(NetcodeCoordinatorConfig {
            max_new_tokens: max_tokens,
            initial_k: 5,
            manual_k_override: Some(5),
            enable_speculation: true,
            enable_saguaro_prespec: false,
            ..NetcodeCoordinatorConfig::default()
        })
        .generate(
            "bench-sync",
            &prompt,
            &sampler_cfg,
            v_sync,
            vec![h_sync as Arc<dyn DraftBackend>],
            Arc::new(LocalNgramDraftBackend::new(64, "sim-tok-v1")),
            Arc::new(NoopEngramPrefetcher),
        )
        .await
        .unwrap();

        // 3. oflo-netcode async Saguaro rollback (2 Wi-Fi Elastic Helpers overlapping verify)
        let v_net = Arc::new(SimRttVerifyBackend::new(model.clone(), verify_profile));
        let h_net_1 = Arc::new(SimRttDraftBackend::new(
            "wifi-helper-1",
            model.clone(),
            wifi_helper_profile,
            0.90,
        ));
        let h_net_2 = Arc::new(SimRttDraftBackend::new(
            "wifi-helper-2",
            model.clone(),
            wifi_helper_profile,
            0.90,
        ));
        let netcode = NetcodeCoordinator::new(NetcodeCoordinatorConfig {
            max_new_tokens: max_tokens,
            initial_k: 5,
            manual_k_override: Some(5),
            enable_speculation: true,
            enable_saguaro_prespec: true,
            ..NetcodeCoordinatorConfig::default()
        })
        .generate(
            "bench-netcode",
            &prompt,
            &sampler_cfg,
            v_net,
            vec![h_net_1 as Arc<dyn DraftBackend>, h_net_2 as Arc<dyn DraftBackend>],
            Arc::new(LocalNgramDraftBackend::new(64, "sim-tok-v1")),
            Arc::new(NoopEngramPrefetcher),
        )
        .await
        .unwrap();

        // Exact lossless equivalence across all three modes
        assert_eq!(netcode.generated_tokens, naive.generated_tokens);
        assert_eq!(sync_spec.generated_tokens, naive.generated_tokens);

        let speedup_vs_sync = netcode.tokens_per_sec / sync_spec.tokens_per_sec.max(1e-6);
        let speedup_vs_naive = netcode.tokens_per_sec / naive.tokens_per_sec.max(1e-6);

        assert!(
            speedup_vs_sync > 1.35,
            "Expected netcode > 1.35x sync_spec: netcode={:.1} tok/s, sync_spec={:.1} tok/s ({:.2}x)",
            netcode.tokens_per_sec,
            sync_spec.tokens_per_sec,
            speedup_vs_sync
        );
        assert!(
            speedup_vs_naive > 2.0,
            "Expected netcode > 2.0x naive_1tok: netcode={:.1} tok/s, naive={:.1} tok/s ({:.2}x)",
            netcode.tokens_per_sec,
            naive.tokens_per_sec,
            speedup_vs_naive
        );
        assert!(
            netcode.telemetry.prespec_hit_rate >= 0.65,
            "Expected prespec_hit_rate >= 0.65, got {:.3} (hits={}, misses={})",
            netcode.telemetry.prespec_hit_rate,
            netcode.telemetry.prespec_hits,
            netcode.telemetry.prespec_misses
        );
    }

    #[tokio::test]
    async fn mid_stream_dual_helper_kill_completes_http_200_with_zero_errors_and_exact_tokens() {
        let prompt = vec![2u32, 11, 17, 23, 29];
        let model = SimTargetModel::new(64, 0x00DE_ADBE_EF99);
        let sampler_cfg = SamplerConfig::greedy();
        let (ref_tokens, ref_kv) = model.generate_reference_greedy(&prompt, 48, &sampler_cfg);

        let verify = Arc::new(SimRttVerifyBackend::new(
            model.clone(),
            SimRttProfile {
                rtt_ms: 0.5,
                jitter_ms: 0.0,
                compute_base_ms: 12.0,
                compute_per_tok_ms: 0.8,
            },
        ));
        let h1 = Arc::new(SimRttDraftBackend::new(
            "helper-laptop-1",
            model.clone(),
            SimRttProfile {
                rtt_ms: 6.0,
                jitter_ms: 0.5,
                compute_base_ms: 1.0,
                compute_per_tok_ms: 0.8,
            },
            0.85,
        ));
        let h2 = Arc::new(SimRttDraftBackend::new(
            "helper-laptop-2",
            model.clone(),
            SimRttProfile {
                rtt_ms: 6.0,
                jitter_ms: 0.5,
                compute_base_ms: 1.0,
                compute_per_tok_ms: 0.8,
            },
            0.85,
        ));

        let k1 = h1.kill_switch();
        let k2 = h2.kill_switch();
        let verify_for_srv = Arc::clone(&verify);
        let prompt_for_srv = prompt.clone();
        let cfg_for_srv = sampler_cfg.clone();

        let app = Router::new().route(
            "/v1/generate",
            post(move || {
                let verify = Arc::clone(&verify_for_srv);
                let h1 = Arc::clone(&h1);
                let h2 = Arc::clone(&h2);
                let prompt = prompt_for_srv.clone();
                let sampler = cfg_for_srv.clone();
                async move {
                    let coord = NetcodeCoordinator::new(NetcodeCoordinatorConfig {
                        max_new_tokens: 48,
                        initial_k: 4,
                        helper_circuit_threshold: 1,
                        ..NetcodeCoordinatorConfig::default()
                    });
                    let res = coord
                        .generate(
                            "http-kill-session",
                            &prompt,
                            &sampler,
                            verify as Arc<dyn VerifyBackend>,
                            vec![h1 as Arc<dyn DraftBackend>, h2 as Arc<dyn DraftBackend>],
                            Arc::new(LocalNgramDraftBackend::new(64, "sim-tok-v1")),
                            Arc::new(NoopEngramPrefetcher),
                        )
                        .await
                        .expect("generation must survive dual helper kill with zero error");
                    Json(serde_json::json!({
                        "ok": true,
                        "tokens": res.generated_tokens,
                        "helperFailovers": res.telemetry.helper_failovers,
                        "degradedReason": res.telemetry.degraded_reason,
                    }))
                }
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // Kill BOTH Elastic Helpers mid-stream while HTTP request is in flight!
        let killer = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(45)).await;
            k1.store(true, Ordering::SeqCst);
            k2.store(true, Ordering::SeqCst);
        });

        let client = reqwest::Client::new();
        let resp = client
            .post(format!("http://{addr}/v1/generate"))
            .send()
            .await
            .expect("HTTP request must succeed");
        assert_eq!(resp.status(), reqwest::StatusCode::OK);

        let body: serde_json::Value = resp.json().await.unwrap();
        killer.await.unwrap();
        srv.abort();

        assert_eq!(body["ok"], true);
        let tokens: Vec<u32> = body["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(
            tokens, ref_tokens,
            "Mid-stream dual-helper kill must still deliver 100% lossless exact tokens"
        );
        assert_eq!(verify.kv_snapshot("http-kill-session"), Some(ref_kv));
        assert!(
            body["degradedReason"].as_str().is_some(),
            "Expected degradedReason recording local N-gram failover"
        );
    }

    #[tokio::test]
    async fn online_k_controller_tokenizer_canary_and_engram_prefetch_work() {
        // 1. Adaptive helper timeout clamp(0.85 * ema_verify_ms, 25ms, 120ms)
        assert_eq!(adaptive_helper_timeout_ms(10.0), 25);
        assert_eq!(adaptive_helper_timeout_ms(60.0), 51);
        assert_eq!(adaptive_helper_timeout_ms(200.0), 120);

        // 2. Online EWMA k* controller adapts smoothly across entropy shifts
        let mut ctrl = OnlineKController::new(5, 10);
        for _ in 0..8 {
            ctrl.observe_step(5, 5, 35.0, 4.0, true);
        }
        let k_low_entropy = ctrl.recommend_k(2, None);
        for _ in 0..10 {
            ctrl.observe_step(k_low_entropy.max(1), 0, 35.0, 4.0, false);
        }
        let k_high_entropy = ctrl.recommend_k(2, None);
        assert!(
            k_high_entropy < k_low_entropy,
            "k* must decrease on high-entropy collapse: low_entropy={k_low_entropy}, high_entropy={k_high_entropy}"
        );

        // 3. 16-phrase tokenizer canary parity check
        let model = SimTargetModel::new(64, 7);
        let verify = Arc::new(SimRttVerifyBackend::new(
            model.clone(),
            SimRttProfile::zero_latency(),
        ));
        let good_helper = Arc::new(SimRttDraftBackend::new(
            "good",
            model.clone(),
            SimRttProfile::zero_latency(),
            0.8,
        ));
        let bad_helper = Arc::new(
            SimRttDraftBackend::new("bad", model.clone(), SimRttProfile::zero_latency(), 0.8)
                .with_tokenizer_sha256("wrong-sha256"),
        );
        assert!(verify_tokenizer_parity(verify.as_ref(), good_helper.as_ref())
            .await
            .is_ok());
        assert!(matches!(
            verify_tokenizer_parity(verify.as_ref(), bad_helper.as_ref()).await,
            Err(NetcodeError::TokenizerMismatch(_))
        ));

        // 4. Non-blocking Engram PrefetchVirtualMemory hook executes cleanly
        let engram = Arc::new(OsEngramPrefetcher::with_backing_buffer(
            vec![0u8; 64 * 1024],
            4096,
        ));
        let res = NetcodeCoordinator::new(NetcodeCoordinatorConfig {
            max_new_tokens: 16,
            initial_k: 4,
            ..NetcodeCoordinatorConfig::default()
        })
        .generate(
            "engram-sess",
            &[1, 2, 3, 4],
            &SamplerConfig::greedy(),
            verify as Arc<dyn VerifyBackend>,
            vec![good_helper as Arc<dyn DraftBackend>],
            Arc::new(LocalNgramDraftBackend::new(64, "sim-tok-v1")),
            Arc::clone(&engram) as Arc<dyn EngramPrefetchHook>,
        )
        .await
        .unwrap();
        assert!(res.telemetry.engram_prefetches > 0);
        assert!(engram.bytes_hinted() > 0);
    }
}
