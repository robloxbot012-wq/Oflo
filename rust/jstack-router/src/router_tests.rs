use super::*;

#[tokio::test]
async fn slot_scheduler_priority_and_affinity() {
    let sched = SlotScheduler::new(3);
    // Swarm skips slot 0 when slots 1..2 are free
    let g1 = sched.acquire("swarm", Some("prefixA".into())).await;
    assert_ne!(g1.slot_id(), 0);
    // Interactive gets slot 0
    let g0 = sched.acquire("interactive", Some("prefix0".into())).await;
    assert_eq!(g0.slot_id(), 0);
    // Release g1, then re-acquire with same prefixA -> sticky affinity hits same slot
    let id1 = g1.slot_id();
    drop(g1);
    let g1_again = sched.acquire("swarm", Some("prefixA".into())).await;
    assert_eq!(g1_again.slot_id(), id1);
    drop(g0);
    drop(g1_again);
}

fn test_state(cfg: EngineConfig, engine_port: u16, state_dir: PathBuf) -> Arc<AppState> {
    Arc::new(AppState {
        cfg,
        config_dir: state_dir.clone(),
        oflo_store: OfloConfigStore::new(state_dir, None),
        engine_host: "127.0.0.1".into(),
        engine_port,
        max_slots: 4,
        slot_ctx_cap: 32768,
        scheduler: SlotScheduler::new(4),
        multi_node_pool: MultiNodeSlotPool::new_solo("127.0.0.1", engine_port, 4),
        client: build_upstream_client(),
        vram_cache: Mutex::new(None),
        routing_cache: Mutex::new(RoutingModeCache::default()),
        active_model_cache: Mutex::new(None),
        mtp_cache: Mutex::new(None),
        strata_metrics_prev: Mutex::new(StrataMetricsPrev::default()),
        strata_cal_tx: None,
        response_cache: ResponseCache::new(CACHE_MAX_ENTRIES, CACHE_MAX_BYTES),
        cluster_bridge: ClusterRouterBridge::inactive(),
        embedded_engine: None,
        radix_affinity: Arc::new(radix_affinity::RadixAffinityRouter::new(Arc::new(
            radix_affinity::RadixAffinityIndex::new(),
        ))),
        local_pressure: Arc::new(pressure_steering::AtomicEnginePressure::default()),
        prewarm_guard: Arc::new(prefix_prewarmer::ForegroundActivityGuard::new()),
        confidence_probe_cfg: oflo_core::confidence_escalation::ConfidenceProbeConfig::default(),
        engine_watchdog: Arc::new(oflo_core::CrashWatchdog::new(
            "jstack-router/engine",
            oflo_core::CrashWatchdogConfig::default(),
        )),
    })
}

#[test]
fn parse_prometheus_mtp_metrics_extracts_counters_and_pos0() {
    let sample = "\
# HELP llamacpp:spec_decode_num_draft_tokens_total Speculative: Total draft tokens generated
llamacpp:spec_decode_num_draft_tokens_total 260
llamacpp:spec_decode_num_accepted_tokens_total 163
llamacpp:spec_decode_num_drafts_total 87
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\"0\"} 82
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\"1\"} 55
llamacpp:tokens_predicted_total 1288
llamacpp:tokens_predicted_seconds_total 18.21
llamacpp:prompt_tokens_total 4096
llamacpp:prompt_seconds_total 8.10
llamacpp:moe_cache_hits_total 912
llamacpp:moe_cache_misses_total 288
";
    let c = parse_prometheus_mtp_metrics(sample);
    assert_eq!(c.draft_tokens, 260);
    assert_eq!(c.accepted_tokens, 163);
    assert_eq!(c.draft_steps, 87);
    assert_eq!(c.pos0_accepted, 82);
    assert_eq!(c.tokens_predicted_total, 1288);
    assert!((c.tokens_predicted_seconds_total - 18.21).abs() < 1e-6);
    assert_eq!(c.prompt_tokens_total, 4096);
    assert!((c.prompt_seconds_total - 8.10).abs() < 1e-6);
    assert_eq!(c.moe_cache_hits_total, 912);
    assert_eq!(c.moe_cache_misses_total, 288);
}

#[test]
fn ollama_payload_maps_zero_temp_and_think() {
    let tmp = env::temp_dir().join(format!("jstack-router-payload-{}", std::process::id()));
    let state = test_state(EngineConfig::default(), 11436, tmp);
    assert_eq!(state.cfg.kv_unified_per_slot, Some(131072));
    let body = json!({
        "model": "qwen4-35b-a3b:iq4xs",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": false,
        "think": false,
        "options": { "temperature": 0, "num_predict": 256 }
    });
    let p = build_llama_payload_from_ollama(&body, 2, &state);
    assert_eq!(p["id_slot"], 2);
    assert_eq!(p["max_tokens"], 256);
    assert_eq!(p["top_k"], 0);
    assert_eq!(p["chat_template_kwargs"]["enable_thinking"], false);
}

#[test]
fn pid_verified_training_lock_distinguishes_live_dead_and_paused() {
    let tmp = env::temp_dir().join(format!("jstack-router-pidtest-{}", std::process::id()));
    let _ = fs::create_dir_all(&tmp);
    let ts_path = tmp.join("training-status.json");
    let rl_path = tmp.join("run-lock.json");

    // 1. Live current PID in training-status.json -> locked
    let my_pid = std::process::id();
    assert!(is_pid_alive(my_pid));
    fs::write(&ts_path, json!({ "state": "running", "pid": my_pid }).to_string()).unwrap();
    let st1 = check_training_lock_paths(&ts_path, &rl_path);
    assert!(st1.locked);
    assert_eq!(st1.training_pid, my_pid);
    assert!(st1.training_pid_alive);

    // 2. Dead/stale PID in training-status.json -> unlocked
    fs::write(&ts_path, json!({ "state": "running", "pid": 999_999_991u32 }).to_string()).unwrap();
    let st2 = check_training_lock_paths(&ts_path, &rl_path);
    assert!(!st2.locked);
    assert!(!st2.training_pid_alive);

    // 3. paused_for_query with pid=0 -> unlocked
    fs::write(&ts_path, json!({ "state": "paused_for_query", "pid": 0 }).to_string()).unwrap();
    let st3 = check_training_lock_paths(&ts_path, &rl_path);
    assert!(!st3.locked);

    // 4. Live run-lock.json overrides idle status -> locked
    fs::write(&rl_path, json!({ "pid": my_pid }).to_string()).unwrap();
    let st4 = check_training_lock_paths(&ts_path, &rl_path);
    assert!(st4.locked);
    assert_eq!(st4.training_pid, my_pid);
    assert!(st4.training_pid_alive);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn lru_response_cache_evicts_by_count_and_tracks_hits_misses() {
    let cache = ResponseCache::new(2, 1024 * 1024);
    assert!(cache.get("k1").is_none());
    cache.put(
        "k1".into(),
        CachedResponse { content_type: "application/json".into(), body: Bytes::from_static(b"{\"a\":1}") },
    );
    cache.put(
        "k2".into(),
        CachedResponse { content_type: "application/json".into(), body: Bytes::from_static(b"{\"a\":2}") },
    );
    // Touch k1 so k2 becomes LRU
    assert!(cache.get("k1").is_some());
    cache.put(
        "k3".into(),
        CachedResponse { content_type: "application/json".into(), body: Bytes::from_static(b"{\"a\":3}") },
    );
    assert!(cache.get("k2").is_none(), "k2 should have been evicted as LRU");
    assert!(cache.get("k1").is_some());
    assert!(cache.get("k3").is_some());
    let (hits, misses, entries, _) = cache.stats();
    assert_eq!(hits, 3);
    assert_eq!(misses, 2);
    assert_eq!(entries, 2);

    // Cache key invalidates when active model digest changes
    let hdrs = HeaderMap::new();
    let body_no_temp = json!({ "model": "qwen4", "messages": [{ "role": "user", "content": "hello world" }] });
    assert!(build_cache_key("ollama_chat", &hdrs, &body_no_temp, "digest_v1", false).is_none());
    let body = json!({ "model": "qwen4", "temperature": 0.0, "messages": [{ "role": "user", "content": "hello   world" }] });
    let k_a = build_cache_key("ollama_chat", &hdrs, &body, "digest_v1", false).unwrap();
    let k_b = build_cache_key("ollama_chat", &hdrs, &body, "digest_v2", false).unwrap();
    assert_ne!(k_a, k_b);
    let body2 = json!({ "model": "qwen4", "temperature": 0.0, "messages": [{ "role": "user", "content": "hello world" }] });
    let k_a2 = build_cache_key("ollama_chat", &hdrs, &body2, "digest_v1", false).unwrap();
    assert_eq!(k_a, k_a2, "whitespace-normalized prompts must share cache key");
}

#[tokio::test]
async fn openai_models_and_tags_merge_oflo_config_and_upstream_models() {
    // Spawn a lightweight mock llama-server serving /v1/models
    let mock_app = Router::new().route(
        "/v1/models",
        get(|| async {
            axum::Json(json!({
                "object": "list",
                "data": [
                    { "id": "qwen2.5-coder:14b", "object": "model" },
                    { "id": "upstream-gguf-model", "object": "model" }
                ]
            }))
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, mock_app).await;
    });

    let tmp = env::temp_dir().join(format!("jstack-router-models-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // Save OfloConfig dynamically into isolated state dir
    let store = OfloConfigStore::new(&tmp, None);
    let mut oflo_cfg = OfloConfig {
        role: OfloRole::Host,
        ..OfloConfig::default()
    };
    oflo_cfg.active_model.tag = "qwen2.5-coder:14b".into();
    oflo_cfg.active_model.family = "qwen2".into();
    oflo_cfg.active_model.param_size = "14B".into();
    oflo_cfg.active_model.quant = "Q4_K_M".into();
    store.save(oflo_cfg, false).unwrap();

    let state = test_state(EngineConfig::default(), addr.port(), tmp.clone());

    let models_resp = handle_openai_models(State(state.clone()), HeaderMap::new()).await;
    assert_eq!(models_resp.status(), StatusCode::OK);
    let models_bytes = axum::body::to_bytes(models_resp.into_body(), 64 * 1024).await.unwrap();
    let models_json: Value = serde_json::from_slice(&models_bytes).unwrap();
    assert_eq!(models_json["object"], "list");
    assert_eq!(models_json["data"].as_array().unwrap().len(), 2);
    assert_eq!(models_json["data"][0]["id"], "qwen2.5-coder:14b");
    assert_eq!(models_json["data"][0]["owned_by"], "oflo");
    assert_eq!(models_json["data"][1]["id"], "upstream-gguf-model");
    assert_eq!(models_json["data"][1]["owned_by"], "llama-server");

    let tags_resp = handle_api_tags(State(state.clone()), HeaderMap::new()).await;
    assert_eq!(tags_resp.status(), StatusCode::OK);
    let tags_bytes = axum::body::to_bytes(tags_resp.into_body(), 64 * 1024).await.unwrap();
    let tags_json: Value = serde_json::from_slice(&tags_bytes).unwrap();
    assert_eq!(tags_json["models"].as_array().unwrap().len(), 2);
    assert_eq!(tags_json["models"][0]["name"], "qwen2.5-coder:14b");
    assert_eq!(tags_json["models"][0]["details"]["family"], "qwen2");
    assert_eq!(tags_json["models"][0]["details"]["parameter_size"], "14B");
    assert_eq!(tags_json["models"][0]["details"]["quantization_level"], "Q4_K_M");
    assert_eq!(tags_json["models"][1]["name"], "upstream-gguf-model");

    assert_eq!(state.effective_role(), "host");

    srv.abort();
    let _ = fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn send_upstream_with_retry_recovers_after_two_transient_drops() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let attempts = Arc::new(AtomicU64::new(0));
    let attempts_server = Arc::clone(&attempts);

    let server_task = tokio::spawn(async move {
        for _ in 0..3 {
            let (mut stream, _) = listener.accept().await.unwrap();
            let n = attempts_server.fetch_add(1, Ordering::SeqCst) + 1;
            if n <= 2 {
                // Simulate llama-server resetting twice while restarting
                drop(stream);
                continue;
            }
            let mut req_buf = [0u8; 4096];
            let _ = stream.read(&mut req_buf).await;
            let body = r#"{"ok":true,"recovered":true}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(resp.as_bytes()).await.unwrap();
            let _ = stream.shutdown().await;
        }
    });

    let client = build_upstream_client();
    let url = format!("http://{addr}/v1/chat/completions");
    let payload = json!({ "model": "test", "messages": [{ "role": "user", "content": "ping" }] });

    let resp = send_upstream_with_retry(|| client.post(&url).json(&payload))
        .await
        .expect("third attempt should succeed transparently after 2 retries");

    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    let json_body: Value = resp.json().await.unwrap();
    assert_eq!(json_body["ok"], true);
    assert_eq!(json_body["recovered"], true);
    assert_eq!(attempts.load(Ordering::SeqCst), 3);
    server_task.await.unwrap();
}

#[tokio::test]
async fn returns_structured_json_503_when_upstream_llama_server_is_restarting() {
    // Reserve and immediately close an ephemeral port so connections are guaranteed refused
    let probe = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let closed_port = probe.local_addr().unwrap().port();
    drop(probe);

    let tmp = env::temp_dir().join(format!("jstack-router-503-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let state = test_state(EngineConfig::default(), closed_port, tmp.clone());

    let ollama_body = Bytes::from(
        json!({ "model": "qwen4", "messages": [{ "role": "user", "content": "hi" }], "stream": false })
            .to_string(),
    );
    let ollama_resp = handle_ollama_chat(State(state.clone()), HeaderMap::new(), ollama_body).await;
    assert_eq!(ollama_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    let obytes = axum::body::to_bytes(ollama_resp.into_body(), 64 * 1024).await.unwrap();
    let ojson: Value = serde_json::from_slice(&obytes).unwrap();
    assert_eq!(ojson["error"], "engine_unavailable");
    assert_eq!(ojson["code"], "engine_restarting");
    assert_eq!(ojson["retryable"], true);

    let oai_body = Bytes::from(
        json!({ "model": "qwen4", "messages": [{ "role": "user", "content": "hi" }], "stream": false })
            .to_string(),
    );
    let oai_resp = handle_openai_chat(State(state), HeaderMap::new(), oai_body).await;
    assert_eq!(oai_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    let abytes = axum::body::to_bytes(oai_resp.into_body(), 64 * 1024).await.unwrap();
    let ajson: Value = serde_json::from_slice(&abytes).unwrap();
    assert_eq!(ajson["error"]["type"], "service_unavailable");
    assert_eq!(ajson["error"]["code"], "engine_restarting");
    assert_eq!(ajson["retryable"], true);

    let _ = fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn router_status_health_and_proxy_responses_expose_routing_mode_and_tier_headers() {
    let mock_app = Router::new()
        .route("/health", get(|| async { axum::Json(json!({ "status": "ok" })) }))
        .route(
            "/v1/chat/completions",
            post(|| async {
                axum::Json(json!({
                    "id": "chatcmpl-route-test",
                    "choices": [{
                        "index": 0,
                        "finish_reason": "stop",
                        "message": { "role": "assistant", "content": "ok" }
                    }],
                    "usage": { "prompt_tokens": 10, "completion_tokens": 2 }
                }))
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, mock_app).await;
    });

    let tmp = env::temp_dir().join(format!("jstack-router-route-mode-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let store = OfloConfigStore::new(&tmp, None);
    let mut oflo_cfg = OfloConfig::default();
    oflo_cfg.routing.mode = RoutingMode::Aggressive;
    store.save(oflo_cfg.clone(), false).unwrap();

    let state = test_state(EngineConfig::default(), addr.port(), tmp.clone());

    // 1. /router/status & /router/health expose routingMode == "aggressive"
    let st_resp = handle_router_status(State(state.clone())).await;
    assert_eq!(st_resp.status(), StatusCode::OK);
    let st_json: Value = serde_json::from_slice(
        &axum::body::to_bytes(st_resp.into_body(), 64 * 1024).await.unwrap(),
    )
    .unwrap();
    assert_eq!(st_json["routingMode"], "aggressive");

    let h_resp = handle_router_health(State(state.clone())).await;
    assert_eq!(h_resp.status(), StatusCode::OK);
    let h_json: Value = serde_json::from_slice(
        &axum::body::to_bytes(h_resp.into_body(), 64 * 1024).await.unwrap(),
    )
    .unwrap();
    assert_eq!(h_json["routingMode"], "aggressive");

    // 2. /api/chat stamps X-Oflo-Route-Mode + default X-Oflo-Task-Tier ("routine")
    let chat_body = Bytes::from(
        json!({ "model": "qwen4", "messages": [{ "role": "user", "content": "hello" }], "stream": false })
            .to_string(),
    );
    let chat_resp = handle_ollama_chat(State(state.clone()), HeaderMap::new(), chat_body).await;
    assert_eq!(chat_resp.status(), StatusCode::OK);
    assert_eq!(
        chat_resp.headers().get("x-oflo-route-mode").and_then(|v| v.to_str().ok()),
        Some("aggressive")
    );
    assert_eq!(
        chat_resp.headers().get("x-oflo-task-tier").and_then(|v| v.to_str().ok()),
        Some("routine")
    );

    // 3. Switch config to "low" & pass custom X-Oflo-Task-Tier: complex on /v1/chat/completions
    oflo_cfg.routing.mode = RoutingMode::Low;
    store.save(oflo_cfg, false).unwrap();
    // Refresh via /router/status
    let st_low = handle_router_status(State(state.clone())).await;
    let st_low_json: Value = serde_json::from_slice(
        &axum::body::to_bytes(st_low.into_body(), 64 * 1024).await.unwrap(),
    )
    .unwrap();
    assert_eq!(st_low_json["routingMode"], "low");

    let mut req_headers = HeaderMap::new();
    req_headers.insert("x-oflo-task-tier", HeaderValue::from_static("complex"));
    req_headers.insert("x-aide-no-cache", HeaderValue::from_static("1"));
    let oai_body = Bytes::from(
        json!({ "model": "qwen4", "messages": [{ "role": "user", "content": "refactor" }], "stream": false })
            .to_string(),
    );
    let oai_resp = handle_openai_chat(State(state), req_headers, oai_body).await;
    assert_eq!(oai_resp.status(), StatusCode::OK);
    assert_eq!(
        oai_resp.headers().get("x-oflo-route-mode").and_then(|v| v.to_str().ok()),
        Some("low")
    );
    assert_eq!(
        oai_resp.headers().get("x-oflo-task-tier").and_then(|v| v.to_str().ok()),
        Some("complex")
    );

    srv.abort();
    let _ = fs::remove_dir_all(&tmp);
}

fn test_state_with_cluster(
    engine_port: u16,
    state_dir: PathBuf,
    cluster_bridge: Arc<ClusterRouterBridge>,
) -> Arc<AppState> {
    Arc::new(AppState {
        cfg: EngineConfig::default(),
        config_dir: state_dir.clone(),
        oflo_store: OfloConfigStore::new(state_dir, None),
        engine_host: "127.0.0.1".into(),
        engine_port,
        max_slots: 4,
        slot_ctx_cap: 32768,
        scheduler: SlotScheduler::new(4),
        multi_node_pool: MultiNodeSlotPool::new_solo("127.0.0.1", engine_port, 4),
        client: build_upstream_client(),
        vram_cache: Mutex::new(None),
        routing_cache: Mutex::new(RoutingModeCache::default()),
        active_model_cache: Mutex::new(None),
        mtp_cache: Mutex::new(None),
        strata_metrics_prev: Mutex::new(StrataMetricsPrev::default()),
        strata_cal_tx: None,
        response_cache: ResponseCache::new(CACHE_MAX_ENTRIES, CACHE_MAX_BYTES),
        cluster_bridge,
        embedded_engine: None,
        radix_affinity: Arc::new(radix_affinity::RadixAffinityRouter::new(Arc::new(
            radix_affinity::RadixAffinityIndex::new(),
        ))),
        local_pressure: Arc::new(pressure_steering::AtomicEnginePressure::default()),
        prewarm_guard: Arc::new(prefix_prewarmer::ForegroundActivityGuard::new()),
        confidence_probe_cfg: oflo_core::confidence_escalation::ConfidenceProbeConfig::default(),
        engine_watchdog: Arc::new(oflo_core::CrashWatchdog::new(
            "jstack-router/engine",
            oflo_core::CrashWatchdogConfig::default(),
        )),
    })
}

struct FailingBackboneVerifyBackend {
    fail_on_tokenize: bool,
}

impl oflo_core::cluster::netcode::transport::VerifyBackend for FailingBackboneVerifyBackend {
    fn backend_name(&self) -> &'static str {
        "failing-backbone-verifyd"
    }

    fn prefill<'a>(
        &'a self,
        _session_id: &'a str,
        _prompt_tokens: &'a [u32],
        _sampler_cfg: &'a oflo_core::cluster::netcode::state::SamplerConfig,
    ) -> oflo_core::cluster::netcode::transport::BoxFuture<
        'a,
        Result<
            oflo_core::cluster::netcode::transport::PrefillOutput,
            oflo_core::cluster::netcode::transport::NetcodeError,
        >,
    > {
        Box::pin(async move {
            Err(oflo_core::cluster::netcode::transport::NetcodeError::BackendUnavailable(
                "backbone node rpc link dropped before token 0".to_string(),
            ))
        })
    }

    fn spec_verify<'a>(
        &'a self,
        _req: oflo_core::cluster::netcode::transport::SpecVerifyRequest,
    ) -> oflo_core::cluster::netcode::transport::BoxFuture<
        'a,
        Result<
            oflo_core::cluster::netcode::state::VerifyVerdict,
            oflo_core::cluster::netcode::transport::NetcodeError,
        >,
    > {
        Box::pin(async move {
            Err(oflo_core::cluster::netcode::transport::NetcodeError::BackendUnavailable(
                "backbone lost".to_string(),
            ))
        })
    }

    fn kv_rollback<'a>(
        &'a self,
        _session_id: &'a str,
        _new_kv_len: usize,
    ) -> oflo_core::cluster::netcode::transport::BoxFuture<
        'a,
        Result<(), oflo_core::cluster::netcode::transport::NetcodeError>,
    > {
        Box::pin(async { Ok(()) })
    }

    fn tokenize<'a>(
        &'a self,
        _text: &'a str,
    ) -> oflo_core::cluster::netcode::transport::BoxFuture<
        'a,
        Result<Vec<u32>, oflo_core::cluster::netcode::transport::NetcodeError>,
    > {
        let fail = self.fail_on_tokenize;
        Box::pin(async move {
            if fail {
                Err(oflo_core::cluster::netcode::transport::NetcodeError::BackendUnavailable(
                    "backbone tokenize unreachable".to_string(),
                ))
            } else {
                Ok(vec![11, 22, 33, 44])
            }
        })
    }

    fn tokenizer_fingerprint<'a>(
        &'a self,
    ) -> oflo_core::cluster::netcode::transport::BoxFuture<
        'a,
        Result<
            oflo_core::cluster::netcode::transport::TokenizerFingerprint,
            oflo_core::cluster::netcode::transport::NetcodeError,
        >,
    > {
        Box::pin(async {
            Ok(oflo_core::cluster::netcode::transport::TokenizerFingerprint {
                tokenizer_sha256: "sim-tok-v1".to_string(),
                vocab_size: 128,
            })
        })
    }
}

fn decode_tokens(tokens: &[u32]) -> String {
    let dec = crate::cluster_proxy::default_token_decoder();
    tokens.iter().map(|&t| (dec)(t)).collect()
}

fn parse_openai_chat_sse(raw: &str) -> (String, bool, bool) {
    let mut out = String::new();
    let mut saw_role = false;
    let mut saw_done = false;
    for line in raw.lines() {
        let trimmed = line.trim();
        let Some(data) = trimmed.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data == "[DONE]" {
            saw_done = true;
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(data) {
            if let Some(delta) = v
                .get("choices")
                .and_then(|c| c.get(0))
                .and_then(|c| c.get("delta"))
            {
                if delta.get("role").and_then(Value::as_str) == Some("assistant") {
                    saw_role = true;
                }
                if let Some(c) = delta.get("content").and_then(Value::as_str) {
                    out.push_str(c);
                }
            }
        }
    }
    (out, saw_role, saw_done)
}

fn parse_openai_completions_sse(raw: &str) -> (String, bool) {
    let mut out = String::new();
    let mut saw_done = false;
    for line in raw.lines() {
        let trimmed = line.trim();
        let Some(data) = trimmed.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data == "[DONE]" {
            saw_done = true;
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(data) {
            if let Some(txt) = v
                .get("choices")
                .and_then(|c| c.get(0))
                .and_then(|c| c.get("text"))
                .and_then(Value::as_str)
            {
                out.push_str(txt);
            }
        }
    }
    (out, saw_done)
}

fn parse_ollama_ndjson(raw: &str, is_generate: bool) -> (String, bool) {
    let mut out = String::new();
    let mut saw_done = false;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(trimmed).expect("valid Ollama NDJSON line");
        if is_generate {
            if let Some(r) = v.get("response").and_then(Value::as_str) {
                out.push_str(r);
            }
        } else if let Some(c) = v
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str)
        {
            out.push_str(c);
        }
        if v.get("done").and_then(Value::as_bool) == Some(true) {
            saw_done = true;
        }
    }
    (out, saw_done)
}

#[tokio::test]
async fn cluster_openai_sse_and_ollama_ndjson_exact_lossless_streaming() {
    use oflo_core::cluster::netcode::{
        engram_prefetch::OsEngramPrefetcher,
        state::SamplerConfig,
        transport::{
            DraftBackend, LocalNgramDraftBackend, SimRttDraftBackend, SimRttProfile,
            SimRttVerifyBackend, SimTargetModel, VerifyBackend,
        },
        NetcodeCoordinatorConfig,
    };

    let model = SimTargetModel::new(128, 0xC105_7E41);
    let verify: Arc<dyn VerifyBackend> = Arc::new(SimRttVerifyBackend::new(
        model.clone(),
        SimRttProfile::zero_latency(),
    ));
    let helper: Arc<dyn DraftBackend> = Arc::new(SimRttDraftBackend::new(
        "helper-1",
        model.clone(),
        SimRttProfile::zero_latency(),
        0.85,
    ));
    let ngram: Arc<dyn DraftBackend> = Arc::new(LocalNgramDraftBackend::new(128, "sim-tok-v1"));
    let engram = Arc::new(OsEngramPrefetcher::metadata_only(16 * 1024, 4096));

    let coord_cfg = NetcodeCoordinatorConfig {
        cluster_epoch: 7,
        initial_k: 4,
        max_k: 8,
        predicted_tps: 38.0,
        ..NetcodeCoordinatorConfig::default()
    };
    let bridge = ClusterRouterBridge::with_backends(
        Arc::clone(&verify),
        vec![helper],
        ngram,
        engram,
        crate::cluster_proxy::default_token_decoder(),
        None,
        coord_cfg,
        2,
    );

    let tmp = env::temp_dir().join(format!("jstack-cluster-stream-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let state = test_state_with_cluster(11436, tmp.clone(), bridge);
    let app = build_router_app(Arc::clone(&state));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        let _ = axum::serve(
            listener,
            app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await;
    });

    let client = build_upstream_client();
    let greedy = SamplerConfig::greedy();

    // 1. OpenAI /v1/chat/completions SSE stream + exact lossless check + ResponseCache HIT
    let chat_prompt = "user: explain speculative rollback";
    let chat_prompt_toks = verify.tokenize(chat_prompt).await.unwrap();
    let (ref_chat_toks, _) = model.generate_reference_greedy(&chat_prompt_toks, 24, &greedy);
    let ref_chat_text = decode_tokens(&ref_chat_toks);

    let chat_payload = json!({
        "model": "qwen4-35b-a3b:iq4xs",
        "messages": [{ "role": "user", "content": "explain speculative rollback" }],
        "temperature": 0.0,
        "max_tokens": 24,
        "stream": true
    });
    let resp1 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .header("x-oflo-task-tier", "complex")
        .json(&chat_payload)
        .send()
        .await
        .unwrap();
    assert_eq!(resp1.status(), reqwest::StatusCode::OK);
    assert_eq!(
        resp1.headers().get("x-aide-cache").and_then(|v| v.to_str().ok()),
        Some("MISS")
    );
    assert_eq!(
        resp1.headers().get("x-oflo-task-tier").and_then(|v| v.to_str().ok()),
        Some("complex")
    );
    let ct1 = resp1
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(ct1.contains("text/event-stream"), "unexpected content-type: {ct1}");
    let raw_sse = resp1.text().await.unwrap();
    let (chat_out, saw_role, saw_done) = parse_openai_chat_sse(&raw_sse);
    assert!(saw_role, "first SSE chunk must carry assistant role");
    assert!(saw_done, "OpenAI SSE stream must terminate with data: [DONE]");
    assert_eq!(
        chat_out, ref_chat_text,
        "OpenAI chat SSE tokens must be 100% lossless bit-identical to target reference"
    );

    // Repeat exact deterministic request -> ResponseCache HIT preserves lossless bytes
    let resp1_cached = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&chat_payload)
        .send()
        .await
        .unwrap();
    assert_eq!(resp1_cached.status(), reqwest::StatusCode::OK);
    assert_eq!(
        resp1_cached
            .headers()
            .get("x-aide-cache")
            .and_then(|v| v.to_str().ok()),
        Some("HIT")
    );
    assert_eq!(resp1_cached.text().await.unwrap(), raw_sse);

    // 2. OpenAI /v1/completions SSE stream + exact lossless check
    let comp_prompt = "fn verify_lossless() {";
    let comp_prompt_toks = verify.tokenize(comp_prompt).await.unwrap();
    let (ref_comp_toks, _) = model.generate_reference_greedy(&comp_prompt_toks, 18, &greedy);
    let ref_comp_text = decode_tokens(&ref_comp_toks);

    let resp2 = client
        .post(format!("http://{addr}/v1/completions"))
        .json(&json!({
            "model": "qwen4-35b-a3b:iq4xs",
            "prompt": comp_prompt,
            "temperature": 0.0,
            "max_tokens": 18,
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp2.status(), reqwest::StatusCode::OK);
    let (comp_out, comp_done) = parse_openai_completions_sse(&resp2.text().await.unwrap());
    assert!(comp_done);
    assert_eq!(comp_out, ref_comp_text);

    // 3. Ollama /api/chat NDJSON stream + exact lossless check
    let ochat_prompt = "user: stream ollama chat cleanly";
    let ochat_toks = verify.tokenize(ochat_prompt).await.unwrap();
    let (ref_ochat_toks, _) = model.generate_reference_greedy(&ochat_toks, 20, &greedy);
    let ref_ochat_text = decode_tokens(&ref_ochat_toks);

    let resp3 = client
        .post(format!("http://{addr}/api/chat"))
        .json(&json!({
            "model": "qwen4-35b-a3b:iq4xs",
            "messages": [{ "role": "user", "content": "stream ollama chat cleanly" }],
            "stream": true,
            "options": { "temperature": 0.0, "num_predict": 20 }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp3.status(), reqwest::StatusCode::OK);
    let ct3 = resp3
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(ct3.contains("application/x-ndjson"), "unexpected content-type: {ct3}");
    let (ochat_out, ochat_done) = parse_ollama_ndjson(&resp3.text().await.unwrap(), false);
    assert!(ochat_done);
    assert_eq!(ochat_out, ref_ochat_text);

    // 4. Ollama /api/generate NDJSON stream + exact lossless check
    let ogen_prompt = "user: stream ollama generate cleanly";
    let ogen_toks = verify.tokenize(ogen_prompt).await.unwrap();
    let (ref_ogen_toks, _) = model.generate_reference_greedy(&ogen_toks, 16, &greedy);
    let ref_ogen_text = decode_tokens(&ref_ogen_toks);

    let resp4 = client
        .post(format!("http://{addr}/api/generate"))
        .json(&json!({
            "model": "qwen4-35b-a3b:iq4xs",
            "prompt": "stream ollama generate cleanly",
            "stream": true,
            "options": { "temperature": 0.0, "num_predict": 16 }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp4.status(), reqwest::StatusCode::OK);
    let (ogen_out, ogen_done) = parse_ollama_ndjson(&resp4.text().await.unwrap(), true);
    assert!(ogen_done);
    assert_eq!(ogen_out, ref_ogen_text);

    // 5. All SlotScheduler slots released cleanly after streams finish
    let (_, _, slots) = state.scheduler.snapshot();
    assert!(
        slots.iter().all(|s| !s.busy),
        "every SlotGuard must be released upon stream completion"
    );

    srv.abort();
    let _ = fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn cluster_mid_stream_helper_kill_during_active_openai_sse_returns_200_lossless() {
    use oflo_core::cluster::netcode::{
        engram_prefetch::NoopEngramPrefetcher,
        state::SamplerConfig,
        transport::{
            DraftBackend, LocalNgramDraftBackend, SimRttDraftBackend, SimRttProfile,
            SimRttVerifyBackend, SimTargetModel, VerifyBackend,
        },
        NetcodeCoordinatorConfig,
    };

    let model = SimTargetModel::new(128, 0x57AE_4001);
    let verify_profile = SimRttProfile {
        rtt_ms: 0.0,
        jitter_ms: 0.0,
        compute_base_ms: 8.0,
        compute_per_tok_ms: 0.5,
    };
    let helper_profile = SimRttProfile {
        rtt_ms: 14.0,
        jitter_ms: 0.0,
        compute_base_ms: 4.0,
        compute_per_tok_ms: 0.2,
    };
    let verify: Arc<dyn VerifyBackend> =
        Arc::new(SimRttVerifyBackend::new(model.clone(), verify_profile));
    let h1 = Arc::new(SimRttDraftBackend::new(
        "wifi-helper-1",
        model.clone(),
        helper_profile,
        0.85,
    ));
    let h2 = Arc::new(SimRttDraftBackend::new(
        "wifi-helper-2",
        model.clone(),
        helper_profile,
        0.80,
    ));
    let kill1 = h1.kill_switch();
    let kill2 = h2.kill_switch();
    let helpers: Vec<Arc<dyn DraftBackend>> = vec![h1, h2];
    let ngram: Arc<dyn DraftBackend> = Arc::new(LocalNgramDraftBackend::new(128, "sim-tok-v1"));

    let coord_cfg = NetcodeCoordinatorConfig {
        cluster_epoch: 3,
        initial_k: 4,
        max_k: 8,
        ..NetcodeCoordinatorConfig::default()
    };
    let bridge = ClusterRouterBridge::with_backends(
        Arc::clone(&verify),
        helpers,
        ngram,
        Arc::new(NoopEngramPrefetcher),
        crate::cluster_proxy::default_token_decoder(),
        None,
        coord_cfg,
        2,
    );

    let tmp = env::temp_dir().join(format!("jstack-cluster-kill-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let state = test_state_with_cluster(11436, tmp.clone(), bridge);
    let app = build_router_app(Arc::clone(&state));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        let _ = axum::serve(
            listener,
            app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await;
    });

    let greedy = SamplerConfig::greedy();
    let prompt_toks = verify
        .tokenize("user: survive mid-stream wifi helper death")
        .await
        .unwrap();
    let (ref_toks, _) = model.generate_reference_greedy(&prompt_toks, 32, &greedy);
    let ref_text = decode_tokens(&ref_toks);

    let client = build_upstream_client();
    let resp = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .header("x-aide-no-cache", "1")
        .json(&json!({
            "model": "qwen4-35b-a3b:iq4xs",
            "messages": [{ "role": "user", "content": "survive mid-stream wifi helper death" }],
            "temperature": 0.0,
            "max_tokens": 32,
            "stream": true
        }))
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), reqwest::StatusCode::OK);

    let mut byte_stream = resp.bytes_stream();
    let mut raw_sse = String::new();
    let mut killed_mid_stream = false;

    while let Some(chunk_res) = byte_stream.next().await {
        let chunk = chunk_res.expect("SSE stream must never error when helpers die mid-stream");
        raw_sse.push_str(&String::from_utf8_lossy(&chunk));
        if !killed_mid_stream && raw_sse.contains("data:") {
            // Kill BOTH remote Elastic Helpers while the OpenAI SSE stream is live!
            kill1.store(true, Ordering::SeqCst);
            kill2.store(true, Ordering::SeqCst);
            killed_mid_stream = true;
        }
    }
    assert!(killed_mid_stream, "must have received live SSE data and killed helpers mid-stream");

    let (streamed_text, saw_role, saw_done) = parse_openai_chat_sse(&raw_sse);
    assert!(saw_role);
    assert!(saw_done);
    assert_eq!(
        streamed_text, ref_text,
        "mid-stream Elastic Helper kill must preserve 100% exact lossless tokens"
    );

    let status_json: Value = client
        .get(format!("http://{addr}/router/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(status_json["clusterActive"], true);
    assert_eq!(status_json["cluster"]["activeHelperNodes"], 0);
    let degraded = status_json["cluster"]["degradedReason"]
        .as_str()
        .unwrap_or("");
    assert!(
        degraded.contains("N-gram"),
        "expected local N-gram degradedReason after all helpers killed, got: {degraded}"
    );

    srv.abort();
    let _ = fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn cluster_backbone_drop_fail_open_fallback_local_and_structured_503() {
    use oflo_core::cluster::netcode::{
        engram_prefetch::NoopEngramPrefetcher,
        transport::{DraftBackend, LocalNgramDraftBackend, VerifyBackend},
        NetcodeCoordinatorConfig,
    };

    // 1. Healthy local fallback upstream (simulating single-host llama-server :11436,
    // supporting both non-stream JSON and OpenAI SSE streaming on /v1/chat/completions)
    let fallback_app = Router::new()
        .route("/health", get(|| async { axum::Json(json!({ "status": "ok" })) }))
        .route(
            "/v1/chat/completions",
            post(|axum::Json(req_body): axum::Json<Value>| async move {
                if req_body.get("stream").and_then(Value::as_bool) == Some(true) {
                    let sse = concat!(
                        "data: {\"id\":\"chatcmpl-fb\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"fallback \"},\"finish_reason\":null}]}\n\n",
                        "data: {\"id\":\"chatcmpl-fb\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"stream ok\"},\"finish_reason\":null}]}\n\n",
                        "data: {\"id\":\"chatcmpl-fb\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2}}\n\n",
                        "data: [DONE]\n\n"
                    );
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                        .body(Body::from(sse))
                        .unwrap()
                } else {
                    axum::Json(json!({
                        "id": "chatcmpl-fallback-local",
                        "object": "chat.completion",
                        "choices": [{
                            "index": 0,
                            "message": { "role": "assistant", "content": "fallback-local-ok" },
                            "finish_reason": "stop"
                        }],
                        "usage": { "prompt_tokens": 4, "completion_tokens": 3 }
                    }))
                    .into_response()
                }
            }),
        )
        .route(
            "/v1/completions",
            post(|| async {
                axum::Json(json!({
                    "id": "cmpl-fallback-local",
                    "object": "text_completion",
                    "choices": [{
                        "index": 0,
                        "text": "fallback-completions-ok",
                        "finish_reason": "stop"
                    }]
                }))
            }),
        );
    let fb_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let fb_addr = fb_listener.local_addr().unwrap();
    let fb_srv = tokio::spawn(async move {
        let _ = axum::serve(fb_listener, fallback_app).await;
    });

    let tmp = env::temp_dir().join(format!("jstack-cluster-failopen-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // Case A: Backbone drops before token 0 WITH healthy fallback -> transparent HTTP 200 + X-Oflo-Cluster-Failover: fallback-local
    let failing_verify: Arc<dyn VerifyBackend> =
        Arc::new(FailingBackboneVerifyBackend { fail_on_tokenize: false });
    let ngram: Arc<dyn DraftBackend> = Arc::new(LocalNgramDraftBackend::new(128, "sim-tok-v1"));
    let bridge_with_fb = ClusterRouterBridge::with_backends(
        failing_verify,
        vec![],
        ngram,
        Arc::new(NoopEngramPrefetcher),
        crate::cluster_proxy::default_token_decoder(),
        Some(format!("http://{fb_addr}")),
        NetcodeCoordinatorConfig::default(),
        2,
    );
    let state_a = test_state_with_cluster(fb_addr.port(), tmp.clone(), bridge_with_fb);
    let listener_a = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr_a = listener_a.local_addr().unwrap();
    let srv_a = tokio::spawn(async move {
        let _ = axum::serve(
            listener_a,
            build_router_app(state_a).into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await;
    });

    let client = build_upstream_client();
    let resp_chat = client
        .post(format!("http://{addr_a}/v1/chat/completions"))
        .json(&json!({
            "model": "qwen4-35b-a3b:iq4xs",
            "messages": [{ "role": "user", "content": "hello fallback" }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp_chat.status(), reqwest::StatusCode::OK);
    assert_eq!(
        resp_chat
            .headers()
            .get("x-oflo-cluster-failover")
            .and_then(|v| v.to_str().ok()),
        Some("fallback-local")
    );
    let fb_json: Value = resp_chat.json().await.unwrap();
    assert_eq!(fb_json["choices"][0]["message"]["content"], "fallback-local-ok");

    let resp_comp = client
        .post(format!("http://{addr_a}/v1/completions"))
        .json(&json!({
            "model": "qwen4-35b-a3b:iq4xs",
            "prompt": "hello fallback completions",
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp_comp.status(), reqwest::StatusCode::OK);
    assert_eq!(
        resp_comp
            .headers()
            .get("x-oflo-cluster-failover")
            .and_then(|v| v.to_str().ok()),
        Some("fallback-local")
    );
    let fb_comp_json: Value = resp_comp.json().await.unwrap();
    assert_eq!(fb_comp_json["choices"][0]["text"], "fallback-completions-ok");

    // Ollama /api/chat (non-stream) fail-open MUST translate OpenAI response -> native Ollama JSON!
    let resp_ochat_sync = client
        .post(format!("http://{addr_a}/api/chat"))
        .header("x-aide-no-cache", "1")
        .json(&json!({
            "model": "qwen4-35b-a3b:iq4xs",
            "messages": [{ "role": "user", "content": "ollama chat fallback sync" }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp_ochat_sync.status(), reqwest::StatusCode::OK);
    assert_eq!(
        resp_ochat_sync
            .headers()
            .get("x-oflo-cluster-failover")
            .and_then(|v| v.to_str().ok()),
        Some("fallback-local")
    );
    let ochat_sync_json: Value = resp_ochat_sync.json().await.unwrap();
    assert!(ochat_sync_json.get("choices").is_none(), "must NOT leak raw OpenAI choices to Ollama client");
    assert_eq!(ochat_sync_json["message"]["role"], "assistant");
    assert_eq!(ochat_sync_json["message"]["content"], "fallback-local-ok");
    assert_eq!(ochat_sync_json["done"], true);

    // Ollama /api/chat (streaming) fail-open MUST translate OpenAI SSE -> native Ollama NDJSON!
    let resp_ochat_stream = client
        .post(format!("http://{addr_a}/api/chat"))
        .header("x-aide-no-cache", "1")
        .json(&json!({
            "model": "qwen4-35b-a3b:iq4xs",
            "messages": [{ "role": "user", "content": "ollama chat fallback stream" }],
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp_ochat_stream.status(), reqwest::StatusCode::OK);
    assert_eq!(
        resp_ochat_stream
            .headers()
            .get("x-oflo-cluster-failover")
            .and_then(|v| v.to_str().ok()),
        Some("fallback-local")
    );
    let ochat_ct = resp_ochat_stream
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(
        ochat_ct.contains("application/x-ndjson"),
        "streaming Ollama fail-open must emit NDJSON, got: {ochat_ct}"
    );
    let (ochat_stream_txt, ochat_stream_done) =
        parse_ollama_ndjson(&resp_ochat_stream.text().await.unwrap(), false);
    assert!(ochat_stream_done);
    assert_eq!(ochat_stream_txt, "fallback stream ok");

    // Ollama /api/generate (non-stream) fail-open MUST return Ollama `response` + `done: true`!
    let resp_ogen_sync = client
        .post(format!("http://{addr_a}/api/generate"))
        .header("x-aide-no-cache", "1")
        .json(&json!({
            "model": "qwen4-35b-a3b:iq4xs",
            "prompt": "ollama generate fallback sync",
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp_ogen_sync.status(), reqwest::StatusCode::OK);
    assert_eq!(
        resp_ogen_sync
            .headers()
            .get("x-oflo-cluster-failover")
            .and_then(|v| v.to_str().ok()),
        Some("fallback-local")
    );
    let ogen_sync_json: Value = resp_ogen_sync.json().await.unwrap();
    assert!(ogen_sync_json.get("choices").is_none());
    assert_eq!(ogen_sync_json["response"], "fallback-local-ok");
    assert_eq!(ogen_sync_json["done"], true);

    // Case B: Backbone drops before token 0 with NO fallback -> structured 503 + X-Oflo-Cluster-Failover: backbone-lost
    let failing_verify_b: Arc<dyn VerifyBackend> =
        Arc::new(FailingBackboneVerifyBackend { fail_on_tokenize: false });
    let ngram_b: Arc<dyn DraftBackend> = Arc::new(LocalNgramDraftBackend::new(128, "sim-tok-v1"));
    let bridge_no_fb = ClusterRouterBridge::with_backends(
        failing_verify_b,
        vec![],
        ngram_b,
        Arc::new(NoopEngramPrefetcher),
        crate::cluster_proxy::default_token_decoder(),
        None,
        NetcodeCoordinatorConfig::default(),
        2,
    );
    let state_b = test_state_with_cluster(fb_addr.port(), tmp.clone(), bridge_no_fb);
    let listener_b = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr_b = listener_b.local_addr().unwrap();
    let srv_b = tokio::spawn(async move {
        let _ = axum::serve(
            listener_b,
            build_router_app(state_b).into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await;
    });

    let resp_503 = client
        .post(format!("http://{addr_b}/v1/chat/completions"))
        .json(&json!({
            "model": "qwen4-35b-a3b:iq4xs",
            "messages": [{ "role": "user", "content": "backbone gone" }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp_503.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        resp_503
            .headers()
            .get("x-oflo-cluster-failover")
            .and_then(|v| v.to_str().ok()),
        Some("backbone-lost")
    );
    let err_json: Value = resp_503.json().await.unwrap();
    assert_eq!(err_json["error"]["code"], "cluster_backbone_degraded");
    assert_eq!(err_json["error"]["retryable"], true);
    assert!(!err_json["error"]["message"].as_str().unwrap_or("").is_empty());

    // Also check Backbone tokenize failure with unreachable fallback port -> structured 503 backbone-lost
    let dead_probe = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let dead_port = dead_probe.local_addr().unwrap().port();
    drop(dead_probe);
    let failing_verify_c: Arc<dyn VerifyBackend> =
        Arc::new(FailingBackboneVerifyBackend { fail_on_tokenize: true });
    let ngram_c: Arc<dyn DraftBackend> = Arc::new(LocalNgramDraftBackend::new(128, "sim-tok-v1"));
    let bridge_dead_fb = ClusterRouterBridge::with_backends(
        failing_verify_c,
        vec![],
        ngram_c,
        Arc::new(NoopEngramPrefetcher),
        crate::cluster_proxy::default_token_decoder(),
        Some(format!("http://127.0.0.1:{dead_port}")),
        NetcodeCoordinatorConfig::default(),
        2,
    );
    let state_c = test_state_with_cluster(dead_port, tmp.clone(), bridge_dead_fb);
    let resp_dead = handle_openai_chat(
        State(state_c),
        HeaderMap::new(),
        Bytes::from(
            json!({
                "model": "qwen4-35b-a3b:iq4xs",
                "messages": [{ "role": "user", "content": "dead fallback" }],
                "stream": false
            })
            .to_string(),
        ),
    )
    .await;
    assert_eq!(resp_dead.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        resp_dead
            .headers()
            .get("x-oflo-cluster-failover")
            .and_then(|v| v.to_str().ok()),
        Some("backbone-lost")
    );

    srv_a.abort();
    srv_b.abort();
    fb_srv.abort();
    let _ = fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn cluster_telemetry_status_health_loopback_admin_and_training_lock_503() {
    use oflo_core::cluster::netcode::{
        engram_prefetch::OsEngramPrefetcher,
        transport::{
            DraftBackend, LocalNgramDraftBackend, SimRttDraftBackend, SimRttProfile,
            SimRttVerifyBackend, SimTargetModel, VerifyBackend,
        },
        NetcodeCoordinatorConfig,
    };

    let model = SimTargetModel::new(128, 0x7E1E_9901);
    let verify: Arc<dyn VerifyBackend> = Arc::new(SimRttVerifyBackend::new(
        model.clone(),
        SimRttProfile::zero_latency(),
    ));
    let helper: Arc<dyn DraftBackend> = Arc::new(SimRttDraftBackend::new(
        "helper-telemetry",
        model,
        SimRttProfile::zero_latency(),
        0.85,
    ));
    let ngram: Arc<dyn DraftBackend> = Arc::new(LocalNgramDraftBackend::new(128, "sim-tok-v1"));
    let engram = Arc::new(OsEngramPrefetcher::metadata_only(16 * 1024, 4096));

    let coord_cfg = NetcodeCoordinatorConfig {
        cluster_epoch: 11,
        initial_k: 4,
        max_k: 8,
        predicted_tps: 42.5,
        ..NetcodeCoordinatorConfig::default()
    };
    let bridge = ClusterRouterBridge::with_backends(
        verify,
        vec![helper],
        ngram,
        engram,
        crate::cluster_proxy::default_token_decoder(),
        None,
        coord_cfg,
        2,
    );

    let tmp = env::temp_dir().join(format!("jstack-cluster-tel-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let training_dir = tmp.join("training");
    fs::create_dir_all(training_dir.join("state")).unwrap();

    let store = OfloConfigStore::new(&tmp, None);
    let oflo_cfg = OfloConfig {
        role: OfloRole::Cluster,
        training_dir: training_dir.to_string_lossy().to_string(),
        ..OfloConfig::default()
    };
    store.save(oflo_cfg, false).unwrap();

    let state = test_state_with_cluster(11436, tmp.clone(), bridge);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let state_for_srv = Arc::clone(&state);
    let srv = tokio::spawn(async move {
        let _ = axum::serve(
            listener,
            build_router_app(state_for_srv)
                .into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await;
    });

    let client = build_upstream_client();

    // 1. Run one live non-stream cluster request to populate NetcodeTelemetry
    let gen_resp = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "qwen4-35b-a3b:iq4xs",
            "messages": [{ "role": "user", "content": "populate telemetry metrics" }],
            "temperature": 0.0,
            "max_tokens": 16,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(gen_resp.status(), reqwest::StatusCode::OK);

    // 2. Verify ALL 11 required NetcodeTelemetry keys on BOTH /router/status and /router/health
    for path in ["/router/status", "/router/health"] {
        let resp = client
            .get(format!("http://{addr}{path}"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK, "{path} should be 200 OK");
        let v: Value = resp.json().await.unwrap();
        assert_eq!(v["clusterActive"], true);
        assert_eq!(v["role"], "cluster");
        let c = &v["cluster"];
        assert_eq!(c["clusterActive"], true);
        assert_eq!(c["verifyMode"], "sim-verifyd");
        assert!(c["liveTokPerSec"].as_f64().unwrap_or(0.0) > 0.0);
        assert!((c["predictedTokPerSec"].as_f64().unwrap_or(0.0) - 42.5).abs() < 1e-6);
        assert!(c["acceptanceRate"].is_number());
        assert!(c["prespecHitRate"].is_number());
        assert!(c["dynamicK"].is_number());
        assert!(c["rollbacksTotal"].is_number());
        assert!(c["helperFailoversTotal"].is_number());
        assert!(c["engramPrefetchHits"].as_u64().unwrap_or(0) > 0);
        assert!(c.as_object().unwrap().contains_key("degradedReason"));
    }

    // 3. Active LoRA training lock takes mutual-exclusion precedence -> HTTP 503 training_active
    let run_lock_path = training_dir.join("state").join("run-lock.json");
    fs::write(&run_lock_path, json!({ "pid": std::process::id() }).to_string()).unwrap();

    let locked_chat = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .header("x-aide-no-cache", "1")
        .json(&json!({
            "model": "qwen4-35b-a3b:iq4xs",
            "messages": [{ "role": "user", "content": "blocked by training" }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(locked_chat.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
    let locked_json: Value = locked_chat.json().await.unwrap();
    assert_eq!(locked_json["error"]["code"], "training_active");

    let locked_health = client
        .get(format!("http://{addr}/router/health"))
        .send()
        .await
        .unwrap();
    assert_eq!(locked_health.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
    let _ = fs::remove_file(&run_lock_path);

    // 4. POST /router/cluster/config rejects non-loopback peers (403) and accepts loopback (200)
    let mut non_loopback_req = Request::builder()
        .method(Method::POST)
        .uri("/router/cluster/config")
        .body(Body::from(json!({ "active": false }).to_string()))
        .unwrap();
    non_loopback_req
        .extensions_mut()
        .insert(ConnectInfo("192.168.1.77:51234".parse::<SocketAddr>().unwrap()));
    let forbidden = handle_router_cluster_config(State(Arc::clone(&state)), non_loopback_req).await;
    assert_eq!(forbidden.status(), StatusCode::FORBIDDEN);

    // Loopback deactivate -> clusterActive flips false cleanly
    let disable_resp = client
        .post(format!("http://{addr}/router/cluster/config"))
        .json(&json!({ "active": false }))
        .send()
        .await
        .unwrap();
    assert_eq!(disable_resp.status(), reqwest::StatusCode::OK);
    let disable_json: Value = disable_resp.json().await.unwrap();
    assert_eq!(disable_json["clusterActive"], false);
    assert_eq!(disable_json["cluster"]["verifyMode"], "inactive");

    // Loopback re-enable via config (with stockLlamaPort fallback)
    let enable_resp = client
        .post(format!("http://{addr}/router/cluster/config"))
        .json(&json!({
            "active": true,
            "clusterEpoch": 12,
            "stockLlamaPort": 11436,
            "predictedTps": 29.0,
            "activeBackboneNodes": 2
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(enable_resp.status(), reqwest::StatusCode::OK);
    let enable_json: Value = enable_resp.json().await.unwrap();
    assert_eq!(enable_json["clusterActive"], true);
    assert_eq!(enable_json["cluster"]["verifyMode"], "stock-llama-fallback");

    // Verify EngineConfig parses optional `cluster` section cleanly
    let parsed_cfg: EngineConfig = serde_json::from_value(json!({
        "modelTag": "qwen4-35b-a3b:iq4xs",
        "cluster": {
            "active": true,
            "clusterEpoch": 5,
            "verifydUrl": "http://127.0.0.1:11441",
            "fallbackUpstreamUrl": "http://127.0.0.1:11436",
            "predictedTps": 31.5
        }
    }))
    .expect("EngineConfig must deserialize optional cluster section");
    assert!(parsed_cfg.cluster.as_ref().is_some_and(|c| c.active));

    srv.abort();
    let _ = fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn cluster_live_http_detokenize_and_stop_sequences_parsed_and_enforced() {
    use oflo_core::cluster::netcode::{
        engram_prefetch::NoopEngramPrefetcher,
        state::SamplerConfig,
        transport::{
            BoxFuture, DraftBackend, LocalNgramDraftBackend, NetcodeError, PrefillOutput,
            SimRttProfile, SimRttVerifyBackend, SimTargetModel, SpecVerifyRequest,
            TokenizerFingerprint, VerifyBackend,
        },
        NetcodeCoordinatorConfig,
    };

    // 1. Unit check: OpenAI `stop` (string / array) + Ollama `options.stop` parsing & dedup
    assert_eq!(
        crate::cluster_proxy::extract_stop_strings(&json!({ "stop": "\n\n" })),
        vec!["\n\n".to_string()]
    );
    assert_eq!(
        crate::cluster_proxy::extract_stop_strings(&json!({
            "stop": ["</s>", "\nUser:"],
            "options": { "stop": ["\nUser:", "###"] }
        })),
        vec!["</s>".to_string(), "\nUser:".to_string(), "###".to_string()]
    );

    // 2. Mock local llama-server exposing POST /detokenize (`{"tokens":[...]}` -> `{"content":"..."}`)
    let detok_calls = Arc::new(AtomicU64::new(0));
    let detok_calls_srv = Arc::clone(&detok_calls);
    let detok_app = Router::new().route(
        "/detokenize",
        post(move |axum::Json(payload): axum::Json<Value>| {
            let calls = Arc::clone(&detok_calls_srv);
            async move {
                calls.fetch_add(1, Ordering::SeqCst);
                let toks: Vec<u64> = payload
                    .get("tokens")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(Value::as_u64).collect())
                    .unwrap_or_default();
                let decoded: String = toks.iter().map(|t| format!("[tok:{t}]")).collect();
                axum::Json(json!({ "content": decoded }))
            }
        }),
    );
    let detok_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let detok_addr = detok_listener.local_addr().unwrap();
    let detok_srv = tokio::spawn(async move {
        let _ = axum::serve(detok_listener, detok_app).await;
    });

    // 3. Wrap SimRttVerifyBackend so `tokenize("<EARLY_STOP>")` resolves to the exact 4th
    // generated token of our deterministic reference sequence!
    let model = SimTargetModel::new(128, 0xDE70_0001);
    let inner_verify = Arc::new(SimRttVerifyBackend::new(
        model.clone(),
        SimRttProfile::zero_latency(),
    ));
    let prompt_toks = inner_verify
        .tokenize("user: test live detokenize and stop")
        .await
        .unwrap();
    let (full_ref_toks, _) =
        model.generate_reference_greedy(&prompt_toks, 20, &SamplerConfig::greedy());
    let early_stop_tok = full_ref_toks[3]; // 4th generated token -> sequence should stop at len 4!

    struct StopAwareVerify {
        inner: Arc<SimRttVerifyBackend>,
        stop_tok: u32,
    }

    impl VerifyBackend for StopAwareVerify {
        fn backend_name(&self) -> &'static str {
            "sim-verifyd-stop"
        }
        fn prefill<'a>(
            &'a self,
            session_id: &'a str,
            prompt_tokens: &'a [u32],
            sampler_cfg: &'a SamplerConfig,
        ) -> BoxFuture<'a, Result<PrefillOutput, NetcodeError>> {
            self.inner.prefill(session_id, prompt_tokens, sampler_cfg)
        }
        fn spec_verify<'a>(
            &'a self,
            req: SpecVerifyRequest,
        ) -> BoxFuture<'a, Result<oflo_core::cluster::netcode::state::VerifyVerdict, NetcodeError>>
        {
            self.inner.spec_verify(req)
        }
        fn kv_rollback<'a>(
            &'a self,
            session_id: &'a str,
            new_kv_len: usize,
        ) -> BoxFuture<'a, Result<(), NetcodeError>> {
            self.inner.kv_rollback(session_id, new_kv_len)
        }
        fn tokenize<'a>(&'a self, text: &'a str) -> BoxFuture<'a, Result<Vec<u32>, NetcodeError>> {
            let stop_tok = self.stop_tok;
            Box::pin(async move {
                if text == "<EARLY_STOP>" {
                    Ok(vec![stop_tok])
                } else {
                    self.inner.tokenize(text).await
                }
            })
        }
        fn tokenizer_fingerprint<'a>(
            &'a self,
        ) -> BoxFuture<'a, Result<TokenizerFingerprint, NetcodeError>> {
            self.inner.tokenizer_fingerprint()
        }
    }

    let verify: Arc<dyn VerifyBackend> = Arc::new(StopAwareVerify {
        inner: inner_verify,
        stop_tok: early_stop_tok,
    });
    let ngram: Arc<dyn DraftBackend> = Arc::new(LocalNgramDraftBackend::new(128, "sim-tok-v1"));
    let bridge = ClusterRouterBridge::with_backends(
        verify,
        vec![],
        ngram,
        Arc::new(NoopEngramPrefetcher),
        crate::cluster_proxy::default_token_decoder(),
        Some(format!("http://{detok_addr}")),
        NetcodeCoordinatorConfig::default(),
        1,
    );

    let tmp = env::temp_dir().join(format!("jstack-cluster-detok-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let state = test_state_with_cluster(detok_addr.port(), tmp.clone(), bridge);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        let _ = axum::serve(
            listener,
            build_router_app(state).into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await;
    });

    let client = build_upstream_client();
    let expected_stopped_text: String = full_ref_toks[..4]
        .iter()
        .map(|t| format!("[tok:{t}]"))
        .collect();

    // A. OpenAI /v1/chat/completions streaming with `"stop": "<EARLY_STOP>"`
    let resp_sse = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .header("x-aide-no-cache", "1")
        .json(&json!({
            "model": "qwen4-35b-a3b:iq4xs",
            "messages": [{ "role": "user", "content": "test live detokenize and stop" }],
            "temperature": 0.0,
            "max_tokens": 20,
            "stop": "<EARLY_STOP>",
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp_sse.status(), reqwest::StatusCode::OK);
    let raw_sse = resp_sse.text().await.unwrap();
    let (sse_text, _, sse_done) = parse_openai_chat_sse(&raw_sse);
    assert!(sse_done);
    assert_eq!(
        sse_text, expected_stopped_text,
        "streaming OpenAI must use live HTTP /detokenize and stop cleanly at `<EARLY_STOP>`"
    );
    assert!(
        raw_sse.contains("\"finish_reason\":\"stop\""),
        "stop sequence hit must emit finish_reason=stop"
    );
    assert!(
        !sse_text.contains(" t"),
        "must NOT emit literal fallback ` t{{tok}}` when /detokenize is live"
    );

    // B. Ollama /api/chat non-streaming with `options.stop: ["<EARLY_STOP>"]`
    let resp_ollama = client
        .post(format!("http://{addr}/api/chat"))
        .header("x-aide-no-cache", "1")
        .json(&json!({
            "model": "qwen4-35b-a3b:iq4xs",
            "messages": [{ "role": "user", "content": "test live detokenize and stop" }],
            "stream": false,
            "options": {
                "temperature": 0.0,
                "num_predict": 20,
                "stop": ["<EARLY_STOP>"]
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp_ollama.status(), reqwest::StatusCode::OK);
    let ollama_json: Value = resp_ollama.json().await.unwrap();
    assert_eq!(ollama_json["message"]["content"], expected_stopped_text);
    assert_eq!(ollama_json["done"], true);
    assert_eq!(ollama_json["done_reason"], "stop");
    assert!(
        detok_calls.load(Ordering::SeqCst) >= 2,
        "live HTTP /detokenize endpoint must have been called for both streaming and sync requests"
    );

    srv.abort();
    detok_srv.abort();
    let _ = fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn multi_node_pool_saturates_two_backends_concurrently_with_auth_and_affinity() {
    use std::sync::atomic::AtomicUsize;

    let primary_inflight = Arc::new(AtomicUsize::new(0));
    let primary_peak = Arc::new(AtomicUsize::new(0));
    let primary_total = Arc::new(AtomicUsize::new(0));
    let primary_auth_seen = Arc::new(Mutex::new(Vec::<Option<String>>::new()));

    let worker_inflight = Arc::new(AtomicUsize::new(0));
    let worker_peak = Arc::new(AtomicUsize::new(0));
    let worker_total = Arc::new(AtomicUsize::new(0));
    let worker_auth_seen = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
    let recorded_slots = Arc::new(Mutex::new(Vec::<(String, i64)>::new()));

    let p_in = Arc::clone(&primary_inflight);
    let p_pk = Arc::clone(&primary_peak);
    let p_tot = Arc::clone(&primary_total);
    let p_auth = Arc::clone(&primary_auth_seen);
    let p_slots = Arc::clone(&recorded_slots);
    let primary_app = Router::new().route(
        "/v1/chat/completions",
        post(move |headers: HeaderMap, axum::Json(payload): axum::Json<Value>| {
            let p_in = Arc::clone(&p_in);
            let p_pk = Arc::clone(&p_pk);
            let p_tot = Arc::clone(&p_tot);
            let p_auth = Arc::clone(&p_auth);
            let p_slots = Arc::clone(&p_slots);
            async move {
                let cur = p_in.fetch_add(1, Ordering::SeqCst) + 1;
                p_pk.fetch_max(cur, Ordering::SeqCst);
                p_tot.fetch_add(1, Ordering::SeqCst);
                let auth = headers
                    .get(header::AUTHORIZATION)
                    .and_then(|v| v.to_str().ok())
                    .map(ToOwned::to_owned);
                p_auth.lock().unwrap().push(auth);
                let slot = payload.get("id_slot").and_then(Value::as_i64).unwrap_or(-1);
                p_slots.lock().unwrap().push(("server-1".to_string(), slot));
                tokio::time::sleep(Duration::from_millis(140)).await;
                p_in.fetch_sub(1, Ordering::SeqCst);
                axum::Json(json!({
                    "id": "chatcmpl-primary",
                    "choices": [{
                        "index": 0,
                        "finish_reason": "stop",
                        "message": { "role": "assistant", "content": format!("primary-slot-{slot}") }
                    }],
                    "timings": { "predicted_per_second": 124.5, "predicted_n": 16 },
                    "usage": { "prompt_tokens": 8, "completion_tokens": 16 }
                }))
            }
        }),
    );

    let w_in = Arc::clone(&worker_inflight);
    let w_pk = Arc::clone(&worker_peak);
    let w_tot = Arc::clone(&worker_total);
    let w_auth = Arc::clone(&worker_auth_seen);
    let w_slots = Arc::clone(&recorded_slots);
    let worker_app = Router::new().route(
        "/v1/chat/completions",
        post(move |headers: HeaderMap, axum::Json(payload): axum::Json<Value>| {
            let w_in = Arc::clone(&w_in);
            let w_pk = Arc::clone(&w_pk);
            let w_tot = Arc::clone(&w_tot);
            let w_auth = Arc::clone(&w_auth);
            let w_slots = Arc::clone(&w_slots);
            async move {
                let cur = w_in.fetch_add(1, Ordering::SeqCst) + 1;
                w_pk.fetch_max(cur, Ordering::SeqCst);
                w_tot.fetch_add(1, Ordering::SeqCst);
                let auth = headers
                    .get(header::AUTHORIZATION)
                    .and_then(|v| v.to_str().ok())
                    .map(ToOwned::to_owned);
                w_auth.lock().unwrap().push(auth);
                let slot = payload.get("id_slot").and_then(Value::as_i64).unwrap_or(-1);
                w_slots.lock().unwrap().push(("host-1".to_string(), slot));
                tokio::time::sleep(Duration::from_millis(140)).await;
                w_in.fetch_sub(1, Ordering::SeqCst);
                axum::Json(json!({
                    "id": "chatcmpl-worker",
                    "choices": [{
                        "index": 0,
                        "finish_reason": "stop",
                        "message": { "role": "assistant", "content": format!("worker-slot-{slot}") }
                    }],
                    "timings": { "predicted_per_second": 98.25, "predicted_n": 16 },
                    "usage": { "prompt_tokens": 8, "completion_tokens": 16 }
                }))
            }
        }),
    );

    let p_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let p_addr = p_listener.local_addr().unwrap();
    let p_srv = tokio::spawn(async move {
        let _ = axum::serve(p_listener, primary_app).await;
    });

    let w_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let w_addr = w_listener.local_addr().unwrap();
    let w_srv = tokio::spawn(async move {
        let _ = axum::serve(w_listener, worker_app).await;
    });

    let tmp = env::temp_dir().join(format!("jstack-router-pool-sat-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let state = test_state(EngineConfig::default(), p_addr.port(), tmp.clone());

    let router_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let router_addr = router_listener.local_addr().unwrap();
    let router_app = build_router_app(Arc::clone(&state));
    let router_srv = tokio::spawn(async move {
        let _ = axum::serve(
            router_listener,
            router_app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await;
    });

    let client = reqwest::Client::new();
    let cfg_resp = client
        .post(format!("http://{router_addr}/internal/cluster/backends"))
        .json(&json!({
            "clusterEpoch": 14,
            "poolMode": "parallel_slots",
            "rpcReconfiguring": false,
            "primary": {
                "nodeId": "server-1",
                "baseUrl": format!("http://{p_addr}"),
                "maxSlots": 4,
                "weight": 1.0,
                "authToken": null,
                "linkClass": "loopback"
            },
            "workers": [{
                "nodeId": "host-1",
                "baseUrl": format!("http://{w_addr}"),
                "maxSlots": 3,
                "weight": 0.75,
                "authToken": "worker-secret-tok",
                "linkClass": "ethernetDirect"
            }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(cfg_resp.status(), reqwest::StatusCode::OK);

    // Fire 6 concurrent requests and prove BOTH backends saturate simultaneously.
    let mut handles = Vec::new();
    for i in 0..6usize {
        let c = client.clone();
        let url = format!("http://{router_addr}/v1/chat/completions");
        handles.push(tokio::spawn(async move {
            let resp = c
                .post(&url)
                .header("x-aide-no-cache", "1")
                .json(&json!({
                    "model": "qwen4",
                    "messages": [{ "role": "user", "content": format!("concurrent prompt {i}") }],
                    "stream": false
                }))
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), reqwest::StatusCode::OK);
            let node = resp
                .headers()
                .get("x-oflo-backend-node")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_string();
            let body: Value = resp.json().await.unwrap();
            (node, body)
        }));
    }

    // Mid-burst snapshot of GET /internal/cluster/pool-stats must show activeSlots > 0 on both.
    tokio::time::sleep(Duration::from_millis(45)).await;
    let mid_stats: Value = client
        .get(format!("http://{router_addr}/internal/cluster/pool-stats"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(mid_stats["clusterEpoch"], 14);
    assert_eq!(mid_stats["poolMode"], "parallel_slots");
    assert_eq!(mid_stats["rpcReconfiguring"], false);
    let mid_backends = mid_stats["backends"].as_array().unwrap();
    assert_eq!(mid_backends.len(), 2);
    assert!(
        mid_backends.iter().all(|b| b["activeSlots"].as_u64().unwrap_or(0) >= 1),
        "both backends must be actively serving concurrent slots mid-burst: {mid_stats}"
    );

    let mut served_nodes = Vec::new();
    for h in handles {
        let (node, _body) = h.await.unwrap();
        served_nodes.push(node);
    }

    assert!(
        primary_total.load(Ordering::SeqCst) >= 2 && worker_total.load(Ordering::SeqCst) >= 2,
        "6 concurrent requests must split across both backends (primary={}, worker={})",
        primary_total.load(Ordering::SeqCst),
        worker_total.load(Ordering::SeqCst)
    );
    assert!(
        primary_peak.load(Ordering::SeqCst) >= 2 && worker_peak.load(Ordering::SeqCst) >= 2,
        "both backends must serve concurrent load simultaneously (primary_peak={}, worker_peak={})",
        primary_peak.load(Ordering::SeqCst),
        worker_peak.load(Ordering::SeqCst)
    );
    assert!(
        worker_auth_seen
            .lock()
            .unwrap()
            .iter()
            .all(|a| a.as_deref() == Some("Bearer worker-secret-tok")),
        "worker requests must attach Authorization: Bearer <authToken>"
    );
    assert!(
        primary_auth_seen.lock().unwrap().iter().all(|a| a.is_none()),
        "primary with null authToken must not receive Authorization header"
    );

    // Verify sticky X-Aide-Prefix-Hash affinity across sequential requests -> exact (backend, id_slot).
    recorded_slots.lock().unwrap().clear();
    for n in 0..2 {
        let r = client
            .post(format!("http://{router_addr}/v1/chat/completions"))
            .header("x-aide-no-cache", "1")
            .header("x-aide-prefix-hash", "sticky-prefix-42")
            .json(&json!({
                "model": "qwen4",
                "messages": [{ "role": "user", "content": format!("sticky turn {n}") }],
                "stream": false
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), reqwest::StatusCode::OK);
    }
    let sticky_log = recorded_slots.lock().unwrap().clone();
    assert_eq!(sticky_log.len(), 2);
    assert_eq!(
        sticky_log[0], sticky_log[1],
        "sequential requests with identical X-Aide-Prefix-Hash must hit the same (backend, id_slot)"
    );

    // Post-burst stats must report 0 activeSlots and positive rollingTokPerSec on both backends.
    let post_stats: Value = client
        .get(format!("http://{router_addr}/internal/cluster/pool-stats"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    for b in post_stats["backends"].as_array().unwrap() {
        assert_eq!(b["activeSlots"], 0);
        assert_eq!(b["healthy"], true);
        assert_eq!(b["circuitOpen"], false);
        assert!(
            b["rollingTokPerSec"].as_f64().unwrap_or(0.0) > 0.0,
            "rollingTokPerSec must update after requests: {b}"
        );
    }

    router_srv.abort();
    p_srv.abort();
    w_srv.abort();
    let _ = fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn multi_node_pool_mid_burst_remote_kill_has_zero_dropped_requests() {
    use std::sync::atomic::AtomicUsize;

    let primary_hits = Arc::new(AtomicUsize::new(0));
    let p_hits = Arc::clone(&primary_hits);
    let primary_app = Router::new()
        .route(
            "/v1/chat/completions",
            post(move |axum::Json(payload): axum::Json<Value>| {
                let p_hits = Arc::clone(&p_hits);
                async move {
                    p_hits.fetch_add(1, Ordering::SeqCst);
                    let is_stream = payload.get("stream").and_then(Value::as_bool).unwrap_or(false);
                    if is_stream {
                        let sse = concat!(
                            "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"primary-stream\"}}]}\n\n",
                            "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"timings\":{\"predicted_per_second\":110.0}}\n\n",
                            "data: [DONE]\n\n"
                        );
                        return Response::builder()
                            .status(StatusCode::OK)
                            .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                            .body(Body::from(sse))
                            .unwrap();
                    }
                    json_response(
                        StatusCode::OK,
                        json!({
                            "id": "chatcmpl-primary-ok",
                            "choices": [{
                                "index": 0,
                                "finish_reason": "stop",
                                "message": { "role": "assistant", "content": "primary-ok" }
                            }],
                            "timings": { "predicted_per_second": 110.0, "predicted_n": 4 },
                            "usage": { "prompt_tokens": 4, "completion_tokens": 4 }
                        }),
                    )
                }
            }),
        )
        .route(
            "/v1/completions",
            post(|| async {
                json_response(
                    StatusCode::OK,
                    json!({
                        "id": "cmpl-primary-ok",
                        "choices": [{ "index": 0, "text": "primary-cmpl", "finish_reason": "stop" }],
                        "usage": { "prompt_tokens": 3, "completion_tokens": 3 }
                    }),
                )
            }),
        );

    let p_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let p_addr = p_listener.local_addr().unwrap();
    let p_srv = tokio::spawn(async move {
        let _ = axum::serve(p_listener, primary_app).await;
    });

    // Remote worker 1: returns 503 on first call, then gets killed mid-burst -> all must retry to primary.
    let worker_calls = Arc::new(AtomicUsize::new(0));
    let wc = Arc::clone(&worker_calls);
    let worker_app = Router::new()
        .route(
            "/v1/chat/completions",
            post(move || {
                let wc = Arc::clone(&wc);
                async move {
                    wc.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(30)).await;
                    json_response(StatusCode::SERVICE_UNAVAILABLE, json!({ "error": "worker_dying" }))
                }
            }),
        )
        .route(
            "/v1/completions",
            post(|| async {
                json_response(StatusCode::BAD_GATEWAY, json!({ "error": "worker_502" }))
            }),
        );
    let w_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let w_addr = w_listener.local_addr().unwrap();
    let w_srv = tokio::spawn(async move {
        let _ = axum::serve(w_listener, worker_app).await;
    });

    let tmp = env::temp_dir().join(format!("jstack-router-pool-failover-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let state = test_state(EngineConfig::default(), p_addr.port(), tmp.clone());

    let router_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let router_addr = router_listener.local_addr().unwrap();
    let router_app = build_router_app(Arc::clone(&state));
    let router_srv = tokio::spawn(async move {
        let _ = axum::serve(
            router_listener,
            router_app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await;
    });

    let client = reqwest::Client::new();
    let upd = client
        .post(format!("http://{router_addr}/internal/cluster/backends"))
        .json(&json!({
            "clusterEpoch": 15,
            "poolMode": "parallel_slots",
            "rpcReconfiguring": false,
            "primary": {
                "nodeId": "server-1",
                "baseUrl": format!("http://{p_addr}"),
                "maxSlots": 4,
                "weight": 1.0,
                "authToken": null,
                "linkClass": "loopback"
            },
            "workers": [{
                "nodeId": "host-1",
                "baseUrl": format!("http://{w_addr}"),
                "maxSlots": 4,
                "weight": 2.0,
                "authToken": "tok-1",
                "linkClass": "ethernetDirect"
            }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(upd.status(), reqwest::StatusCode::OK);

    // Fire 8 concurrent requests across OpenAI chat (sync + SSE), OpenAI completions, and Ollama chat/generate
    // while hard-killing the remote worker mid-burst.
    let mut handles = Vec::new();
    for i in 0..8usize {
        let c = client.clone();
        let base = format!("http://{router_addr}");
        handles.push(tokio::spawn(async move {
            if i == 2 {
                tokio::time::sleep(Duration::from_millis(15)).await;
            }
            let resp = match i % 4 {
                0 => {
                    c.post(format!("{base}/v1/chat/completions"))
                        .header("x-aide-no-cache", "1")
                        .json(&json!({
                            "model": "qwen4",
                            "messages": [{ "role": "user", "content": format!("burst chat {i}") }],
                            "stream": false
                        }))
                        .send()
                        .await
                        .unwrap()
                }
                1 => {
                    c.post(format!("{base}/v1/chat/completions"))
                        .header("x-aide-no-cache", "1")
                        .json(&json!({
                            "model": "qwen4",
                            "messages": [{ "role": "user", "content": format!("burst sse {i}") }],
                            "stream": true
                        }))
                        .send()
                        .await
                        .unwrap()
                }
                2 => {
                    c.post(format!("{base}/v1/completions"))
                        .header("x-aide-no-cache", "1")
                        .json(&json!({
                            "model": "qwen4",
                            "prompt": format!("burst cmpl {i}"),
                            "stream": false
                        }))
                        .send()
                        .await
                        .unwrap()
                }
                _ => {
                    c.post(format!("{base}/api/chat"))
                        .header("x-aide-no-cache", "1")
                        .json(&json!({
                            "model": "qwen4",
                            "messages": [{ "role": "user", "content": format!("burst ollama {i}") }],
                            "stream": false
                        }))
                        .send()
                        .await
                        .unwrap()
                }
            };
            let status = resp.status();
            let text = resp.text().await.unwrap();
            (i, status, text)
        }));
    }

    // Kill remote worker mid-burst!
    tokio::time::sleep(Duration::from_millis(10)).await;
    w_srv.abort();

    for h in handles {
        let (i, status, text) = h.await.unwrap();
        assert_eq!(
            status,
            reqwest::StatusCode::OK,
            "request {i} failed during mid-burst worker kill (must be 0 dropped requests): {text}"
        );
        assert!(!text.is_empty(), "request {i} returned empty body");
    }

    // Worker must now be degraded / circuitOpen in GET /internal/cluster/pool-stats.
    let stats: Value = client
        .get(format!("http://{router_addr}/internal/cluster/pool-stats"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let worker_stat = stats["backends"]
        .as_array()
        .unwrap()
        .iter()
        .find(|b| b["nodeId"] == "host-1")
        .unwrap();
    assert_eq!(worker_stat["healthy"], false, "dead worker must be marked unhealthy");
    assert_eq!(worker_stat["circuitOpen"], true, "dead worker circuit must be open");
    assert!(
        worker_stat["errorCount"].as_u64().unwrap_or(0) >= 1,
        "dead worker must record errorCount >= 1"
    );

    // Part B: Post-first-token hard disconnect emits clean structured SSE error + [DONE]
    // and immediately degrades worker so the very next request routes cleanly to primary.
    let drop_worker_app = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            let (tx, mut rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(4);
            tokio::spawn(async move {
                let _ = tx
                    .send(Ok(Bytes::from(
                        "data: {\"id\":\"s1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"first-tok\"}}]}\n\n",
                    )))
                    .await;
                tokio::time::sleep(Duration::from_millis(60)).await;
                let _ = tx
                    .send(Err(std::io::Error::other("simulated ethernet unplug")))
                    .await;
            });
            let s = futures_util::stream::poll_fn(move |cx| rx.poll_recv(cx));
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                .body(Body::from_stream(s))
                .unwrap()
        }),
    );
    let dw_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let dw_addr = dw_listener.local_addr().unwrap();
    let dw_srv = tokio::spawn(async move {
        let _ = axum::serve(dw_listener, drop_worker_app).await;
    });

    // New epoch with high-weight worker so the streaming request lands on it first.
    let upd2 = client
        .post(format!("http://{router_addr}/internal/cluster/backends"))
        .json(&json!({
            "clusterEpoch": 16,
            "poolMode": "parallel_slots",
            "rpcReconfiguring": false,
            "primary": {
                "nodeId": "server-1",
                "baseUrl": format!("http://{p_addr}"),
                "maxSlots": 4,
                "weight": 1.0,
                "authToken": null,
                "linkClass": "loopback"
            },
            "workers": [{
                "nodeId": "host-drop",
                "baseUrl": format!("http://{dw_addr}"),
                "maxSlots": 4,
                "weight": 5.0,
                "authToken": "tok-drop",
                "linkClass": "ethernetDirect"
            }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(upd2.status(), reqwest::StatusCode::OK);

    let sse_resp = client
        .post(format!("http://{router_addr}/v1/chat/completions"))
        .header("x-aide-no-cache", "1")
        .json(&json!({
            "model": "qwen4",
            "messages": [{ "role": "user", "content": "trigger post-first-token drop" }],
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), reqwest::StatusCode::OK);
    let sse_body = sse_resp.text().await.unwrap();
    assert!(
        sse_body.contains("first-tok"),
        "must deliver first token before disconnect: {sse_body}"
    );
    assert!(
        sse_body.contains("backend_disconnected"),
        "must emit clean structured SSE error chunk on post-first-token disconnect: {sse_body}"
    );
    assert!(
        sse_body.contains("data: [DONE]"),
        "must terminate SSE stream cleanly with data: [DONE]: {sse_body}"
    );

    let stats_after_drop: Value = client
        .get(format!("http://{router_addr}/internal/cluster/pool-stats"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let drop_stat = stats_after_drop["backends"]
        .as_array()
        .unwrap()
        .iter()
        .find(|b| b["nodeId"] == "host-drop")
        .unwrap();
    assert_eq!(drop_stat["healthy"], false);
    assert_eq!(drop_stat["circuitOpen"], true);

    // Very next request must route straight to primary and succeed 200 OK.
    let next_resp = client
        .post(format!("http://{router_addr}/v1/chat/completions"))
        .header("x-aide-no-cache", "1")
        .json(&json!({
            "model": "qwen4",
            "messages": [{ "role": "user", "content": "after drop route to primary" }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(next_resp.status(), reqwest::StatusCode::OK);
    assert_eq!(
        next_resp
            .headers()
            .get("x-oflo-backend-node")
            .and_then(|v| v.to_str().ok()),
        Some("server-1")
    );

    assert!(primary_hits.load(Ordering::SeqCst) >= 6);
    router_srv.abort();
    p_srv.abort();
    dw_srv.abort();
    let _ = fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn multi_node_pool_rpc_reconfiguring_hold_queue_releases_on_clear() {
    use std::sync::atomic::AtomicUsize;

    let primary_hits = Arc::new(AtomicUsize::new(0));
    let p_hits = Arc::clone(&primary_hits);
    let primary_app = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let p_hits = Arc::clone(&p_hits);
            async move {
                p_hits.fetch_add(1, Ordering::SeqCst);
                json_response(
                    StatusCode::OK,
                    json!({
                        "id": "chatcmpl-after-reconfig",
                        "choices": [{
                            "index": 0,
                            "finish_reason": "stop",
                            "message": { "role": "assistant", "content": "resumed-ok" }
                        }],
                        "usage": { "prompt_tokens": 5, "completion_tokens": 4 }
                    }),
                )
            }
        }),
    );

    let p_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let p_addr = p_listener.local_addr().unwrap();
    let p_srv = tokio::spawn(async move {
        let _ = axum::serve(p_listener, primary_app).await;
    });

    let tmp = env::temp_dir().join(format!("jstack-router-pool-hold-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let state = test_state(EngineConfig::default(), p_addr.port(), tmp.clone());

    let router_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let router_addr = router_listener.local_addr().unwrap();
    let router_app = build_router_app(Arc::clone(&state));
    let router_srv = tokio::spawn(async move {
        let _ = axum::serve(
            router_listener,
            router_app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await;
    });

    let client = reqwest::Client::new();
    // Enter rpcReconfiguring = true.
    let enter_resp = client
        .post(format!("http://{router_addr}/internal/cluster/backends"))
        .json(&json!({
            "clusterEpoch": 20,
            "poolMode": "wired_rpc",
            "rpcReconfiguring": true,
            "primary": {
                "nodeId": "server-1",
                "baseUrl": format!("http://{p_addr}"),
                "maxSlots": 4,
                "weight": 1.0,
                "authToken": null,
                "linkClass": "loopback"
            },
            "workers": []
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(enter_resp.status(), reqwest::StatusCode::OK);

    let t0 = Instant::now();
    // Fire 4 concurrent requests across /v1/chat/completions and /api/chat while rpcReconfiguring=true.
    let mut handles = Vec::new();
    for i in 0..4usize {
        let c = client.clone();
        let base = format!("http://{router_addr}");
        handles.push(tokio::spawn(async move {
            let resp = if i % 2 == 0 {
                c.post(format!("{base}/v1/chat/completions"))
                    .header("x-aide-no-cache", "1")
                    .json(&json!({
                        "model": "qwen4",
                        "messages": [{ "role": "user", "content": format!("held openai {i}") }],
                        "stream": false
                    }))
                    .send()
                    .await
                    .unwrap()
            } else {
                c.post(format!("{base}/api/chat"))
                    .header("x-aide-no-cache", "1")
                    .json(&json!({
                        "model": "qwen4",
                        "messages": [{ "role": "user", "content": format!("held ollama {i}") }],
                        "stream": false
                    }))
                    .send()
                    .await
                    .unwrap()
            };
            (resp.status(), resp.text().await.unwrap())
        }));
    }

    // Hold for 2 seconds; confirm none reached primary prematurely.
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(
        primary_hits.load(Ordering::SeqCst),
        0,
        "incoming requests must be held while rpcReconfiguring == true"
    );

    // Flip rpcReconfiguring = false -> must release all waiting requests immediately.
    let clear_resp = client
        .post(format!("http://{router_addr}/internal/cluster/backends"))
        .json(&json!({
            "clusterEpoch": 20,
            "poolMode": "wired_rpc",
            "rpcReconfiguring": false,
            "primary": {
                "nodeId": "server-1",
                "baseUrl": format!("http://{p_addr}"),
                "maxSlots": 4,
                "weight": 1.0,
                "authToken": null,
                "linkClass": "loopback"
            },
            "workers": []
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(clear_resp.status(), reqwest::StatusCode::OK);

    for h in handles {
        let (status, body) = h.await.unwrap();
        assert_eq!(status, reqwest::StatusCode::OK, "held request failed: {body}");
        assert!(body.contains("resumed-ok"));
    }

    let elapsed = t0.elapsed();
    assert!(
        elapsed >= Duration::from_millis(1900),
        "requests must have been held for ~2s, elapsed={elapsed:?}"
    );
    assert!(
        elapsed < Duration::from_secs(6),
        "requests must release immediately on clear, elapsed={elapsed:?}"
    );
    assert_eq!(primary_hits.load(Ordering::SeqCst), 4);

    router_srv.abort();
    p_srv.abort();
    let _ = fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn internal_cluster_backends_and_pool_stats_reject_non_loopback_with_403() {
    let tmp = env::temp_dir().join(format!("jstack-router-pool-loopback-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let state = test_state(EngineConfig::default(), 11436, tmp.clone());

    let valid_payload = json!({
        "clusterEpoch": 14,
        "poolMode": "parallel_slots",
        "rpcReconfiguring": false,
        "primary": {
            "nodeId": "server-1",
            "baseUrl": "http://127.0.0.1:11436",
            "maxSlots": 4,
            "weight": 1.0,
            "authToken": null,
            "linkClass": "loopback"
        },
        "workers": [{
            "nodeId": "host-1",
            "baseUrl": "http://192.168.137.2:11442",
            "maxSlots": 3,
            "weight": 0.75,
            "authToken": "tok",
            "linkClass": "ethernetDirect"
        }]
    });

    // Non-loopback POST /internal/cluster/backends -> 403 Forbidden
    let mut non_lb_post = Request::builder()
        .method(Method::POST)
        .uri("/internal/cluster/backends")
        .body(Body::from(valid_payload.to_string()))
        .unwrap();
    non_lb_post
        .extensions_mut()
        .insert(ConnectInfo("192.168.137.2:54321".parse::<SocketAddr>().unwrap()));
    let post_403 = handle_internal_cluster_backends(State(Arc::clone(&state)), non_lb_post).await;
    assert_eq!(post_403.status(), StatusCode::FORBIDDEN);

    // Non-loopback GET /internal/cluster/pool-stats -> 403 Forbidden
    let mut non_lb_get = Request::builder()
        .method(Method::GET)
        .uri("/internal/cluster/pool-stats")
        .body(Body::empty())
        .unwrap();
    non_lb_get
        .extensions_mut()
        .insert(ConnectInfo("10.0.0.5:43210".parse::<SocketAddr>().unwrap()));
    let get_403 = handle_internal_cluster_pool_stats(State(Arc::clone(&state)), non_lb_get).await;
    assert_eq!(get_403.status(), StatusCode::FORBIDDEN);

    // Loopback POST + GET -> 200 OK with exact canonical JSON contract
    let mut lb_post = Request::builder()
        .method(Method::POST)
        .uri("/internal/cluster/backends")
        .body(Body::from(valid_payload.to_string()))
        .unwrap();
    lb_post
        .extensions_mut()
        .insert(ConnectInfo("127.0.0.1:50001".parse::<SocketAddr>().unwrap()));
    let post_ok = handle_internal_cluster_backends(State(Arc::clone(&state)), lb_post).await;
    assert_eq!(post_ok.status(), StatusCode::OK);

    let mut lb_get = Request::builder()
        .method(Method::GET)
        .uri("/internal/cluster/pool-stats")
        .body(Body::empty())
        .unwrap();
    lb_get
        .extensions_mut()
        .insert(ConnectInfo("127.0.0.1:50002".parse::<SocketAddr>().unwrap()));
    let get_ok = handle_internal_cluster_pool_stats(State(Arc::clone(&state)), lb_get).await;
    assert_eq!(get_ok.status(), StatusCode::OK);

    let stats_json: Value = serde_json::from_slice(
        &axum::body::to_bytes(get_ok.into_body(), 64 * 1024).await.unwrap(),
    )
    .unwrap();
    assert_eq!(stats_json["clusterEpoch"], 14);
    assert_eq!(stats_json["poolMode"], "parallel_slots");
    assert_eq!(stats_json["rpcReconfiguring"], false);
    let backends = stats_json["backends"].as_array().unwrap();
    assert_eq!(backends.len(), 2);
    assert_eq!(backends[0]["nodeId"], "server-1");
    assert_eq!(backends[0]["baseUrl"], "http://127.0.0.1:11436");
    assert_eq!(backends[0]["isPrimary"], true);
    assert_eq!(backends[0]["maxSlots"], 4);
    assert_eq!(backends[0]["activeSlots"], 0);
    assert_eq!(backends[0]["queuedRequests"], 0);
    assert_eq!(backends[0]["weight"], 1.0);
    assert_eq!(backends[0]["poolMode"], "parallel_slots");
    assert!(backends[0]["rollingTokPerSec"].is_number());
    assert_eq!(backends[0]["errorCount"], 0);
    assert_eq!(backends[0]["healthy"], true);
    assert_eq!(backends[0]["circuitOpen"], false);
    assert_eq!(backends[0]["linkClass"], "loopback");

    assert_eq!(backends[1]["nodeId"], "host-1");
    assert_eq!(backends[1]["baseUrl"], "http://192.168.137.2:11442");
    assert_eq!(backends[1]["isPrimary"], false);
    assert_eq!(backends[1]["maxSlots"], 3);
    assert_eq!(backends[1]["weight"], 0.75);
    assert_eq!(backends[1]["poolMode"], "parallel_slots");
    assert_eq!(backends[1]["healthy"], true);
    assert_eq!(backends[1]["linkClass"], "ethernetDirect");

    // Dual-stack Windows IPv4-mapped IPv6 loopback (::ffff:127.0.0.1) is allowed,
    // while IPv4-mapped non-loopback (::ffff:192.168.137.2) is rejected with 403.
    let mut mapped_lb_get = Request::builder()
        .method(Method::GET)
        .uri("/internal/cluster/pool-stats")
        .body(Body::empty())
        .unwrap();
    mapped_lb_get
        .extensions_mut()
        .insert(ConnectInfo("[::ffff:127.0.0.1]:50003".parse::<SocketAddr>().unwrap()));
    let mapped_ok = handle_internal_cluster_pool_stats(State(Arc::clone(&state)), mapped_lb_get).await;
    assert_eq!(mapped_ok.status(), StatusCode::OK);

    let mut mapped_lan_get = Request::builder()
        .method(Method::GET)
        .uri("/internal/cluster/pool-stats")
        .body(Body::empty())
        .unwrap();
    mapped_lan_get
        .extensions_mut()
        .insert(ConnectInfo("[::ffff:192.168.137.2]:50004".parse::<SocketAddr>().unwrap()));
    let mapped_403 = handle_internal_cluster_pool_stats(State(Arc::clone(&state)), mapped_lan_get).await;
    assert_eq!(mapped_403.status(), StatusCode::FORBIDDEN);

    let _ = fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn router_unavailable_errors_include_structured_oflo_err_code_hint_and_watchdog() {
    let tmp = std::env::temp_dir().join(format!(
        "jstack-router-diag-{}",
        std::process::id()
    ));
    let _ = fs::create_dir_all(&tmp);
    // Use an unbound ephemeral port so upstream engine is guaranteed offline.
    let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let dead_port = probe.local_addr().unwrap().port();
    drop(probe);

    let state = test_state(EngineConfig::default(), dead_port, tmp.clone());

    let health_resp = handle_router_health(State(Arc::clone(&state))).await;
    assert_eq!(health_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    let health_bytes = axum::body::to_bytes(health_resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let health_json: Value = serde_json::from_slice(&health_bytes).unwrap();
    assert_eq!(health_json["ok"], false);
    assert_eq!(health_json["errorCode"], "OFLO_ERR_ENGINE_UNAVAILABLE");
    assert!(health_json["hint"].as_str().unwrap_or("").len() > 10);
    assert_eq!(health_json["watchdog"]["service"], "jstack-router/engine");
    assert_eq!(health_json["watchdog"]["circuitOpen"], false);

    let openai_503 = engine_unavailable_openai_with_code("engine_restarting", "connection refused");
    assert_eq!(openai_503.status(), StatusCode::SERVICE_UNAVAILABLE);
    let openai_bytes = axum::body::to_bytes(openai_503.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let openai_json: Value = serde_json::from_slice(&openai_bytes).unwrap();
    assert_eq!(openai_json["errorCode"], "OFLO_ERR_ENGINE_UNAVAILABLE");
    assert_eq!(openai_json["error"]["errorCode"], "OFLO_ERR_ENGINE_UNAVAILABLE");
    assert!(openai_json["hint"].as_str().unwrap_or("").len() > 10);

    let ollama_503 = engine_unavailable_ollama_with_code("engine_restarting", "connection refused");
    assert_eq!(ollama_503.status(), StatusCode::SERVICE_UNAVAILABLE);
    let ollama_bytes = axum::body::to_bytes(ollama_503.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let ollama_json: Value = serde_json::from_slice(&ollama_bytes).unwrap();
    assert_eq!(ollama_json["errorCode"], "OFLO_ERR_ENGINE_UNAVAILABLE");
    assert!(ollama_json["hint"].as_str().unwrap_or("").len() > 10);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn router_bind_host_promotes_loopback_to_0_0_0_0_in_host_and_cluster_server_modes() {
    let host_cfg = oflo_core::OfloConfig {
        role: OfloRole::Host,
        ..oflo_core::OfloConfig::default()
    };
    assert_eq!(resolve_router_bind_host(&host_cfg, None, "127.0.0.1"), "0.0.0.0");
    assert_eq!(
        resolve_router_bind_host(&host_cfg, Some("localhost"), "127.0.0.1"),
        "0.0.0.0"
    );

    let mut cluster_server_cfg = oflo_core::OfloConfig {
        role: OfloRole::Cluster,
        ..oflo_core::OfloConfig::default()
    };
    cluster_server_cfg.cluster.enabled = true;
    cluster_server_cfg
        .cluster
        .set_node_mode(oflo_core::ClusterMachineRole::Server);
    assert_eq!(
        resolve_router_bind_host(&cluster_server_cfg, None, "127.0.0.1"),
        "0.0.0.0"
    );

    let standalone_cfg = oflo_core::OfloConfig {
        role: OfloRole::Standalone,
        ..oflo_core::OfloConfig::default()
    };
    assert_eq!(
        resolve_router_bind_host(&standalone_cfg, None, "127.0.0.1"),
        "127.0.0.1"
    );
}

#[tokio::test]
async fn router_routes_all_inference_and_catalog_endpoints_for_ollama_and_multishard_gguf_in_clustered_mode() {
    use axum::routing::{get, post};

    // Mock upstream engine serving OpenAI chat, models, and health (using `{"ok": true}` format).
    let mock_upstream = Router::new()
        .route("/health", get(|| async { axum::Json(json!({ "ok": true })) }))
        .route(
            "/v1/models",
            get(|| async {
                axum::Json(json!({
                    "object": "list",
                    "data": [{ "id": "qwen4-35b-a3b:iq4xs", "object": "model" }]
                }))
            }),
        )
        .route(
            "/v1/chat/completions",
            post(|axum::Json(req): axum::Json<Value>| async move {
                let model = req
                    .get("model")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_string();
                axum::Json(json!({
                    "id": "chatcmpl-cluster-test",
                    "object": "chat.completion",
                    "created": 1700000000u64,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "message": { "role": "assistant", "content": format!("ok:{model}") },
                        "finish_reason": "stop"
                    }],
                    "usage": { "prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6 }
                }))
            }),
        );

    let up_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_port = up_listener.local_addr().unwrap().port();
    let up_task = tokio::spawn(async move {
        let _ = axum::serve(up_listener, mock_upstream).await;
    });

    let tmp = std::env::temp_dir().join(format!(
        "jstack-router-clustered-gguf-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let state = test_state(
        EngineConfig {
            model_tag: "qwen4-35b-a3b:iq4xs".into(),
            ..EngineConfig::default()
        },
        up_port,
        tmp.clone(),
    );

    // Put the multi-node pool into clustered WiredRpc mode so /router/health reports clusterActive=true.
    let reconf_payload = crate::multi_node_pool::ClusterBackendsUpdate {
        cluster_epoch: 1,
        pool_mode: crate::multi_node_pool::PoolMode::WiredRpc,
        rpc_reconfiguring: false,
        rpc_reconfig_hold_timeout_ms: None,
        primary: crate::multi_node_pool::BackendSpec {
            node_id: "primary".into(),
            base_url: format!("http://127.0.0.1:{up_port}"),
            max_slots: 4,
            weight: 1.0,
            auth_token: None,
            link_class: "wired_ethernet".into(),
        },
        workers: Vec::new(),
    };
    state
        .multi_node_pool
        .update_backends(reconf_payload)
        .expect("pool update to WiredRpc");

    // 1. Ollama tag mode: /router/health, /v1/models, /api/tags, /v1/chat/completions, /api/chat, /api/generate
    let mut oflo_cfg = oflo_core::OfloConfig {
        role: OfloRole::Cluster,
        ..oflo_core::OfloConfig::default()
    };
    oflo_cfg.cluster.enabled = true;
    oflo_cfg
        .cluster
        .set_node_mode(oflo_core::ClusterMachineRole::Server);
    oflo_cfg.active_model.tag = "qwen4-35b-a3b:iq4xs".into();
    oflo_cfg.active_model.digest = "sha256:aaaa1111".into();
    oflo_cfg.active_model.family = "qwen4exp".into();
    oflo_cfg.active_model.quant = "IQ4_XS".into();
    oflo_cfg.active_model.size_bytes = 19_000_000_000;
    state.oflo_store.save(oflo_cfg.clone(), false).unwrap();

    let h1 = handle_router_health(State(Arc::clone(&state))).await;
    assert_eq!(h1.status(), StatusCode::OK);
    let h1_json: Value =
        serde_json::from_slice(&axum::body::to_bytes(h1.into_body(), 1024 * 1024).await.unwrap())
            .unwrap();
    assert_eq!(h1_json["ok"], true);
    assert_eq!(h1_json["clusterActive"], true);
    assert_eq!(h1_json["model"], "qwen4-35b-a3b:iq4xs");

    let chat1 = handle_openai_chat(
        State(Arc::clone(&state)),
        HeaderMap::new(),
        Bytes::from(
            json!({
                "model": "qwen4-35b-a3b:iq4xs",
                "messages": [{ "role": "user", "content": "ping" }],
                "stream": false
            })
            .to_string(),
        ),
    )
    .await;
    assert_eq!(chat1.status(), StatusCode::OK);
    let chat1_json: Value = serde_json::from_slice(
        &axum::body::to_bytes(chat1.into_body(), 1024 * 1024)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        chat1_json["choices"][0]["message"]["content"],
        "ok:qwen4-35b-a3b:iq4xs"
    );

    // 2. Switch active model to multi-shard gguf/... model -> verify /v1/models, /api/tags,
    //    /router/health, /v1/chat/completions (auto model fallback), /api/chat, and /api/generate
    //    all reflect the gguf/... tag, combined size, digest, and fresh uncached routing!
    oflo_cfg.active_model.tag = "gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S".into();
    oflo_cfg.active_model.digest = "sha256:bbbb2222".into();
    oflo_cfg.active_model.family = "deepseek41".into();
    oflo_cfg.active_model.quant = "IQ1_S".into();
    oflo_cfg.active_model.size_bytes = 52_000_000_000;
    state.oflo_store.save(oflo_cfg, false).unwrap();

    let models_resp = handle_openai_models(State(Arc::clone(&state)), HeaderMap::new()).await;
    assert_eq!(models_resp.status(), StatusCode::OK);
    let models_json: Value = serde_json::from_slice(
        &axum::body::to_bytes(models_resp.into_body(), 1024 * 1024)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        models_json["data"][0]["id"],
        "gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S"
    );

    let tags_resp = handle_api_tags(State(Arc::clone(&state)), HeaderMap::new()).await;
    assert_eq!(tags_resp.status(), StatusCode::OK);
    let tags_json: Value = serde_json::from_slice(
        &axum::body::to_bytes(tags_resp.into_body(), 1024 * 1024)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        tags_json["models"][0]["name"],
        "gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S"
    );
    assert_eq!(tags_json["models"][0]["size"], 52_000_000_000u64);
    assert_eq!(tags_json["models"][0]["digest"], "bbbb2222");

    // /v1/chat/completions with empty model falls back to live gguf/... active model
    let chat2 = handle_openai_chat(
        State(Arc::clone(&state)),
        HeaderMap::new(),
        Bytes::from(
            json!({
                "model": "",
                "messages": [{ "role": "user", "content": "ping" }],
                "stream": false
            })
            .to_string(),
        ),
    )
    .await;
    assert_eq!(chat2.status(), StatusCode::OK);
    let chat2_json: Value = serde_json::from_slice(
        &axum::body::to_bytes(chat2.into_body(), 1024 * 1024)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        chat2_json["choices"][0]["message"]["content"],
        "ok:gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S"
    );

    // /api/chat non-streaming with gguf/... model
    let o_chat = handle_ollama_chat(
        State(Arc::clone(&state)),
        HeaderMap::new(),
        Bytes::from(
            json!({
                "model": "gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S",
                "messages": [{ "role": "user", "content": "hello cluster" }],
                "stream": false
            })
            .to_string(),
        ),
    )
    .await;
    assert_eq!(o_chat.status(), StatusCode::OK);
    let o_chat_json: Value = serde_json::from_slice(
        &axum::body::to_bytes(o_chat.into_body(), 1024 * 1024)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        o_chat_json["message"]["content"],
        "ok:gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S"
    );

    // /api/generate non-streaming with auto model fallback
    let o_gen = handle_ollama_generate(
        State(Arc::clone(&state)),
        HeaderMap::new(),
        Bytes::from(
            json!({
                "model": "auto",
                "prompt": "hello generate",
                "stream": false
            })
            .to_string(),
        ),
    )
    .await;
    assert_eq!(o_gen.status(), StatusCode::OK);
    let o_gen_json: Value = serde_json::from_slice(
        &axum::body::to_bytes(o_gen.into_body(), 1024 * 1024)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        o_gen_json["response"],
        "ok:gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S"
    );

    up_task.abort();
    let _ = fs::remove_dir_all(&tmp);
}
