use jstack_graph_engine::{
    jstack_engine_abi_version, jstack_engine_version, jstack_free_string, jstack_graph_close,
    jstack_graph_open, jstack_graph_sync_and_project, jstack_telemetry_close,
    jstack_telemetry_open, jstack_telemetry_poll,
};
use serde_json::Value;
use std::ffi::{CStr, CString};
use std::fs;
use std::path::PathBuf;

unsafe fn take_c_string(ptr: *mut std::ffi::c_char) -> String {
    assert!(!ptr.is_null(), "expected non-null C string");
    let s = CStr::from_ptr(ptr).to_string_lossy().into_owned();
    jstack_free_string(ptr);
    s
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("jstack-rust-test-{tag}-{nanos}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn ffi_version_and_null_safety() {
    assert_eq!(jstack_engine_abi_version(), 1);
    unsafe {
        let ver_json = take_c_string(jstack_engine_version());
        let v: Value = serde_json::from_str(&ver_json).unwrap();
        assert_eq!(v["ok"], true);
        assert_eq!(v["abi"], 1);

        assert!(jstack_graph_open(std::ptr::null()).is_null());
        assert!(jstack_telemetry_open(std::ptr::null()).is_null());

        let bad_graph = take_c_string(jstack_graph_sync_and_project(
            std::ptr::null_mut(),
            std::ptr::null(),
        ));
        let bv: Value = serde_json::from_str(&bad_graph).unwrap();
        assert_eq!(bv["ok"], false);
        assert_eq!(bv["code"], "null_handle");

        let bad_tel = take_c_string(jstack_telemetry_poll(
            std::ptr::null_mut(),
            std::ptr::null(),
        ));
        let tv: Value = serde_json::from_str(&bad_tel).unwrap();
        assert_eq!(tv["ok"], false);

        // Must not crash on null close/free
        jstack_free_string(std::ptr::null_mut());
        jstack_graph_close(std::ptr::null_mut());
        jstack_telemetry_close(std::ptr::null_mut());
    }
}

#[test]
fn graph_projection_determinism_touched_and_expand() {
    let dir = temp_test_dir("graph");
    let out_dir = dir.join("graphify-out");
    fs::create_dir_all(&out_dir).unwrap();

    fs::write(
        out_dir.join("graph.json"),
        r#"{
          "nodes": [
            {"id":"n1","label":"App","community":1,"community_name":"CoreShell","source_file":"monitor/App.xaml.cs","source_location":"L10","_callable":true},
            {"id":"n2","label":"MainWindow","community":1,"community_name":"CoreShell","source_file":"monitor/MainWindow.xaml.cs","source_location":"L20","_callable":true},
            {"id":"n3","label":"StatsPoller","community":2,"community_name":"Polling","source_file":"monitor/Services/StatsPoller.cs","source_location":"L5","_callable":true},
            {"id":"n4","label":"LanStatsServer","community":2,"community_name":"Polling","source_file":"monitor/Services/LanStatsServer.cs","source_location":"L8","_callable":true}
          ],
          "links": [
            {"source":"n1","target":"n2","relation":"calls","weight":2.0},
            {"source":"n2","target":"n3","relation":"imports","weight":1.0},
            {"source":"n3","target":"n4","relation":"calls","weight":3.0}
          ]
        }"#,
    )
    .unwrap();
    fs::write(
        out_dir.join("auto_state.json"),
        r#"{"repo_name":"demo-repo","revision":7,"structural_hash":"sha256:abc123","updated_at":1797575523.5,"stats":{"code_files":4,"nodes":4,"edges":3,"communities":2}}"#,
    )
    .unwrap();
    fs::write(
        out_dir.join(".auto_latest_delta.md"),
        "[Auto-Graphify Delta r6->r7]\nFiles: monitor/App.xaml.cs",
    )
    .unwrap();

    let repo_c = CString::new(dir.to_string_lossy().as_ref()).unwrap();
    let req_str = format!(
        r#"{{"expandedCommunities":[1],"searchQuery":"app","touchedFiles":[{{"path":"{}\\monitor\\App.xaml.cs","kind":"edit"}}],"touchedOnly":false}}"#,
        dir.to_string_lossy().replace('\\', "\\\\")
    );
    let req_c = CString::new(req_str).unwrap();

    unsafe {
        let handle = jstack_graph_open(repo_c.as_ptr());
        assert!(!handle.is_null());

        let r1 = take_c_string(jstack_graph_sync_and_project(handle, req_c.as_ptr()));
        let r2 = take_c_string(jstack_graph_sync_and_project(handle, req_c.as_ptr()));
        let v1: Value = serde_json::from_str(&r1).unwrap();
        let v2: Value = serde_json::from_str(&r2).unwrap();

        assert_eq!(v1["ok"], true);
        assert_eq!(v1["status"], "ready", "unexpected error: {:?}", v1["error"]);
        assert_eq!(v1["repoName"], "demo-repo");
        assert_eq!(v1["revision"], 7);
        assert_eq!(v1["stats"]["totalNodes"], 4);
        assert_eq!(v1["stats"]["totalEdges"], 3);
        assert_eq!(v1["stats"]["totalCommunities"], 2);
        assert_eq!(v1["touchedNodeCount"], 1);
        assert_eq!(v1["matchedCount"], 1);
        assert_eq!(v1["communities"][0]["name"], "CoreShell");
        assert_eq!(v1["communities"][0]["touchedByChat"], true);
        assert_eq!(v1["communities"][0]["touchKind"], "edit");
        assert_eq!(v1["expandedNodes"].as_array().unwrap().len(), 2);

        // Deterministic coordinates across runs
        assert_eq!(v1["communities"][0]["x"], v2["communities"][0]["x"]);
        assert_eq!(v1["communities"][0]["y"], v2["communities"][0]["y"]);
        assert_eq!(v1["expandedNodes"][0]["x"], v2["expandedNodes"][0]["x"]);

        // Malformed request JSON returns ok=false cleanly
        let bad_req = CString::new("{not-json").unwrap();
        let err_s = take_c_string(jstack_graph_sync_and_project(handle, bad_req.as_ptr()));
        let ev: Value = serde_json::from_str(&err_s).unwrap();
        assert_eq!(ev["ok"], false);
        assert_eq!(ev["code"], "invalid_json");

        jstack_graph_close(handle);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn real_local_aide_graph_scale_and_bounds() {
    let real_repo = std::env::var_os("USERPROFILE")
        .map(|u| PathBuf::from(u).join("local-aide"))
        .unwrap_or_else(|| PathBuf::from(r"C:\Users\dev\local-aide"));
    if !real_repo.join("graphify-out").join("graph.json").is_file() {
        return;
    }

    let repo_c = CString::new(real_repo.to_string_lossy().as_ref()).unwrap();
    let req_c = CString::new(r#"{"expandedCommunities":[],"searchQuery":"","touchedFiles":[{"path":"monitor/App.xaml.cs","kind":"read"}],"touchedOnly":false}"#).unwrap();

    unsafe {
        let handle = jstack_graph_open(repo_c.as_ptr());
        assert!(!handle.is_null());

        let first = take_c_string(jstack_graph_sync_and_project(handle, req_c.as_ptr()));
        let second = take_c_string(jstack_graph_sync_and_project(handle, req_c.as_ptr()));
        let v1: Value = serde_json::from_str(&first).unwrap();
        let v2: Value = serde_json::from_str(&second).unwrap();

        assert_eq!(v1["status"], "ready", "unexpected error: {:?}", v1["error"]);
        let total_nodes = v1["stats"]["totalNodes"].as_u64().unwrap();
        assert!(total_nodes > 2000, "expected >2000 real nodes, got {total_nodes}");
        let comms = v1["communities"].as_array().unwrap();
        assert!(comms.len() > 50, "expected >50 communities, got {}", comms.len());

        for c in comms {
            let x = c["x"].as_f64().unwrap();
            let y = c["y"].as_f64().unwrap();
            assert!(x.is_finite() && (0.05..=0.95).contains(&x), "x out of bounds: {x}");
            assert!(y.is_finite() && (0.05..=0.95).contains(&y), "y out of bounds: {y}");
        }

        // Cached second call is blazing fast and bit-identical
        assert_eq!(v1["communities"][0]["x"], v2["communities"][0]["x"]);
        assert_eq!(v1["communities"][0]["y"], v2["communities"][0]["y"]);
        let cached_ms = v2["computeMs"].as_f64().unwrap();
        assert!(cached_ms < 50.0, "expected cached re-projection <50ms, got {cached_ms:.2}ms");

        jstack_graph_close(handle);
    }
}

#[test]
fn telemetry_correlator_handles_all_hooks_breaker_tailing_and_rotation() {
    let dir = temp_test_dir("telemetry");
    let state_dir = dir.join("state");
    let gf_dir = dir.join("gf");
    let brain_dir = dir.join("brain");
    fs::create_dir_all(state_dir.join("agents")).unwrap();
    fs::create_dir_all(state_dir.join("slots")).unwrap();
    fs::create_dir_all(gf_dir.join("sessions").join("antigravity").join("p1")).unwrap();
    fs::create_dir_all(brain_dir.join("chat-1").join(".system_generated").join("logs")).unwrap();

    fs::write(
        state_dir.join("circuit-breaker.json"),
        r#"{"consecutiveFailures":2,"openUntilMs":9999999999999,"lastError":"timeout"}"#,
    )
    .unwrap();
    fs::write(
        state_dir.join("active-model.json"),
        r#"{"model":"qwen4-35b-a3b:iq4xs","version":"v14","digest":"abc123"}"#,
    )
    .unwrap();
    fs::write(
        state_dir.join("hook-blocks.jsonl"),
        concat!(
            "{\"ts\":\"2026-12-19T10:00:00Z\",\"hook\":\"compact\",\"platform\":\"antigravity\",\"tool\":\"PreInvocation\",\"target\":\"t\",\"reason\":\"r\"}\n",
            "{\"ts\":\"2026-12-19T10:00:01Z\",\"hook\":\"command-overwrite\",\"platform\":\"antigravity\",\"tool\":\"run_command\",\"target\":\"x\",\"reason\":\"r2\"}\n",
            "{broken-json-line\n",
            "{\"ts\":\"2026-12-19T10:00:02Z\",\"hook\":\"read-overwrite\",\"platform\":\"cursor\",\"tool\":\"read_file\",\"target\":\"y\",\"reason\":\"r3\"}\n"
        ),
    )
    .unwrap();
    fs::write(
        state_dir.join("telemetry.jsonl"),
        concat!(
            "{\"ts\":\"2026-12-19T10:00:00Z\",\"slot\":0,\"caller\":\"gemini\",\"model\":\"zero-llm-parser\",\"mode\":\"repomap\",\"summary\":\"map\",\"promptTokens\":500,\"completionTokens\":100,\"durationMs\":12,\"cacheHit\":false,\"status\":\"ok\"}\n",
            "{\"ts\":\"2026-12-19T10:00:01Z\",\"slot\":1,\"caller\":\"gemini\",\"model\":\"qwen4-35b-a3b:iq4xs\",\"mode\":\"read_smart\",\"summary\":\"App.xaml.cs\",\"promptTokens\":1000,\"completionTokens\":200,\"tokensPerSec\":112.5,\"durationMs\":400,\"cacheHit\":true,\"status\":\"ok\"}\n"
        ),
    )
    .unwrap();
    fs::write(
        gf_dir
            .join("sessions")
            .join("antigravity")
            .join("p1")
            .join("c1.json"),
        r#"{"schema_version":1,"host":"antigravity","conversation_id":"chat-1","repo_root":"C:/repo","seed_injected":true,"last_seen_revision":3,"turn_full_code_reads":2,"turn_graph_queried":true,"updated_at":1797575523.0}"#,
    )
    .unwrap();
    let transcript_path = brain_dir
        .join("chat-1")
        .join(".system_generated")
        .join("logs")
        .join("transcript.jsonl");
    fs::write(
        &transcript_path,
        concat!(
            "{\"type\":\"PLANNER_RESPONSE\",\"created_at\":\"2026-12-19T10:00:01Z\",\"model\":\"gemini-4-neon-xhigh\",\"input_tokens\":1000,\"cache_read_tokens\":5000,\"output_tokens\":250,\"tool_calls\":[{\"name\":\"update_focus\",\"args\":{\"focus\":\"\\\"Building Rust engine\\\"\"}},{\"name\":\"edit_file\",\"args\":{\"Path\":\"\\\"C:\\\\repo\\\\src\\\\main.rs\\\"\"}}]}\n",
            "{\"type\":\"GENERIC\",\"created_at\":\"2026-12-19T10:00:02Z\",\"content\":\"[Compressed by local-aide: 10KB -> 1KB]\"}\n"
        ),
    )
    .unwrap();

    let cfg_json = serde_json::json!({
        "localAideStateDir": state_dir.to_string_lossy(),
        "graphifyHomeDir": gf_dir.to_string_lossy(),
        "antigravityBrainDir": brain_dir.to_string_lossy(),
        "maxLogLines": 80
    });
    let poll_json = serde_json::json!({
        "nowUnixMs": 1797674400000i64,
        "chats": [{
            "chatId": "chat-1",
            "host": "antigravity",
            "title": "Test Chat",
            "workspaceRoot": "C:/repo",
            "transcriptPath": transcript_path.to_string_lossy(),
            "isActive": true
        }]
    });

    let cfg_c = CString::new(cfg_json.to_string()).unwrap();
    let poll_c = CString::new(poll_json.to_string()).unwrap();

    unsafe {
        let handle = jstack_telemetry_open(cfg_c.as_ptr());
        assert!(!handle.is_null());

        let r1 = take_c_string(jstack_telemetry_poll(handle, poll_c.as_ptr()));
        let v1: Value = serde_json::from_str(&r1).unwrap();
        assert_eq!(v1["ok"], true);
        assert_eq!(v1["supervisor"]["totalHookBlocks"], 3);
        assert_eq!(v1["supervisor"]["blocksByHook"]["compact"], 1);
        assert_eq!(v1["supervisor"]["blocksByHook"]["command-overwrite"], 1);
        assert_eq!(v1["supervisor"]["blocksByHook"]["read-overwrite"], 1);
        assert_eq!(v1["supervisor"]["localAideCircuit"]["state"], "open");
        assert!(v1["supervisor"].get("translatorCircuit").is_none());
        assert!(v1.get("translator").is_none());
        assert_eq!(v1["supervisor"]["activeModelVersion"], "v14");
        assert_eq!(v1["zeroLlm"]["parserCalls"], 1);
        assert_eq!(v1["zeroLlm"]["repomapCalls"], 1);
        assert_eq!(v1["zeroLlm"]["cacheHits"], 1);
        assert_eq!(v1["zeroLlm"]["graphifyQueriedSessions"], 1);
        assert_eq!(v1["perChat"][0]["modelId"], "gemini-4-neon-xhigh");
        assert_eq!(v1["perChat"][0]["currentFocus"], "Building Rust engine");
        assert_eq!(v1["perChat"][0]["compressedOutputs"], 1);
        assert_eq!(v1["perChat"][0]["touchedFiles"][0]["kind"], "edit");

        // Second poll with no changes must NOT double count!
        let r2 = take_c_string(jstack_telemetry_poll(handle, poll_c.as_ptr()));
        let v2: Value = serde_json::from_str(&r2).unwrap();
        assert_eq!(v2["supervisor"]["totalHookBlocks"], 3);

        // Truncate/rotate hook-blocks.jsonl -> resets cleanly to 1
        fs::write(
            state_dir.join("hook-blocks.jsonl"),
            "{\"ts\":\"2026-12-19T10:05:00Z\",\"hook\":\"swarm\",\"platform\":\"antigravity\",\"tool\":\"swarm\",\"target\":\"t\",\"reason\":\"r\"}\n",
        )
        .unwrap();
        let r3 = take_c_string(jstack_telemetry_poll(handle, poll_c.as_ptr()));
        let v3: Value = serde_json::from_str(&r3).unwrap();
        assert_eq!(v3["supervisor"]["totalHookBlocks"], 1);
        assert_eq!(v3["supervisor"]["blocksByHook"]["swarm"], 1);

        jstack_telemetry_close(handle);
    }

    let _ = fs::remove_dir_all(&dir);
}
