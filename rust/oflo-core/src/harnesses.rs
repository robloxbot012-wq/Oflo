use crate::config::{write_atomic, OfloConfigStore};
use crate::lan_policy;
use crate::models::{
    HarnessActionResult, HarnessConfigTarget, HarnessDescriptor, HarnessRegistryDocument,
    HarnessStatus, OfloConfig, OpenAiEndpointTestResult, UniversalHarnessSnippet,
};
use chrono::Utc;
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use toml_edit::{Array, DocumentMut, Item, Table, Value as TomlValue};

const EMBEDDED_HARNESSES_JSON: &str = include_str!("../../../harnesses.json");

#[derive(Debug, Clone, Default)]
pub struct EnvPathOverrides {
    pub user_profile: Option<PathBuf>,
    pub app_data: Option<PathBuf>,
    pub local_app_data: Option<PathBuf>,
    pub path_dirs: Option<Vec<PathBuf>>,
}

impl EnvPathOverrides {
    pub fn from_system() -> Self {
        let user_profile = dirs::home_dir();
        let app_data = dirs::config_dir();
        let local_app_data = dirs::data_local_dir();
        let path_dirs = std::env::var_os("PATH")
            .map(|p| std::env::split_paths(&p).collect::<Vec<_>>());
        Self {
            user_profile,
            app_data,
            local_app_data,
            path_dirs,
        }
    }

    pub fn isolated(root: &Path) -> Self {
        Self {
            user_profile: Some(root.join("home")),
            app_data: Some(root.join("appdata_roaming")),
            local_app_data: Some(root.join("appdata_local")),
            path_dirs: Some(vec![root.join("bin")]),
        }
    }

    pub fn expand_template(&self, raw: &str, detected_path: &str) -> String {
        let home = self
            .user_profile
            .as_ref()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default();
        let app = self
            .app_data
            .as_ref()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default();
        let local = self
            .local_app_data
            .as_ref()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default();

        let mut s = raw.to_string();
        for (pat, rep) in [
            ("{userProfile}", home.as_str()),
            ("{home}", home.as_str()),
            ("%USERPROFILE%", home.as_str()),
            ("{appData}", app.as_str()),
            ("%APPDATA%", app.as_str()),
            ("{localAppData}", local.as_str()),
            ("%LOCALAPPDATA%", local.as_str()),
            ("{detectedPath}", detected_path),
        ] {
            s = replace_ascii_case_insensitive(&s, pat, rep);
        }
        #[cfg(windows)]
        {
            s = s.replace('/', "\\");
        }
        s
    }

    pub fn find_executable(&self, exe: &str) -> Option<PathBuf> {
        let dirs = self.path_dirs.as_ref()?;
        for name in executable_search_names(exe) {
            for d in dirs {
                let candidate = d.join(&name);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
        None
    }
}

/// Windows harness registries declare `*.exe` / `*.cmd`. On macOS/Linux also
/// search the unsuffixed PATH name (`Cursor.exe` → `cursor`).
pub fn executable_search_names(exe: &str) -> Vec<String> {
    let mut names = vec![exe.to_string()];
    if cfg!(windows) {
        return names;
    }
    let lower = exe.to_ascii_lowercase();
    let stem = lower
        .strip_suffix(".cmd")
        .or_else(|| lower.strip_suffix(".bat"))
        .or_else(|| lower.strip_suffix(".exe"))
        .unwrap_or(&lower);
    if stem != exe {
        names.push(stem.to_string());
    }
    names
}

/// `harnesses.json` ships `mcpBinaryName: "oflo-mcp.exe"`. On Unix the native
/// coordinator binary is `oflo-mcp` — never look for the Windows filename.
pub fn native_mcp_binary_name(declared: &str) -> String {
    let declared = declared.trim();
    if cfg!(windows) {
        if declared.is_empty() {
            "oflo-mcp.exe".to_string()
        } else {
            declared.to_string()
        }
    } else {
        let raw = if declared.is_empty() {
            "oflo-mcp"
        } else {
            declared
        };
        raw.strip_suffix(".exe")
            .or_else(|| raw.strip_suffix(".EXE"))
            .unwrap_or(raw)
            .to_string()
    }
}

pub struct HarnessRegistryService {
    config_store: Arc<OfloConfigStore>,
    env_paths: EnvPathOverrides,
    harnesses_json_override: Option<PathBuf>,
}

impl HarnessRegistryService {
    pub fn new(config_store: Arc<OfloConfigStore>) -> Self {
        Self {
            config_store,
            env_paths: EnvPathOverrides::from_system(),
            harnesses_json_override: None,
        }
    }

    pub fn with_env_overrides(mut self, env_paths: EnvPathOverrides) -> Self {
        self.env_paths = env_paths;
        self
    }

    pub fn with_harnesses_json_override(mut self, path: PathBuf) -> Self {
        self.harnesses_json_override = Some(path);
        self
    }

    pub fn backups_dir(&self) -> PathBuf {
        self.config_store.state_dir().join("harness-backups")
    }

    pub fn load_registry(&self) -> HarnessRegistryDocument {
        let mut candidates = Vec::new();
        if let Some(ref ov) = self.harnesses_json_override {
            candidates.push(ov.clone());
        }
        candidates.push(self.config_store.resolve_repo_root().join("harnesses.json"));
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                candidates.push(dir.join("harnesses.json"));
            }
        }

        for p in candidates {
            if let Ok(raw) = fs::read_to_string(&p) {
                let cleaned = strip_json_comments_and_trailing_commas(&raw);
                if let Ok(doc) = serde_json::from_str::<HarnessRegistryDocument>(&cleaned) {
                    if !doc.harnesses.is_empty() {
                        return doc;
                    }
                }
            }
        }
        embedded_registry()
    }

    pub fn scan_harnesses(&self) -> Vec<HarnessStatus> {
        let doc = self.load_registry();
        let statuses: Vec<HarnessStatus> = doc
            .harnesses
            .iter()
            .map(|h| self.evaluate_harness_status(h))
            .collect();
        self.sync_connected_harnesses_to_config(&statuses);
        statuses
    }

    pub fn connect_harness(&self, harness_id: &str) -> HarnessActionResult {
        let doc = self.load_registry();
        let Some(harness) = find_harness(&doc, harness_id) else {
            return HarnessActionResult {
                ok: false,
                harness_id: harness_id.to_string(),
                action: "connect".to_string(),
                message: format!("Unknown harness '{harness_id}'."),
                backup_path: None,
            };
        };

        let targets = harness.all_config_targets();
        if targets.is_empty() {
            return HarnessActionResult {
                ok: false,
                harness_id: harness.id.clone(),
                action: "connect".to_string(),
                message: format!("No config target declared for {}.", harness.display_name),
                backup_path: None,
            };
        };

        let detected_dir = self.detected_dir_for(harness);
        let mut last = HarnessActionResult {
            ok: true,
            harness_id: harness.id.clone(),
            action: "connect".to_string(),
            message: format!("{} already connected (up to date).", harness.display_name),
            backup_path: None,
        };
        for target in targets {
            let config_path = PathBuf::from(self.env_paths.expand_template(&target.path, &detected_dir));
            last = match target.format.to_ascii_lowercase().as_str() {
                "toml" => self.connect_toml_harness(&doc, harness, target, &config_path),
                "yaml" | "yml" => self.connect_yaml_harness(&doc, harness, target, &config_path),
                _ => self.connect_json_harness(&doc, harness, target, &config_path),
            };
            if !last.ok {
                return last;
            }
        }

        let updated = self.scan_harnesses();
        self.sync_connected_harnesses_to_config(&updated);
        last
    }

    pub fn disconnect_harness(&self, harness_id: &str) -> HarnessActionResult {
        let doc = self.load_registry();
        let Some(harness) = find_harness(&doc, harness_id) else {
            return HarnessActionResult {
                ok: false,
                harness_id: harness_id.to_string(),
                action: "disconnect".to_string(),
                message: format!("Unknown harness '{harness_id}'."),
                backup_path: None,
            };
        };

        let targets = harness.all_config_targets();
        if targets.is_empty() {
            return HarnessActionResult {
                ok: false,
                harness_id: harness.id.clone(),
                action: "disconnect".to_string(),
                message: format!("No config target declared for {}.", harness.display_name),
                backup_path: None,
            };
        };

        let detected_dir = self.detected_dir_for(harness);
        let mut last = HarnessActionResult {
            ok: true,
            harness_id: harness.id.clone(),
            action: "disconnect".to_string(),
            message: format!("{} is already disconnected.", harness.display_name),
            backup_path: None,
        };
        for target in targets {
            let config_path = PathBuf::from(self.env_paths.expand_template(&target.path, &detected_dir));
            last = match target.format.to_ascii_lowercase().as_str() {
                "toml" => self.disconnect_toml_harness(harness, target, &config_path),
                "yaml" | "yml" => self.disconnect_yaml_harness(harness, target, &config_path),
                _ => self.disconnect_json_harness(harness, target, &config_path),
            };
            if !last.ok {
                return last;
            }
        }

        let updated = self.scan_harnesses();
        self.sync_connected_harnesses_to_config(&updated);
        last
    }

    pub fn verify_harness(&self, harness_id: &str) -> HarnessActionResult {
        let doc = self.load_registry();
        let Some(harness) = find_harness(&doc, harness_id) else {
            return HarnessActionResult {
                ok: false,
                harness_id: harness_id.to_string(),
                action: "verify".to_string(),
                message: format!("Unknown harness '{harness_id}'."),
                backup_path: None,
            };
        };
        let status = self.evaluate_harness_status(harness);
        HarnessActionResult {
            ok: status.connected,
            harness_id: harness.id.clone(),
            action: "verify".to_string(),
            message: if status.connected {
                format!(
                    "{} verified at {}.",
                    harness.display_name, status.resolved_config_path
                )
            } else {
                format!(
                    "{} is not connected ({}).",
                    harness.display_name, status.status_note
                )
            },
            backup_path: None,
        }
    }

    pub fn connect_all_installed(&self) -> Vec<HarnessActionResult> {
        let scanned = self.scan_harnesses();
        scanned
            .into_iter()
            .filter(|h| h.installed)
            .map(|h| self.connect_harness(&h.id))
            .collect()
    }

    pub fn build_universal_snippet(&self, config: Option<&OfloConfig>) -> UniversalHarnessSnippet {
        let owned;
        let cfg = match config {
            Some(c) => c,
            None => {
                owned = self.config_store.load();
                &owned
            }
        };
        let doc = self.load_registry();
        let (host_ip, router_port, hosts_env) = resolve_host_endpoint(cfg);
        let openai_url = doc
            .universal
            .openai_base_url_template
            .replace("{hostIp}", &host_ip)
            .replace("{routerPort}", &router_port.to_string());
        let api_key = if doc.universal.api_key_placeholder.trim().is_empty() {
            "oflo-local".to_string()
        } else {
            doc.universal.api_key_placeholder.clone()
        };
        let server_name = if doc.universal.mcp_server_name.trim().is_empty() {
            "oflo-local-aide".to_string()
        } else {
            doc.universal.mcp_server_name.clone()
        };
        let active_model = if cfg.active_model.tag.trim().is_empty() {
            "auto".to_string()
        } else {
            cfg.active_model.tag.clone()
        };

        let (cmd, args) = self.resolve_mcp_command(&doc);
        let mut env_obj = Map::new();
        env_obj.insert("LOCAL_AIDE_PLATFORM".into(), Value::String("universal".into()));
        env_obj.insert(
            "LOCAL_AIDE_STATE_DIR".into(),
            Value::String(self.config_store.state_dir().to_string_lossy().to_string()),
        );
        env_obj.insert("OFLO_HOST".into(), Value::String(host_ip.clone()));
        env_obj.insert("LOCAL_AIDE_HOSTS".into(), Value::String(hosts_env));

        let mut server_entry = Map::new();
        server_entry.insert("command".into(), Value::String(cmd));
        server_entry.insert(
            "args".into(),
            Value::Array(args.into_iter().map(Value::String).collect()),
        );
        server_entry.insert("env".into(), Value::Object(env_obj));

        let mut servers = Map::new();
        servers.insert(server_name, Value::Object(server_entry));
        let mut root = Map::new();
        root.insert("mcpServers".into(), Value::Object(servers));

        let mcp_json = serde_json::to_string_pretty(&Value::Object(root)).unwrap_or_default();
        let openai_env_snippet = format!(
            "OPENAI_BASE_URL={openai_url}\nOPENAI_API_KEY={api_key}\nOFLO_HOST={host_ip}"
        );

        UniversalHarnessSnippet {
            openai_base_url: openai_url,
            ollama_base_url: String::new(),
            api_key_placeholder: api_key,
            active_model_tag: active_model,
            mcp_json,
            openai_env_snippet,
        }
    }

    pub async fn test_openai_endpoint(&self, base_url: &str) -> OpenAiEndpointTestResult {
        let trimmed = base_url.trim().trim_end_matches('/');
        if trimmed.is_empty() {
            return OpenAiEndpointTestResult {
                ok: false,
                status_code: 0,
                message: "Base URL is empty.".to_string(),
                models: Vec::new(),
            };
        }
        let Ok(parsed) = reqwest::Url::parse(trimmed) else {
            return OpenAiEndpointTestResult {
                ok: false,
                status_code: 0,
                message: format!("Invalid URL: '{trimmed}'."),
                models: Vec::new(),
            };
        };
        let host = parsed.host_str().unwrap_or("");
        let allow_ll = crate::config::allows_wired_link_local(&self.config_store.load());
        if let Err(err) = lan_policy::validate_cluster_peer_ip(host, allow_ll) {
            return OpenAiEndpointTestResult {
                ok: false,
                status_code: 403,
                message: err,
                models: Vec::new(),
            };
        }

        let models_url = if trimmed.to_ascii_lowercase().ends_with("/v1") {
            format!("{trimmed}/models")
        } else {
            format!("{trimmed}/v1/models")
        };

        let Ok(client) = reqwest::Client::builder()
            .timeout(Duration::from_secs(4))
            .build()
        else {
            return OpenAiEndpointTestResult {
                ok: false,
                status_code: 0,
                message: "Failed to create HTTP client.".to_string(),
                models: Vec::new(),
            };
        };

        let resp = match client.get(&models_url).send().await {
            Ok(r) => r,
            Err(e) => {
                return OpenAiEndpointTestResult {
                    ok: false,
                    status_code: 0,
                    message: format!("Endpoint unreachable: {e}"),
                    models: Vec::new(),
                };
            }
        };

        let code = resp.status().as_u16();
        let ok = resp.status().is_success();
        let body = resp.text().await.unwrap_or_default();
        if !ok {
            return OpenAiEndpointTestResult {
                ok: false,
                status_code: code,
                message: format!("HTTP {code} from {models_url}"),
                models: Vec::new(),
            };
        }

        let mut models = Vec::new();
        if let Ok(v) = serde_json::from_str::<Value>(&body) {
            if let Some(arr) = v.get("data").and_then(Value::as_array) {
                for item in arr {
                    if let Some(id) = item.get("id").and_then(Value::as_str) {
                        if !id.trim().is_empty() {
                            models.push(id.to_string());
                        }
                    }
                }
            } else if let Some(arr) = v.get("models").and_then(Value::as_array) {
                for item in arr {
                    if let Some(name) = item.get("name").and_then(Value::as_str) {
                        if !name.trim().is_empty() {
                            models.push(name.to_string());
                        }
                    }
                }
            }
        }

        let summary = if models.is_empty() {
            format!("HTTP {code} OK — endpoint reachable")
        } else {
            let preview: Vec<&str> = models.iter().take(4).map(String::as_str).collect();
            format!(
                "HTTP {code} OK — {} model(s): {}",
                models.len(),
                preview.join(", ")
            )
        };
        OpenAiEndpointTestResult {
            ok: true,
            status_code: code,
            message: summary,
            models,
        }
    }

    fn detected_dir_for(&self, h: &HarnessDescriptor) -> String {
        let (_, _, detected_dir) = self.detect_harness_install(h);
        detected_dir
    }

    fn detect_harness_install(&self, h: &HarnessDescriptor) -> (bool, String, String) {
        let mut detected_path = String::new();
        let mut installed = false;

        for raw in &h.detect_paths {
            let expanded = self.env_paths.expand_template(raw, "");
            let p = Path::new(&expanded);
            if p.exists() {
                installed = true;
                detected_path = expanded;
                break;
            }
        }

        if !installed {
            for exe in &h.executables {
                if let Some(found) = self.env_paths.find_executable(exe) {
                    installed = true;
                    detected_path = found.to_string_lossy().to_string();
                    break;
                }
            }
        }

        let fallback_dir = h
            .detect_paths
            .first()
            .map(|p| self.env_paths.expand_template(p, ""))
            .unwrap_or_default();
        let target_detected_dir = if !detected_path.is_empty() && Path::new(&detected_path).is_dir()
        {
            detected_path.clone()
        } else {
            fallback_dir
        };
        (installed, detected_path, target_detected_dir)
    }

    fn evaluate_harness_status(&self, h: &HarnessDescriptor) -> HarnessStatus {
        let (installed, detected_path, target_detected_dir) = self.detect_harness_install(h);

        let resolved_config_path = h
            .primary_config_target()
            .map(|t| self.env_paths.expand_template(&t.path, &target_detected_dir))
            .unwrap_or_default();

        let connected = h.all_config_targets().iter().any(|t| {
            let path = self.env_paths.expand_template(&t.path, &target_detected_dir);
            check_target_connected(t, Path::new(&path))
        });

        let status_note = if connected && installed {
            match h.connect_mode.as_str() {
                "jstack-full" => "Connected (Full J-Stack MCP + hooks + skills)".to_string(),
                "openai-env" => "Connected (Oflo MCP + OpenAI provider)".to_string(),
                "yaml-config" => "Connected (Oflo OpenAI-compatible YAML)".to_string(),
                "jsonc-settings" => "Connected (Oflo context server)".to_string(),
                _ => "Connected (Oflo MCP server)".to_string(),
            }
        } else if installed {
            "Installed — ready to connect".to_string()
        } else if connected {
            "Config entry present (app binary not detected)".to_string()
        } else {
            "Not detected on this PC".to_string()
        };

        HarnessStatus {
            id: h.id.clone(),
            display_name: h.display_name.clone(),
            short_badge: h.short_badge.clone(),
            category: h.category.clone(),
            connect_mode: h.connect_mode.clone(),
            accent_color_dark: h.accent_color_dark.clone(),
            accent_color_light: h.accent_color_light.clone(),
            installed,
            connected,
            detected_path,
            resolved_config_path,
            capabilities: h.capabilities.clone(),
            status_note,
        }
    }

    fn sync_connected_harnesses_to_config(&self, statuses: &[HarnessStatus]) {
        let connected: Vec<String> = statuses
            .iter()
            .filter(|s| s.connected)
            .map(|s| s.id.clone())
            .collect();
        let mut cfg = self.config_store.load();
        if cfg.connected_harnesses != connected {
            cfg.connected_harnesses = connected;
            let _ = self.config_store.save(cfg, false);
        }
    }

    fn resolve_mcp_command(&self, doc: &HarnessRegistryDocument) -> (String, Vec<String>) {
        // Pure native Rust `oflo-mcp` (zero Node.js script fallback).
        // harnesses.json ships `oflo-mcp.exe`; also accept the extensionless name on Unix.
        let bin_name = native_mcp_binary_name(&doc.universal.mcp_binary_name);
        let mut names = vec![bin_name.clone()];
        let declared = doc.universal.mcp_binary_name.trim();
        if !declared.is_empty() && !names.iter().any(|n| n == declared) {
            names.push(declared.to_string());
        }
        if bin_name.ends_with(".exe") {
            let stem = bin_name.trim_end_matches(".exe").to_string();
            if !names.iter().any(|n| n == &stem) {
                names.push(stem);
            }
        } else if cfg!(windows) {
            let with_exe = format!("{bin_name}.exe");
            if !names.iter().any(|n| n == &with_exe) {
                names.push(with_exe);
            }
        } else if !names.iter().any(|n| n == "oflo-mcp.exe") {
            names.push("oflo-mcp.exe".to_string());
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                for name in &names {
                    let sibling = dir.join(name);
                    if sibling.is_file() {
                        return (sibling.to_string_lossy().to_string(), Vec::new());
                    }
                }
            }
        }
        let repo_root = self.config_store.resolve_repo_root();
        let dirs = [
            repo_root.join("rust").join("bin"),
            repo_root.join("rust").join("target").join("release"),
            repo_root.join("rust").join("target").join("debug"),
        ];
        for dir in &dirs {
            for name in &names {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return (candidate.to_string_lossy().to_string(), Vec::new());
                }
            }
        }
        if let Some(home) = dirs::home_dir() {
            for name in &names {
                let user_bin = home.join("local-aide").join("bin").join(name);
                if user_bin.is_file() {
                    return (user_bin.to_string_lossy().to_string(), Vec::new());
                }
            }
        }
        (bin_name, Vec::new())
    }

    fn create_backup(&self, harness_id: &str, action: &str, config_path: &Path) -> Option<String> {
        if !config_path.is_file() {
            return None;
        }
        let backup_dir = self.backups_dir();
        fs::create_dir_all(&backup_dir).ok()?;
        let ts = Utc::now().format("%Y%m%dT%H%M%SZ");
        let file_name = config_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("config");
        let dst = backup_dir.join(format!("{harness_id}-{action}-{ts}-{file_name}"));
        fs::copy(config_path, &dst).ok()?;
        Some(dst.to_string_lossy().to_string())
    }

    fn connect_json_harness(
        &self,
        doc: &HarnessRegistryDocument,
        harness: &HarnessDescriptor,
        target: &HarnessConfigTarget,
        config_path: &Path,
    ) -> HarnessActionResult {
        let existing_raw = fs::read_to_string(config_path).ok();
        let mut root: Map<String, Value> = match existing_raw.as_deref() {
            Some(raw) => {
                let stripped = strip_json_comments_and_trailing_commas(raw);
                if stripped.trim().is_empty() {
                    Map::new()
                } else {
                    match serde_json::from_str::<Value>(&stripped) {
                        Ok(Value::Object(obj)) => obj,
                        Ok(_) => {
                            return HarnessActionResult {
                                ok: false,
                                harness_id: harness.id.clone(),
                                action: "connect".to_string(),
                                message: format!(
                                    "Refusing to overwrite non-object JSON at {}.",
                                    config_path.display()
                                ),
                                backup_path: None,
                            };
                        }
                        Err(e) => {
                            return HarnessActionResult {
                                ok: false,
                                harness_id: harness.id.clone(),
                                action: "connect".to_string(),
                                message: format!(
                                    "Refusing to overwrite malformed JSON at {}: {e}",
                                    config_path.display()
                                ),
                                backup_path: None,
                            };
                        }
                    }
                }
            }
            None => Map::new(),
        };

        let cfg = self.config_store.load();
        let (host_ip, router_port, hosts_env) = resolve_host_endpoint(&cfg);
        let (cmd, args) = self.resolve_mcp_command(doc);
        let openai_url = doc
            .universal
            .openai_base_url_template
            .replace("{hostIp}", &host_ip)
            .replace("{routerPort}", &router_port.to_string());
        let api_key = if doc.universal.api_key_placeholder.trim().is_empty() {
            "oflo-local"
        } else {
            doc.universal.api_key_placeholder.as_str()
        };
        let active_model = if cfg.active_model.tag.trim().is_empty() {
            "local-model"
        } else {
            cfg.active_model.tag.as_str()
        };

        let container = ensure_object_at_pointer(&mut root, &target.pointer);
        let mut entry = build_mcp_json_entry(
            &harness.id,
            &target.entry_shape,
            &cmd,
            &args,
            &self.config_store.state_dir().to_string_lossy(),
            &host_ip,
            &hosts_env,
        );
        decorate_antigravity_mcp_entry(&harness.id, &mut entry);
        container.insert(target.entry_key.clone(), entry);

        if let Some(ref ptr) = target.openai_provider_pointer {
            if !ptr.trim().is_empty() {
                let provider = serde_json::json!({
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "Oflo Local",
                    "options": {
                        "baseURL": openai_url,
                        "apiKey": api_key
                    },
                    "models": {
                        active_model: {
                            "name": active_model
                        }
                    }
                });
                set_value_at_pointer(&mut root, ptr, provider);
            }
        }

        let next_json =
            serde_json::to_string_pretty(&Value::Object(root)).unwrap_or_default() + "\n";
        if existing_raw.as_deref() == Some(next_json.as_str()) {
            return HarnessActionResult {
                ok: true,
                harness_id: harness.id.clone(),
                action: "connect".to_string(),
                message: format!("{} already connected (up to date).", harness.display_name),
                backup_path: None,
            };
        }

        let backup = existing_raw
            .as_ref()
            .and_then(|_| self.create_backup(&harness.id, "connect", config_path));
        if let Err(e) = write_atomic(config_path, &next_json) {
            return HarnessActionResult {
                ok: false,
                harness_id: harness.id.clone(),
                action: "connect".to_string(),
                message: format!("Failed to write {}: {e}", config_path.display()),
                backup_path: backup,
            };
        }

        HarnessActionResult {
            ok: true,
            harness_id: harness.id.clone(),
            action: "connect".to_string(),
            message: format!(
                "Connected {} ({}).",
                harness.display_name,
                config_path.display()
            ),
            backup_path: backup,
        }
    }

    fn disconnect_json_harness(
        &self,
        harness: &HarnessDescriptor,
        target: &HarnessConfigTarget,
        config_path: &Path,
    ) -> HarnessActionResult {
        if !config_path.is_file() {
            return HarnessActionResult {
                ok: true,
                harness_id: harness.id.clone(),
                action: "disconnect".to_string(),
                message: format!("{} is already disconnected.", harness.display_name),
                backup_path: None,
            };
        }
        let Ok(raw) = fs::read_to_string(config_path) else {
            return HarnessActionResult {
                ok: false,
                harness_id: harness.id.clone(),
                action: "disconnect".to_string(),
                message: format!("Failed to read {}.", config_path.display()),
                backup_path: None,
            };
        };
        let stripped = strip_json_comments_and_trailing_commas(&raw);
        let Ok(Value::Object(mut root)) = serde_json::from_str::<Value>(&stripped) else {
            return HarnessActionResult {
                ok: false,
                harness_id: harness.id.clone(),
                action: "disconnect".to_string(),
                message: format!("Cannot parse JSON object at {}.", config_path.display()),
                backup_path: None,
            };
        };

        let mut changed = false;
        if let Some(container) = get_object_at_pointer_mut(&mut root, &target.pointer) {
            if container.remove(&target.entry_key).is_some() {
                changed = true;
            }
            if container.remove("oflo-local-aide").is_some() {
                changed = true;
            }
        }
        if let Some(ref ptr) = target.openai_provider_pointer {
            if remove_at_pointer(&mut root, ptr) {
                changed = true;
            }
        }

        if !changed {
            return HarnessActionResult {
                ok: true,
                harness_id: harness.id.clone(),
                action: "disconnect".to_string(),
                message: format!("{} is already disconnected.", harness.display_name),
                backup_path: None,
            };
        }

        let backup = self.create_backup(&harness.id, "disconnect", config_path);
        let next_json =
            serde_json::to_string_pretty(&Value::Object(root)).unwrap_or_default() + "\n";
        if let Err(e) = write_atomic(config_path, &next_json) {
            return HarnessActionResult {
                ok: false,
                harness_id: harness.id.clone(),
                action: "disconnect".to_string(),
                message: format!("Failed to write {}: {e}", config_path.display()),
                backup_path: backup,
            };
        }

        HarnessActionResult {
            ok: true,
            harness_id: harness.id.clone(),
            action: "disconnect".to_string(),
            message: format!(
                "Disconnected {} (preserved unrelated user config).",
                harness.display_name
            ),
            backup_path: backup,
        }
    }

    fn connect_toml_harness(
        &self,
        doc: &HarnessRegistryDocument,
        harness: &HarnessDescriptor,
        target: &HarnessConfigTarget,
        config_path: &Path,
    ) -> HarnessActionResult {
        let existing = fs::read_to_string(config_path).ok();
        let mut toml_doc: DocumentMut = match existing.as_deref() {
            Some(raw) => match raw.trim_start_matches('\u{feff}').parse::<DocumentMut>() {
                Ok(d) => d,
                Err(e) => {
                    return HarnessActionResult {
                        ok: false,
                        harness_id: harness.id.clone(),
                        action: "connect".to_string(),
                        message: format!("Malformed TOML at {}: {e}", config_path.display()),
                        backup_path: None,
                    };
                }
            },
            None => DocumentMut::new(),
        };

        let cfg = self.config_store.load();
        let (host_ip, _, hosts_env) = resolve_host_endpoint(&cfg);
        let (cmd, args) = self.resolve_mcp_command(doc);

        if !toml_doc.contains_key("mcp_servers") {
            toml_doc["mcp_servers"] = Item::Table(Table::new());
        }
        let mut server_tbl = Table::new();
        server_tbl["command"] = toml_edit::value(cmd);
        let mut args_arr = Array::new();
        for a in args {
            args_arr.push(TomlValue::from(a));
        }
        server_tbl["args"] = Item::Value(TomlValue::Array(args_arr));

        let mut env_tbl = Table::new();
        env_tbl["LOCAL_AIDE_PLATFORM"] = toml_edit::value(harness.id.as_str());
        env_tbl["LOCAL_AIDE_STATE_DIR"] =
            toml_edit::value(self.config_store.state_dir().to_string_lossy().as_ref());
        env_tbl["OFLO_HOST"] = toml_edit::value(host_ip.as_str());
        env_tbl["LOCAL_AIDE_HOSTS"] = toml_edit::value(hosts_env.as_str());
        server_tbl["env"] = Item::Table(env_tbl);

        if let Some(mcp_tbl) = toml_doc["mcp_servers"].as_table_mut() {
            mcp_tbl.insert(&target.entry_key, Item::Table(server_tbl));
        }

        let next_toml = toml_doc.to_string();
        if existing.as_deref() == Some(next_toml.as_str()) {
            return HarnessActionResult {
                ok: true,
                harness_id: harness.id.clone(),
                action: "connect".to_string(),
                message: format!("{} already connected (up to date).", harness.display_name),
                backup_path: None,
            };
        }

        let backup = existing
            .as_ref()
            .and_then(|_| self.create_backup(&harness.id, "connect", config_path));
        if let Err(e) = write_atomic(config_path, &next_toml) {
            return HarnessActionResult {
                ok: false,
                harness_id: harness.id.clone(),
                action: "connect".to_string(),
                message: format!("Failed to write {}: {e}", config_path.display()),
                backup_path: backup,
            };
        }
        HarnessActionResult {
            ok: true,
            harness_id: harness.id.clone(),
            action: "connect".to_string(),
            message: format!(
                "Connected {} ({}).",
                harness.display_name,
                config_path.display()
            ),
            backup_path: backup,
        }
    }

    fn disconnect_toml_harness(
        &self,
        harness: &HarnessDescriptor,
        target: &HarnessConfigTarget,
        config_path: &Path,
    ) -> HarnessActionResult {
        if !config_path.is_file() {
            return HarnessActionResult {
                ok: true,
                harness_id: harness.id.clone(),
                action: "disconnect".to_string(),
                message: format!("{} is already disconnected.", harness.display_name),
                backup_path: None,
            };
        }
        let Ok(raw) = fs::read_to_string(config_path) else {
            return HarnessActionResult {
                ok: false,
                harness_id: harness.id.clone(),
                action: "disconnect".to_string(),
                message: format!("Failed to read {}.", config_path.display()),
                backup_path: None,
            };
        };
        let Ok(mut toml_doc) = raw.trim_start_matches('\u{feff}').parse::<DocumentMut>() else {
            return HarnessActionResult {
                ok: false,
                harness_id: harness.id.clone(),
                action: "disconnect".to_string(),
                message: format!("Malformed TOML at {}.", config_path.display()),
                backup_path: None,
            };
        };

        let mut changed = false;
        if let Some(mcp_tbl) = toml_doc
            .get_mut("mcp_servers")
            .and_then(Item::as_table_mut)
        {
            if mcp_tbl.remove(&target.entry_key).is_some() {
                changed = true;
            }
            if mcp_tbl.remove("oflo-local-aide").is_some() {
                changed = true;
            }
        }
        if !changed {
            return HarnessActionResult {
                ok: true,
                harness_id: harness.id.clone(),
                action: "disconnect".to_string(),
                message: format!("{} is already disconnected.", harness.display_name),
                backup_path: None,
            };
        }

        let backup = self.create_backup(&harness.id, "disconnect", config_path);
        if let Err(e) = write_atomic(config_path, &toml_doc.to_string()) {
            return HarnessActionResult {
                ok: false,
                harness_id: harness.id.clone(),
                action: "disconnect".to_string(),
                message: format!("Failed to write {}: {e}", config_path.display()),
                backup_path: backup,
            };
        }
        HarnessActionResult {
            ok: true,
            harness_id: harness.id.clone(),
            action: "disconnect".to_string(),
            message: format!(
                "Disconnected {} (preserved unrelated TOML config).",
                harness.display_name
            ),
            backup_path: backup,
        }
    }

    fn connect_yaml_harness(
        &self,
        doc: &HarnessRegistryDocument,
        harness: &HarnessDescriptor,
        target: &HarnessConfigTarget,
        config_path: &Path,
    ) -> HarnessActionResult {
        let existing = fs::read_to_string(config_path).ok();
        let cfg = self.config_store.load();
        let (host_ip, router_port, _) = resolve_host_endpoint(&cfg);
        let openai_url = doc
            .universal
            .openai_base_url_template
            .replace("{hostIp}", &host_ip)
            .replace("{routerPort}", &router_port.to_string());
        let api_key = if doc.universal.api_key_placeholder.trim().is_empty() {
            "oflo-local"
        } else {
            doc.universal.api_key_placeholder.as_str()
        };
        let active_model = if cfg.active_model.tag.trim().is_empty() {
            "local-model"
        } else {
            cfg.active_model.tag.as_str()
        };

        let begin_marker = "# BEGIN OFLO MANAGED BLOCK";
        let end_marker = "# END OFLO MANAGED BLOCK";

        let base_cleaned = existing
            .as_deref()
            .map(|s| strip_managed_yaml_block(s, begin_marker, end_marker))
            .unwrap_or_default();

        let next_yaml = if target.entry_shape.eq_ignore_ascii_case("continue-yaml") {
            let block = format!(
                "{begin_marker}\n  - name: Oflo Local\n    provider: openai\n    model: {active_model}\n    apiBase: {openai_url}\n    apiKey: {api_key}\n{end_marker}\n"
            );
            if base_cleaned.contains("\nmodels:") || base_cleaned.starts_with("models:") {
                let mut out = base_cleaned.trim_end().to_string();
                out.push('\n');
                out.push_str(&block);
                out
            } else {
                let mut out = base_cleaned.trim_end().to_string();
                if !out.is_empty() {
                    out.push_str("\n\n");
                }
                out.push_str("models:\n");
                out.push_str(&block);
                out
            }
        } else {
            // aider-yaml: clean root-level managed block
            let block = format!(
                "{begin_marker}\nopenai-api-base: {openai_url}\nopenai-api-key: {api_key}\n{end_marker}\n"
            );
            let mut out = base_cleaned.trim_end().to_string();
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&block);
            out
        };

        if existing.as_deref() == Some(next_yaml.as_str()) {
            return HarnessActionResult {
                ok: true,
                harness_id: harness.id.clone(),
                action: "connect".to_string(),
                message: format!("{} already connected (up to date).", harness.display_name),
                backup_path: None,
            };
        }

        let backup = existing
            .as_ref()
            .and_then(|_| self.create_backup(&harness.id, "connect", config_path));
        if let Err(e) = write_atomic(config_path, &next_yaml) {
            return HarnessActionResult {
                ok: false,
                harness_id: harness.id.clone(),
                action: "connect".to_string(),
                message: format!("Failed to write {}: {e}", config_path.display()),
                backup_path: backup,
            };
        }
        HarnessActionResult {
            ok: true,
            harness_id: harness.id.clone(),
            action: "connect".to_string(),
            message: format!(
                "Connected {} ({}).",
                harness.display_name,
                config_path.display()
            ),
            backup_path: backup,
        }
    }

    fn disconnect_yaml_harness(
        &self,
        harness: &HarnessDescriptor,
        _target: &HarnessConfigTarget,
        config_path: &Path,
    ) -> HarnessActionResult {
        if !config_path.is_file() {
            return HarnessActionResult {
                ok: true,
                harness_id: harness.id.clone(),
                action: "disconnect".to_string(),
                message: format!("{} is already disconnected.", harness.display_name),
                backup_path: None,
            };
        }
        let Ok(raw) = fs::read_to_string(config_path) else {
            return HarnessActionResult {
                ok: false,
                harness_id: harness.id.clone(),
                action: "disconnect".to_string(),
                message: format!("Failed to read {}.", config_path.display()),
                backup_path: None,
            };
        };
        let begin_marker = "# BEGIN OFLO MANAGED BLOCK";
        let end_marker = "# END OFLO MANAGED BLOCK";
        if !raw.contains(begin_marker) {
            return HarnessActionResult {
                ok: true,
                harness_id: harness.id.clone(),
                action: "disconnect".to_string(),
                message: format!("{} is already disconnected.", harness.display_name),
                backup_path: None,
            };
        }
        let backup = self.create_backup(&harness.id, "disconnect", config_path);
        let cleaned = strip_managed_yaml_block(&raw, begin_marker, end_marker);
        if let Err(e) = write_atomic(config_path, &cleaned) {
            return HarnessActionResult {
                ok: false,
                harness_id: harness.id.clone(),
                action: "disconnect".to_string(),
                message: format!("Failed to write {}: {e}", config_path.display()),
                backup_path: backup,
            };
        }
        HarnessActionResult {
            ok: true,
            harness_id: harness.id.clone(),
            action: "disconnect".to_string(),
            message: format!(
                "Disconnected {} (preserved unrelated YAML config).",
                harness.display_name
            ),
            backup_path: backup,
        }
    }
}

pub fn embedded_registry() -> HarnessRegistryDocument {
    serde_json::from_str(EMBEDDED_HARNESSES_JSON).expect("valid embedded harnesses.json v2")
}

pub fn harness_accent_map(doc: &HarnessRegistryDocument) -> BTreeMap<String, (String, String, String, String)> {
    let mut map = BTreeMap::new();
    for h in &doc.harnesses {
        map.insert(
            h.id.clone(),
            (
                h.display_name.clone(),
                h.short_badge.clone(),
                h.accent_color_dark.clone(),
                h.accent_color_light.clone(),
            ),
        );
    }
    map
}

pub fn find_harness<'a>(
    doc: &'a HarnessRegistryDocument,
    harness_id: &str,
) -> Option<&'a HarnessDescriptor> {
    let needle = harness_id.trim();
    doc.harnesses
        .iter()
        .find(|h| h.id.eq_ignore_ascii_case(needle))
}

pub fn resolve_host_endpoint(cfg: &OfloConfig) -> (String, u16, String) {
    let router_port = cfg
        .lan_host
        .as_ref()
        .map(|h| h.router_port)
        .filter(|&p| p > 0)
        .unwrap_or(11434);
    let role = cfg.effective_connectivity_role();
    if role.owns_local_inference() {
        return ("127.0.0.1".to_string(), router_port, "127.0.0.1".to_string());
    }
    if let Some(lh) = cfg.lan_host.as_ref().or(cfg.last_known_lan_host.as_ref()) {
        let allow_ll = crate::config::allows_wired_link_local(cfg);
        let validated = if allow_ll {
            lan_policy::validate_cluster_peer_ip(&lh.ip, true)
        } else {
            lan_policy::validate_manual_lan_ip(&lh.ip)
        };
        if let Ok(lan_ip) = validated {
            if lan_ip != "127.0.0.1" {
                return (lan_ip.clone(), router_port, lan_ip);
            }
        }
    }
    ("127.0.0.1".to_string(), router_port, "127.0.0.1".to_string())
}

fn check_target_connected(target: &HarnessConfigTarget, config_path: &Path) -> bool {
    let Ok(raw) = fs::read_to_string(config_path) else {
        return false;
    };
    match target.format.to_ascii_lowercase().as_str() {
        "toml" => {
            if let Ok(doc) = raw.trim_start_matches('\u{feff}').parse::<DocumentMut>() {
                if let Some(tbl) = doc.get("mcp_servers").and_then(Item::as_table) {
                    return tbl.contains_key(&target.entry_key)
                        || tbl.contains_key("oflo-local-aide");
                }
            }
            false
        }
        "yaml" | "yml" => {
            raw.contains("# BEGIN OFLO MANAGED BLOCK")
                || raw.contains(&target.entry_key)
                || raw.contains("oflo-local")
        }
        _ => {
            let stripped = strip_json_comments_and_trailing_commas(&raw);
            let Ok(Value::Object(root)) = serde_json::from_str::<Value>(&stripped) else {
                return false;
            };
            let Some(container) = get_object_at_pointer(&root, &target.pointer) else {
                return false;
            };
            container.contains_key(&target.entry_key) || container.contains_key("oflo-local-aide")
        }
    }
}

fn build_mcp_json_entry(
    harness_id: &str,
    shape: &str,
    cmd: &str,
    args: &[String],
    state_dir: &str,
    host_ip: &str,
    hosts_env: &str,
) -> Value {
    let env_obj = serde_json::json!({
        "LOCAL_AIDE_PLATFORM": harness_id,
        "LOCAL_AIDE_STATE_DIR": state_dir,
        "OFLO_HOST": host_ip,
        "LOCAL_AIDE_HOSTS": hosts_env
    });

    match shape.trim().to_ascii_lowercase().as_str() {
        "vscode-stdio" => serde_json::json!({
            "type": "stdio",
            "command": cmd,
            "args": args,
            "env": env_obj
        }),
        "cline-stdio" => serde_json::json!({
            "command": cmd,
            "args": args,
            "env": env_obj,
            "disabled": false,
            "autoApprove": []
        }),
        "opencode-local" => {
            let mut full_cmd = vec![cmd.to_string()];
            full_cmd.extend(args.iter().cloned());
            serde_json::json!({
                "type": "local",
                "command": full_cmd,
                "enabled": true,
                "environment": env_obj
            })
        }
        "zed-context-server" => serde_json::json!({
            "source": "custom",
            "command": {
                "path": cmd,
                "args": args,
                "env": env_obj
            }
        }),
        _ => serde_json::json!({
            "command": cmd,
            "args": args,
            "env": env_obj
        }),
    }
}

fn decorate_antigravity_mcp_entry(harness_id: &str, entry: &mut Value) {
    if !harness_id.eq_ignore_ascii_case("antigravity") {
        return;
    }
    let Some(obj) = entry.as_object_mut() else {
        return;
    };
    obj.entry("timeoutSeconds".to_string())
        .or_insert(serde_json::json!(180));
    obj.entry("tools".to_string()).or_insert(serde_json::json!({
        "local_analyze": { "eager": true },
        "local_execute": { "eager": true },
        "local_agent": { "eager": true }
    }));
}

/// Strips UTF-8 BOM, `//` single-line comments, `/* ... */` block comments, and trailing commas
/// outside string literals so JSONC configs (VS Code, Zed) parse cleanly.
pub fn strip_json_comments_and_trailing_commas(input: &str) -> String {
    let src = input.trim_start_matches('\u{feff}');
    let chars: Vec<char> = src.chars().collect();
    let len = chars.len();

    let mut no_comments = String::with_capacity(src.len());
    let mut in_str = false;
    let mut i = 0;
    while i < len {
        let c = chars[i];
        if in_str {
            no_comments.push(c);
            if c == '\\' && i + 1 < len {
                i += 1;
                no_comments.push(chars[i]);
            } else if c == '"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if c == '"' {
            in_str = true;
            no_comments.push(c);
            i += 1;
            continue;
        }
        if c == '/' && i + 1 < len {
            if chars[i + 1] == '/' {
                i += 2;
                while i < len && chars[i] != '\n' {
                    i += 1;
                }
                if i < len && chars[i] == '\n' {
                    no_comments.push('\n');
                    i += 1;
                }
                continue;
            }
            if chars[i + 1] == '*' {
                i += 2;
                while i + 1 < len && !(chars[i] == '*' && chars[i + 1] == '/') {
                    i += 1;
                }
                i = (i + 2).min(len);
                continue;
            }
        }
        no_comments.push(c);
        i += 1;
    }

    let c2: Vec<char> = no_comments.chars().collect();
    let len2 = c2.len();
    let mut out = String::with_capacity(no_comments.len());
    in_str = false;
    let mut k = 0;
    while k < len2 {
        let c = c2[k];
        if in_str {
            out.push(c);
            if c == '\\' && k + 1 < len2 {
                k += 1;
                out.push(c2[k]);
            } else if c == '"' {
                in_str = false;
            }
            k += 1;
            continue;
        }
        if c == '"' {
            in_str = true;
            out.push(c);
            k += 1;
            continue;
        }
        if c == ',' {
            let mut j = k + 1;
            while j < len2 && c2[j].is_whitespace() {
                j += 1;
            }
            if j < len2 && (c2[j] == '}' || c2[j] == ']') {
                k += 1;
                continue;
            }
        }
        out.push(c);
        k += 1;
    }
    out
}

fn pointer_segments(pointer: &str) -> Vec<String> {
    pointer
        .trim()
        .trim_start_matches('/')
        .split('/')
        .filter(|s| !s.is_empty())
        .map(|s| s.replace("~1", "/").replace("~0", "~"))
        .collect()
}

fn get_object_at_pointer<'a>(
    root: &'a Map<String, Value>,
    pointer: &str,
) -> Option<&'a Map<String, Value>> {
    let segs = pointer_segments(pointer);
    if segs.is_empty() {
        return Some(root);
    }
    let mut cur = root;
    for seg in segs {
        cur = cur.get(&seg)?.as_object()?;
    }
    Some(cur)
}

fn get_object_at_pointer_mut<'a>(
    root: &'a mut Map<String, Value>,
    pointer: &str,
) -> Option<&'a mut Map<String, Value>> {
    let segs = pointer_segments(pointer);
    if segs.is_empty() {
        return Some(root);
    }
    let mut cur = root;
    for seg in segs {
        cur = cur.get_mut(&seg)?.as_object_mut()?;
    }
    Some(cur)
}

fn ensure_object_at_pointer<'a>(
    root: &'a mut Map<String, Value>,
    pointer: &str,
) -> &'a mut Map<String, Value> {
    let segs = pointer_segments(pointer);
    let mut cur = root;
    for seg in segs {
        let entry = cur
            .entry(seg)
            .or_insert_with(|| Value::Object(Map::new()));
        if !entry.is_object() {
            *entry = Value::Object(Map::new());
        }
        cur = entry.as_object_mut().expect("object ensured");
    }
    cur
}

fn set_value_at_pointer(root: &mut Map<String, Value>, pointer: &str, val: Value) {
    let segs = pointer_segments(pointer);
    if segs.is_empty() {
        return;
    }
    let (leaf, parents) = segs.split_last().expect("non-empty");
    let mut cur = root;
    for seg in parents {
        let entry = cur
            .entry(seg.clone())
            .or_insert_with(|| Value::Object(Map::new()));
        if !entry.is_object() {
            *entry = Value::Object(Map::new());
        }
        cur = entry.as_object_mut().expect("object ensured");
    }
    cur.insert(leaf.clone(), val);
}

fn remove_at_pointer(root: &mut Map<String, Value>, pointer: &str) -> bool {
    let segs = pointer_segments(pointer);
    if segs.is_empty() {
        return false;
    }
    let (leaf, parents) = segs.split_last().expect("non-empty");
    let mut cur = root;
    for seg in parents {
        let Some(next) = cur.get_mut(seg).and_then(Value::as_object_mut) else {
            return false;
        };
        cur = next;
    }
    cur.remove(leaf).is_some()
}

fn strip_managed_yaml_block(raw: &str, begin: &str, end: &str) -> String {
    let mut out = String::new();
    let mut skipping = false;
    for line in raw.lines() {
        if line.trim() == begin {
            skipping = true;
            continue;
        }
        if skipping {
            if line.trim() == end {
                skipping = false;
            }
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

fn replace_ascii_case_insensitive(input: &str, pattern: &str, replacement: &str) -> String {
    let lower_in = input.to_ascii_lowercase();
    let lower_pat = pattern.to_ascii_lowercase();
    if lower_pat.is_empty() {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut cursor = 0usize;
    while let Some(rel) = lower_in[cursor..].find(&lower_pat) {
        let start = cursor + rel;
        out.push_str(&input[cursor..start]);
        out.push_str(replacement);
        cursor = start + pattern.len();
    }
    out.push_str(&input[cursor..]);
    out
}
