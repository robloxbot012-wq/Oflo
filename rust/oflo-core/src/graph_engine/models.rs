use serde::{Deserialize, Deserializer, Serialize};
use std::collections::BTreeMap;

fn de_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    T: Default + Deserialize<'de>,
    D: Deserializer<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

fn de_null_weight<'de, D>(deserializer: D) -> Result<f32, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<f32>::deserialize(deserializer)?.unwrap_or(1.0))
}

fn default_weight() -> f32 {
    1.0
}

fn default_max_symbols() -> usize {
    160
}

fn default_max_logs() -> usize {
    120
}

fn default_window_minutes() -> u64 {
    1440
}

#[derive(Debug, Clone, Deserialize)]
pub struct RawGraphFile {
    #[serde(default, deserialize_with = "de_null_default")]
    pub nodes: Vec<RawGraphNode>,
    #[serde(default, alias = "edges", deserialize_with = "de_null_default")]
    pub links: Vec<RawGraphLink>,
    #[serde(default, deserialize_with = "de_null_default")]
    pub built_at_commit: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RawGraphNode {
    #[serde(default, deserialize_with = "de_null_default")]
    pub id: String,
    #[serde(default, deserialize_with = "de_null_default")]
    pub label: String,
    #[serde(default)]
    pub community: Option<i32>,
    #[serde(default, deserialize_with = "de_null_default")]
    pub community_name: String,
    #[serde(default, deserialize_with = "de_null_default")]
    pub source_file: String,
    #[serde(default, deserialize_with = "de_null_default")]
    pub source_location: String,
    #[serde(default, deserialize_with = "de_null_default")]
    pub file_type: String,
    #[serde(default, rename = "_callable", deserialize_with = "de_null_default")]
    pub callable: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RawGraphLink {
    #[serde(default, deserialize_with = "de_null_default")]
    pub source: String,
    #[serde(default, deserialize_with = "de_null_default")]
    pub target: String,
    #[serde(default, deserialize_with = "de_null_default")]
    pub relation: String,
    #[serde(default, deserialize_with = "de_null_default")]
    pub confidence: String,
    #[serde(default = "default_weight", deserialize_with = "de_null_weight")]
    pub weight: f32,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct RawAutoStats {
    #[serde(default, deserialize_with = "de_null_default")]
    pub code_files: usize,
    #[serde(default, deserialize_with = "de_null_default")]
    pub nodes: usize,
    #[serde(default, deserialize_with = "de_null_default")]
    pub edges: usize,
    #[serde(default, deserialize_with = "de_null_default")]
    pub communities: usize,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct RawAutoState {
    #[serde(default, deserialize_with = "de_null_default")]
    pub repo_root: String,
    #[serde(default, deserialize_with = "de_null_default")]
    pub repo_name: String,
    #[serde(default, deserialize_with = "de_null_default")]
    pub revision: u64,
    #[serde(default, deserialize_with = "de_null_default")]
    pub structural_hash: String,
    #[serde(default, deserialize_with = "de_null_default")]
    pub updated_at: f64,
    #[serde(default, deserialize_with = "de_null_default")]
    pub stats: RawAutoStats,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TouchedFileInput {
    pub path: String,
    #[serde(default)]
    pub kind: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GraphProjectionRequest {
    #[serde(default)]
    pub expanded_communities: Vec<i32>,
    #[serde(default)]
    pub search_query: String,
    #[serde(default)]
    pub touched_files: Vec<TouchedFileInput>,
    #[serde(default)]
    pub touched_only: bool,
    #[serde(default)]
    pub force_reload: bool,
    #[serde(default = "default_max_symbols")]
    pub max_symbols_per_community: usize,
}

impl Default for GraphProjectionRequest {
    fn default() -> Self {
        Self {
            expanded_communities: Vec::new(),
            search_query: String::new(),
            touched_files: Vec::new(),
            touched_only: false,
            force_reload: false,
            max_symbols_per_community: default_max_symbols(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct GraphStatsDto {
    pub total_nodes: usize,
    pub total_edges: usize,
    pub total_communities: usize,
    pub code_files: usize,
    pub visible_communities: usize,
    pub visible_symbols: usize,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CommunityNodeDto {
    pub id: i32,
    pub name: String,
    pub node_count: usize,
    pub file_count: usize,
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub expanded: bool,
    pub touched_by_chat: bool,
    pub touch_kind: String,
    pub touched_count: usize,
    pub search_matched: bool,
    pub top_files: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CommunityEdgeDto {
    pub source_id: i32,
    pub target_id: i32,
    pub weight: u32,
    pub touched: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SymbolNodeDto {
    pub id: String,
    pub label: String,
    pub community_id: i32,
    pub source_file: String,
    pub source_location: String,
    pub file_type: String,
    pub callable: bool,
    pub x: f32,
    pub y: f32,
    pub degree: u32,
    pub touched_by_chat: bool,
    pub touch_kind: String,
    pub search_matched: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SymbolEdgeDto {
    pub source_id: String,
    pub target_id: String,
    pub relation: String,
    pub weight: f32,
    pub touched: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GraphProjectionDto {
    pub ok: bool,
    pub status: String,
    pub error: Option<String>,
    pub repo_root: String,
    pub repo_name: String,
    pub revision: u64,
    pub structural_hash: String,
    pub updated_at_unix: f64,
    pub delta_summary: String,
    pub graph_html_exists: bool,
    pub graph_html_path: String,
    pub stats: GraphStatsDto,
    pub communities: Vec<CommunityNodeDto>,
    pub community_edges: Vec<CommunityEdgeDto>,
    pub expanded_nodes: Vec<SymbolNodeDto>,
    pub expanded_edges: Vec<SymbolEdgeDto>,
    pub matched_count: usize,
    pub touched_node_count: usize,
    pub compute_ms: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TelemetryConfig {
    pub local_aide_state_dir: String,
    pub graphify_home_dir: String,
    pub antigravity_brain_dir: String,
    #[serde(default = "default_max_logs")]
    pub max_log_lines: usize,
    #[serde(default = "default_window_minutes")]
    pub window_minutes: u64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ActiveChatInput {
    pub chat_id: String,
    pub host: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub workspace_root: String,
    #[serde(default)]
    pub transcript_path: String,
    #[serde(default)]
    pub is_active: bool,
    #[serde(default)]
    pub last_modified_ms: i64,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct TelemetryPollRequest {
    #[serde(default)]
    pub now_unix_ms: i64,
    #[serde(default)]
    pub chats: Vec<ActiveChatInput>,
}

#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct CircuitBreakerDto {
    pub state: String,
    pub consecutive_failures: u32,
    pub remaining_sec: i64,
    pub last_error: String,
}

#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct HookBlockSummaryDto {
    pub ts: String,
    pub hook: String,
    pub platform: String,
    pub tool: String,
    pub target: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct SupervisorRollupDto {
    pub total_hook_blocks: u64,
    pub blocks_by_hook: BTreeMap<String, u64>,
    pub last_hook_block: Option<HookBlockSummaryDto>,
    pub last_hook_age_sec: i64,
    pub local_aide_circuit: CircuitBreakerDto,
    pub active_model_version: String,
    pub active_model_name: String,
    pub active_model_digest: String,
    pub tool_cache_files: u64,
    pub tool_cache_bytes: u64,
    pub slot_locks_active: Vec<u8>,
}

#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ZeroLlmRollupDto {
    pub parser_calls: u64,
    pub parser_tokens_saved: u64,
    pub skeleton_calls: u64,
    pub repomap_calls: u64,
    pub read_smart_zero_llm_calls: u64,
    pub fast_direct_calls: u64,
    pub triage_direct_calls: u64,
    pub post_compress_calls: u64,
    pub cache_hits: u64,
    pub total_local_calls: u64,
    pub graphify_queried_sessions: u64,
    pub graphify_full_reads: u64,
    pub hook_offloads: u64,
}

#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct LocalAgentFileDto {
    pub job_id: String,
    pub label: String,
    pub name: String,
    pub status: String,
    pub slot: u8,
    pub step: u32,
    pub max_steps: u32,
    pub last_action: String,
    pub recent_actions: Vec<String>,
    pub files_changed: Vec<String>,
    pub workspace: String,
    pub caller_harness: String,
    pub caller_model: String,
    pub caller_chat_id: String,
    pub tokens_per_sec: f64,
    pub duration_ms: u64,
    pub error: String,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct GraphifySessionDto {
    pub host: String,
    pub conversation_id: String,
    pub repo_root: String,
    pub seed_injected: bool,
    pub last_seen_revision: u64,
    pub turn_full_code_reads: u64,
    pub turn_graph_queried: bool,
    pub updated_at: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct TerminalLogDto {
    pub ts_utc: String,
    pub hhmmss: String,
    pub tier: String,
    pub actor: String,
    pub action: String,
    pub target: String,
    pub detail: String,
    pub severity: String,
    pub host: String,
    pub chat_id: String,
    #[serde(default)]
    pub caller_model: String,
}

#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct PerChatTelemetryDto {
    pub chat_id: String,
    pub host: String,
    pub model_id: String,
    pub current_focus: String,
    pub current_step_title: String,
    pub steps_done: u32,
    pub steps_total: u32,
    pub input_tokens: u64,
    pub cache_read_tokens: u64,
    pub output_tokens: u64,
    pub turns: u32,
    pub local_aide_calls: u32,
    pub cloud_subagent_calls: u32,
    pub compressed_outputs: u32,
    pub last_activity_utc: String,
    pub touched_files: Vec<TouchedFileInput>,
    pub graphify_session: Option<GraphifySessionDto>,
    pub referenced_job_ids: Vec<String>,
    pub session_logs: Vec<TerminalLogDto>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TelemetryRollupDto {
    pub ok: bool,
    pub polled_at_unix_ms: i64,
    pub supervisor: SupervisorRollupDto,
    pub zero_llm: ZeroLlmRollupDto,
    pub local_agents: Vec<LocalAgentFileDto>,
    pub graphify_sessions: Vec<GraphifySessionDto>,
    pub per_chat: Vec<PerChatTelemetryDto>,
    pub fleet_logs: Vec<TerminalLogDto>,
}
