use crate::config::{write_atomic, OfloConfigStore};
use crate::models::{
    DailyGitHubPoint, GitHubAuthMode, GitHubAuthState, GitHubCalendarDay, GitHubPrItem,
    GitHubPushItem, GitHubRepoStat, GitHubSnapshot, GitHubWindowStats, TimeWindow,
};
use crate::usage::is_date_in_window;
use chrono::{DateTime, Duration, Local, NaiveDate, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeviceFlowStartResponse {
    pub device_code: String,
    pub user_code: String,
    pub verification_uri: String,
    pub expires_in: u64,
    pub interval: u64,
}

impl std::fmt::Debug for DeviceFlowStartResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceFlowStartResponse")
            .field(
                "device_code",
                &crate::models::secret_debug_flag(&self.device_code),
            )
            .field("user_code", &self.user_code)
            .field("verification_uri", &self.verification_uri)
            .field("expires_in", &self.expires_in)
            .field("interval", &self.interval)
            .finish()
    }
}

/// Device-flow poll result. Authorized never carries the access token in-process
/// (it is persisted to DPAPI secrets only) so Debug/logs cannot print it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeviceFlowPollOutcome {
    Pending,
    SlowDown,
    Authorized { login: String },
    Expired,
    Denied,
    Error(String),
}

pub struct GitHubAuthService {
    config_store: Arc<OfloConfigStore>,
    oauth_base_url: String,
    api_base_url: String,
    client_id_override: Option<String>,
}

impl GitHubAuthService {
    pub fn new(config_store: Arc<OfloConfigStore>) -> Self {
        Self {
            config_store,
            oauth_base_url: "https://github.com".to_string(),
            api_base_url: "https://api.github.com".to_string(),
            client_id_override: None,
        }
    }

    pub fn with_endpoints(
        mut self,
        oauth_base_url: impl Into<String>,
        api_base_url: impl Into<String>,
    ) -> Self {
        self.oauth_base_url = oauth_base_url.into().trim_end_matches('/').to_string();
        self.api_base_url = api_base_url.into().trim_end_matches('/').to_string();
        self
    }

    pub fn with_client_id(mut self, client_id: impl Into<String>) -> Self {
        self.client_id_override = Some(client_id.into());
        self
    }

    pub fn resolve_oauth_client_id(&self) -> Option<String> {
        if let Some(ref c) = self.client_id_override {
            if !c.trim().is_empty() {
                return Some(c.trim().to_string());
            }
        }
        std::env::var("OFLO_GITHUB_CLIENT_ID")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    }

    pub fn is_gh_cli_available() -> bool {
        let mut cmd = Command::new("gh");
        cmd.arg("--version");
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        cmd.output().is_ok_and(|o| o.status.success())
    }

    pub fn read_gh_cli_token() -> Option<String> {
        let mut cmd = Command::new("gh");
        cmd.args(["auth", "token"]);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        let out = cmd.output().ok()?;
        if !out.status.success() {
            return None;
        }
        let tok = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if tok.is_empty() {
            None
        } else {
            Some(tok)
        }
    }

    /// Resolves the best active GitHub Bearer token: DPAPI stored token first, then `gh auth token`.
    pub fn resolve_access_token(&self) -> Option<(String, GitHubAuthMode)> {
        let sec = self.config_store.load_secrets();
        if !sec.github_access_token.trim().is_empty() {
            let mode = match sec.github_auth_mode.as_str() {
                "device_flow" => GitHubAuthMode::DeviceFlow,
                "gh_cli" => GitHubAuthMode::GhCli,
                _ => GitHubAuthMode::PersonalAccessToken,
            };
            return Some((sec.github_access_token.trim().to_string(), mode));
        }
        if let Some(tok) = Self::read_gh_cli_token() {
            return Some((tok, GitHubAuthMode::GhCli));
        }
        None
    }

    pub fn auth_state(&self) -> GitHubAuthState {
        let sec = self.config_store.load_secrets();
        let gh_avail = Self::is_gh_cli_available();
        let device_avail = self.resolve_oauth_client_id().is_some();

        if !sec.github_access_token.trim().is_empty() {
            let mode = match sec.github_auth_mode.as_str() {
                "device_flow" => GitHubAuthMode::DeviceFlow,
                "gh_cli" => GitHubAuthMode::GhCli,
                _ => GitHubAuthMode::PersonalAccessToken,
            };
            return GitHubAuthState {
                authenticated: true,
                mode,
                login: sec.github_login,
                device_flow_available: device_avail,
                gh_cli_available: gh_avail,
            };
        }
        if Self::read_gh_cli_token().is_some() {
            return GitHubAuthState {
                authenticated: true,
                mode: GitHubAuthMode::GhCli,
                login: sec.github_login,
                device_flow_available: device_avail,
                gh_cli_available: gh_avail,
            };
        }
        GitHubAuthState {
            authenticated: false,
            mode: GitHubAuthMode::SignedOut,
            login: String::new(),
            device_flow_available: device_avail,
            gh_cli_available: gh_avail,
        }
    }

    /// Saves a Personal Access Token into DPAPI secrets after verifying login against `GET /user`.
    pub async fn sign_in_with_pat(&self, pat: &str) -> Result<String, String> {
        let token = pat.trim();
        if token.is_empty() {
            return Err("Personal Access Token cannot be empty.".to_string());
        }
        let login = self.fetch_viewer_login(token).await?;
        let mut sec = self.config_store.load_secrets();
        sec.github_access_token = token.to_string();
        sec.github_auth_mode = "pat".to_string();
        sec.github_login = login.clone();
        self.config_store
            .save_secrets(&sec)
            .map_err(|e| format!("Failed to save DPAPI token: {e}"))?;
        Ok(login)
    }

    /// Imports an active `gh auth token` session into DPAPI secrets.
    pub async fn sync_from_gh_cli(&self) -> Result<String, String> {
        let token = Self::read_gh_cli_token()
            .ok_or_else(|| "GitHub CLI is not authenticated (run `gh auth login --web`).".to_string())?;
        let login = self.fetch_viewer_login(&token).await?;
        let mut sec = self.config_store.load_secrets();
        sec.github_access_token = token;
        sec.github_auth_mode = "gh_cli".to_string();
        sec.github_login = login.clone();
        self.config_store
            .save_secrets(&sec)
            .map_err(|e| format!("Failed to save DPAPI token: {e}"))?;
        Ok(login)
    }

    /// RFC 8628 OAuth Device Flow Step 1: requests `device_code` and `user_code`.
    pub async fn start_device_flow(&self) -> Result<DeviceFlowStartResponse, String> {
        let client_id = self.resolve_oauth_client_id().ok_or_else(|| {
            "OFLO_GITHUB_CLIENT_ID is not configured; use `gh auth login --web` or DPAPI PAT."
                .to_string()
        })?;
        let client = github_http_client()?;
        let url = format!("{}/login/device/code", self.oauth_base_url);
        let resp = client
            .post(&url)
            .header("Accept", "application/json")
            .form(&[("client_id", client_id.as_str()), ("scope", "read:user repo")])
            .send()
            .await
            .map_err(|e| format!("Device flow start failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("GitHub device flow HTTP {}", resp.status()));
        }
        let v: Value = resp
            .json()
            .await
            .map_err(|e| format!("Invalid device flow JSON: {e}"))?;
        Ok(DeviceFlowStartResponse {
            device_code: v
                .get("device_code")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            user_code: v
                .get("user_code")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            verification_uri: v
                .get("verification_uri")
                .and_then(Value::as_str)
                .unwrap_or("https://github.com/login/device")
                .to_string(),
            expires_in: v.get("expires_in").and_then(Value::as_u64).unwrap_or(900),
            interval: v.get("interval").and_then(Value::as_u64).unwrap_or(5),
        })
    }

    /// RFC 8628 OAuth Device Flow Step 2: polls for access token and persists to DPAPI on authorization.
    pub async fn poll_device_flow(&self, device_code: &str) -> DeviceFlowPollOutcome {
        let Some(client_id) = self.resolve_oauth_client_id() else {
            return DeviceFlowPollOutcome::Error("OFLO_GITHUB_CLIENT_ID not set".to_string());
        };
        let Ok(client) = github_http_client() else {
            return DeviceFlowPollOutcome::Error("HTTP client build error".to_string());
        };
        let url = format!("{}/login/oauth/access_token", self.oauth_base_url);
        let resp = match client
            .post(&url)
            .header("Accept", "application/json")
            .form(&[
                ("client_id", client_id.as_str()),
                ("device_code", device_code),
                ("grant_type", "urn:ietf:params:oauth:grant-type:device_code"),
            ])
            .send()
            .await
        {
            Ok(r) => r,
            Err(e) => return DeviceFlowPollOutcome::Error(e.to_string()),
        };

        let Ok(v) = resp.json::<Value>().await else {
            return DeviceFlowPollOutcome::Error("Invalid device poll JSON".to_string());
        };

        if let Some(tok) = v
            .get("access_token")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        {
            let login = self
                .fetch_viewer_login(tok)
                .await
                .unwrap_or_else(|_| "github-user".to_string());
            let mut sec = self.config_store.load_secrets();
            sec.github_access_token = tok.to_string();
            sec.github_auth_mode = "device_flow".to_string();
            sec.github_login = login.clone();
            let _ = self.config_store.save_secrets(&sec);
            return DeviceFlowPollOutcome::Authorized { login };
        }

        match v.get("error").and_then(Value::as_str).unwrap_or("") {
            "authorization_pending" => DeviceFlowPollOutcome::Pending,
            "slow_down" => DeviceFlowPollOutcome::SlowDown,
            "expired_token" => DeviceFlowPollOutcome::Expired,
            "access_denied" => DeviceFlowPollOutcome::Denied,
            other => DeviceFlowPollOutcome::Error(format!("GitHub OAuth error: {other}")),
        }
    }

    pub fn sign_out(&self) -> std::io::Result<()> {
        let mut sec = self.config_store.load_secrets();
        sec.github_access_token.clear();
        sec.github_auth_mode.clear();
        sec.github_login.clear();
        self.config_store.save_secrets(&sec)
    }

    pub async fn fetch_viewer_login(&self, token: &str) -> Result<String, String> {
        let client = github_http_client()?;
        let url = format!("{}/user", self.api_base_url);
        let resp = client
            .get(&url)
            .bearer_auth(token)
            .send()
            .await
            .map_err(|e| format!("GitHub /user request failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("GitHub token rejected (HTTP {})", resp.status()));
        }
        let v: Value = resp
            .json()
            .await
            .map_err(|e| format!("Invalid GitHub /user JSON: {e}"))?;
        v.get("login")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .ok_or_else(|| "GitHub /user response missing login".to_string())
    }
}

pub struct GitHubCollector {
    cache_path: PathBuf,
    auth: Arc<GitHubAuthService>,
    api_base_url: String,
}

impl GitHubCollector {
    pub fn new(config_store: Arc<OfloConfigStore>, auth: Arc<GitHubAuthService>) -> Self {
        Self {
            cache_path: config_store.state_dir().join("github-cache.json"),
            auth,
            api_base_url: "https://api.github.com".to_string(),
        }
    }

    pub fn with_api_base_url(mut self, url: impl Into<String>) -> Self {
        self.api_base_url = url.into().trim_end_matches('/').to_string();
        self
    }

    pub fn load_cache(&self) -> Option<GitHubSnapshot> {
        let raw = fs::read_to_string(&self.cache_path).ok()?;
        let mut snap: GitHubSnapshot = serde_json::from_str(raw.trim_start_matches('\u{feff}')).ok()?;
        snap.is_from_cache = true;
        Some(snap)
    }

    pub fn save_cache(&self, snap: &GitHubSnapshot) {
        if let Ok(json) = serde_json::to_string_pretty(snap) {
            let _ = write_atomic(&self.cache_path, &(json + "\n"));
        }
    }

    /// Direct HTTPS GraphQL + REST collection using the active GitHub Bearer token (zero `gh.exe` required!).
    pub async fn refresh(&self) -> GitHubSnapshot {
        let Some((token, _)) = self.auth.resolve_access_token() else {
            let mut base = self.load_cache().unwrap_or_default();
            base.is_from_cache = true;
            base.error = Some("Not signed in to GitHub.".to_string());
            return base;
        };

        let now = Utc::now();
        let from_iso = (now - Duration::days(364))
            .format("%Y-%m-%dT%H:%M:%SZ")
            .to_string();
        let to_iso = now.format("%Y-%m-%dT%H:%M:%SZ").to_string();

        let query = r#"
query($from: DateTime!, $to: DateTime!) {
  viewer {
    login
    contributionsCollection(from: $from, to: $to) {
      totalCommitContributions
      totalPullRequestContributions
      contributionCalendar { weeks { contributionDays { date contributionCount } } }
      commitContributionsByRepository(maxRepositories: 40) {
        repository { nameWithOwner pushedAt }
        contributions(first: 100) { nodes { commitCount occurredAt } }
      }
    }
    pullRequests(first: 100, orderBy: {field: CREATED_AT, direction: DESC}) {
      nodes { number title state createdAt mergedAt url repository { nameWithOwner } }
    }
  }
}
"#;

        let res = async {
            let client = github_http_client()?;
            let gql_resp = client
                .post(format!("{}/graphql", self.api_base_url))
                .bearer_auth(&token)
                .json(&serde_json::json!({
                    "query": query,
                    "variables": { "from": from_iso, "to": to_iso }
                }))
                .send()
                .await
                .map_err(|e| e.to_string())?;
            if !gql_resp.status().is_success() {
                return Err(format!("GitHub GraphQL HTTP {}", gql_resp.status()));
            }
            let gql_json = gql_resp.text().await.map_err(|e| e.to_string())?;
            let login = extract_login_from_gql(&gql_json)
                .ok_or_else(|| "GitHub GraphQL response missing viewer.login".to_string())?;

            let events_json = match client
                .get(format!("{}/users/{login}/events?per_page=100", self.api_base_url))
                .bearer_auth(&token)
                .send()
                .await
            {
                Ok(r) if r.status().is_success() => r.text().await.unwrap_or_default(),
                _ => "[]".to_string(),
            };

            parse_github_payloads(&gql_json, &events_json, now)
        }
        .await;

        match res {
            Ok(snap) => {
                self.save_cache(&snap);
                snap
            }
            Err(err) => {
                let mut fallback = self.load_cache().unwrap_or_default();
                fallback.is_from_cache = true;
                fallback.error = Some(err);
                fallback
            }
        }
    }
}

pub fn parse_github_payloads(
    gql_json: &str,
    events_json: &str,
    now_utc: DateTime<Utc>,
) -> Result<GitHubSnapshot, String> {
    let gql: Value = serde_json::from_str(gql_json).map_err(|e| e.to_string())?;
    let viewer = gql
        .get("data")
        .and_then(|d| d.get("viewer"))
        .ok_or_else(|| "Missing data.viewer".to_string())?;
    let login = viewer
        .get("login")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let contrib = viewer
        .get("contributionsCollection")
        .ok_or_else(|| "Missing contributionsCollection".to_string())?;

    let annual_commits = contrib
        .get("totalCommitContributions")
        .and_then(Value::as_i64)
        .unwrap_or(0) as i32;

    let mut daily_cal: BTreeMap<NaiveDate, i32> = BTreeMap::new();
    if let Some(weeks) = contrib
        .get("contributionCalendar")
        .and_then(|c| c.get("weeks"))
        .and_then(Value::as_array)
    {
        for w in weeks {
            if let Some(days) = w.get("contributionDays").and_then(Value::as_array) {
                for d in days {
                    let ds = d.get("date").and_then(Value::as_str).unwrap_or("");
                    let cnt = d
                        .get("contributionCount")
                        .and_then(Value::as_i64)
                        .unwrap_or(0) as i32;
                    if let Ok(day) = NaiveDate::parse_from_str(ds, "%Y-%m-%d") {
                        daily_cal.insert(day, cnt);
                    }
                }
            }
        }
    }

    type RepoCommitTuple = (String, DateTime<Utc>, i32, Option<DateTime<Utc>>);
    let mut repo_commits: Vec<RepoCommitTuple> = Vec::new();
    if let Some(by_repo) = contrib
        .get("commitContributionsByRepository")
        .and_then(Value::as_array)
    {
        for entry in by_repo {
            let repo_name = entry
                .get("repository")
                .and_then(|r| r.get("nameWithOwner"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let last_pushed = entry
                .get("repository")
                .and_then(|r| r.get("pushedAt"))
                .and_then(Value::as_str)
                .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
                .map(|d| d.with_timezone(&Utc));
            if let Some(nodes) = entry
                .get("contributions")
                .and_then(|c| c.get("nodes"))
                .and_then(Value::as_array)
            {
                for n in nodes {
                    let cnt = n.get("commitCount").and_then(Value::as_i64).unwrap_or(0) as i32;
                    if let Some(occ) = n
                        .get("occurredAt")
                        .and_then(Value::as_str)
                        .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
                        .map(|d| d.with_timezone(&Utc))
                    {
                        repo_commits.push((repo_name.clone(), occ, cnt, last_pushed));
                    }
                }
            }
        }
    }

    let mut prs = Vec::new();
    if let Some(pr_nodes) = viewer
        .get("pullRequests")
        .and_then(|p| p.get("nodes"))
        .and_then(Value::as_array)
    {
        for p in pr_nodes {
            let repo_name = p
                .get("repository")
                .and_then(|r| r.get("nameWithOwner"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let number = p.get("number").and_then(Value::as_i64).unwrap_or(0) as i32;
            let title = p
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let state = p
                .get("state")
                .and_then(Value::as_str)
                .unwrap_or("OPEN")
                .to_string();
            let created_utc = p
                .get("createdAt")
                .and_then(Value::as_str)
                .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
                .map(|d| d.with_timezone(&Utc))
                .unwrap_or(now_utc);
            let merged_utc = p
                .get("mergedAt")
                .and_then(Value::as_str)
                .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
                .map(|d| d.with_timezone(&Utc));
            let url = p
                .get("url")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            prs.push(GitHubPrItem {
                repo_name,
                number,
                title,
                state,
                created_utc,
                merged_utc,
                url,
            });
        }
    }

    let mut pushes = Vec::new();
    if let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(events_json) {
        for ev in arr {
            if ev.get("type").and_then(Value::as_str) != Some("PushEvent") {
                continue;
            }
            let repo_name = ev
                .get("repo")
                .and_then(|r| r.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let Some(ts) = ev
                .get("created_at")
                .and_then(Value::as_str)
                .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
                .map(|d| d.with_timezone(&Utc))
            else {
                continue;
            };
            let pay = ev.get("payload");
            let branch = pay
                .and_then(|p| p.get("ref"))
                .and_then(Value::as_str)
                .map(|r| r.replace("refs/heads/", ""))
                .unwrap_or_else(|| "main".to_string());
            let commit_count = pay
                .and_then(|p| p.get("size"))
                .and_then(Value::as_i64)
                .unwrap_or(1)
                .max(1) as i32;
            let head_message = pay
                .and_then(|p| p.get("commits"))
                .and_then(Value::as_array)
                .and_then(|c| c.last())
                .and_then(|c| c.get("message"))
                .and_then(Value::as_str)
                .and_then(|m| m.lines().next())
                .unwrap_or("Push")
                .to_string();
            pushes.push(GitHubPushItem {
                repo_name,
                branch,
                commit_count,
                head_message,
                timestamp_utc: ts,
            });
        }
    }

    let today_local = now_utc.with_timezone(&Local).date_naive();
    let mut by_window = BTreeMap::new();
    for w in TimeWindow::ALL {
        by_window.insert(
            w,
            build_gh_window_stats(
                w,
                today_local,
                annual_commits,
                &daily_cal,
                &repo_commits,
                &prs,
                &pushes,
            ),
        );
    }

    let contribution_calendar: Vec<GitHubCalendarDay> = daily_cal
        .iter()
        .map(|(&date, &count)| GitHubCalendarDay { date, count })
        .collect();
    let total_year_contributions: i32 = daily_cal.values().sum();

    prs.sort_by_key(|a| std::cmp::Reverse(a.created_utc));
    prs.truncate(25);
    pushes.sort_by_key(|a| std::cmp::Reverse(a.timestamp_utc));
    pushes.truncate(25);

    Ok(GitHubSnapshot {
        account_login: login,
        last_refreshed_utc: Some(now_utc),
        is_from_cache: false,
        error: None,
        by_window,
        recent_prs: prs,
        recent_pushes: pushes,
        contribution_calendar,
        total_year_contributions,
    })
}

type RepoCommitEntry = (String, DateTime<Utc>, i32, Option<DateTime<Utc>>);

fn build_gh_window_stats(
    window: TimeWindow,
    today_local: NaiveDate,
    annual_commits: i32,
    calendar: &BTreeMap<NaiveDate, i32>,
    repo_commits: &[RepoCommitEntry],
    prs: &[GitHubPrItem],
    pushes: &[GitHubPushItem],
) -> GitHubWindowStats {
    let in_win = |ts: DateTime<Utc>| {
        is_date_in_window(ts.with_timezone(&Local).date_naive(), today_local, window)
    };

    let win_pushes: Vec<&GitHubPushItem> =
        pushes.iter().filter(|p| in_win(p.timestamp_utc)).collect();
    let win_commits: Vec<&RepoCommitEntry> =
        repo_commits.iter().filter(|c| in_win(c.1)).collect();
    let win_prs_open: Vec<&GitHubPrItem> = prs.iter().filter(|p| in_win(p.created_utc)).collect();
    let win_prs_merged: Vec<&GitHubPrItem> = prs
        .iter()
        .filter(|p| p.merged_utc.is_some_and(in_win))
        .collect();

    let repo_sum: i32 = win_commits.iter().map(|c| c.2).sum();
    let push_sum: i32 = win_pushes.iter().map(|p| p.commit_count).sum();
    let commits = if window == TimeWindow::AllTime {
        annual_commits.max(repo_sum)
    } else {
        repo_sum.max(push_sum)
    };

    #[derive(Default)]
    struct Acc {
        commits: i32,
        pushes: i32,
        opened: i32,
        merged: i32,
        last: Option<DateTime<Utc>>,
    }
    let mut repo_map: BTreeMap<String, Acc> = BTreeMap::new();
    for (repo, occ, cnt, _) in &win_commits {
        let e = repo_map.entry(repo.clone()).or_default();
        e.commits += cnt;
        if e.last.is_none_or(|p| *occ > p) {
            e.last = Some(*occ);
        }
    }
    for p in &win_pushes {
        let e = repo_map.entry(p.repo_name.clone()).or_default();
        e.pushes += 1;
        if e.last.is_none_or(|prev| p.timestamp_utc > prev) {
            e.last = Some(p.timestamp_utc);
        }
    }
    for pr in &win_prs_open {
        let e = repo_map.entry(pr.repo_name.clone()).or_default();
        e.opened += 1;
        if e.last.is_none_or(|prev| pr.created_utc > prev) {
            e.last = Some(pr.created_utc);
        }
    }
    for pr in &win_prs_merged {
        let e = repo_map.entry(pr.repo_name.clone()).or_default();
        e.merged += 1;
    }

    let mut top_repos: Vec<GitHubRepoStat> = repo_map
        .into_iter()
        .map(|(name, a)| GitHubRepoStat {
            name_with_owner: name,
            commits: a.commits,
            pushes: a.pushes,
            prs_opened: a.opened,
            prs_merged: a.merged,
            last_pushed_utc: a.last,
        })
        .collect();
    top_repos.sort_by(|a, b| {
        b.commits
            .cmp(&a.commits)
            .then_with(|| (b.prs_opened + b.prs_merged).cmp(&(a.prs_opened + a.prs_merged)))
            .then_with(|| b.pushes.cmp(&a.pushes))
    });
    top_repos.truncate(12);

    let days = match window {
        TimeWindow::Today => 1,
        TimeWindow::Days7 => 7,
        TimeWindow::Days30 | TimeWindow::AllTime => 30,
    };
    let mut daily_cadence = Vec::with_capacity(days);
    for i in (0..days).rev() {
        let d = today_local - Duration::days(i as i64);
        let d_commits = calendar.get(&d).copied().unwrap_or(0);
        let d_pushes = win_pushes
            .iter()
            .filter(|p| p.timestamp_utc.with_timezone(&Local).date_naive() == d)
            .count() as i32;
        let d_open = prs
            .iter()
            .filter(|p| p.created_utc.with_timezone(&Local).date_naive() == d)
            .count() as i32;
        let d_merged = prs
            .iter()
            .filter(|p| {
                p.merged_utc
                    .is_some_and(|m| m.with_timezone(&Local).date_naive() == d)
            })
            .count() as i32;
        daily_cadence.push(DailyGitHubPoint {
            local_date: d,
            commits: d_commits,
            pushes: d_pushes,
            prs_opened: d_open,
            prs_merged: d_merged,
        });
    }

    GitHubWindowStats {
        window,
        pushes: win_pushes.len() as i32,
        commits,
        prs_opened: win_prs_open.len() as i32,
        prs_merged: win_prs_merged.len() as i32,
        top_repos,
        daily_cadence,
    }
}

fn extract_login_from_gql(gql_json: &str) -> Option<String> {
    let v: Value = serde_json::from_str(gql_json).ok()?;
    v.get("data")?
        .get("viewer")?
        .get("login")?
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
}

fn github_http_client() -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .user_agent("Oflo-Desktop/2.0")
        .timeout(std::time::Duration::from_secs(15))
        .build()
        .map_err(|e| e.to_string())
}
