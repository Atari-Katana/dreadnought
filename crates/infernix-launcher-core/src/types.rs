//! Serializable domain records, settings, library, instance, download, telemetry, and usage types.

use serde::{Deserialize, Serialize};

pub type UnixMs = u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnknownModelPolicy {
    #[default]
    Loaded,
    Reject,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelRoute {
    pub pattern: String,
    pub target: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApiKeyScope {
    Api,
    Admin,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApiKeyRecord {
    pub id: String,
    pub name: String,
    pub prefix: String,
    pub scope: ApiKeyScope,
    pub sha256_hex: String,
    pub created_at: UnixMs,
    pub last_used_at: Option<UnixMs>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApiKeyInfo {
    pub id: String,
    pub name: String,
    pub prefix: String,
    pub scope: ApiKeyScope,
    pub created_at: UnixMs,
    pub last_used_at: Option<UnixMs>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreatedApiKey {
    pub id: String,
    pub name: String,
    pub prefix: String,
    pub scope: ApiKeyScope,
    pub key: String,
    pub created_at: UnixMs,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Settings {
    pub host: String,
    pub port: u16,
    pub cors: bool,
    pub allow_remote_admin: bool,
    pub serve_executable: String,
    pub model_dirs: Vec<String>,
    pub scan_depth: u32,
    pub download_dir: String,
    pub child_port: u16,
    pub drain_timeout_s: u32,
    pub load_timeout_s: u32,
    pub stop_timeout_s: u32,
    pub idle_unload_min: u32,
    pub model_routes: Vec<ModelRoute>,
    pub pin_loaded: bool,
    pub llamacpp_api: bool,
    pub unknown_model: UnknownModelPolicy,
    pub default_model: Option<String>,
    pub autoload: bool,
    pub download_connections: u32,
    pub verify_downloads: bool,
    pub hf_token: String,
    pub open_browser: bool,
    pub persist_prefix_cache: bool,
    pub log_dir: String,
    pub log_bodies: bool,
    pub watchdog: bool,
    pub restart_on_failure: bool,
    pub hang_timeout_s: u32,
    pub stall_timeout_s: u32,
    pub load_ram_floor_mib: u32,
}

impl Default for Settings {
    fn default() -> Self {
        let lt = &infernix_core::tuning::active_tuning().launcher;
        Self {
            host: lt.default_host.clone(),
            port: lt.default_port,
            cors: true,
            allow_remote_admin: false,
            serve_executable: String::new(),
            model_dirs: Vec::new(),
            scan_depth: lt.scan_depth,
            download_dir: String::new(),
            child_port: 0,
            drain_timeout_s: lt.drain_timeout_s,
            load_timeout_s: lt.load_timeout_s,
            stop_timeout_s: lt.stop_timeout_s,
            idle_unload_min: 0,
            model_routes: Vec::new(),
            pin_loaded: false,
            llamacpp_api: false,
            unknown_model: UnknownModelPolicy::Loaded,
            default_model: None,
            autoload: false,
            download_connections: lt.download_connections,
            verify_downloads: true,
            hf_token: String::new(),
            open_browser: true,
            persist_prefix_cache: true,
            log_dir: String::new(),
            log_bodies: false,
            watchdog: true,
            restart_on_failure: true,
            hang_timeout_s: lt.hang_timeout_s,
            stall_timeout_s: lt.stall_timeout_s,
            load_ram_floor_mib: lt.load_ram_floor_mib,
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct SettingsPatch {
    pub host: Option<String>,
    pub port: Option<u16>,
    pub cors: Option<bool>,
    pub allow_remote_admin: Option<bool>,
    pub serve_executable: Option<String>,
    pub model_dirs: Option<Vec<String>>,
    pub scan_depth: Option<u32>,
    pub download_dir: Option<String>,
    pub child_port: Option<u16>,
    pub drain_timeout_s: Option<u32>,
    pub load_timeout_s: Option<u32>,
    pub stop_timeout_s: Option<u32>,
    pub idle_unload_min: Option<u32>,
    pub model_routes: Option<Vec<ModelRoute>>,
    pub pin_loaded: Option<bool>,
    pub llamacpp_api: Option<bool>,
    pub unknown_model: Option<UnknownModelPolicy>,
    pub default_model: Option<Option<String>>,
    pub autoload: Option<bool>,
    pub download_connections: Option<u32>,
    pub verify_downloads: Option<bool>,
    pub hf_token: Option<String>,
    pub open_browser: Option<bool>,
    pub persist_prefix_cache: Option<bool>,
    pub log_dir: Option<String>,
    pub log_bodies: Option<bool>,
    pub watchdog: Option<bool>,
    pub restart_on_failure: Option<bool>,
    pub hang_timeout_s: Option<u32>,
    pub stall_timeout_s: Option<u32>,
    pub load_ram_floor_mib: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnvVar {
    pub name: String,
    pub value: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactKind {
    Model,
    Drafter,
    Ngram,
    Adapter,
    Sidecar,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactEntry {
    pub key: String,
    pub path: String,
    pub name: String,
    pub size_bytes: u64,
    pub arch: Option<String>,
    pub family: String,
    pub kind: ArtifactKind,
    pub has_tokenizer: bool,
    pub has_vision: bool,
    pub vocab_size: Option<usize>,
    pub max_position_embeddings: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelConfig {
    pub id: String,
    pub artifact_key: String,
    pub name: String,
    pub alias: Option<String>,
    pub args: Vec<String>,
    pub env: Vec<EnvVar>,
    pub updated_at: UnixMs,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LibrarySnapshot {
    pub artifacts: Vec<ArtifactEntry>,
    pub configs: Vec<ModelConfig>,
    pub scanned_at: UnixMs,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstanceStatus {
    #[default]
    Stopped,
    Starting,
    Ready,
    Stopping,
    Error,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct InstanceSnapshot {
    pub status: InstanceStatus,
    pub config_id: Option<String>,
    pub artifact_key: Option<String>,
    pub model_name: Option<String>,
    pub pid: Option<u32>,
    pub port: Option<u16>,
    pub started_at: Option<UnixMs>,
    pub ready_at: Option<UnixMs>,
    pub last_activity_at: Option<UnixMs>,
    pub last_error: Option<String>,
    pub restarts_in_window: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DownloadStatus {
    Queued,
    Downloading,
    Paused,
    Verifying,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadJob {
    pub id: String,
    pub repo: String,
    pub revision: String,
    pub file: String,
    pub url: String,
    pub dest_path: String,
    pub expected_sha256: Option<String>,
    pub status: DownloadStatus,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub error: Option<String>,
    pub created_at: UnixMs,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DownloadRequest {
    pub repo: String,
    #[serde(default = "default_main")]
    pub revision: String,
    pub files: Vec<String>,
    pub dest_dir: Option<String>,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub sha256: std::collections::BTreeMap<String, String>,
}

fn default_main() -> String {
    "main".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatSummary {
    pub id: String,
    pub title: String,
    pub model: Option<String>,
    pub updated_at: UnixMs,
    pub message_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatRecord {
    pub id: String,
    pub title: String,
    pub model: Option<String>,
    pub updated_at: UnixMs,
    pub messages: Vec<serde_json::Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelUsage {
    pub requests: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UsageTotals {
    pub total_requests: u64,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub by_model: std::collections::BTreeMap<String, ModelUsage>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetrySample {
    pub t: UnixMs,
    pub cpu_percent: f32,
    pub ram_used_bytes: u64,
    pub ram_total_bytes: u64,
    pub gpu_name: Option<String>,
    pub vram_used_bytes: u64,
    pub vram_total_bytes: u64,
    pub gpu_util_percent: Option<f32>,
    pub gpu_temp_c: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EventEntry {
    pub seq: u64,
    pub t: UnixMs,
    pub kind: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogLine {
    pub seq: u64,
    pub t: UnixMs,
    pub stream: String,
    pub line: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProxyActivityEntry {
    pub id: u64,
    pub t: UnixMs,
    pub method: String,
    pub path: String,
    pub model: Option<String>,
    pub status: u16,
    pub duration_ms: u64,
    pub client: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AblationState {
    pub python_path: Option<String>,
    pub python_version: Option<String>,
    pub ablate_dir: Option<String>,
    pub running: bool,
    pub pid: Option<u32>,
    pub active_run: Option<String>,
    pub last_exit_code: Option<i32>,
    pub last_error: Option<String>,
    pub output_lines: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReleaseInfo {
    pub current_version: String,
    pub latest_version: Option<String>,
    pub release_url: Option<String>,
    pub update_available: bool,
    pub checked_at: Option<UnixMs>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FsEntry {
    pub name: String,
    pub path: String,
    pub kind: String,
    pub size_bytes: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FsListing {
    pub path: String,
    pub parent: String,
    pub entries: Vec<FsEntry>,
    pub error: Option<String>,
}
