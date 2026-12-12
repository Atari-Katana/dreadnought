//! Workspace-wide autotunable configuration schema, descriptor catalog, persistence,
//! and thread-safe active runtime state.

pub mod catalog;
pub mod catalog_access;
pub mod catalog_validate;
pub mod types_core_ops;
pub mod types_data_models;
pub mod types_runtime;
pub mod types_service_tools;

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use parking_lot::RwLock;
use serde::{Deserialize, Serialize};

use crate::error::{CoreError, CoreResult};

pub use catalog::{
    TunableBounds, TunableDescriptor, TuningDomain, all_descriptors, find_descriptor,
};
pub use catalog_access::{get_value, set_value};
pub use catalog_validate::validate_config;
pub use types_core_ops::{CoreTuning, OpsTuning};
pub use types_data_models::{ArtifactTuning, MediaTuning, ModelsTuning, TextTuning};
pub use types_runtime::RuntimeTuning;
pub use types_service_tools::{
    LauncherTuning, ProductTuning, ScriptsTuning, ServingTuning, ToolsTuning,
};

pub const TUNING_PROFILE_ENV: &str = "INFERNIX_TUNING_PROFILE";
pub const TUNING_SCHEMA_VERSION: u32 = 1;

/// Dynamically typed tunable value used by descriptor get/set APIs and CLI commands.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum TuningValue {
    Bool(bool),
    Int(i64),
    Uint(u64),
    Float(f64),
    String(String),
    StringList(Vec<String>),
}

/// Hardware fingerprint captured alongside a persisted [`TuningProfile`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct HardwareFingerprint {
    pub gpu_name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub sm_count: i32,
    pub vram_total_bytes: u64,
    pub cpu_threads: usize,
    pub ram_total_bytes: u64,
    pub os_arch: String,
}

/// Empirical measurement summary emitted by a single tuner stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TunerMeasurement {
    pub tuner_id: String,
    pub domain: String,
    pub keys: Vec<String>,
    pub metric_unit: String,
    pub baseline_score: f64,
    pub tuned_score: f64,
    pub speedup: f64,
    pub verified_accurate: bool,
    pub notes: String,
}

impl Default for TunerMeasurement {
    fn default() -> Self {
        Self {
            tuner_id: String::new(),
            domain: String::new(),
            keys: Vec::new(),
            metric_unit: String::new(),
            baseline_score: 0.0,
            tuned_score: 0.0,
            speedup: 1.0,
            verified_accurate: true,
            notes: String::new(),
        }
    }
}

/// Complete workspace tunable configuration spanning all 12 crate/tool/script domains.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TuningConfig {
    pub core: CoreTuning,
    pub ops: OpsTuning,
    pub artifact: ArtifactTuning,
    pub text: TextTuning,
    pub media: MediaTuning,
    pub models: ModelsTuning,
    pub runtime: RuntimeTuning,
    pub product: ProductTuning,
    pub serving: ServingTuning,
    pub launcher: LauncherTuning,
    pub tools: ToolsTuning,
    pub scripts: ScriptsTuning,
}

impl TuningConfig {
    /// Validates every tunable field and cross-field constraint in this configuration.
    pub fn validate(&self) -> Result<(), Vec<String>> {
        validate_config(self)
    }

    /// Reads a tunable value by dotted key (e.g. `"ops.tiled_min_m"`).
    pub fn get(&self, key: &str) -> CoreResult<TuningValue> {
        get_value(self, key)
    }

    /// Updates a tunable value by dotted key and validates the resulting configuration.
    pub fn set(&mut self, key: &str, value: TuningValue) -> CoreResult<()> {
        let mut candidate = self.clone();
        set_value(&mut candidate, key, value)?;
        candidate
            .validate()
            .map_err(|errs| CoreError::InvalidArgument(errs.join("; ")))?;
        *self = candidate;
        Ok(())
    }
}

/// Persisted autotuner artifact combining hardware identity, tuned config, and measurements.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TuningProfile {
    pub schema_version: u32,
    pub created_utc_secs: u64,
    pub mode: String,
    pub hardware: HardwareFingerprint,
    pub config: TuningConfig,
    pub measurements: Vec<TunerMeasurement>,
}

impl Default for TuningProfile {
    fn default() -> Self {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        Self {
            schema_version: TUNING_SCHEMA_VERSION,
            created_utc_secs: now,
            mode: "default".to_owned(),
            hardware: HardwareFingerprint::default(),
            config: TuningConfig::default(),
            measurements: Vec::new(),
        }
    }
}

static ACTIVE_TUNING: OnceLock<RwLock<Arc<TuningConfig>>> = OnceLock::new();
static TUNING_EPOCH: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static TLS_TUNING: RefCell<Option<(u64, Arc<TuningConfig>)>> = const { RefCell::new(None) };
}

fn active_cell() -> &'static RwLock<Arc<TuningConfig>> {
    ACTIVE_TUNING.get_or_init(|| RwLock::new(Arc::new(TuningConfig::default())))
}

/// Returns the monotonically increasing epoch counter incremented whenever active tuning changes.
pub fn tuning_epoch() -> u64 {
    TUNING_EPOCH.load(Ordering::Acquire)
}

/// Runs `f` with a reference to the active thread-local cached [`TuningConfig`] (lock-free, zero refcount churn).
pub fn with_active_tuning<R>(f: impl FnOnce(&TuningConfig) -> R) -> R {
    let epoch = TUNING_EPOCH.load(Ordering::Acquire);
    TLS_TUNING.with(|cell| {
        {
            let borrow = cell.borrow();
            if let Some((cached_epoch, cfg)) = borrow.as_ref()
                && *cached_epoch == epoch
            {
                return f(cfg);
            }
        }
        let guard = active_cell().read();
        let cfg = Arc::clone(&guard);
        let actual_epoch = TUNING_EPOCH.load(Ordering::Acquire);
        *cell.borrow_mut() = Some((actual_epoch, Arc::clone(&cfg)));
        drop(guard);
        f(&cfg)
    })
}

/// Returns the currently installed process-wide [`TuningConfig`] snapshot (lock-free on TLS cache hit).
pub fn active_tuning() -> Arc<TuningConfig> {
    let epoch = TUNING_EPOCH.load(Ordering::Acquire);
    TLS_TUNING.with(|cell| {
        {
            let borrow = cell.borrow();
            if let Some((cached_epoch, cfg)) = borrow.as_ref()
                && *cached_epoch == epoch
            {
                return Arc::clone(cfg);
            }
        }
        let guard = active_cell().read();
        let cfg = Arc::clone(&guard);
        let actual_epoch = TUNING_EPOCH.load(Ordering::Acquire);
        *cell.borrow_mut() = Some((actual_epoch, Arc::clone(&cfg)));
        cfg
    })
}

/// Validates and installs `cfg` as the active process-wide [`TuningConfig`].
pub fn install_tuning(cfg: TuningConfig) -> CoreResult<Arc<TuningConfig>> {
    cfg.validate()
        .map_err(|errs| CoreError::InvalidArgument(errs.join("; ")))?;
    let arc = Arc::new(cfg);
    let mut guard = active_cell().write();
    *guard = Arc::clone(&arc);
    TUNING_EPOCH.fetch_add(1, Ordering::Release);
    Ok(arc)
}

/// Resets the active process-wide [`TuningConfig`] back to compiled defaults.
pub fn reset_tuning() -> Arc<TuningConfig> {
    let arc = Arc::new(TuningConfig::default());
    let mut guard = active_cell().write();
    *guard = Arc::clone(&arc);
    TUNING_EPOCH.fetch_add(1, Ordering::Release);
    arc
}

/// Resolves the default tuning profile path (`INFERNIX_TUNING_PROFILE` or `~/.infernix-launcher/tuning.json`).
pub fn default_profile_path() -> Option<PathBuf> {
    if let Ok(env_val) = std::env::var(TUNING_PROFILE_ENV) {
        let trimmed = env_val.trim();
        if trimmed.eq_ignore_ascii_case("none") {
            return None;
        }
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)?;
    Some(home.join(".infernix-launcher").join("tuning.json"))
}

/// Saves `profile` to `path` as JSON (or TOML when `.toml` extension is used).
pub fn save_profile(path: &Path, profile: &TuningProfile) -> CoreResult<()> {
    profile
        .config
        .validate()
        .map_err(|errs| CoreError::InvalidArgument(errs.join("; ")))?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let is_toml = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("toml"));
    let body = if is_toml {
        toml::to_string_pretty(profile)
            .map_err(|e| CoreError::InvalidArgument(format!("serialize TOML profile: {e}")))?
    } else {
        serde_json::to_string_pretty(profile)
            .map_err(|e| CoreError::InvalidArgument(format!("serialize JSON profile: {e}")))?
    };
    static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let fname = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("tuning_profile");
    let tmp = path.with_file_name(format!(".{fname}.{}.{seq}.tmp", std::process::id()));
    std::fs::write(&tmp, body.as_bytes())?;
    if let Err(err) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err.into());
    }
    Ok(())
}

/// Loads and validates a [`TuningProfile`] from JSON or TOML.
pub fn load_profile(path: &Path) -> CoreResult<TuningProfile> {
    let raw = std::fs::read_to_string(path)?;
    let is_toml = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("toml"));
    let profile: TuningProfile = if is_toml {
        toml::from_str(&raw)
            .map_err(|e| CoreError::InvalidArgument(format!("parse TOML profile: {e}")))?
    } else {
        serde_json::from_str(&raw)
            .map_err(|e| CoreError::InvalidArgument(format!("parse JSON profile: {e}")))?
    };
    profile
        .config
        .validate()
        .map_err(|errs| CoreError::InvalidArgument(errs.join("; ")))?;
    Ok(profile)
}

/// Loads a [`TuningProfile`] from `path` and installs its config into [`active_tuning`].
pub fn load_and_install_profile(path: &Path) -> CoreResult<TuningProfile> {
    let profile = load_profile(path)?;
    install_tuning(profile.config.clone())?;
    Ok(profile)
}

/// Loads and installs the profile from `explicit_path` (if given) or [`default_profile_path`] if present.
pub fn load_and_install_default_profile(
    explicit_path: Option<&Path>,
) -> CoreResult<Option<PathBuf>> {
    if let Some(p) = explicit_path {
        load_and_install_profile(p)?;
        return Ok(Some(p.to_path_buf()));
    }
    if let Some(p) = default_profile_path()
        && p.is_file()
    {
        load_and_install_profile(&p)?;
        return Ok(Some(p));
    }
    Ok(None)
}
