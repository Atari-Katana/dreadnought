//! Launcher HTTP API routes for inspecting, updating, resetting, and running the autotuner.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use axum::Json;
use axum::extract::State;
use infernix_core::tuning::{
    TuningConfig, TuningProfile, TuningValue, active_tuning, all_descriptors, default_profile_path,
    install_tuning, load_and_install_default_profile, load_profile, reset_tuning, save_profile,
};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::process::Command;
use tokio::sync::Mutex;

static TUNING_IO_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn tuning_io_lock() -> &'static Mutex<()> {
    TUNING_IO_LOCK.get_or_init(|| Mutex::new(()))
}

use crate::error::LauncherError;
use crate::state::LauncherApp;

#[derive(Debug, Deserialize)]
pub struct TuningUpdateBody {
    pub config: Option<TuningConfig>,
    pub set: Option<BTreeMap<String, TuningValue>>,
    #[serde(default = "default_true")]
    pub persist: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
pub struct TuningRunBody {
    pub mode: Option<String>,
    pub domain: Option<String>,
    pub key: Option<String>,
    pub model: Option<String>,
}

fn resolve_tools_executable() -> PathBuf {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let bin = if cfg!(windows) {
            "infernix-tools.exe"
        } else {
            "infernix-tools"
        };
        let cand = dir.join(bin);
        if cand.is_file() {
            return cand;
        }
    }
    PathBuf::from("infernix-tools")
}

pub async fn get_tuning() -> Json<Value> {
    let profile_path = default_profile_path();
    let (saved, saved_err) = match profile_path.as_ref().filter(|p| p.is_file()) {
        Some(p) => match load_profile(p) {
            Ok(prof) => (Some(prof), None),
            Err(e) => (None, Some(e.to_string())),
        },
        None => (None, None),
    };
    Json(json!({
        "profile_path": profile_path,
        "descriptors": all_descriptors(),
        "active": &*active_tuning(),
        "saved_profile": saved,
        "saved_profile_error": saved_err,
    }))
}

pub async fn put_tuning(
    State(app): State<Arc<LauncherApp>>,
    Json(body): Json<TuningUpdateBody>,
) -> Result<Json<Value>, LauncherError> {
    let _guard = tuning_io_lock().lock().await;
    let mut cfg = body.config.unwrap_or_else(|| (*active_tuning()).clone());
    if let Some(updates) = body.set {
        for (k, v) in updates {
            cfg.set(&k, v)
                .map_err(|e| LauncherError::InvalidRequest(e.to_string()))?;
        }
    }
    let installed =
        install_tuning(cfg.clone()).map_err(|e| LauncherError::InvalidRequest(e.to_string()))?;
    let mut saved_to = None;
    if body.persist
        && let Some(path) = default_profile_path()
    {
        let mut profile = if path.is_file() {
            load_profile(&path).map_err(|e| {
                LauncherError::Internal(format!(
                    "load existing tuning profile {}: {e}",
                    path.display()
                ))
            })?
        } else {
            TuningProfile::default()
        };
        profile.mode = "manual".to_owned();
        profile.config = cfg;
        save_profile(&path, &profile)
            .map_err(|e| LauncherError::Internal(format!("save tuning profile: {e}")))?;
        saved_to = Some(path);
    }
    app.emit_event("tuning", "updated active tuning configuration");
    Ok(Json(json!({
        "ok": true,
        "config": &*installed,
        "profile_path": saved_to,
    })))
}

pub async fn post_tuning_reset(
    State(app): State<Arc<LauncherApp>>,
) -> Result<Json<Value>, LauncherError> {
    let _guard = tuning_io_lock().lock().await;
    let installed = reset_tuning();
    if let Some(path) = default_profile_path()
        && path.is_file()
    {
        let profile = TuningProfile::default();
        save_profile(&path, &profile)
            .map_err(|e| LauncherError::Internal(format!("reset tuning profile: {e}")))?;
    }
    app.emit_event("tuning", "reset tuning configuration to defaults");
    Ok(Json(json!({
        "ok": true,
        "config": &*installed,
    })))
}

pub async fn post_tuning_run(
    State(app): State<Arc<LauncherApp>>,
    Json(body): Json<TuningRunBody>,
) -> Result<Json<Value>, LauncherError> {
    let _guard = tuning_io_lock().lock().await;
    let exe = resolve_tools_executable();
    let mode = body.mode.unwrap_or_else(|| "quick".to_owned());
    let mut cmd = Command::new(&exe);
    cmd.arg("autotune")
        .arg("run")
        .arg("--mode")
        .arg(&mode)
        .arg("--json");
    if let Some(d) = body.domain {
        cmd.arg("--domain").arg(d);
    }
    if let Some(k) = body.key {
        cmd.arg("--key").arg(k);
    }
    if let Some(m) = body.model {
        cmd.arg("--model").arg(m);
    }
    let out = cmd
        .output()
        .await
        .map_err(|e| LauncherError::BadGateway(format!("failed to run {}: {e}", exe.display())))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
        return Err(LauncherError::BadGateway(format!(
            "autotune exited with {}: {stderr}",
            out.status
        )));
    }
    let parsed: Value = serde_json::from_slice(&out.stdout)
        .map_err(|e| LauncherError::Internal(format!("invalid autotune JSON output: {e}")))?;
    load_and_install_default_profile(None)
        .map_err(|e| LauncherError::Internal(format!("reload autotuned profile: {e}")))?;
    app.emit_event("tuning", format!("completed autotune run (mode={mode})"));
    Ok(Json(parsed))
}
