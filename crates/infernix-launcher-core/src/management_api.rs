//! Management API routes under `/launcher/api/*`.

use std::sync::Arc;

use axum::Json;
use axum::extract::{Path, Query, State};
use infernix_product::serve_options::serve_usage_text;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::args::{command_line_for_display, render_launch_script_ps1, render_launch_script_sh};
use crate::auth::to_key_info;
use crate::error::{LauncherError, LauncherResult};
use crate::hf_hub::{builtin_catalog, hf_list_files};
use crate::state::LauncherApp;
use crate::types::{DownloadRequest, SettingsPatch};

pub fn public_settings_json(app: &LauncherApp) -> Value {
    let st = app.store.lock().unwrap();
    let keys: Vec<_> = st.config.api_keys.iter().map(to_key_info).collect();
    let mut v = serde_json::to_value(&st.config.settings).unwrap_or_default();
    if let Some(obj) = v.as_object_mut() {
        let hf_set = !st.config.settings.hf_token.trim().is_empty();
        obj.remove("hf_token");
        obj.insert("hf_token_set".into(), json!(hf_set));
        obj.insert("api_keys".into(), json!(keys));
    }
    v
}

pub async fn get_state(State(app): State<Arc<LauncherApp>>) -> Json<Value> {
    let lib = app.library.lock().unwrap().clone();
    let inst = app.supervisor.snapshot();
    let latest = app.telemetry.lock().unwrap().latest();
    let dl = app.downloads.list();
    let act: Vec<_> = app.activity.lock().unwrap().iter().cloned().collect();
    Json(json!({
        "settings": public_settings_json(&app),
        "library": lib,
        "instance": inst,
        "telemetry": latest,
        "downloads": dl,
        "ablation": app.ablation.state(),
        "release": *app.release.lock().unwrap(),
        "activity": act,
        "version": app.opts.version,
    }))
}

pub async fn get_settings(State(app): State<Arc<LauncherApp>>) -> Json<Value> {
    Json(public_settings_json(&app))
}

pub async fn put_settings(
    State(app): State<Arc<LauncherApp>>,
    Json(patch): Json<SettingsPatch>,
) -> LauncherResult<Json<Value>> {
    app.update_settings(patch)?;
    Ok(Json(public_settings_json(&app)))
}

pub async fn get_library(State(app): State<Arc<LauncherApp>>) -> Json<Value> {
    Json(json!(*app.library.lock().unwrap()))
}

pub async fn post_rescan(State(app): State<Arc<LauncherApp>>) -> Json<Value> {
    Json(json!(app.rescan_library()))
}

#[derive(Deserialize)]
pub struct DirBody {
    path: String,
}

pub async fn post_dir(
    State(app): State<Arc<LauncherApp>>,
    Json(b): Json<DirBody>,
) -> LauncherResult<Json<Value>> {
    let mut dirs = app.store.lock().unwrap().config.settings.model_dirs.clone();
    if !dirs.contains(&b.path) {
        dirs.push(b.path);
    }
    app.update_settings(SettingsPatch {
        model_dirs: Some(dirs),
        ..Default::default()
    })?;
    Ok(Json(json!(*app.library.lock().unwrap())))
}

pub async fn delete_dir(
    State(app): State<Arc<LauncherApp>>,
    Query(q): Query<DirBody>,
) -> LauncherResult<Json<Value>> {
    let mut dirs = app.store.lock().unwrap().config.settings.model_dirs.clone();
    dirs.retain(|d| d != &q.path);
    app.update_settings(SettingsPatch {
        model_dirs: Some(dirs),
        ..Default::default()
    })?;
    Ok(Json(json!(*app.library.lock().unwrap())))
}

pub async fn get_model_config(
    State(app): State<Arc<LauncherApp>>,
    Path(id): Path<String>,
) -> LauncherResult<Json<Value>> {
    let (cfg, _) = app.find_config_and_artifact(&id)?;
    Ok(Json(json!(cfg)))
}

#[derive(Deserialize)]
pub struct ConfigPatchBody {
    name: Option<String>,
    alias: Option<Option<String>>,
    args: Option<Vec<String>>,
    env: Option<Vec<crate::types::EnvVar>>,
}

pub async fn put_model_config(
    State(app): State<Arc<LauncherApp>>,
    Path(id): Path<String>,
    Json(b): Json<ConfigPatchBody>,
) -> LauncherResult<Json<Value>> {
    let cfg = app.save_model_config(&id, b.name, b.alias, b.args, b.env)?;
    Ok(Json(json!(cfg)))
}

#[derive(Deserialize)]
pub struct CreateVariantBody {
    name: String,
    alias: Option<String>,
    args: Option<Vec<String>>,
}

pub async fn post_model_variant(
    State(app): State<Arc<LauncherApp>>,
    Path(key): Path<String>,
    Json(b): Json<CreateVariantBody>,
) -> LauncherResult<Json<Value>> {
    let cfg = app.create_config_variant(&key, b.name, b.alias, b.args)?;
    Ok(Json(json!(cfg)))
}

pub async fn get_model_script(
    State(app): State<Arc<LauncherApp>>,
    Path(id): Path<String>,
) -> LauncherResult<Json<Value>> {
    let (cfg, art) = app.find_config_and_artifact(&id)?;
    let exe = app.resolve_serve_executable()?;
    let exe_str = exe.to_string_lossy().into_owned();
    let sh = render_launch_script_sh(&exe_str, &art.path, &cfg.args, &cfg.env);
    let ps1 = render_launch_script_ps1(&exe_str, &art.path, &cfg.args, &cfg.env);
    let mut argv = vec![exe_str, art.path];
    argv.extend(cfg.args);
    Ok(Json(json!({
        "display": command_line_for_display(&argv),
        "sh": sh,
        "ps1": ps1,
    })))
}

pub async fn post_model_plan(
    State(app): State<Arc<LauncherApp>>,
    Path(id): Path<String>,
) -> LauncherResult<Json<Value>> {
    let (cfg, art) = app.find_config_and_artifact(&id)?;
    let exe = app.resolve_serve_executable()?;
    let plan = app.supervisor.run_plan(&exe, &art.path, &cfg.args).await?;
    Ok(Json(plan))
}

pub async fn post_model_load(
    State(app): State<Arc<LauncherApp>>,
    Path(id): Path<String>,
) -> LauncherResult<Json<Value>> {
    let inst = app.load_model(&id).await?;
    Ok(Json(json!(inst)))
}

pub async fn post_unload(State(app): State<Arc<LauncherApp>>) -> Json<Value> {
    app.unload_model().await;
    Json(json!(app.supervisor.snapshot()))
}

pub async fn get_instance(State(app): State<Arc<LauncherApp>>) -> Json<Value> {
    Json(json!(app.supervisor.snapshot()))
}

#[derive(Deserialize)]
pub struct PageQuery {
    after: Option<u64>,
    limit: Option<usize>,
}

pub async fn get_logs(
    State(app): State<Arc<LauncherApp>>,
    Query(q): Query<PageQuery>,
) -> Json<Value> {
    let (lines, next) = app
        .supervisor
        .logs_since(q.after.unwrap_or(0), q.limit.unwrap_or(200));
    Json(json!({ "lines": lines, "next": next }))
}

pub async fn get_eventlog(
    State(app): State<Arc<LauncherApp>>,
    Query(q): Query<PageQuery>,
) -> Json<Value> {
    let after = q.after.unwrap_or(0);
    let limit = q.limit.unwrap_or(200);
    let st = app.store.lock().unwrap();
    let entries: Vec<_> = st
        .events
        .iter()
        .filter(|e| e.seq > after)
        .take(limit)
        .cloned()
        .collect();
    let next = entries.last().map_or(after, |e| e.seq);
    Json(json!({ "entries": entries, "next": next }))
}

pub async fn get_telemetry(State(app): State<Arc<LauncherApp>>) -> Json<Value> {
    let hist = app.telemetry.lock().unwrap().history();
    Json(json!({ "samples": hist }))
}

pub async fn get_activity(State(app): State<Arc<LauncherApp>>) -> Json<Value> {
    let entries: Vec<_> = app.activity.lock().unwrap().iter().cloned().collect();
    Json(json!({ "entries": entries }))
}

pub async fn get_serve_options() -> Json<Value> {
    Json(json!({ "usage": serve_usage_text("infernix-serve") }))
}

pub async fn get_catalog() -> Json<Value> {
    Json(json!({ "models": builtin_catalog() }))
}

#[derive(Deserialize)]
pub struct RepoQuery {
    repo: String,
}

pub async fn get_hf_files(
    State(app): State<Arc<LauncherApp>>,
    Query(q): Query<RepoQuery>,
) -> LauncherResult<Json<Value>> {
    let tok = app.store.lock().unwrap().config.settings.hf_token.clone();
    let listing = hf_list_files(&app.http_client, &q.repo, &tok).await?;
    Ok(Json(json!(listing)))
}

pub async fn get_downloads(State(app): State<Arc<LauncherApp>>) -> Json<Value> {
    Json(json!({ "downloads": app.downloads.list() }))
}

pub async fn post_download(
    State(app): State<Arc<LauncherApp>>,
    Json(req): Json<DownloadRequest>,
) -> LauncherResult<Json<Value>> {
    let (def_dir, tok, verify) = {
        let st = app.store.lock().unwrap();
        (
            st.config.settings.download_dir.clone(),
            st.config.settings.hf_token.clone(),
            st.config.settings.verify_downloads,
        )
    };
    let jobs = app.downloads.enqueue(req, &def_dir, tok, verify)?;
    Ok(Json(json!({ "jobs": jobs })))
}

pub async fn post_download_action(
    State(app): State<Arc<LauncherApp>>,
    Path((id, action)): Path<(String, String)>,
) -> LauncherResult<Json<Value>> {
    match action.as_str() {
        "pause" => app.downloads.pause(&id)?,
        "cancel" => app.downloads.cancel(&id)?,
        "resume" => {
            let (tok, verify) = {
                let st = app.store.lock().unwrap();
                (
                    st.config.settings.hf_token.clone(),
                    st.config.settings.verify_downloads,
                )
            };
            app.downloads.resume(&id, tok, verify)?;
        }
        other => {
            return Err(LauncherError::InvalidRequest(format!(
                "unknown action '{other}'"
            )));
        }
    }
    Ok(Json(json!({ "downloads": app.downloads.list() })))
}

pub async fn delete_download(
    State(app): State<Arc<LauncherApp>>,
    Path(id): Path<String>,
) -> Json<Value> {
    app.downloads.remove(&id);
    Json(json!({ "deleted": id }))
}
