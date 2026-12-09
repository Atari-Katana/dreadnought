//! Secondary management API routes under `/launcher/api/*`:
//! API keys, admin session, chats, usage, filesystem browser, SSE events, ablation, and releases.

use std::convert::Infallible;
use std::fs;
use std::sync::Arc;

use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, HeaderValue};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::ablation_updates::check_latest_release;
use crate::artifact_scan::list_directory;
use crate::auth::{authenticate_key, extract_session_cookie};
use crate::error::{LauncherError, LauncherResult};
use crate::state::LauncherApp;
use crate::types::{ApiKeyScope, ChatRecord};

#[derive(Deserialize)]
pub struct CreateKeyBody {
    name: String,
    scope: ApiKeyScope,
}

pub async fn post_key(
    State(app): State<Arc<LauncherApp>>,
    Json(b): Json<CreateKeyBody>,
) -> LauncherResult<Json<Value>> {
    Ok(Json(json!(app.create_key(b.name, b.scope)?)))
}

pub async fn delete_key(
    State(app): State<Arc<LauncherApp>>,
    Path(id): Path<String>,
) -> LauncherResult<Json<Value>> {
    let mut st = app.store.lock().unwrap();
    let before = st.config.api_keys.len();
    st.config.api_keys.retain(|k| k.id != id);
    if st.config.api_keys.len() == before {
        return Err(LauncherError::NotFound(format!("API key '{id}' not found")));
    }
    st.save_config()?;
    Ok(Json(json!({ "deleted": id })))
}

#[derive(Deserialize)]
pub struct SessionBody {
    key: String,
}

pub async fn get_session(State(app): State<Arc<LauncherApp>>, headers: HeaderMap) -> Json<Value> {
    let st = app.store.lock().unwrap();
    let has_admin = st
        .config
        .api_keys
        .iter()
        .any(|k| k.scope == ApiKeyScope::Admin);
    let authed =
        !has_admin || extract_session_cookie(&headers).is_some_and(|t| app.sessions.validate(&t));
    Json(json!({ "authenticated": authed, "admin_required": has_admin }))
}

pub async fn post_session(
    State(app): State<Arc<LauncherApp>>,
    Json(b): Json<SessionBody>,
) -> LauncherResult<Response> {
    let tok = {
        let mut st = app.store.lock().unwrap();
        let rec = authenticate_key(&b.key, &mut st.config.api_keys)
            .ok_or_else(|| LauncherError::Unauthorized("invalid key".into()))?;
        if rec.scope != ApiKeyScope::Admin {
            return Err(LauncherError::Forbidden("key is not admin scope".into()));
        }
        let id = rec.id.clone();
        let _ = st.save_config();
        app.sessions.issue(&id)
    };
    let mut resp = Json(json!({ "authenticated": true })).into_response();
    if let Ok(hv) = HeaderValue::from_str(&format!(
        "infernix_session={tok}; Path=/; HttpOnly; SameSite=Lax"
    )) {
        resp.headers_mut().insert("set-cookie", hv);
    }
    Ok(resp)
}

pub async fn delete_session(State(app): State<Arc<LauncherApp>>, headers: HeaderMap) -> Response {
    if let Some(tok) = extract_session_cookie(&headers) {
        app.sessions.revoke(&tok);
    }
    let mut resp = Json(json!({ "authenticated": false })).into_response();
    resp.headers_mut().insert(
        "set-cookie",
        HeaderValue::from_static("infernix_session=; Path=/; Max-Age=0"),
    );
    resp
}

pub async fn get_chats(State(app): State<Arc<LauncherApp>>) -> LauncherResult<Json<Value>> {
    Ok(Json(
        json!({ "chats": app.store.lock().unwrap().list_chats()? }),
    ))
}

pub async fn get_chat(
    State(app): State<Arc<LauncherApp>>,
    Path(id): Path<String>,
) -> LauncherResult<Json<Value>> {
    Ok(Json(json!(app.store.lock().unwrap().get_chat(&id)?)))
}

pub async fn put_chat(
    State(app): State<Arc<LauncherApp>>,
    Path(id): Path<String>,
    Json(mut rec): Json<ChatRecord>,
) -> LauncherResult<Json<Value>> {
    rec.id = id;
    Ok(Json(json!(app.store.lock().unwrap().save_chat(rec)?)))
}

pub async fn delete_chat(
    State(app): State<Arc<LauncherApp>>,
    Path(id): Path<String>,
) -> LauncherResult<Json<Value>> {
    Ok(Json(
        json!({ "deleted": app.store.lock().unwrap().delete_chat(&id)? }),
    ))
}

pub async fn get_usage(State(app): State<Arc<LauncherApp>>) -> Json<Value> {
    Json(json!(app.store.lock().unwrap().usage))
}

#[derive(Deserialize)]
pub struct FsQuery {
    path: Option<String>,
    files: Option<bool>,
}

pub async fn get_fs(Query(q): Query<FsQuery>) -> Json<Value> {
    Json(json!(list_directory(
        q.path.as_deref().unwrap_or(""),
        q.files.unwrap_or(false)
    )))
}

#[derive(Deserialize)]
pub struct MkdirBody {
    path: String,
}

pub async fn post_fs_mkdir(Json(b): Json<MkdirBody>) -> LauncherResult<Json<Value>> {
    fs::create_dir_all(&b.path)?;
    Ok(Json(json!({ "created": b.path })))
}

pub async fn get_events_sse(
    State(app): State<Arc<LauncherApp>>,
) -> Sse<impl futures_core::Stream<Item = Result<Event, Infallible>>> {
    let mut rx = app.events_tx.subscribe();
    let (tx, out_rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
    tokio::spawn(async move {
        while let Ok(payload) = rx.recv().await {
            if tx
                .send(Ok(Event::default().event("event").data(payload)))
                .is_err()
            {
                break;
            }
        }
    });
    Sse::new(UnboundedReceiverStream::new(out_rx)).keep_alive(KeepAlive::default())
}

pub async fn get_ablation(State(app): State<Arc<LauncherApp>>) -> Json<Value> {
    Json(json!(app.ablation.state()))
}

#[derive(Deserialize)]
pub struct PythonBody {
    path: Option<String>,
}

pub async fn post_ablation_python(
    State(app): State<Arc<LauncherApp>>,
    Json(b): Json<PythonBody>,
) -> Json<Value> {
    Json(json!(app.ablation.redetect_python(b.path.as_deref())))
}

#[derive(Deserialize)]
pub struct AblateRunBody {
    args: Vec<String>,
    name: String,
}

pub async fn post_ablation_run(
    State(app): State<Arc<LauncherApp>>,
    Json(b): Json<AblateRunBody>,
) -> LauncherResult<Json<Value>> {
    Ok(Json(json!(app.ablation.start_run(b.args, b.name)?)))
}

pub async fn post_ablation_stop(State(app): State<Arc<LauncherApp>>) -> Json<Value> {
    app.ablation.stop_run();
    Json(json!(app.ablation.state()))
}

pub async fn get_release(State(app): State<Arc<LauncherApp>>) -> Json<Value> {
    Json(json!(*app.release.lock().unwrap()))
}

pub async fn post_release_check(State(app): State<Arc<LauncherApp>>) -> Json<Value> {
    let info = check_latest_release(&app.http_client, &app.opts.version).await;
    *app.release.lock().unwrap() = info.clone();
    Json(json!(info))
}
