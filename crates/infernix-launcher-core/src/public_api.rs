//! Public OpenAI/Anthropic/Infernix-compatible endpoints & llama.cpp router extensions.

use std::sync::Arc;

use axum::Json;
use axum::body::Bytes;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

use crate::auth::extract_bearer_or_key;
use crate::error::LauncherError;
use crate::proxy::forward_to_serve;
use crate::state::LauncherApp;

pub async fn handle_public_models(
    State(app): State<Arc<LauncherApp>>,
    headers: HeaderMap,
) -> Result<Json<Value>, LauncherError> {
    let _client = check_public_api_auth(&app, &headers)?;
    let lib = app.library.lock().unwrap();
    let entries: Vec<Value> = lib
        .configs
        .iter()
        .map(|c| {
            let owned = c.alias.clone().unwrap_or_else(|| c.name.clone());
            json!({
                "id": c.alias.as_deref().unwrap_or(&c.id),
                "object": "model",
                "created": c.updated_at / 1000,
                "owned_by": "infernix",
                "display_name": owned,
                "config_id": c.id,
            })
        })
        .collect();
    let first_id = entries.first().and_then(|e| e.get("id")).cloned();
    let last_id = entries.last().and_then(|e| e.get("id")).cloned();
    Ok(Json(json!({
        "object": "list",
        "data": entries,
        "models": entries,
        "has_more": false,
        "first_id": first_id,
        "last_id": last_id,
    })))
}

pub async fn handle_public_proxy(
    State(app): State<Arc<LauncherApp>>,
    req: Request,
) -> Result<Response, LauncherError> {
    if req.method() == Method::OPTIONS {
        return Ok(handle_public_options().await);
    }
    let headers = req.headers().clone();
    let method = req.method().clone();
    let uri = req.uri().clone();
    let path_query = uri
        .path_and_query()
        .map(|pq| pq.as_str().to_owned())
        .unwrap_or_else(|| uri.path().to_owned());

    let client = check_public_api_auth(&app, &headers)?;
    let max_body = infernix_core::tuning::active_tuning()
        .launcher
        .proxy_max_request_bytes;
    let body = axum::body::to_bytes(req.into_body(), max_body)
        .await
        .map_err(|e| LauncherError::InvalidRequest(format!("body read error: {e}")))?;

    forward_to_serve(&app, method, &path_query, &headers, body.to_vec(), &client).await
}

pub async fn handle_llamacpp_load(
    State(app): State<Arc<LauncherApp>>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, LauncherError> {
    if !app.store.lock().unwrap().config.settings.llamacpp_api {
        return Err(LauncherError::NotFound(
            "llama.cpp router API disabled".into(),
        ));
    }
    let model = body
        .get("model")
        .and_then(|v| v.as_str())
        .ok_or_else(|| LauncherError::InvalidRequest("missing 'model'".into()))?;
    let inst = app.load_model(model).await?;
    Ok(Json(json!({ "success": true, "instance": inst })))
}

pub async fn handle_llamacpp_unload(
    State(app): State<Arc<LauncherApp>>,
) -> Result<Json<Value>, LauncherError> {
    if !app.store.lock().unwrap().config.settings.llamacpp_api {
        return Err(LauncherError::NotFound(
            "llama.cpp router API disabled".into(),
        ));
    }
    app.unload_model().await;
    Ok(Json(json!({ "success": true })))
}

pub async fn handle_public_options() -> Response {
    (
        StatusCode::NO_CONTENT,
        [
            ("access-control-allow-origin", "*"),
            (
                "access-control-allow-methods",
                "GET, POST, PUT, DELETE, PATCH, OPTIONS",
            ),
            (
                "access-control-allow-headers",
                "Authorization, Content-Type, X-Api-Key, Api-Key, Anthropic-Version",
            ),
        ],
    )
        .into_response()
}

pub fn check_public_api_auth(
    app: &LauncherApp,
    headers: &HeaderMap,
) -> Result<String, LauncherError> {
    let mut st = app.store.lock().unwrap();
    if st.config.api_keys.is_empty() {
        return Ok("anonymous".into());
    }
    let Some(secret) = extract_bearer_or_key(headers) else {
        return Err(LauncherError::Unauthorized("missing API key".into()));
    };
    let Some(rec) = crate::auth::authenticate_key(&secret, &mut st.config.api_keys) else {
        return Err(LauncherError::Unauthorized("invalid API key".into()));
    };
    let name = rec.name.clone();
    let _ = st.save_config();
    Ok(name)
}

#[allow(dead_code)]
fn _unused(_m: Method, _b: Bytes) {}
