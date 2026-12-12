//! Reverse HTTP + SSE streaming proxy forwarding public API calls to managed `infernix-serve`.

use std::sync::Arc;
use std::time::Instant;

use axum::body::Body;
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode};
use axum::response::Response;
use futures_core::Stream;
use tokio_stream::StreamExt;

use crate::error::{LauncherError, LauncherResult};
use crate::routing::resolve_requested_model;
use crate::state::LauncherApp;
use crate::store::now_ms;
use crate::types::{InstanceStatus, ProxyActivityEntry};

pub async fn forward_to_serve(
    app: &Arc<LauncherApp>,
    method: Method,
    path_and_query: &str,
    headers: &HeaderMap,
    body_bytes: Vec<u8>,
    client_label: &str,
) -> LauncherResult<Response> {
    let t0 = Instant::now();
    let req_json: Option<serde_json::Value> = if body_bytes.is_empty() {
        None
    } else {
        serde_json::from_slice(&body_bytes).ok()
    };
    let requested_model = req_json
        .as_ref()
        .and_then(|v| v.get("model").and_then(|m| m.as_str()))
        .map(str::to_owned);

    let needs_model = !matches!(
        path_and_query.split('?').next().unwrap_or(""),
        "/health" | "/v1/health" | "/v1/models" | "/v1/v1/models" | "/models"
    );

    let port = if needs_model {
        ensure_target_loaded(app, requested_model.as_deref()).await?
    } else {
        let snap = app.supervisor.snapshot();
        match snap.port {
            Some(p) if snap.status == InstanceStatus::Ready => p,
            _ => {
                if path_and_query.starts_with("/health") {
                    return Ok(axum::Json(serde_json::json!({
                        "status": "ok",
                        "model_loaded": false,
                    }))
                    .into_response_bytes());
                }
                return Err(LauncherError::ServiceUnavailable(
                    "no model currently loaded".into(),
                ));
            }
        }
    };

    app.supervisor.touch_activity();
    let target_url = format!("http://127.0.0.1:{port}{path_and_query}");
    let mut rb = app.http_client.request(method.clone(), &target_url);
    if let Some(ct) = headers.get("content-type") {
        rb = rb.header("content-type", ct);
    }
    if !body_bytes.is_empty() {
        rb = rb.body(body_bytes);
    }

    let upstream = rb.send().await?;
    let status =
        StatusCode::from_u16(upstream.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let mut builder = Response::builder().status(status);
    for (k, v) in upstream.headers() {
        if !matches!(k.as_str(), "transfer-encoding" | "connection") {
            builder = builder.header(k, v);
        }
    }

    let is_sse = upstream
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.contains("text/event-stream"));

    if is_sse {
        let app_c = Arc::clone(app);
        let model_lbl = requested_model
            .clone()
            .or_else(|| app.supervisor.snapshot().model_name)
            .unwrap_or_else(|| "unknown".into());
        let stream = upstream_stream_with_usage(app_c, model_lbl, upstream.bytes_stream());
        record_activity(
            app,
            method.as_str(),
            path_and_query,
            requested_model,
            status.as_u16(),
            t0.elapsed().as_millis() as u64,
            client_label,
        );
        return Ok(builder
            .body(Body::from_stream(stream))
            .unwrap_or_else(|_| Response::default()));
    }

    let resp_bytes = upstream.bytes().await?;
    if status.is_success()
        && let Ok(v) = serde_json::from_slice::<serde_json::Value>(&resp_bytes)
        && let Some((pt, ct)) = extract_usage_counts(&v)
    {
        let model_lbl = requested_model
            .clone()
            .or_else(|| app.supervisor.snapshot().model_name)
            .unwrap_or_else(|| "unknown".into());
        app.store.lock().unwrap().record_usage(&model_lbl, pt, ct);
    }
    record_activity(
        app,
        method.as_str(),
        path_and_query,
        requested_model,
        status.as_u16(),
        t0.elapsed().as_millis() as u64,
        client_label,
    );
    Ok(builder
        .body(Body::from(resp_bytes))
        .unwrap_or_else(|_| Response::default()))
}

async fn ensure_target_loaded(
    app: &Arc<LauncherApp>,
    requested_model: Option<&str>,
) -> LauncherResult<u16> {
    let loaded_cfg = app.supervisor.snapshot().config_id;
    let resolved = {
        let st = app.store.lock().unwrap();
        let lib = app.library.lock().unwrap();
        resolve_requested_model(
            requested_model,
            loaded_cfg.as_deref(),
            st.config.settings.pin_loaded,
            &st.config.settings.model_routes,
            st.config.settings.unknown_model,
            st.config.settings.default_model.as_deref(),
            &lib.configs,
            &lib.artifacts,
        )
    }
    .ok_or_else(|| {
        LauncherError::NotFound(format!(
            "no matching model found for '{}'",
            requested_model.unwrap_or("<default>")
        ))
    })?;

    let inst = app.load_model(&resolved.config_id).await?;
    inst.port
        .ok_or_else(|| LauncherError::ServiceUnavailable("model port missing".into()))
}

fn upstream_stream_with_usage(
    app: Arc<LauncherApp>,
    model_name: String,
    mut src: impl Stream<Item = Result<axum::body::Bytes, reqwest::Error>> + Unpin + Send + 'static,
) -> impl Stream<Item = Result<axum::body::Bytes, std::io::Error>> + Send {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    tokio::spawn(async move {
        let mut tail = String::new();
        while let Some(chunk_res) = src.next().await {
            match chunk_res {
                Ok(bytes) => {
                    if let Ok(s) = std::str::from_utf8(&bytes) {
                        tail.push_str(s);
                        let cap = infernix_core::tuning::active_tuning()
                            .launcher
                            .sse_usage_tail_cap
                            .max(256);
                        if tail.len() > cap {
                            let drop_n = tail.len() - (cap / 2);
                            tail.drain(..drop_n);
                        }
                    }
                    if tx.send(Ok(bytes)).is_err() {
                        break;
                    }
                }
                Err(e) => {
                    let _ = tx.send(Err(std::io::Error::other(e.to_string())));
                    break;
                }
            }
        }
        for line in tail.lines() {
            if let Some(payload) = line.strip_prefix("data: ")
                && let Ok(v) = serde_json::from_str::<serde_json::Value>(payload)
                && let Some((pt, ct)) = extract_usage_counts(&v)
            {
                app.store.lock().unwrap().record_usage(&model_name, pt, ct);
                break;
            }
        }
    });
    tokio_stream::wrappers::UnboundedReceiverStream::new(rx)
}

fn extract_usage_counts(v: &serde_json::Value) -> Option<(u64, u64)> {
    let u = v
        .get("usage")
        .or_else(|| v.get("response").and_then(|r| r.get("usage")))?;
    let pt = u
        .get("prompt_tokens")
        .or_else(|| u.get("input_tokens"))
        .and_then(|x| x.as_u64())
        .unwrap_or(0);
    let ct = u
        .get("completion_tokens")
        .or_else(|| u.get("output_tokens"))
        .and_then(|x| x.as_u64())
        .unwrap_or(0);
    Some((pt, ct))
}

fn record_activity(
    app: &LauncherApp,
    method: &str,
    path: &str,
    model: Option<String>,
    status: u16,
    duration_ms: u64,
    client: &str,
) {
    let mut act = app.activity.lock().unwrap();
    let next_id = act.back().map_or(1, |a| a.id + 1);
    let cap = infernix_core::tuning::active_tuning()
        .launcher
        .activity_cap
        .max(1);
    while act.len() >= cap {
        act.pop_front();
    }
    act.push_back(ProxyActivityEntry {
        id: next_id,
        t: now_ms(),
        method: method.to_owned(),
        path: path.to_owned(),
        model,
        status,
        duration_ms,
        client: client.to_owned(),
    });
}

trait IntoResponseBytesExt {
    fn into_response_bytes(self) -> Response;
}
impl IntoResponseBytesExt for axum::Json<serde_json::Value> {
    fn into_response_bytes(self) -> Response {
        use axum::response::IntoResponse;
        let mut r = self.into_response();
        r.headers_mut()
            .insert("cache-control", HeaderValue::from_static("no-store"));
        r
    }
}
