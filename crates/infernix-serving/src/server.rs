//! Axum HTTP router, `/v1/v1/...` aliasing, Bearer/`x-api-key` auth, CORS, body limits,
//! and graceful TCP listener (`src/serve/http_server.cpp`).

use std::net::SocketAddr;
use std::sync::Arc;

use axum::extract::{DefaultBodyLimit, Path, Query, Request, State};
use axum::http::{HeaderValue, Method, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::net::TcpListener;

use crate::anthropic_messages::{handle_anthropic_count_tokens, handle_anthropic_messages};
use crate::auth_cors::{
    authorize_request, canonical_api_path, cors_preflight_response, insert_cors_headers,
};
use crate::decide::handle_decide;
use crate::error::ApiError;
use crate::metrics::unix_time_secs;
use crate::openai_chat::handle_chat_completions;
use crate::openai_responses::{
    handle_response_cancel, handle_response_compact, handle_response_delete, handle_response_get,
    handle_response_input_items, handle_response_input_tokens, handle_responses_create,
    handle_responses_get_upgrade,
};
use crate::prompt_bridge::ServingContext;
use crate::score_route::handle_score;

#[derive(Deserialize)]
struct MetricsQuery {
    format: Option<String>,
}

async fn handle_health(State(ctx): State<Arc<ServingContext>>) -> Response {
    let ok = ctx.engine.is_available();
    let status = if ok {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (
        status,
        Json(json!({ "status": if ok { "ok" } else { "unavailable" } })),
    )
        .into_response()
}

async fn handle_models(State(ctx): State<Arc<ServingContext>>) -> Json<Value> {
    let n_ctx = ctx
        .options
        .max_context_tokens_or_default(ctx.engine.metadata().max_position_embeddings);
    Json(json!({
        "object": "list",
        "data": [{
            "id": ctx.model_id,
            "object": "model",
            "created": unix_time_secs(),
            "owned_by": "infernix",
            "max_model_len": n_ctx,
            "architecture": format!("{:?}", ctx.engine.metadata().arch),
        }]
    }))
}

async fn handle_model_one(
    State(ctx): State<Arc<ServingContext>>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    if id != ctx.model_id {
        return Err(ApiError::not_found(format!("model '{id}' not found")));
    }
    Ok(Json(json!({
        "id": ctx.model_id,
        "object": "model",
        "created": unix_time_secs(),
        "owned_by": "infernix",
    })))
}

async fn handle_metrics(
    State(ctx): State<Arc<ServingContext>>,
    Query(q): Query<MetricsQuery>,
) -> Response {
    match q.format.as_deref() {
        Some("json") => {
            let mut r = Json(ctx.metrics.render_json(&ctx.model_id, &ctx.engine)).into_response();
            r.headers_mut()
                .insert("cache-control", HeaderValue::from_static("no-store"));
            r
        }
        None | Some("prometheus") => {
            let body = ctx.metrics.render_prometheus(&ctx.engine);
            let mut r = (StatusCode::OK, body).into_response();
            r.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
            );
            r.headers_mut()
                .insert("cache-control", HeaderValue::from_static("no-store"));
            r
        }
        Some(_) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"error":{"code":"invalid_format","message":"format must be json or prometheus"}})),
        )
            .into_response(),
    }
}

async fn handle_monitor(State(ctx): State<Arc<ServingContext>>) -> Response {
    let mut r = Json(ctx.metrics.render_monitor(&ctx.engine)).into_response();
    r.headers_mut()
        .insert("cache-control", HeaderValue::from_static("no-store"));
    r
}

#[derive(Deserialize)]
struct SlotsQuery {
    fail_on_no_slot: Option<String>,
}

async fn handle_slots(
    State(ctx): State<Arc<ServingContext>>,
    Query(q): Query<SlotsQuery>,
) -> Response {
    let (slots, all_busy) = ctx.metrics.render_slots(&ctx.engine);
    if q.fail_on_no_slot.as_deref() == Some("1") && all_busy {
        return ApiError {
            status: StatusCode::SERVICE_UNAVAILABLE,
            error_type: "unavailable_error",
            code: "no_slot_available",
            message: "no slot available".into(),
            anthropic: false,
            request_id: None,
        }
        .into_response();
    }
    let mut r = Json(slots).into_response();
    r.headers_mut()
        .insert("cache-control", HeaderValue::from_static("no-store"));
    r
}

trait ServeMaxCtxExt {
    fn max_context_tokens_or_default(&self, model_max: u32) -> u32;
}
impl ServeMaxCtxExt for infernix_product::serve_options::ServeOptions {
    fn max_context_tokens_or_default(&self, model_max: u32) -> u32 {
        if self.max_context_auto {
            model_max
        } else {
            self.max_context
        }
    }
}

async fn auth_and_cors_layer(
    State(ctx): State<Arc<ServingContext>>,
    req: Request,
    next: Next,
) -> Response {
    if req.method() == Method::OPTIONS {
        return cors_preflight_response();
    }
    let canon = canonical_api_path(req.uri().path()).to_owned();
    let is_public = matches!(canon.as_str(), "/health" | "/metrics");
    if !is_public && !authorize_request(req.headers(), &ctx.options.api_key) {
        let mut r = ApiError::unauthorized("invalid or missing API key").into_response();
        if canon.starts_with("/v1/messages") {
            r = ApiError::unauthorized("invalid or missing API key")
                .into_anthropic(crate::error::next_id("req"))
                .into_response();
        }
        insert_cors_headers(&mut r);
        return r;
    }
    let mut res = next.run(req).await;
    if res.status() == StatusCode::PAYLOAD_TOO_LARGE
        && !res
            .headers()
            .get(axum::http::header::CONTENT_TYPE)
            .is_some_and(|v| v.as_bytes().starts_with(b"application/json"))
    {
        res = ApiError {
            status: StatusCode::PAYLOAD_TOO_LARGE,
            error_type: "invalid_request_error",
            code: "request_too_large",
            message: format!(
                "request body exceeds configured limit of {} bytes",
                ctx.options.max_request_bytes
            ),
            anthropic: false,
            request_id: None,
        }
        .into_response();
    }
    insert_cors_headers(&mut res);
    res
}

pub fn build_router(ctx: Arc<ServingContext>) -> Router {
    let max_body = ctx.options.max_request_bytes;
    let api_routes = Router::new()
        .route("/models", get(handle_models))
        .route("/models/{id}", get(handle_model_one))
        .route("/chat/completions", post(handle_chat_completions))
        .route(
            "/responses",
            post(handle_responses_create).get(handle_responses_get_upgrade),
        )
        .route(
            "/responses/input_tokens",
            post(handle_response_input_tokens),
        )
        .route("/responses/compact", post(handle_response_compact))
        .route(
            "/responses/{id}",
            get(handle_response_get).delete(handle_response_delete),
        )
        .route("/responses/{id}/cancel", post(handle_response_cancel))
        .route(
            "/responses/{id}/input_items",
            get(handle_response_input_items),
        )
        .route("/messages", post(handle_anthropic_messages))
        .route(
            "/messages/count_tokens",
            post(handle_anthropic_count_tokens),
        )
        .route("/decide", post(handle_decide))
        .route("/systemone", post(handle_decide))
        .route("/score", post(handle_score));

    Router::new()
        .route("/health", get(handle_health))
        .route("/metrics", get(handle_metrics))
        .route("/monitor", get(handle_monitor))
        .route("/slots", get(handle_slots))
        .nest("/v1", api_routes.clone())
        .nest("/v1/v1", api_routes)
        .layer(DefaultBodyLimit::max(max_body))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&ctx),
            auth_and_cors_layer,
        ))
        .with_state(ctx)
}

pub struct BoundHttpServer {
    listener: TcpListener,
    local_addr: SocketAddr,
    app: Router,
}

impl BoundHttpServer {
    pub async fn bind(ctx: Arc<ServingContext>) -> std::io::Result<Self> {
        let addr = format!("{}:{}", ctx.options.host, ctx.options.port);
        let listener = TcpListener::bind(&addr).await?;
        let local_addr = listener.local_addr()?;
        let app = build_router(ctx);
        Ok(Self {
            listener,
            local_addr,
            app,
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub async fn serve_until<F>(self, shutdown: F) -> std::io::Result<()>
    where
        F: std::future::Future<Output = ()> + Send + 'static,
    {
        axum::serve(self.listener, self.app)
            .with_graceful_shutdown(shutdown)
            .await
    }
}
