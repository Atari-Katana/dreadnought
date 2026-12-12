//! Axum router binding management API, public proxy routes, static WebUI, and background loops.

use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use axum::extract::{ConnectInfo, Request, State};
use axum::http::StatusCode;
use axum::middleware::{self, Next};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{any, delete, get, post};
use axum::{Json, Router};
use serde_json::json;
use tokio::net::TcpListener;

use crate::auth::{extract_bearer_or_key, extract_session_cookie, is_loopback_peer};
use crate::management_api as mgmt;
use crate::management_extra as mgmt_extra;
use crate::public_api;
use crate::state::LauncherApp;
use crate::tuning_api;
use crate::types::ApiKeyScope;

async fn admin_guard(State(app): State<Arc<LauncherApp>>, req: Request, next: Next) -> Response {
    let path = req.uri().path().to_owned();
    if path == "/launcher/api/session" {
        return next.run(req).await;
    }

    let peer: Option<IpAddr> = req
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ci| ci.0.ip());

    let (allow_remote, has_admin_keys) = {
        let st = app.store.lock().unwrap();
        (
            st.config.settings.allow_remote_admin,
            st.config
                .api_keys
                .iter()
                .any(|k| k.scope == ApiKeyScope::Admin),
        )
    };

    if !is_loopback_peer(peer) && !allow_remote {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"error":{"code":"forbidden","message":"remote admin access disabled"}})),
        )
            .into_response();
    }

    if has_admin_keys {
        let headers = req.headers();
        let valid_session =
            extract_session_cookie(headers).is_some_and(|t| app.sessions.validate(&t));
        let valid_key = extract_bearer_or_key(headers).is_some_and(|secret| {
            let mut st = app.store.lock().unwrap();
            crate::auth::authenticate_key(&secret, &mut st.config.api_keys)
                .is_some_and(|r| r.scope == ApiKeyScope::Admin)
        });
        if !valid_session && !valid_key {
            return (
                StatusCode::UNAUTHORIZED,
                Json(json!({"error":{"code":"unauthorized","message":"admin session or key required"}})),
            )
                .into_response();
        }
    }

    next.run(req).await
}

async fn serve_webui(State(app): State<Arc<LauncherApp>>) -> Response {
    match app.ui_index_html() {
        Some(html) => Html(html).into_response(),
        None => (
            StatusCode::SERVICE_UNAVAILABLE,
            "infernix-launcher WebUI bundle missing",
        )
            .into_response(),
    }
}

pub fn build_launcher_router(app: Arc<LauncherApp>) -> Router {
    let mgmt_routes = Router::new()
        .route("/state", get(mgmt::get_state))
        .route("/settings", get(mgmt::get_settings).put(mgmt::put_settings))
        .route("/library", get(mgmt::get_library))
        .route("/library/rescan", post(mgmt::post_rescan))
        .route("/dirs", post(mgmt::post_dir).delete(mgmt::delete_dir))
        .route(
            "/models/{id}/config",
            get(mgmt::get_model_config).put(mgmt::put_model_config),
        )
        .route("/models/{key}/configs", post(mgmt::post_model_variant))
        .route("/models/{id}/script", get(mgmt::get_model_script))
        .route("/models/{id}/plan", post(mgmt::post_model_plan))
        .route("/models/{id}/load", post(mgmt::post_model_load))
        .route("/unload", post(mgmt::post_unload))
        .route("/instance", get(mgmt::get_instance))
        .route("/logs", get(mgmt::get_logs))
        .route("/eventlog", get(mgmt::get_eventlog))
        .route("/telemetry", get(mgmt::get_telemetry))
        .route("/activity", get(mgmt::get_activity))
        .route("/serve/options", get(mgmt::get_serve_options))
        .route("/catalog", get(mgmt::get_catalog))
        .route("/hf/files", get(mgmt::get_hf_files))
        .route(
            "/downloads",
            get(mgmt::get_downloads).post(mgmt::post_download),
        )
        .route("/downloads/{id}/{action}", post(mgmt::post_download_action))
        .route("/downloads/{id}", delete(mgmt::delete_download))
        .route("/keys", post(mgmt_extra::post_key))
        .route("/keys/{id}", delete(mgmt_extra::delete_key))
        .route(
            "/session",
            get(mgmt_extra::get_session)
                .post(mgmt_extra::post_session)
                .delete(mgmt_extra::delete_session),
        )
        .route("/chats", get(mgmt_extra::get_chats))
        .route(
            "/chats/{id}",
            get(mgmt_extra::get_chat)
                .put(mgmt_extra::put_chat)
                .delete(mgmt_extra::delete_chat),
        )
        .route("/usage", get(mgmt_extra::get_usage))
        .route("/fs", get(mgmt_extra::get_fs))
        .route("/fs/mkdir", post(mgmt_extra::post_fs_mkdir))
        .route("/events", get(mgmt_extra::get_events_sse))
        .route("/ablation", get(mgmt_extra::get_ablation))
        .route("/ablation/python", post(mgmt_extra::post_ablation_python))
        .route("/ablation/runs", post(mgmt_extra::post_ablation_run))
        .route("/ablation/stop", post(mgmt_extra::post_ablation_stop))
        .route("/infernix/release", get(mgmt_extra::get_release))
        .route("/infernix/check", post(mgmt_extra::post_release_check))
        .route(
            "/tuning",
            get(tuning_api::get_tuning).put(tuning_api::put_tuning),
        )
        .route("/tuning/run", post(tuning_api::post_tuning_run))
        .route("/tuning/reset", post(tuning_api::post_tuning_reset))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&app),
            admin_guard,
        ));

    Router::new()
        .route("/", get(serve_webui))
        .nest("/launcher/api", mgmt_routes)
        .route("/health", get(public_api::handle_public_proxy))
        .route("/metrics", get(public_api::handle_public_proxy))
        .route("/slots", get(public_api::handle_public_proxy))
        .route("/monitor", get(public_api::handle_public_proxy))
        .route("/models/load", post(public_api::handle_llamacpp_load))
        .route("/models/unload", post(public_api::handle_llamacpp_unload))
        .route(
            "/v1/models",
            get(public_api::handle_public_models).options(public_api::handle_public_options),
        )
        .route(
            "/v1/v1/models",
            get(public_api::handle_public_models).options(public_api::handle_public_options),
        )
        .route("/v1/{*rest}", any(public_api::handle_public_proxy))
        .route("/v1/v1/{*rest}", any(public_api::handle_public_proxy))
        .with_state(app)
}

pub struct BoundLauncherServer {
    listener: TcpListener,
    local_addr: SocketAddr,
    app: Arc<LauncherApp>,
}

impl BoundLauncherServer {
    pub async fn bind(app: Arc<LauncherApp>) -> std::io::Result<Self> {
        let host = app.effective_host();
        let port = app.effective_port();
        let listener = TcpListener::bind((host.as_str(), port)).await?;
        let local_addr = listener.local_addr()?;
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
        let bg_app = Arc::clone(&self.app);
        let tick_ms = infernix_core::tuning::active_tuning()
            .launcher
            .watchdog_tick_ms
            .max(100);
        let bg_handle = tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_millis(tick_ms));
            loop {
                interval.tick().await;
                bg_app.telemetry.lock().unwrap().sample_now();
                bg_app.watchdog_step().await;
            }
        });

        let autoload_target = if self.app.skip_autoload.load(Ordering::Acquire) {
            None
        } else {
            let st = self.app.store.lock().unwrap();
            if st.config.settings.autoload {
                st.config.settings.default_model.clone()
            } else {
                None
            }
        };
        let autoload_app = Arc::clone(&self.app);
        let autoload_handle = autoload_target.map(|target_name| {
            tokio::spawn(async move {
                let cfg_id = {
                    let lib = autoload_app.library.lock().unwrap();
                    crate::routing::find_config_by_name(&target_name, &lib.configs, &lib.artifacts)
                        .map(|c| c.id.clone())
                };
                if let Some(id) = cfg_id {
                    let _ = autoload_app.load_model(&id).await;
                } else {
                    autoload_app.emit_event(
                        "autoload",
                        format!("default_model '{target_name}' not found in library"),
                    );
                }
            })
        });

        let router = build_launcher_router(Arc::clone(&self.app));
        let res = axum::serve(
            self.listener,
            router.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .with_graceful_shutdown(shutdown)
        .await;

        if let Some(h) = autoload_handle {
            h.abort();
            let _ = h.await;
        }
        bg_handle.abort();
        self.app.shutdown().await;
        res
    }
}
