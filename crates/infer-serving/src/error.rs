//! OpenAI & Anthropic HTTP API error envelopes, request ID generators, and `ApiError`.

use std::sync::atomic::{AtomicU64, Ordering};

use axum::http::{HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::json;

static REQ_SEQ: AtomicU64 = AtomicU64::new(1);

pub fn next_id(prefix: &str) -> String {
    let n = REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}_{n:012x}")
}

#[derive(Debug, Clone)]
pub struct ApiError {
    pub status: StatusCode,
    pub error_type: &'static str,
    pub code: &'static str,
    pub message: String,
    pub anthropic: bool,
    pub request_id: Option<String>,
}

impl ApiError {
    pub fn invalid_request(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            error_type: "invalid_request_error",
            code: "invalid_request",
            message: msg.into(),
            anthropic: false,
            request_id: None,
        }
    }

    pub fn unauthorized(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::UNAUTHORIZED,
            error_type: "authentication_error",
            code: "invalid_api_key",
            message: msg.into(),
            anthropic: false,
            request_id: None,
        }
    }

    pub fn not_found(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            error_type: "not_found_error",
            code: "not_found",
            message: msg.into(),
            anthropic: false,
            request_id: None,
        }
    }

    pub fn not_supported(code: &'static str, msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_IMPLEMENTED,
            error_type: "not_supported",
            code,
            message: msg.into(),
            anthropic: false,
            request_id: None,
        }
    }

    pub fn service_unavailable(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            error_type: "server_error",
            code: "engine_unavailable",
            message: msg.into(),
            anthropic: false,
            request_id: None,
        }
    }

    pub fn internal(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            error_type: "server_error",
            code: "internal_error",
            message: msg.into(),
            anthropic: false,
            request_id: None,
        }
    }

    pub fn into_anthropic(mut self, request_id: String) -> Self {
        self.anthropic = true;
        self.request_id = Some(request_id);
        self
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let mut res = if self.anthropic {
            let rid = self.request_id.unwrap_or_else(|| next_id("req"));
            let body = json!({
                "type": "error",
                "error": {
                    "type": self.error_type,
                    "message": self.message,
                },
                "request_id": rid,
            });
            let mut r = (self.status, axum::Json(body)).into_response();
            if let Ok(hv) = HeaderValue::from_str(&rid) {
                r.headers_mut().insert("request-id", hv);
            }
            r
        } else {
            let body = json!({
                "error": {
                    "message": self.message,
                    "type": self.error_type,
                    "code": self.code,
                }
            });
            let mut r = (self.status, axum::Json(body)).into_response();
            let rid = self.request_id.unwrap_or_else(|| next_id("req"));
            if let Ok(hv) = HeaderValue::from_str(&rid) {
                r.headers_mut().insert("x-request-id", hv);
            }
            r
        };
        res.headers_mut()
            .insert("cache-control", HeaderValue::from_static("no-store"));
        res
    }
}
