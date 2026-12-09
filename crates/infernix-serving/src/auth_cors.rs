//! Authentication (`Authorization: Bearer` & `x-api-key`), `/v1/v1/` path aliasing,
//! RFC 9110 WebSocket upgrade detection, and CORS headers (`src/serve/http_server.cpp`).

use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::Response;

/// Checks exact token match against `Authorization: Bearer <token>` (case-insensitive scheme).
pub fn matches_bearer_credential(authorization: &str, expected: &str) -> bool {
    if expected.is_empty() {
        return true;
    }
    let trimmed = authorization.trim();
    if trimmed.len() <= 7 {
        return false;
    }
    let (scheme, rest) = trimmed.split_at(6);
    if !scheme.eq_ignore_ascii_case("bearer") {
        return false;
    }
    let token = rest.trim_start();
    !token.is_empty() && token == expected
}

/// Validates request authentication when `api_key` is non-empty (`Bearer` or `x-api-key`).
pub fn authorize_request(headers: &HeaderMap, api_key: &str) -> bool {
    if api_key.is_empty() {
        return true;
    }
    if let Some(auth) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        && matches_bearer_credential(auth, api_key)
    {
        return true;
    }
    if let Some(xkey) = headers.get("x-api-key").and_then(|v| v.to_str().ok())
        && xkey.trim() == api_key
    {
        return true;
    }
    false
}

/// Maps Anthropic-style doubled `/v1/v1/...` paths back to canonical `/v1/...`.
pub fn canonical_api_path(path: &str) -> &str {
    if let Some(rest) = path.strip_prefix("/v1/v1")
        && (rest.is_empty() || rest.starts_with('/'))
    {
        return &path[3..];
    }
    path
}

/// True when the request includes `Upgrade: websocket` (case-insensitive, RFC 9110 §7.8).
pub fn requests_websocket(headers: &HeaderMap) -> bool {
    headers
        .get(header::UPGRADE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.to_ascii_lowercase().contains("websocket"))
}

pub fn insert_cors_headers(res: &mut Response) {
    let h = res.headers_mut();
    h.insert(
        header::ACCESS_CONTROL_ALLOW_ORIGIN,
        HeaderValue::from_static("*"),
    );
    h.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("GET, POST, DELETE, OPTIONS"),
    );
    h.insert(
        header::ACCESS_CONTROL_ALLOW_HEADERS,
        HeaderValue::from_static(
            "Authorization, Content-Type, X-API-Key, Anthropic-Version, Anthropic-Beta",
        ),
    );
    h.insert(
        header::ACCESS_CONTROL_EXPOSE_HEADERS,
        HeaderValue::from_static("x-request-id, request-id"),
    );
}

pub fn cors_preflight_response() -> Response {
    let mut r = Response::new(axum::body::Body::empty());
    *r.status_mut() = StatusCode::NO_CONTENT;
    insert_cors_headers(&mut r);
    r
}
