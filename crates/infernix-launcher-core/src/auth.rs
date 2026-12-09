//! API key generation/hashing, Bearer/x-api-key verification, admin session cookies, and IP gating.

use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::Mutex;

use axum::http::HeaderMap;
use sha2::{Digest, Sha256};

use crate::store::now_ms;
use crate::types::{ApiKeyInfo, ApiKeyRecord, ApiKeyScope, CreatedApiKey};

pub fn sha256_hex(input: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input);
    hex::encode(hasher.finalize())
}

pub fn create_api_key(name: String, scope: ApiKeyScope, seq: u64) -> (ApiKeyRecord, CreatedApiKey) {
    let seed = format!("infernix:{name}:{seq}:{}", now_ms());
    let digest = sha256_hex(seed.as_bytes());
    let secret = format!("inx-{}", &digest[..32]);
    let prefix = format!("{}...", &secret[..10]);
    let id = digest[..12].to_owned();
    let hash = sha256_hex(secret.as_bytes());
    let ts = now_ms();

    let rec = ApiKeyRecord {
        id: id.clone(),
        name: name.clone(),
        prefix: prefix.clone(),
        scope,
        sha256_hex: hash,
        created_at: ts,
        last_used_at: None,
    };
    let created = CreatedApiKey {
        id,
        name,
        prefix,
        scope,
        key: secret,
        created_at: ts,
    };
    (rec, created)
}

pub fn to_key_info(r: &ApiKeyRecord) -> ApiKeyInfo {
    ApiKeyInfo {
        id: r.id.clone(),
        name: r.name.clone(),
        prefix: r.prefix.clone(),
        scope: r.scope,
        created_at: r.created_at,
        last_used_at: r.last_used_at,
    }
}

pub fn extract_bearer_or_key(headers: &HeaderMap) -> Option<String> {
    if let Some(auth) = headers.get("authorization").and_then(|v| v.to_str().ok())
        && let Some(tok) = auth
            .strip_prefix("Bearer ")
            .or_else(|| auth.strip_prefix("bearer "))
    {
        let trimmed = tok.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_owned());
        }
    }
    for name in ["x-api-key", "api-key"] {
        if let Some(val) = headers.get(name).and_then(|v| v.to_str().ok()) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    None
}

pub fn extract_session_cookie(headers: &HeaderMap) -> Option<String> {
    let raw = headers.get("cookie").and_then(|v| v.to_str().ok())?;
    for part in raw.split(';') {
        if let Some((k, v)) = part.trim().split_once('=')
            && k.trim() == "infernix_session"
        {
            return Some(v.trim().to_owned());
        }
    }
    None
}

pub fn authenticate_key<'a>(
    secret: &str,
    keys: &'a mut [ApiKeyRecord],
) -> Option<&'a ApiKeyRecord> {
    let digest = sha256_hex(secret.as_bytes());
    let rec = keys.iter_mut().find(|k| k.sha256_hex == digest)?;
    rec.last_used_at = Some(now_ms());
    Some(rec)
}

pub fn is_loopback_peer(peer: Option<IpAddr>) -> bool {
    peer.is_none_or(|ip| ip.is_loopback())
}

#[derive(Default)]
pub struct SessionStore {
    tokens: Mutex<HashMap<String, String>>,
}

impl SessionStore {
    pub fn issue(&self, key_id: &str) -> String {
        let tok = sha256_hex(format!("sess:{key_id}:{}", now_ms()).as_bytes());
        self.tokens
            .lock()
            .unwrap()
            .insert(tok.clone(), key_id.to_owned());
        tok
    }

    pub fn validate(&self, tok: &str) -> bool {
        self.tokens.lock().unwrap().contains_key(tok)
    }

    pub fn revoke(&self, tok: &str) {
        self.tokens.lock().unwrap().remove(tok);
    }
}
