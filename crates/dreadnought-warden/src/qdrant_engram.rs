use crate::engram::{EngramPrefixSource, HotEngramPrefix};
use ahash::AHashMap;
use arc_swap::ArcSwap;
use dreadnought_core::TokenizerCodec;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use thiserror::Error;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

#[derive(Debug, Error)]
pub enum QdrantPollError {
    #[error("Qdrant socket I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Qdrant connect/read timeout after {0:?}")]
    Timeout(Duration),
    #[error("Qdrant HTTP status {status}: {body}")]
    HttpStatus { status: u16, body: String },
    #[error("Malformed Qdrant HTTP/JSON payload: {0}")]
    Protocol(String),
}

#[derive(Clone, Debug)]
pub struct QdrantEngramConfig {
    /// Local Qdrant REST address (default `"127.0.0.1:6333"`).
    pub host_port: String,
    /// Qdrant collection backing the Engram Storage Protocol (default `"archive_engrams"`).
    pub collection_name: String,
    /// Optional Qdrant `api-key` header for authenticated local/LAN instances.
    pub api_key: Option<String>,
    /// Payload integer field tracking cumulative Engram retrieval hits (default `"access_count"`).
    pub hit_counter_field: String,
    /// Payload string field naming Engram memory tier: `"core"`, `"semantic"`, `"episodic"`.
    pub tier_field: String,
    /// Payload field holding raw prompt text if `token_ids_field` is absent (default `"content"`).
    pub text_field: String,
    /// Optional payload field holding pre-encoded `[u32]` token IDs (default `"token_ids"`).
    pub token_ids_field: String,
    /// Minimum hits required before an Engram qualifies for Stage 1b VRAM pinning.
    pub min_hit_threshold: u64,
    /// Maximum top candidates fetched per Qdrant scroll query.
    pub fetch_limit: usize,
    /// Background poll interval (default `45s`, keeping snapshots fresh before the 180s Warden fires).
    pub poll_interval: Duration,
    /// Per-request socket timeout (default `3s`).
    pub request_timeout: Duration,
    /// Canonical Archive-AI / Bureau system preamble tokens prepended before every Engram block
    /// so `RadixCache` matches the exact prefix layout seen during live agent inference.
    pub system_preamble_tokens: Vec<u32>,
}

impl Default for QdrantEngramConfig {
    fn default() -> Self {
        Self {
            host_port: "127.0.0.1:6333".to_string(),
            collection_name: "archive_engrams".to_string(),
            api_key: None,
            hit_counter_field: "access_count".to_string(),
            tier_field: "tier".to_string(),
            text_field: "content".to_string(),
            token_ids_field: "token_ids".to_string(),
            min_hit_threshold: 2,
            fetch_limit: 16,
            poll_interval: Duration::from_secs(45),
            request_timeout: Duration::from_secs(3),
            system_preamble_tokens: Vec::new(),
        }
    }
}

#[derive(Serialize)]
struct ScrollRequest<'a> {
    limit: usize,
    with_payload: bool,
    with_vector: bool,
    order_by: OrderByClause<'a>,
    filter: ScrollFilter<'a>,
}

#[derive(Serialize)]
struct OrderByClause<'a> {
    key: &'a str,
    direction: &'static str,
}

#[derive(Serialize)]
struct ScrollFilter<'a> {
    must: Vec<RangeCondition<'a>>,
}

#[derive(Serialize)]
struct RangeCondition<'a> {
    key: &'a str,
    range: GteRange,
}

#[derive(Serialize)]
struct GteRange {
    gte: u64,
}

#[derive(Deserialize)]
struct ScrollResponseEnvelope {
    result: Option<ScrollResultBody>,
}

#[derive(Deserialize)]
struct ScrollResultBody {
    points: Vec<QdrantPoint>,
}

#[derive(Deserialize)]
struct QdrantPoint {
    id: Value,
    #[serde(default)]
    payload: serde_json::Map<String, Value>,
}

#[derive(Default, Debug)]
pub struct QdrantPollerMetrics {
    pub polls_succeeded: AtomicU64,
    pub polls_failed: AtomicU64,
    pub cached_tokenizations_reused: AtomicU64,
}

/// Async Qdrant HTTP/JSON poller + wait-free `EngramPrefixSource` bridge for Stage 1b.
pub struct QdrantEngramAdapter {
    cfg: QdrantEngramConfig,
    codec: Arc<dyn TokenizerCodec>,
    hot_snapshot: ArcSwap<Vec<HotEngramPrefix>>,
    token_memo: Mutex<AHashMap<u64, Vec<u32>>>,
    pub metrics: QdrantPollerMetrics,
}

impl QdrantEngramAdapter {
    pub fn new(cfg: QdrantEngramConfig, codec: Arc<dyn TokenizerCodec>) -> Self {
        Self {
            cfg,
            codec,
            hot_snapshot: ArcSwap::from_pointee(Vec::new()),
            token_memo: Mutex::new(AHashMap::with_capacity(64)),
            metrics: QdrantPollerMetrics::default(),
        }
    }

    pub fn spawn_poller(
        self: &Arc<Self>,
        shutdown: CancellationToken,
    ) -> tokio::task::JoinHandle<()> {
        let adapter = self.clone();
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(adapter.cfg.poll_interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                tokio::select! {
                    _ = shutdown.cancelled() => break,
                    _ = ticker.tick() => {
                        match adapter.poll_once().await {
                            Ok(count) => {
                                debug!(count, "Refreshed hot Engram prefix snapshot from Qdrant");
                            }
                            Err(err) => {
                                warn!(%err, "Qdrant Engram poll failed; retaining previous snapshot");
                            }
                        }
                    }
                }
            }
        })
    }

    pub async fn poll_once(&self) -> Result<usize, QdrantPollError> {
        let res = tokio::time::timeout(self.cfg.request_timeout, self.fetch_qdrant_scroll()).await;
        let envelope = match res {
            Ok(Ok(env)) => env,
            Ok(Err(e)) => {
                self.metrics.polls_failed.fetch_add(1, Ordering::Relaxed);
                return Err(e);
            }
            Err(_) => {
                self.metrics.polls_failed.fetch_add(1, Ordering::Relaxed);
                return Err(QdrantPollError::Timeout(self.cfg.request_timeout));
            }
        };

        let points = envelope.result.map(|r| r.points).unwrap_or_default();
        let mut next_hot = Vec::with_capacity(points.len());

        for pt in points {
            let raw_hits = pt
                .payload
                .get(&self.cfg.hit_counter_field)
                .and_then(value_as_u64)
                .unwrap_or(0);
            if raw_hits < self.cfg.min_hit_threshold {
                continue;
            }
            let engram_id = stringify_point_id(&pt.id);
            let tier_mult = pt
                .payload
                .get(&self.cfg.tier_field)
                .and_then(Value::as_str)
                .map(tier_priority_multiplier)
                .unwrap_or(10);
            let weighted_freq = (raw_hits.saturating_mul(tier_mult)) / 10;

            let suffix_tokens = if let Some(arr) = pt
                .payload
                .get(&self.cfg.token_ids_field)
                .and_then(Value::as_array)
            {
                let ids: Vec<u32> = arr
                    .iter()
                    .filter_map(|v| v.as_u64().map(|n| n as u32))
                    .collect();
                if ids.is_empty() {
                    continue;
                }
                ids
            } else if let Some(txt) = pt.payload.get(&self.cfg.text_field).and_then(Value::as_str) {
                if txt.is_empty() {
                    continue;
                }
                self.encode_memoized(txt)
            } else {
                continue;
            };

            let mut full_prefix =
                Vec::with_capacity(self.cfg.system_preamble_tokens.len() + suffix_tokens.len());
            full_prefix.extend_from_slice(&self.cfg.system_preamble_tokens);
            full_prefix.extend_from_slice(&suffix_tokens);

            next_hot.push(HotEngramPrefix {
                engram_id,
                tokens: full_prefix,
                access_frequency: weighted_freq.max(1),
            });
        }

        next_hot.sort_by(|a, b| b.access_frequency.cmp(&a.access_frequency));
        let count = next_hot.len();
        self.hot_snapshot.store(Arc::new(next_hot));
        self.metrics.polls_succeeded.fetch_add(1, Ordering::Relaxed);
        Ok(count)
    }

    fn encode_memoized(&self, text: &str) -> Vec<u32> {
        use std::hash::{Hash, Hasher};
        let mut h = ahash::AHasher::default();
        text.hash(&mut h);
        let key = h.finish();
        if let Some(cached) = self.token_memo.lock().get(&key).cloned() {
            self.metrics
                .cached_tokenizations_reused
                .fetch_add(1, Ordering::Relaxed);
            return cached;
        }
        let encoded = self.codec.encode(text);
        let mut guard = self.token_memo.lock();
        if guard.len() >= 512 {
            guard.clear();
        }
        guard.insert(key, encoded.clone());
        encoded
    }

    async fn fetch_qdrant_scroll(&self) -> Result<ScrollResponseEnvelope, QdrantPollError> {
        let req_body = ScrollRequest {
            limit: self.cfg.fetch_limit.max(1),
            with_payload: true,
            with_vector: false,
            order_by: OrderByClause {
                key: &self.cfg.hit_counter_field,
                direction: "desc",
            },
            filter: ScrollFilter {
                must: vec![RangeCondition {
                    key: &self.cfg.hit_counter_field,
                    range: GteRange {
                        gte: self.cfg.min_hit_threshold,
                    },
                }],
            },
        };

        let json_bytes =
            serde_json::to_vec(&req_body).map_err(|e| QdrantPollError::Protocol(e.to_string()))?;
        let path = format!("/collections/{}/points/scroll", self.cfg.collection_name);
        let api_key_header = match self.cfg.api_key {
            Some(ref k) => format!("api-key: {k}\r\n"),
            None => String::new(),
        };

        let http_req = format!(
            "POST {path} HTTP/1.1\r\n\
             Host: {}\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\
             {api_key_header}\r\n",
            self.cfg.host_port,
            json_bytes.len()
        );

        let mut stream = TcpStream::connect(&self.cfg.host_port).await?;
        stream.write_all(http_req.as_bytes()).await?;
        stream.write_all(&json_bytes).await?;
        stream.flush().await?;

        let mut raw_resp = Vec::with_capacity(8192);
        stream.read_to_end(&mut raw_resp).await?;

        let (status, body_bytes) = parse_http1_response(&raw_resp)?;
        if !(200..300).contains(&status) {
            return Err(QdrantPollError::HttpStatus {
                status,
                body: String::from_utf8_lossy(&body_bytes).into_owned(),
            });
        }

        serde_json::from_slice(&body_bytes)
            .map_err(|e| QdrantPollError::Protocol(format!("invalid Qdrant JSON: {e}")))
    }
}

impl EngramPrefixSource for QdrantEngramAdapter {
    #[inline]
    fn top_hot_prefixes(&self, limit: usize) -> Vec<HotEngramPrefix> {
        let guard = self.hot_snapshot.load();
        guard.iter().take(limit).cloned().collect()
    }
}

fn tier_priority_multiplier(tier: &str) -> u64 {
    if tier.eq_ignore_ascii_case("core")
        || tier.eq_ignore_ascii_case("identity")
        || tier.eq_ignore_ascii_case("persona")
    {
        20
    } else if tier.eq_ignore_ascii_case("semantic") || tier.eq_ignore_ascii_case("lore") {
        15
    } else if tier.eq_ignore_ascii_case("working") || tier.eq_ignore_ascii_case("scratch") {
        5
    } else {
        10
    }
}

fn value_as_u64(v: &Value) -> Option<u64> {
    v.as_u64()
        .or_else(|| v.as_i64().and_then(|n| u64::try_from(n).ok()))
        .or_else(|| v.as_f64().map(|f| f.max(0.0) as u64))
}

fn stringify_point_id(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        other => other.to_string(),
    }
}

/// Minimal RFC 9112 HTTP/1.1 response parser handling both `Content-Length` and `chunked` bodies.
fn parse_http1_response(raw: &[u8]) -> Result<(u16, Vec<u8>), QdrantPollError> {
    let header_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| QdrantPollError::Protocol("incomplete HTTP response headers".into()))?;
    let header_str = std::str::from_utf8(&raw[..header_end])
        .map_err(|e| QdrantPollError::Protocol(e.to_string()))?;
    let mut lines = header_str.lines();
    let status_line = lines
        .next()
        .ok_or_else(|| QdrantPollError::Protocol("missing HTTP status line".into()))?;
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| QdrantPollError::Protocol(format!("bad status line: {status_line}")))?;
    let is_chunked = lines.any(|line| {
        if let Some((k, v)) = line.split_once(':') {
            k.trim().eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
        } else {
            false
        }
    });
    let body_slice = &raw[header_end + 4..];
    if is_chunked {
        decode_chunked_body(body_slice).map(|b| (status_code, b))
    } else {
        Ok((status_code, body_slice.to_vec()))
    }
}

fn decode_chunked_body(mut src: &[u8]) -> Result<Vec<u8>, QdrantPollError> {
    let mut out = Vec::with_capacity(src.len());
    loop {
        let Some(crlf) = src.windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_str = std::str::from_utf8(&src[..crlf])
            .map_err(|e| QdrantPollError::Protocol(e.to_string()))?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let chunk_len = usize::from_str_radix(size_str, 16)
            .map_err(|e| QdrantPollError::Protocol(format!("bad chunk length '{size_str}': {e}")))?;
        src = &src[crlf + 2..];
        if chunk_len == 0 {
            break;
        }
        if src.len() < chunk_len + 2 {
            return Err(QdrantPollError::Protocol("truncated HTTP chunk".into()));
        }
        out.extend_from_slice(&src[..chunk_len]);
        src = &src[chunk_len + 2..];
    }
    Ok(out)
}
