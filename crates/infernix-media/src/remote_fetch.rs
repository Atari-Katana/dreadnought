//! Remote HTTP(S) media fetching with SSRF protection, redirect validation,
//! streaming byte-budget enforcement, and single-flight request deduplication.

use std::collections::{HashMap, VecDeque};
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use infernix_core::content_hash::fast_hash64;
use parking_lot::Mutex;
use reqwest::redirect::Policy;
use reqwest::{Client, Url};
use tokio::sync::watch;

use crate::error::{MediaError, MediaResult};

/// Policy governing remote HTTP(S) media acquisition.
#[derive(Debug, Clone)]
pub struct RemoteFetchConfig {
    pub timeout: Duration,
    pub max_bytes: usize,
    pub max_redirects: usize,
    pub allow_private_ips: bool,
}

impl Default for RemoteFetchConfig {
    fn default() -> Self {
        let m = &infernix_core::tuning::active_tuning().media;
        Self {
            timeout: Duration::from_secs(m.remote_timeout_secs),
            max_bytes: m.remote_max_bytes,
            max_redirects: m.remote_max_redirects,
            allow_private_ips: false,
        }
    }
}

#[derive(Clone)]
enum CachedErr {
    Budget(String),
    Invalid(String),
    Io(String),
}

impl CachedErr {
    fn from_err(e: &MediaError) -> Self {
        match e {
            MediaError::BudgetExceeded(m) => Self::Budget(m.clone()),
            MediaError::Io(io) => Self::Io(io.to_string()),
            other => Self::Invalid(other.to_string()),
        }
    }
    fn to_media_err(&self) -> MediaError {
        match self {
            Self::Budget(m) => MediaError::BudgetExceeded(m.clone()),
            Self::Invalid(m) => MediaError::InvalidInput(m.clone()),
            Self::Io(m) => MediaError::Io(std::io::Error::other(m.clone())),
        }
    }
}

type InflightOutcome = Result<(Vec<u8>, u64), CachedErr>;
type InflightRx = watch::Receiver<Option<InflightOutcome>>;

#[derive(Default)]
struct CacheState {
    inflight: HashMap<String, InflightRx>,
    completed: HashMap<String, (Vec<u8>, u64)>,
    order: VecDeque<String>,
    total_bytes: usize,
}

/// Thread-safe single-flight deduplicating cache for remote HTTP(S) media payloads.
#[derive(Clone)]
pub struct RemoteMediaCache {
    config: RemoteFetchConfig,
    max_cache_bytes: usize,
    state: Arc<Mutex<CacheState>>,
}

struct InflightGuard {
    url: String,
    state: Arc<Mutex<CacheState>>,
    active: bool,
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        if self.active {
            self.state.lock().inflight.remove(&self.url);
        }
    }
}

impl RemoteMediaCache {
    pub fn new(config: RemoteFetchConfig) -> Self {
        let cap = infernix_core::tuning::active_tuning()
            .media
            .remote_cache_max_bytes;
        Self::with_max_cache_bytes(config, cap)
    }

    pub fn with_max_cache_bytes(config: RemoteFetchConfig, max_cache_bytes: usize) -> Self {
        Self {
            config,
            max_cache_bytes,
            state: Arc::new(Mutex::new(CacheState::default())),
        }
    }

    pub fn config(&self) -> &RemoteFetchConfig {
        &self.config
    }

    fn record_success(&self, url: &str, bytes: &[u8], hash: u64) {
        let mut st = self.state.lock();
        st.inflight.remove(url);
        if bytes.len() <= self.max_cache_bytes && !st.completed.contains_key(url) {
            while st.total_bytes + bytes.len() > self.max_cache_bytes {
                let Some(evict) = st.order.pop_front() else {
                    break;
                };
                if let Some((old, _)) = st.completed.remove(&evict) {
                    st.total_bytes = st.total_bytes.saturating_sub(old.len());
                }
            }
            st.total_bytes += bytes.len();
            st.order.push_back(url.to_owned());
            st.completed.insert(url.to_owned(), (bytes.to_vec(), hash));
        }
    }

    /// Fetches `url`, deduplicating concurrent in-flight HTTP GETs and caching completed payloads.
    pub async fn fetch(&self, url: &str) -> MediaResult<(Vec<u8>, u64)> {
        enum Action {
            Hit((Vec<u8>, u64)),
            Follow(InflightRx),
            Lead(watch::Sender<Option<InflightOutcome>>),
        }
        let action = {
            let mut st = self.state.lock();
            if let Some((b, h)) = st.completed.get(url) {
                Action::Hit((b.clone(), *h))
            } else if let Some(rx) = st.inflight.get(url) {
                Action::Follow(rx.clone())
            } else {
                let (tx, rx) = watch::channel(None);
                st.inflight.insert(url.to_owned(), rx);
                Action::Lead(tx)
            }
        };
        match action {
            Action::Hit(res) => Ok(res),
            Action::Follow(mut rx) => {
                let _ = rx.wait_for(|v| v.is_some()).await;
                match rx.borrow().as_ref() {
                    Some(Ok((b, h))) => Ok((b.clone(), *h)),
                    Some(Err(e)) => Err(e.to_media_err()),
                    None => Err(MediaError::InvalidInput(format!(
                        "remote fetch cancelled for {url}"
                    ))),
                }
            }
            Action::Lead(tx) => {
                let mut guard = InflightGuard {
                    url: url.to_owned(),
                    state: Arc::clone(&self.state),
                    active: true,
                };
                let res = fetch_remote_bytes(url, &self.config).await;
                let outcome = match &res {
                    Ok((bytes, hash)) => {
                        self.record_success(url, bytes, *hash);
                        guard.active = false;
                        Ok((bytes.clone(), *hash))
                    }
                    Err(err) => {
                        self.state.lock().inflight.remove(url);
                        guard.active = false;
                        Err(CachedErr::from_err(err))
                    }
                };
                let _ = tx.send(Some(outcome));
                res
            }
        }
    }
}

fn is_disallowed_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let oct = v4.octets();
            let cgnat = oct[0] == 100 && (oct[1] & 0b1100_0000) == 64;
            let benchmark = oct[0] == 198 && (oct[1] & 0b1111_1110) == 18;
            let reserved = oct[0] >= 240;
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.is_multicast()
                || v4.is_broadcast()
                || v4.is_documentation()
                || cgnat
                || benchmark
                || reserved
        }
        IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped().or_else(|| v6.to_ipv4()) {
                return is_disallowed_ip(IpAddr::V4(mapped));
            }
            let s0 = v6.segments()[0];
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || (s0 & 0xfe00) == 0xfc00
                || (s0 & 0xffc0) == 0xfe80
                || (s0 & 0xffc0) == 0xfec0
        }
    }
}

async fn validate_and_resolve(
    url: &Url,
    allow_private: bool,
) -> MediaResult<(String, Vec<SocketAddr>)> {
    if !matches!(url.scheme(), "http" | "https") {
        return Err(MediaError::InvalidInput(format!(
            "unsupported remote scheme '{}'",
            url.scheme()
        )));
    }
    let raw_host = url
        .host_str()
        .filter(|h| !h.is_empty())
        .ok_or_else(|| MediaError::InvalidInput("remote URL missing host".into()))?;
    let host = raw_host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(raw_host)
        .to_owned();
    let port = url
        .port_or_known_default()
        .ok_or_else(|| MediaError::InvalidInput("remote URL missing known port".into()))?;
    let addrs: Vec<SocketAddr> = if let Ok(ip) = host.parse::<IpAddr>() {
        vec![SocketAddr::new(ip, port)]
    } else {
        tokio::net::lookup_host((host.as_str(), port))
            .await
            .map_err(|e| MediaError::InvalidInput(format!("DNS lookup failed for '{host}': {e}")))?
            .collect()
    };
    if addrs.is_empty() {
        return Err(MediaError::InvalidInput(format!(
            "DNS returned no addrs for '{host}'"
        )));
    }
    if !allow_private && let Some(bad) = addrs.iter().find(|a| is_disallowed_ip(a.ip())) {
        return Err(MediaError::InvalidInput(format!(
            "SSRF protection blocked disallowed IP {} for '{host}'",
            bad.ip()
        )));
    }
    Ok((host, addrs))
}

/// Fetches remote `http://` or `https://` media bytes with SSRF, redirect, and byte-cap checks.
pub async fn fetch_remote_bytes(
    raw_url: &str,
    cfg: &RemoteFetchConfig,
) -> MediaResult<(Vec<u8>, u64)> {
    let mut current = Url::parse(raw_url)
        .map_err(|e| MediaError::InvalidInput(format!("invalid remote URL '{raw_url}': {e}")))?;
    for hop in 0..=cfg.max_redirects {
        let (host, addrs) = validate_and_resolve(&current, cfg.allow_private_ips).await?;
        let mut builder = Client::builder()
            .redirect(Policy::none())
            .timeout(cfg.timeout);
        if host.parse::<IpAddr>().is_err() {
            builder = builder.resolve_to_addrs(&host, &addrs);
        }
        let client = builder
            .build()
            .map_err(|e| MediaError::InvalidInput(format!("HTTP client build failed: {e}")))?;
        let mut resp = client
            .get(current.clone())
            .send()
            .await
            .map_err(|e| MediaError::InvalidInput(format!("HTTP fetch failed: {e}")))?;
        if resp.status().is_redirection() {
            if hop == cfg.max_redirects {
                return Err(MediaError::InvalidInput(format!(
                    "exceeded max_redirects ({})",
                    cfg.max_redirects
                )));
            }
            let loc = resp
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|v| v.to_str().ok())
                .ok_or_else(|| {
                    MediaError::InvalidInput("redirect missing Location header".into())
                })?;
            current = current
                .join(loc)
                .map_err(|e| MediaError::InvalidInput(format!("invalid redirect '{loc}': {e}")))?;
            continue;
        }
        if !resp.status().is_success() {
            return Err(MediaError::InvalidInput(format!(
                "HTTP {} fetching {current}",
                resp.status()
            )));
        }
        if let Some(len) = resp.content_length()
            && len > cfg.max_bytes as u64
        {
            return Err(MediaError::BudgetExceeded(format!(
                "Content-Length {len} exceeds max_bytes {}",
                cfg.max_bytes
            )));
        }
        let cap = resp
            .content_length()
            .and_then(|l| usize::try_from(l).ok())
            .map_or(0, |l| l.min(cfg.max_bytes));
        let mut buf = Vec::with_capacity(cap);
        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| MediaError::InvalidInput(format!("HTTP stream failed: {e}")))?
        {
            if buf.len().saturating_add(chunk.len()) > cfg.max_bytes {
                return Err(MediaError::BudgetExceeded(format!(
                    "stream exceeded max_bytes {}",
                    cfg.max_bytes
                )));
            }
            buf.extend_from_slice(&chunk);
        }
        let hash = fast_hash64(&buf);
        return Ok((buf, hash));
    }
    Err(MediaError::InvalidInput("redirect loop terminated".into()))
}
