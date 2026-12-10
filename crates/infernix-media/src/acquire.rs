//! Media payload acquisition from local files, `data:...;base64,...` URIs,
//! remote HTTP(S) URLs, and video files with byte budget checks and XXH3 keys.

use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static TEMP_VID_SEQ: AtomicU64 = AtomicU64::new(0);

use base64::Engine;
use infernix_core::content_hash::fast_hash64;

use crate::error::{MediaError, MediaResult};
use crate::remote_fetch::{RemoteFetchConfig, RemoteMediaCache, fetch_remote_bytes};
use crate::video::{RgbImage, VideoDecodeOptions, decode_video_frames};

/// Supported local, inline, remote, or video media payload references.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MediaSource {
    LocalPath(PathBuf),
    DataUri(String),
    RemoteUrl(String),
    VideoPath(PathBuf),
}

fn read_local_file_bytes(path: &Path, max_bytes: usize) -> MediaResult<Vec<u8>> {
    let meta = std::fs::metadata(path)?;
    if meta.len() > max_bytes as u64 {
        return Err(MediaError::BudgetExceeded(format!(
            "media file '{}' size {} exceeds budget {max_bytes}",
            path.display(),
            meta.len()
        )));
    }
    let file = File::open(path)?;
    let mut limited = file.take((max_bytes as u64) + 1);
    let mut buf = Vec::with_capacity((meta.len() as usize).min(max_bytes));
    limited.read_to_end(&mut buf)?;
    if buf.len() > max_bytes {
        return Err(MediaError::BudgetExceeded(format!(
            "media file '{}' exceeded budget {max_bytes}",
            path.display()
        )));
    }
    Ok(buf)
}

fn fetch_remote_bytes_blocking(url: &str, max_bytes: usize) -> MediaResult<(Vec<u8>, u64)> {
    let cfg = RemoteFetchConfig {
        max_bytes,
        ..RemoteFetchConfig::default()
    };
    let run = || -> MediaResult<(Vec<u8>, u64)> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        rt.block_on(fetch_remote_bytes(url, &cfg))
    };
    if tokio::runtime::Handle::try_current().is_ok() {
        let url_owned = url.to_owned();
        std::thread::spawn(move || -> MediaResult<(Vec<u8>, u64)> {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()?;
            rt.block_on(fetch_remote_bytes(&url_owned, &cfg))
        })
        .join()
        .map_err(|_| MediaError::InvalidInput("remote fetch thread panicked".into()))?
    } else {
        run()
    }
}

/// Synchronously loads raw media bytes from `source` without exceeding `max_bytes`,
/// returning `(bytes, cache_key_u64)` using a deterministic XXH3 content hash.
pub fn load_media_bytes(source: &MediaSource, max_bytes: usize) -> MediaResult<(Vec<u8>, u64)> {
    let bytes = match source {
        MediaSource::LocalPath(path) | MediaSource::VideoPath(path) => {
            read_local_file_bytes(path, max_bytes)?
        }
        MediaSource::DataUri(uri) => decode_data_uri(uri, max_bytes)?,
        MediaSource::RemoteUrl(url) => return fetch_remote_bytes_blocking(url, max_bytes),
    };
    let key = fast_hash64(&bytes);
    Ok((bytes, key))
}

/// Asynchronously loads raw media bytes from `source`, using `cache` for single-flight
/// deduplication on [`MediaSource::RemoteUrl`].
pub async fn load_media_bytes_async(
    source: &MediaSource,
    cache: &RemoteMediaCache,
    max_bytes: usize,
) -> MediaResult<(Vec<u8>, u64)> {
    match source {
        MediaSource::LocalPath(path) | MediaSource::VideoPath(path) => {
            let path = path.clone();
            let bytes =
                tokio::task::spawn_blocking(move || read_local_file_bytes(&path, max_bytes))
                    .await
                    .map_err(|e| MediaError::InvalidInput(format!("file task failed: {e}")))??;
            let key = fast_hash64(&bytes);
            Ok((bytes, key))
        }
        MediaSource::DataUri(uri) => {
            let bytes = decode_data_uri(uri, max_bytes)?;
            let key = fast_hash64(&bytes);
            Ok((bytes, key))
        }
        MediaSource::RemoteUrl(url) => {
            let (bytes, key) = cache.fetch(url).await?;
            if bytes.len() > max_bytes {
                return Err(MediaError::BudgetExceeded(format!(
                    "remote media '{}' length {} exceeds budget {max_bytes}",
                    url,
                    bytes.len()
                )));
            }
            Ok((bytes, key))
        }
    }
}

struct TempFileGuard(PathBuf);
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Acquires decoded RGB video frames from any [`MediaSource`].
pub async fn acquire_video_frames(
    source: &MediaSource,
    video_opts: &VideoDecodeOptions,
    cache: &RemoteMediaCache,
    max_bytes: usize,
) -> MediaResult<Vec<RgbImage>> {
    let opts = *video_opts;
    match source {
        MediaSource::VideoPath(path) | MediaSource::LocalPath(path) => {
            let path = path.clone();
            tokio::task::spawn_blocking(move || decode_video_frames(&path, &opts))
                .await
                .map_err(|e| MediaError::InvalidInput(format!("video decode task failed: {e}")))?
        }
        MediaSource::RemoteUrl(_) | MediaSource::DataUri(_) => {
            let (bytes, hash) = load_media_bytes_async(source, cache, max_bytes).await?;
            let ns = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let seq = TEMP_VID_SEQ.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let tmp_path =
                std::env::temp_dir().join(format!("infernix_vid_{hash:016x}_{pid}_{seq}_{ns}.bin"));
            tokio::task::spawn_blocking(move || {
                let mut f = OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&tmp_path)?;
                f.write_all(&bytes)?;
                f.flush()?;
                let guard = TempFileGuard(tmp_path);
                decode_video_frames(&guard.0, &opts)
            })
            .await
            .map_err(|e| MediaError::InvalidInput(format!("video decode task failed: {e}")))?
        }
    }
}

/// Decodes a `data:[<mediatype>][;base64],<data>` URI strictly checking `max_bytes`.
pub fn decode_data_uri(uri: &str, max_bytes: usize) -> MediaResult<Vec<u8>> {
    let rest = uri
        .strip_prefix("data:")
        .ok_or_else(|| MediaError::InvalidInput("data URI missing 'data:' scheme".into()))?;
    let (header, body) = rest
        .split_once(',')
        .ok_or_else(|| MediaError::InvalidInput("data URI missing ',' separator".into()))?;
    if !header
        .split(';')
        .any(|part| part.eq_ignore_ascii_case("base64"))
    {
        return Err(MediaError::InvalidInput(
            "only base64-encoded data URIs are supported".into(),
        ));
    }

    let cleaned: String = body.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    if (cleaned.len() / 4) * 3 > max_bytes + 3 {
        return Err(MediaError::BudgetExceeded(format!(
            "base64 data URI exceeds max_bytes {max_bytes}"
        )));
    }
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(cleaned)
        .map_err(|e| MediaError::InvalidInput(format!("invalid base64 data URI: {e}")))?;
    if decoded.len() > max_bytes {
        return Err(MediaError::BudgetExceeded(format!(
            "decoded data URI length {} exceeds max_bytes {max_bytes}",
            decoded.len()
        )));
    }
    Ok(decoded)
}
