//! Media payload acquisition from local files or `data:...;base64,...` URIs
//! with byte budget checks and deterministic content-addressed keys.

use std::fs::File;
use std::io::Read;
use std::path::PathBuf;

use base64::Engine;
use infernix_core::content_hash::fast_hash64;

use crate::error::{MediaError, MediaResult};

/// Supported local or inline media payload references.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MediaSource {
    LocalPath(PathBuf),
    DataUri(String),
}

/// Loads raw media bytes from `source` without exceeding `max_bytes`, returning
/// `(bytes, cache_key_u64)` where `cache_key_u64` is a deterministic XXH3 content hash.
pub fn load_media_bytes(source: &MediaSource, max_bytes: usize) -> MediaResult<(Vec<u8>, u64)> {
    let bytes = match source {
        MediaSource::LocalPath(path) => {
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
            buf
        }
        MediaSource::DataUri(uri) => decode_data_uri(uri, max_bytes)?,
    };
    let key = fast_hash64(&bytes);
    Ok((bytes, key))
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
    // Quick upper bound estimate before decoding.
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
