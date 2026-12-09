//! Binary persistent prefix cache serializer/loader with XXH3 integrity checksums,
//! fingerprint validation, atomic temp-file rename, and kept SSD filename derivation
//! (`prefix_cache/persist_file.cpp`).

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use xxhash_rust::xxh3::xxh3_64;

use crate::error::{RuntimeError, RuntimeResult};
use crate::prefix_index::SnapshotKind;

const PERSIST_MAGIC: &[u8; 8] = b"IFXPC001";
const PERSIST_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersistedSnapshotRecord {
    pub tokens: Vec<i32>,
    pub payload: Vec<u8>,
    pub kind: SnapshotKind,
    pub hits: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersistedPrefixCache {
    pub fingerprint: String,
    pub geometry: Vec<u8>,
    pub records: Vec<PersistedSnapshotRecord>,
}

/// Deterministic kept SSD backing path matching `persist_file::kept_ssd_file`.
pub fn kept_ssd_file(ssd_dir: &Path, prefix_cache_file: &Path) -> PathBuf {
    let abs =
        fs::canonicalize(prefix_cache_file).unwrap_or_else(|_| prefix_cache_file.to_path_buf());
    let hash = xxh3_64(abs.to_string_lossy().as_bytes());
    ssd_dir.join(format!("infernix_ssd_{hash:016x}.bin"))
}

/// Atomically writes persistent prefix cache snapshots with header + per-record XXH3 digests.
pub fn save_prefix_cache(path: &Path, cache: &PersistedPrefixCache) -> RuntimeResult<()> {
    let mut body = Vec::new();
    let fp_bytes = cache.fingerprint.as_bytes();
    body.extend_from_slice(&(fp_bytes.len() as u32).to_le_bytes());
    body.extend_from_slice(fp_bytes);
    body.extend_from_slice(&(cache.geometry.len() as u32).to_le_bytes());
    body.extend_from_slice(&cache.geometry);
    body.extend_from_slice(&(cache.records.len() as u32).to_le_bytes());

    for rec in &cache.records {
        let kind_u8 = match rec.kind {
            SnapshotKind::Tap => 0u8,
            SnapshotKind::Endpoint => 1,
            SnapshotKind::OutputBoundary => 2,
            SnapshotKind::Boundary => 3,
        };
        body.push(kind_u8);
        body.extend_from_slice(&rec.hits.to_le_bytes());
        body.extend_from_slice(&(rec.tokens.len() as u32).to_le_bytes());
        for &tok in &rec.tokens {
            body.extend_from_slice(&tok.to_le_bytes());
        }
        let digest = xxh3_64(&rec.payload);
        body.extend_from_slice(&digest.to_le_bytes());
        body.extend_from_slice(&(rec.payload.len() as u64).to_le_bytes());
        body.extend_from_slice(&rec.payload);
    }

    let body_hash = xxh3_64(&body);
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("tmp_save");
    {
        let mut f = File::create(&tmp)?;
        f.write_all(PERSIST_MAGIC)?;
        f.write_all(&PERSIST_VERSION.to_le_bytes())?;
        f.write_all(&body_hash.to_le_bytes())?;
        f.write_all(&(body.len() as u64).to_le_bytes())?;
        f.write_all(&body)?;
        f.sync_all()?;
    }
    fs::rename(&tmp, path)?;
    Ok(())
}

/// Loads and cryptographically validates a persisted prefix cache against `(fingerprint, geometry)`.
pub fn load_prefix_cache(
    path: &Path,
    expected_fingerprint: &str,
    expected_geometry: &[u8],
) -> RuntimeResult<PersistedPrefixCache> {
    let mut raw = Vec::new();
    File::open(path)?.read_to_end(&mut raw)?;
    if raw.len() < 28 {
        return Err(RuntimeError::PersistCorrupt("truncated file header".into()));
    }
    if &raw[0..8] != PERSIST_MAGIC {
        return Err(RuntimeError::PersistCorrupt("invalid persist magic".into()));
    }
    let ver = u32::from_le_bytes(raw[8..12].try_into().unwrap());
    if ver != PERSIST_VERSION {
        return Err(RuntimeError::PersistCorrupt(format!(
            "unsupported persist version {ver}"
        )));
    }
    let expected_hash = u64::from_le_bytes(raw[12..20].try_into().unwrap());
    let body_len = u64::from_le_bytes(raw[20..28].try_into().unwrap()) as usize;
    let body = raw
        .get(28..28 + body_len)
        .ok_or_else(|| RuntimeError::PersistCorrupt("truncated persist body".into()))?;
    if xxh3_64(body) != expected_hash {
        return Err(RuntimeError::PersistCorrupt(
            "persist body checksum mismatch".into(),
        ));
    }

    let mut cur = 0usize;
    let read_u32 = |c: &mut usize| -> RuntimeResult<u32> {
        let sl = body
            .get(*c..*c + 4)
            .ok_or_else(|| RuntimeError::PersistCorrupt("unexpected EOF".into()))?;
        *c += 4;
        Ok(u32::from_le_bytes(sl.try_into().unwrap()))
    };
    let read_u64 = |c: &mut usize| -> RuntimeResult<u64> {
        let sl = body
            .get(*c..*c + 8)
            .ok_or_else(|| RuntimeError::PersistCorrupt("unexpected EOF".into()))?;
        *c += 8;
        Ok(u64::from_le_bytes(sl.try_into().unwrap()))
    };

    let fp_len = read_u32(&mut cur)? as usize;
    let fp_bytes = body
        .get(cur..cur + fp_len)
        .ok_or_else(|| RuntimeError::PersistCorrupt("bad fingerprint".into()))?;
    cur += fp_len;
    let fp = String::from_utf8(fp_bytes.to_vec())
        .map_err(|_| RuntimeError::PersistCorrupt("non-utf8 fingerprint".into()))?;
    if fp != expected_fingerprint {
        return Err(RuntimeError::PersistCorrupt(format!(
            "fingerprint mismatch: file '{fp}' != expected '{expected_fingerprint}'"
        )));
    }

    let geom_len = read_u32(&mut cur)? as usize;
    let geom = body
        .get(cur..cur + geom_len)
        .ok_or_else(|| RuntimeError::PersistCorrupt("bad geometry".into()))?
        .to_vec();
    cur += geom_len;
    if geom != expected_geometry {
        return Err(RuntimeError::PersistCorrupt(
            "model geometry mismatch".into(),
        ));
    }

    let count = read_u32(&mut cur)? as usize;
    let mut records = Vec::with_capacity(count);
    for _ in 0..count {
        let kind = match *body
            .get(cur)
            .ok_or_else(|| RuntimeError::PersistCorrupt("missing record kind".into()))?
        {
            0 => SnapshotKind::Tap,
            1 => SnapshotKind::Endpoint,
            2 => SnapshotKind::OutputBoundary,
            3 => SnapshotKind::Boundary,
            other => {
                return Err(RuntimeError::PersistCorrupt(format!(
                    "unknown snapshot kind {other}"
                )));
            }
        };
        cur += 1;
        let hits = read_u32(&mut cur)?;
        let n_tok = read_u32(&mut cur)? as usize;
        let mut tokens = Vec::with_capacity(n_tok);
        for _ in 0..n_tok {
            tokens.push(read_u32(&mut cur)? as i32);
        }
        let p_hash = read_u64(&mut cur)?;
        let p_len = read_u64(&mut cur)? as usize;
        let payload = body
            .get(cur..cur + p_len)
            .ok_or_else(|| RuntimeError::PersistCorrupt("truncated snapshot payload".into()))?
            .to_vec();
        cur += p_len;
        if xxh3_64(&payload) != p_hash {
            return Err(RuntimeError::PersistCorrupt(
                "snapshot payload checksum mismatch".into(),
            ));
        }
        records.push(PersistedSnapshotRecord {
            tokens,
            payload,
            kind,
            hits,
        });
    }

    Ok(PersistedPrefixCache {
        fingerprint: fp,
        geometry: geom,
        records,
    })
}
