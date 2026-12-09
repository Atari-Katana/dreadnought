//! NInfer / Infernix v3 binary framing constants and 32-byte header codecs.

use crate::error::{ArtifactError, ArtifactResult};

/// Entry file header magic bytes (`NINFER\0\x03`).
pub const ENTRY_MAGIC: [u8; 8] = *b"NINFER\0\x03";

/// Continuation shard file header magic bytes (`NINPRT\0\x03`).
pub const PART_MAGIC: [u8; 8] = *b"NINPRT\0\x03";

/// Unsupported legacy v2 magic prefix (`NINFER\0\x02`).
pub const LEGACY_V2_MAGIC: [u8; 8] = *b"NINFER\0\x02";

/// Fixed size of every entry and continuation shard header in bytes.
pub const HEADER_BYTES: usize = 32;

/// Payload alignment in bytes for both entry and continuation files.
pub const PAYLOAD_ALIGNMENT: u64 = 4096;

/// 16-byte unique identifier matching an entry file to its continuation parts.
pub type ArtifactId = [u8; 16];

/// Decoded 32-byte v3 entry or continuation header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileHeader {
    pub magic: [u8; 8],
    pub field: u64,
    pub artifact_id: ArtifactId,
}

impl FileHeader {
    /// Serializes a 32-byte v3 header: `[magic: 8B][u64 LE field: 8B][artifact_id: 16B]`.
    pub fn encode(&self) -> [u8; HEADER_BYTES] {
        let mut out = [0u8; HEADER_BYTES];
        out[0..8].copy_from_slice(&self.magic);
        out[8..16].copy_from_slice(&self.field.to_le_bytes());
        out[16..32].copy_from_slice(&self.artifact_id);
        out
    }

    /// Parses a 32-byte v3 header, checking minimum buffer length.
    pub fn decode(bytes: &[u8]) -> ArtifactResult<Self> {
        if bytes.len() < HEADER_BYTES {
            return Err(ArtifactError::InvalidArtifact(format!(
                "truncated artifact header: expected {HEADER_BYTES} bytes, got {}",
                bytes.len()
            )));
        }
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&bytes[0..8]);
        let field = u64::from_le_bytes(bytes[8..16].try_into().expect("8 bytes"));
        let mut artifact_id = [0u8; 16];
        artifact_id.copy_from_slice(&bytes[16..32]);
        Ok(Self {
            magic,
            field,
            artifact_id,
        })
    }
}

/// Aligns `value` up to a multiple of `align` (which must be positive power-of-two/nonzero).
pub fn align_up(value: u64, align: u64) -> ArtifactResult<u64> {
    if align == 0 {
        return Err(ArtifactError::InvalidArtifact(
            "alignment must be non-zero".to_string(),
        ));
    }
    let rem = value % align;
    if rem == 0 {
        Ok(value)
    } else {
        value.checked_add(align - rem).ok_or_else(|| {
            ArtifactError::InvalidArtifact("overflow aligning artifact offset".to_string())
        })
    }
}
