//! Content hashing primitives: exact XXH64 construction matching Infernix's
//! slab integrity hash plus XXH3-64 for token-block and media cache keys.

use xxhash_rust::xxh3::xxh3_64;

const PRIME1: u64 = 0x9E37_79B1_85EB_CA87;
const PRIME2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const PRIME3: u64 = 0x1656_67B1_9E37_79F9;
const PRIME4: u64 = 0x85EB_CA77_C2B2_AE63;
const PRIME5: u64 = 0x27D4_EB2F_1656_67C5;

#[inline]
const fn round(acc: u64, input: u64) -> u64 {
    acc.wrapping_add(input.wrapping_mul(PRIME2))
        .rotate_left(31)
        .wrapping_mul(PRIME1)
}

#[inline]
const fn merge(acc: u64, lane: u64) -> u64 {
    (acc ^ round(0, lane))
        .wrapping_mul(PRIME1)
        .wrapping_add(PRIME4)
}

#[inline]
fn read_le_u64(bytes: &[u8]) -> u64 {
    let arr: [u8; 8] = bytes[..8].try_into().expect("slice length >= 8");
    u64::from_le_bytes(arr)
}

/// Exact 64-bit content hash (seed-0 XXH64 construction over little-endian words)
/// matching Infernix's `content_hash` for SSD slab verification and block keys.
pub fn content_hash(data: &[u8]) -> u64 {
    let mut offset = 0usize;
    let len = data.len();
    let mut hash: u64 = if len >= 32 {
        let mut v1 = PRIME1.wrapping_add(PRIME2);
        let mut v2 = PRIME2;
        let mut v3 = 0u64;
        let mut v4 = 0u64.wrapping_sub(PRIME1);
        while offset + 32 <= len {
            v1 = round(v1, read_le_u64(&data[offset..]));
            v2 = round(v2, read_le_u64(&data[offset + 8..]));
            v3 = round(v3, read_le_u64(&data[offset + 16..]));
            v4 = round(v4, read_le_u64(&data[offset + 24..]));
            offset += 32;
        }
        let h = v1
            .rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18));
        let h = merge(h, v1);
        let h = merge(h, v2);
        let h = merge(h, v3);
        merge(h, v4)
    } else {
        PRIME5
    };

    hash = hash.wrapping_add(len as u64);

    while offset + 8 <= len {
        hash = (hash ^ round(0, read_le_u64(&data[offset..])))
            .rotate_left(27)
            .wrapping_mul(PRIME1)
            .wrapping_add(PRIME4);
        offset += 8;
    }

    while offset < len {
        hash = (hash ^ (u64::from(data[offset]).wrapping_mul(PRIME5)))
            .rotate_left(11)
            .wrapping_mul(PRIME1);
        offset += 1;
    }

    hash ^= hash >> 33;
    hash = hash.wrapping_mul(PRIME2);
    hash ^= hash >> 29;
    hash = hash.wrapping_mul(PRIME3);
    hash ^= hash >> 32;
    hash
}

/// Fast 64-bit XXH3 hash for in-memory prefix and media cache lookups.
pub fn fast_hash64(data: &[u8]) -> u64 {
    xxh3_64(data)
}

/// Chains a parent KV block hash with a slice of token IDs (up to 64 tokens) and an
/// optional media cache key, producing a deterministic content-addressed block key.
pub fn hash_kv_block(parent_hash: u64, tokens: &[u32], media_key: Option<u64>) -> u64 {
    let mut buf = Vec::with_capacity(8 + 8 + tokens.len() * 4);
    buf.extend_from_slice(&parent_hash.to_le_bytes());
    buf.extend_from_slice(&media_key.unwrap_or(0).to_le_bytes());
    for &tok in tokens {
        buf.extend_from_slice(&tok.to_le_bytes());
    }
    xxh3_64(&buf)
}
