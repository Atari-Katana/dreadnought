//! GPT-2 byte-to-Unicode bijection, Qwen/Inkling pre-tokenizer regex patterns,
//! and flat open-addressed BPE merge lookup table (`src/text/tokenizer.h`).

/// GPT-2 / HuggingFace `ByteLevel` split regex for Qwen3.5 / Qwen3.8 / Qwen4.
pub const QWEN_SPLIT_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// GPT-2 / HuggingFace o200k-style `ByteLevel` split regex for Inkling 2.
pub const INKLING_SPLIT_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Returns the GPT-2 printable Unicode scalar representing raw byte `b`.
pub const fn byte_to_unicode_char(b: u8) -> char {
    let cp = match b {
        0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF => b as u32,
        0x00..=0x20 => 256 + b as u32,
        0x7F..=0xA0 => 256 + 0x21 + (b - 0x7F) as u32,
        0xAD => 256 + 0x21 + (0xA1 - 0x7F),
    };
    // SAFETY: Every mapped value lies in valid BMP printable ranges.
    char::from_u32(cp).expect("valid GPT-2 Unicode codepoint")
}

/// Decodes a GPT-2 byte-level encoded string (used in `vocab` / `merges`) back into raw UTF-8/byte bytes.
pub fn unicode_str_to_bytes(s: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(s.len());
    for ch in s.chars() {
        out.push(unicode_char_to_byte(ch).ok_or_else(|| {
            format!(
                "character U+{:04X} is not in GPT-2 ByteLevel alphabet",
                ch as u32
            )
        })?);
    }
    Ok(out)
}

/// Maps a GPT-2 ByteLevel Unicode character back to its byte value, if valid.
pub const fn unicode_char_to_byte(ch: char) -> Option<u8> {
    let cp = ch as u32;
    match cp {
        0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF => Some(cp as u8),
        256..=288 => Some((cp - 256) as u8),
        289..=322 => Some((0x7F + (cp - 289)) as u8),
        323 => Some(0xAD),
        _ => None,
    }
}

/// Encodes raw bytes into a GPT-2 ByteLevel Unicode `String`.
pub fn bytes_to_unicode_string(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(byte_to_unicode_char(b));
    }
    out
}

#[derive(Debug, Clone, Copy)]
struct MergeSlot {
    key: u64,
    rank: i32,
    result: i32,
}

impl MergeSlot {
    const EMPTY: Self = Self {
        key: 0,
        rank: 0,
        result: -1,
    };
}

/// Open-addressed linear-probing merge table (`BpeMergeTable` from `tokenizer.h`)
/// storing packed `(left_id << 32) | right_id` -> `(rank, merged_id)`.
pub struct BpeMergeTable {
    slots: Vec<MergeSlot>,
    mask: usize,
}

impl BpeMergeTable {
    /// Builds a merge table sized to a power of two strictly > `load_factor_divisor * rule_count`.
    pub fn with_capacity(rule_count: usize) -> Self {
        let text = &infernix_core::tuning::active_tuning().text;
        let min_cap = text.bpe_min_capacity.max(2).next_power_of_two();
        let mult = text.bpe_load_factor_divisor.max(2);
        let mut cap = min_cap;
        while cap <= rule_count.saturating_mul(mult) {
            cap = cap.saturating_mul(2);
        }
        Self {
            slots: vec![MergeSlot::EMPTY; cap],
            mask: cap - 1,
        }
    }

    #[inline]
    fn hash_pair(key: u64) -> usize {
        // Fibonacci / SplitMix fast mixer for dense integer pairs.
        let mut z = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        z ^= z >> 30;
        z = z.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        (z ^ (z >> 31)) as usize
    }

    /// Inserts rule `(left, right) -> result` with priority `rank`.
    pub fn insert(&mut self, left: i32, right: i32, rank: i32, result: i32) {
        let key = ((left as u64) << 32) | (right as u32 as u64);
        let mut idx = Self::hash_pair(key) & self.mask;
        loop {
            let slot = &mut self.slots[idx];
            if slot.result < 0 || slot.key == key {
                *slot = MergeSlot { key, rank, result };
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    /// Looks up `(left, right)` returning `Some((rank, result))` if present.
    #[inline]
    pub fn find(&self, left: i32, right: i32) -> Option<(i32, i32)> {
        let key = ((left as u64) << 32) | (right as u32 as u64);
        let mut idx = Self::hash_pair(key) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot.result < 0 {
                return None;
            }
            if slot.key == key {
                return Some((slot.rank, slot.result));
            }
            idx = (idx + 1) & self.mask;
        }
    }
}
