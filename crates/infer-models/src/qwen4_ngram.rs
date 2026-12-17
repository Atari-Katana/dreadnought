//! Qwen4 PLE n-gram hashing (`src/models/qwen4/frontend/ngram_hash.h/.cpp`).

use crate::error::{ModelError, ModelResult};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NgramRowFormat {
    Fp8E4m3,
    Iq4Nl,
    Bf16,
    Nvfp4,
    Q8_0,
    Bf16P12,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramTableConfig {
    pub format: NgramRowFormat,
    pub rows: u64,
    pub row_bytes: u32,
    pub rows_per_block: u32,
    pub block_bytes: u32,
    pub header_bytes: u32,
    pub blocks: u64,
    pub file_bytes: u64,
    pub volume_id: [u8; 16],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NgramConfig {
    pub vocab_size: u32,
    pub eos_token_id: i32,
    pub ngram_size: u32,
    pub heads_per_ngram: u32,
    pub ngram_vocab_size_base: u64,
    pub make_ngram_vocab_size_divisible_by: u64,
    pub seed: u64,
}

const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const PRIME1: u64 = 10_007;

const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(GAMMA);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn is_prime(v: u64) -> bool {
    if v < 2 {
        return false;
    }
    if v.is_multiple_of(2) {
        return v == 2;
    }
    let mut d = 3u64;
    while d.saturating_mul(d) <= v {
        if v.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

/// Deterministic multi-head prime-modulo n-gram hasher for Qwen4 PLE embeddings.
#[derive(Debug, Clone)]
pub struct NgramHash {
    config: NgramConfig,
    multipliers: Vec<u64>,
    sizes: Vec<u64>,
    offsets: Vec<u64>,
    padded_rows: u64,
}

impl NgramHash {
    pub fn new(config: NgramConfig, ple_layer_index: u32) -> ModelResult<Self> {
        if config.ngram_size < 2
            || config.ngram_size > 32
            || config.heads_per_ngram == 0
            || config.vocab_size == 0
            || config.ngram_vocab_size_base == 0
            || config.make_ngram_vocab_size_divisible_by == 0
        {
            return Err(ModelError::InvalidConfig(
                "qwen4 n-gram config invalid or incomplete".into(),
            ));
        }
        let half_bound = (i64::MAX as u64 / u64::from(config.vocab_size) / 2).max(1);
        let base = config
            .seed
            .wrapping_add(PRIME1.wrapping_mul(u64::from(ple_layer_index)));
        let mut multipliers = Vec::with_capacity(config.ngram_size as usize);
        for i in 0..config.ngram_size {
            let mixed = splitmix64(base.wrapping_add(GAMMA.wrapping_mul(u64::from(i + 1))));
            multipliers.push(2 * (mixed % half_bound) + 1);
        }

        let heads = u64::from(config.ngram_size - 1) * u64::from(config.heads_per_ngram);
        let mut prime = config.ngram_vocab_size_base - 1;
        let mut total = 0u64;
        let mut sizes = Vec::with_capacity(heads as usize);
        let mut offsets = Vec::with_capacity(heads as usize);
        let layer_start = u64::from(ple_layer_index) * heads;
        let layer_end = u64::from(ple_layer_index + 1) * heads;
        for i in 0..layer_end {
            loop {
                prime += 1;
                if is_prime(prime) {
                    break;
                }
            }
            if i >= layer_start {
                sizes.push(prime);
                offsets.push(total);
                total += prime;
            }
        }

        let d = config.make_ngram_vocab_size_divisible_by;
        let padded_rows = total.div_ceil(d) * d;
        if padded_rows > u64::from(u32::MAX) {
            return Err(ModelError::InvalidConfig(
                "qwen4 n-gram table exceeds u32 row ids".into(),
            ));
        }

        Ok(Self {
            config,
            multipliers,
            sizes,
            offsets,
            padded_rows,
        })
    }

    pub fn heads(&self) -> usize {
        self.sizes.len()
    }

    pub const fn table_rows(&self) -> u64 {
        self.padded_rows
    }

    pub fn sizes(&self) -> &[u64] {
        &self.sizes
    }

    pub fn offsets(&self) -> &[u64] {
        &self.offsets
    }

    /// Computes `[count, heads()]` row IDs for the final `count` tokens of `history`.
    /// An EOS inside the window closes all earlier tokens to `eos_token_id`.
    pub fn row_ids(&self, history: &[i32], count: usize) -> ModelResult<Vec<u32>> {
        let n_ctx = self.config.ngram_size as usize;
        if history.len() < count + n_ctx - 1 {
            return Err(ModelError::InvalidInput("n-gram history too short".into()));
        }
        let mut out = Vec::with_capacity(count * self.heads());
        let mut ctx = [0u64; 32];
        for p in (history.len() - count)..history.len() {
            let mut closed = false;
            for s in 0..n_ctx {
                if s > 0 && history[p - s] == self.config.eos_token_id {
                    closed = true;
                }
                let tok = if closed {
                    self.config.eos_token_id
                } else {
                    history[p - s]
                };
                if tok < 0 || tok as u32 >= self.config.vocab_size {
                    return Err(ModelError::InvalidInput(
                        "n-gram token outside vocabulary".into(),
                    ));
                }
                ctx[s] = tok as u64;
            }
            let mut mixed = ctx[0].wrapping_mul(self.multipliers[0]);
            for n in 2..=n_ctx {
                mixed ^= ctx[n - 1].wrapping_mul(self.multipliers[n - 1]);
                let base = (n - 2) * (self.config.heads_per_ngram as usize);
                for j in base..(base + self.config.heads_per_ngram as usize) {
                    out.push(((mixed % self.sizes[j]) + self.offsets[j]) as u32);
                }
            }
        }
        Ok(out)
    }
}
