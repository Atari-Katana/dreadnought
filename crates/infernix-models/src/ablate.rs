//! Refusal ablation gate scoring, sticky per-conversation decision table,
//! SplitMix64 cache tagging, and device refusal-cut buffers (`src/models/ablate/`).

use std::collections::{HashMap, VecDeque};

use half::bf16;
use infernix_artifact::ablate_sidecar::{AblateGate, AblateSidecar};
use infernix_core::content_hash::fast_hash64;
use infernix_core::cuda::{CudaContext, DeviceBuffer};

use crate::error::ModelResult;

/// Sticky cut direction vector and scaling coefficient uploaded for one model layer.
pub struct AblateLayerCut {
    pub unit_dir_f32: DeviceBuffer,
    pub alpha: f32,
}

/// Uploads validated per-layer ablation cuts from an [`AblateSidecar`] to GPU memory.
pub fn upload_ablate_cuts(
    ctx: &CudaContext,
    sidecar: &AblateSidecar,
    num_layers: usize,
) -> ModelResult<Vec<Option<AblateLayerCut>>> {
    let mut out = Vec::with_capacity(num_layers);
    for layer in 0..num_layers {
        let alpha = sidecar
            .alpha_per_layer
            .as_ref()
            .and_then(|l| l.alphas.get(layer).copied())
            .or_else(|| {
                sidecar
                    .alpha_per_layer
                    .as_ref()
                    .filter(|l| l.shared)
                    .and_then(|l| l.alphas.first().copied())
            })
            .unwrap_or(1.0);
        let dir = sidecar.directions.get(layer).or_else(|| {
            if sidecar.shared_direction {
                sidecar.directions.first()
            } else {
                None
            }
        });
        if let Some(d) = dir
            && alpha != 0.0
        {
            let raw: Vec<u8> = d.iter().flat_map(|&v| (v as f32).to_le_bytes()).collect();
            let mut buf = DeviceBuffer::alloc(ctx, raw.len())?;
            buf.copy_from_host(&raw)?;
            out.push(Some(AblateLayerCut {
                unit_dir_f32: buf,
                alpha: alpha as f32,
            }));
        } else {
            out.push(None);
        }
    }
    Ok(out)
}

/// Evaluates an ablation gate score in exact FP64 (`src/models/ablate/gate.cpp` `gate_score`).
/// Non-finite hidden values yield a non-finite score.
pub fn gate_score(gate: &AblateGate, row_bf16: &[u16], hidden: usize) -> f64 {
    let len = hidden.min(gate.direction.len()).min(row_bf16.len());
    let mut dot = 0.0f64;
    for (&dir_v, &bits) in gate.direction.iter().zip(row_bf16.iter()).take(len) {
        let x = f64::from(bf16::from_bits(bits).to_f32());
        dot += dir_v * x;
    }
    gate.slope * dot
}

/// Mixes a prefix-cache block extra with the SplitMix64 `"cut-gate"` tag (`0x6375742d67617465`).
pub const fn cut_extra(extra: u64) -> u64 {
    let mut z = extra ^ 0x6375_742d_6761_7465u64;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9u64);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EBu64);
    z ^ (z >> 31)
}

/// Tags every complete block extra for a cut request (`tokens / block_tokens` blocks).
pub fn cut_extras(mut extras: Vec<u64>, tokens: usize, block_tokens: usize) -> Vec<u64> {
    let blocks = if block_tokens == 0 {
        0
    } else {
        tokens / block_tokens
    };
    extras.resize(blocks, 0);
    for e in &mut extras {
        *e = cut_extra(*e);
    }
    extras
}

/// Bounded 16,384-entry LRU table mapping turn key hashes to FP64 probe scores.
pub struct GateTable {
    map: HashMap<u64, f64>,
    order: VecDeque<u64>,
}

impl Default for GateTable {
    fn default() -> Self {
        Self::new()
    }
}

impl GateTable {
    pub const MAX_ENTRIES: usize = 16_384;

    pub fn new() -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.order.len()
    }

    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    pub fn find(&mut self, key: u64) -> Option<f64> {
        let val = self.map.get(&key).copied()?;
        self.touch(key);
        Some(val)
    }

    pub fn put(&mut self, key: u64, score: f64) {
        if let Some(slot) = self.map.get_mut(&key) {
            *slot = score;
            self.touch(key);
            return;
        }
        let max_entries = infernix_core::tuning::active_tuning()
            .models
            .ablate_gate_table_max_entries;
        self.map.insert(key, score);
        self.order.push_back(key);
        while self.order.len() > max_entries {
            if let Some(evicted) = self.order.pop_front() {
                self.map.remove(&evicted);
            }
        }
    }

    /// Iterates entries from least recently used to most recently used.
    pub fn iter_lru(&self) -> impl Iterator<Item = (u64, f64)> + '_ {
        self.order
            .iter()
            .filter_map(|&k| self.map.get(&k).map(|&v| (k, v)))
    }

    fn touch(&mut self, key: u64) {
        if let Some(pos) = self.order.iter().position(|&k| k == key) {
            self.order.remove(pos);
            self.order.push_back(key);
        }
    }
}

/// Content hash over gate direction weights (`xxh3_64` of LE `f64` direction elements).
pub fn gate_digest(gate: &AblateGate) -> u64 {
    let mut bytes = Vec::with_capacity(gate.direction.len() * 8 + 16);
    for &d in &gate.direction {
        bytes.extend_from_slice(&d.to_le_bytes());
    }
    bytes.extend_from_slice(&gate.threshold.to_le_bytes());
    bytes.extend_from_slice(&gate.slope.to_le_bytes());
    fast_hash64(&bytes)
}

/// Serializes `(digest, count, [key, score]*)` in LRU order for persistent prefix-cache files.
pub fn save_gate_scores(gate: &AblateGate, table: &GateTable) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + table.len() * 16);
    out.extend_from_slice(&gate_digest(gate).to_le_bytes());
    out.extend_from_slice(&(table.len() as u64).to_le_bytes());
    for (k, s) in table.iter_lru() {
        out.extend_from_slice(&k.to_le_bytes());
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Restores saved turn scores into `table` if digest and framing match, returning count loaded.
pub fn load_gate_scores(gate: &AblateGate, bytes: &[u8], table: &mut GateTable) -> usize {
    if bytes.len() < 16 || !(bytes.len() - 16).is_multiple_of(16) {
        return 0;
    }
    let digest = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
    let count = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    let max_entries = infernix_core::tuning::active_tuning()
        .models
        .ablate_gate_table_max_entries;
    if digest != gate_digest(gate)
        || count != ((bytes.len() - 16) / 16) as u64
        || count > max_entries as u64
    {
        return 0;
    }
    let mut taken = 0usize;
    for chunk in bytes[16..].chunks_exact(16) {
        let key = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
        let score = f64::from_le_bytes(chunk[8..16].try_into().unwrap());
        if score.is_finite() {
            table.put(key, score);
            taken += 1;
        }
    }
    taken
}
