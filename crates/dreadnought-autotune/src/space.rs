use crate::fingerprint::HardwareFingerprint;
use dreadnought_core::{DType, KernelDispatchConfig};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TunableOpKind {
    RaggedPrefillGemm,
    PagedDecodeAttention,
    SpeculativeTreeAttention,
    FusedSwiGluMlp,
}

impl TunableOpKind {
    pub const fn as_tag(self) -> &'static str {
        match self {
            Self::RaggedPrefillGemm => "prefill_gemm",
            Self::PagedDecodeAttention => "paged_decode_attn",
            Self::SpeculativeTreeAttention => "spec_tree_attn",
            Self::FusedSwiGluMlp => "swiglu_mlp",
        }
    }
}

/// Canonical lookup key quantized to power-of-two workload buckets.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TuningKey {
    pub hw_sig: u64,
    pub model_arch_hash: u64,
    pub op: TunableOpKind,
    pub batch_bucket: u32,
    pub seq_len_bucket: u32,
    pub dtype: DType,
}

impl TuningKey {
    pub fn new_bucketed(
        hw_sig: u64,
        model_arch_hash: u64,
        op: TunableOpKind,
        raw_batch_tokens: usize,
        raw_seq_len: usize,
        dtype: DType,
    ) -> Self {
        Self {
            hw_sig,
            model_arch_hash,
            op,
            batch_bucket: bucket_batch_tokens(raw_batch_tokens),
            seq_len_bucket: bucket_seq_len(raw_seq_len),
            dtype,
        }
    }

    /// Deterministic string key used inside `redb` B+tree storage.
    pub fn to_storage_key(&self) -> String {
        format!(
            "{:016x}:{:016x}:{}:{}:{}:{:?}",
            self.hw_sig,
            self.model_arch_hash,
            self.op.as_tag(),
            self.batch_bucket,
            self.seq_len_bucket,
            self.dtype
        )
    }
}

/// Quantizes batch token counts into `[1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]`.
#[inline]
pub fn bucket_batch_tokens(n: usize) -> u32 {
    let clamped = n.clamp(1, 4096);
    clamped.next_power_of_two() as u32
}

/// Quantizes KV context lengths into `[64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]`.
#[inline]
pub fn bucket_seq_len(seq_len: usize) -> u32 {
    let clamped = seq_len.clamp(64, 32_768);
    clamped.next_power_of_two() as u32
}

/// Complete launch geometry tuned for a specific `(HardwareFingerprint, TuningKey)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KernelTileConfig {
    pub block_m: u32,
    pub block_n: u32,
    pub block_k: u32,
    pub num_warps: u32,
    pub smem_stages: u32,
    pub split_k: u32,
}

impl KernelTileConfig {
    /// Estimates dynamic shared memory footprint in bytes for pipelined tile staging.
    pub const fn estimated_smem_bytes(&self, dtype: DType) -> usize {
        let elem = dtype.element_size_bytes();
        let tile_a = (self.block_m as usize) * (self.block_k as usize) * elem;
        let tile_b = (self.block_k as usize) * (self.block_n as usize) * elem;
        (self.smem_stages as usize) * (tile_a + tile_b)
    }

    /// Exports winning parameters into `dreadnought-core`'s `KernelDispatchConfig`.
    pub fn apply_to_dispatch(&self, base: &KernelDispatchConfig) -> KernelDispatchConfig {
        KernelDispatchConfig {
            paged_attn_warps: self.num_warps,
            block_m: self.block_m,
            block_n: self.block_n,
            prefill_chunk_tokens: base.prefill_chunk_tokens,
            custom_ptx_module_id: base.custom_ptx_module_id,
        }
    }

    /// Safe cold-start heuristic before `dreadnought-warden` sweeps the bucket.
    pub fn heuristic_default(hw: &HardwareFingerprint, key: &TuningKey) -> Self {
        match key.op {
            TunableOpKind::PagedDecodeAttention | TunableOpKind::SpeculativeTreeAttention => {
                let split_k = if key.seq_len_bucket >= 4096 && key.batch_bucket <= 8 {
                    4
                } else if key.seq_len_bucket >= 1024 {
                    2
                } else {
                    1
                };
                Self {
                    block_m: 16,
                    block_n: 64,
                    block_k: 64,
                    num_warps: 4,
                    smem_stages: 2,
                    split_k,
                }
            }
            TunableOpKind::RaggedPrefillGemm | TunableOpKind::FusedSwiGluMlp => {
                let block_m = if key.batch_bucket >= 256 { 128 } else { 64 };
                let stages = if hw.max_shared_mem_per_block >= 98_304 {
                    3
                } else {
                    2
                };
                Self {
                    block_m,
                    block_n: 128,
                    block_k: 32,
                    num_warps: 8,
                    smem_stages: stages,
                    split_k: 1,
                }
            }
        }
    }
}

/// Generates valid candidate tile configs for `key`, pruning any tile whose shared-memory
/// staging exceeds `hw.max_shared_mem_per_block` or wastes SMs on small decode batches.
type TileChoiceGrid<'a> = (&'a [u32], &'a [u32], &'a [u32], &'a [u32], &'a [u32], &'a [u32]);

pub fn generate_tile_candidates(
    hw: &HardwareFingerprint,
    key: &TuningKey,
) -> Vec<KernelTileConfig> {
    let mut out = Vec::with_capacity(32);
    let (m_choices, n_choices, k_choices, warp_choices, stage_choices, split_choices): TileChoiceGrid<'_> =
        match key.op {
        TunableOpKind::PagedDecodeAttention | TunableOpKind::SpeculativeTreeAttention => (
            &[16, 32, 64],
            &[32, 64, 128],
            &[64, 128],
            &[2, 4, 8],
            &[1, 2],
            if key.seq_len_bucket >= 1024 {
                &[1, 2, 4, 8]
            } else {
                &[1, 2]
            },
        ),
        TunableOpKind::RaggedPrefillGemm | TunableOpKind::FusedSwiGluMlp => (
            if key.batch_bucket <= 32 {
                &[32, 64]
            } else {
                &[64, 128]
            },
            &[64, 128],
            &[32, 64],
            &[4, 8],
            &[2, 3, 4],
            &[1, 2],
        ),
    };

    for &block_m in m_choices {
        for &block_n in n_choices {
            for &block_k in k_choices {
                for &num_warps in warp_choices {
                    if num_warps * 32 < block_m {
                        continue;
                    }
                    for &smem_stages in stage_choices {
                        for &split_k in split_choices {
                            let cand = KernelTileConfig {
                                block_m,
                                block_n,
                                block_k,
                                num_warps,
                                smem_stages,
                                split_k,
                            };
                            if cand.estimated_smem_bytes(key.dtype) <= hw.max_shared_mem_per_block {
                                out.push(cand);
                            }
                        }
                    }
                }
            }
        }
    }

    if out.is_empty() {
        out.push(KernelTileConfig::heuristic_default(hw, key));
    }
    out
}
