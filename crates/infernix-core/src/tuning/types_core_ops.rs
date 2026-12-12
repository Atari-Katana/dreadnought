//! Core and CUDA ops tunable configuration schemas.

use serde::{Deserialize, Serialize};

/// Tier-0 CUDA NVRTC, JIT, VMM, memory budget, and direct I/O tunables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CoreTuning {
    pub nvrtc_opt_level: u32,
    pub nvrtc_max_registers: u32,
    pub nvrtc_dopt: bool,
    pub nvrtc_extra_vectorization: bool,
    pub nvrtc_fmad: bool,
    pub nvrtc_ftz: bool,
    pub vmm_use_recommended_granularity: bool,
    pub vmm_chunk_granularity_mult: usize,
    pub past_budget_margin_bytes: u64,
    pub spill_tolerance_bytes: u64,
    pub direct_io_alignment: usize,
    pub direct_io_max_win_chunk: usize,
}

impl Default for CoreTuning {
    fn default() -> Self {
        Self {
            nvrtc_opt_level: 4,
            nvrtc_max_registers: 0,
            nvrtc_dopt: true,
            nvrtc_extra_vectorization: false,
            nvrtc_fmad: true,
            nvrtc_ftz: false,
            vmm_use_recommended_granularity: false,
            vmm_chunk_granularity_mult: 1,
            past_budget_margin_bytes: 128 << 20,
            spill_tolerance_bytes: 32 << 20,
            direct_io_alignment: 4096,
            direct_io_max_win_chunk: 1usize << 30,
        }
    }
}

/// Tier-1 CUDA kernel block sizes, Tensor Core GEMM tile shapes, and dispatch cutoffs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OpsTuning {
    pub tiled_min_m: usize,
    pub gemv_vec4_max_m: usize,
    pub bf16_tc_bm: u32,
    pub bf16_tc_bn: u32,
    pub bf16_tc_bk: u32,
    pub bf16_tc_warps_m: u32,
    pub bf16_tc_warps_n: u32,
    pub quant_tc_bm: u32,
    pub quant_tc_bn: u32,
    pub quant_tc_bk: u32,
    pub quant_tc_warps_m: u32,
    pub quant_tc_warps_n: u32,
    pub linear_block_threads: u32,
    pub linear_vec4_threads: u32,
    pub linear_fused_warp_threads: u32,
    pub adapters_block_threads: u32,
    pub attention_block_threads: u32,
    pub elementwise_block_threads: u32,
    pub ggml_block_threads: u32,
    pub kv_quant_block_threads: u32,
    pub linear_attn_block_threads: u32,
    pub gdn_block_min: u32,
    pub gdn_block_max: u32,
    pub lossless_block_threads: u32,
    pub mixer_block_threads: u32,
    pub mixer_scratch_alignment: usize,
    pub moe_block_threads: u32,
    pub argmax_block_threads: u32,
    pub sample_block_threads: u32,
    pub sample_topk_iters: u32,
    pub sample_topp_iters: u32,
    pub norm_rope_block_threads: u32,
    pub stream_mix_block_threads: u32,
}

impl Default for OpsTuning {
    fn default() -> Self {
        Self {
            tiled_min_m: 8,
            gemv_vec4_max_m: 7,
            bf16_tc_bm: 64,
            bf16_tc_bn: 64,
            bf16_tc_bk: 64,
            bf16_tc_warps_m: 2,
            bf16_tc_warps_n: 2,
            quant_tc_bm: 64,
            quant_tc_bn: 128,
            quant_tc_bk: 64,
            quant_tc_warps_m: 4,
            quant_tc_warps_n: 2,
            linear_block_threads: 256,
            linear_vec4_threads: 256,
            linear_fused_warp_threads: 256,
            adapters_block_threads: 256,
            attention_block_threads: 256,
            elementwise_block_threads: 256,
            ggml_block_threads: 256,
            kv_quant_block_threads: 256,
            linear_attn_block_threads: 256,
            gdn_block_min: 32,
            gdn_block_max: 256,
            lossless_block_threads: 256,
            mixer_block_threads: 256,
            mixer_scratch_alignment: 256,
            moe_block_threads: 256,
            argmax_block_threads: 512,
            sample_block_threads: 512,
            sample_topk_iters: 32,
            sample_topp_iters: 32,
            norm_rope_block_threads: 256,
            stream_mix_block_threads: 256,
        }
    }
}
