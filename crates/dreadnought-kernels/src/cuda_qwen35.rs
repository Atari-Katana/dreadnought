//! Native CUDA GPU Runner for Qwen3.5 / Qwen3.8 Hybrid Architecture (`qwen35`).
//!
//! Runs all Gated DeltaNet recurrent layers, Gated Full-Attention layers (with bounded
//! FP16 KV caches allocated ONLY for full-attention layers), SwiGLU FFNs, RMSNorms,
//! embedding lookups, and all 16 GGML weight formats (F32, F16, Q8_0, Q2_K, Q3_K,
//! Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS)
//! natively on GPU via NVRTC-compiled CUDA kernels.
//!
//! Implements both `TargetTreeRunner` (with branch-exact D2D state snapshot/restore/commit
//! for both FP16 KV and GPU Gated DeltaNet recurrent/conv1d states) and `DraftModelRunner`.

use crate::error::{KernelError, KernelResult};
use crate::iq_tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS,
    KSIGNS_IQ2XS, KVALUES_IQ4NL,
};
use crate::qwen35_runner::{
    Qwen35ArchConfig, Qwen35LayerAttnBindings, Qwen35ModelWeights,
};
use crate::weights::DeviceTensorBinding;
use ahash::AHashMap;
use cudarc::driver::{
    CudaDevice, CudaFunction, CudaSlice, DevicePtr, DevicePtrMut, DeviceSlice, LaunchAsync,
    LaunchConfig,
};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions, Ptx};
use dreadnought_core::{DType, DreadnoughtError, Result as CoreResult};
use dreadnought_speculate::{DraftModelRunner, PackedTreeBatch, TargetTreeRunner};
use parking_lot::Mutex;
use std::ffi::c_void;
use std::sync::Arc;

const CUDA_QWEN35_MODULE_NAME: &str = "dreadnought_qwen35_cuda_v1";

const CUDA_QWEN35_KERNEL_NAMES: &[&str] = &[
    // common_math.cu
    "dn_q35_rmsnorm_f32",
    "dn_q35_residual_add_f32",
    "dn_q35_swiglu_f32",
    // embed_and_dense_gemv.cu
    "dn_q35_embed_std_f32",
    "dn_q35_gemv_f32_f32",
    "dn_q35_gemv_f16_f32",
    "dn_q35_gemv_q8_0_f32",
    "dn_q35_gemv_q4_k_f32",
    "dn_q35_gemv_q6_k_f32",
    // 11 quantized GEMV / embed kernels
    "dn_q35_gemv_q2_k_f32",
    "dn_q35_embed_q2_k_f32",
    "dn_q35_gemv_q3_k_f32",
    "dn_q35_gemv_q5_k_f32",
    "dn_q35_gemv_iq1_s_f32",
    "dn_q35_gemv_iq1_m_f32",
    "dn_q35_gemv_iq2_xxs_f32",
    "dn_q35_gemv_iq2_xs_f32",
    "dn_q35_gemv_iq2_s_f32",
    "dn_q35_gemv_iq3_xxs_f32",
    "dn_q35_gemv_iq3_s_f32",
    "dn_q35_gemv_iq4_xs_f32",
    // 5 hybrid DeltaNet + Full-Attention kernels + batched linear-chain & argmax kernels
    "dn_q35_conv1d_step_silu_f32",
    "dn_q35_l2_norm_qk_f32",
    "dn_q35_deltanet_step_f32",
    "dn_q35_deltanet_linear_chain_f32",
    "dn_q35_gated_rmsnorm_f32",
    "dn_q35_split_q_gate_norm_rope_f32",
    "dn_q35_k_norm_rope_store_f16",
    "dn_q35_gqa_attn_gated_f16kv_f32",
    "dn_q35_argmax_batch_f32",
    // Q8_1 activation quantizer + __dp4a INT8 GEMV kernels
    "dn_q35_quantize_q8_1_f32",
    "dn_q35_gemv_iq3_xxs_q8_1_f32",
    "dn_q35_gemv_iq3_s_q8_1_f32",
    "dn_q35_gemv_q8_0_q8_1_f32",
    "dn_q35_gemv_q4_k_q8_1_f32",
];

const CUDA_QWEN35_COMBINED_SRC: &str = concat!(
    include_str!("cuda_qwen35_kernels/common_math.cu"),
    "\n",
    include_str!("cuda_qwen35_kernels/embed_and_dense_gemv.cu"),
    "\n",
    include_str!("cuda_qwen35_kernels/gemv_q2_k.cu"),
    "\n",
    include_str!("cuda_qwen35_kernels/gemv_q3_k.cu"),
    "\n",
    include_str!("cuda_qwen35_kernels/gemv_q5_k.cu"),
    "\n",
    include_str!("cuda_qwen35_kernels/gemv_iq1_s.cu"),
    "\n",
    include_str!("cuda_qwen35_kernels/gemv_iq1_m.cu"),
    "\n",
    include_str!("cuda_qwen35_kernels/gemv_iq2_xxs.cu"),
    "\n",
    include_str!("cuda_qwen35_kernels/gemv_iq2_xs.cu"),
    "\n",
    include_str!("cuda_qwen35_kernels/gemv_iq2_s.cu"),
    "\n",
    include_str!("cuda_qwen35_kernels/gemv_iq3_xxs.cu"),
    "\n",
    include_str!("cuda_qwen35_kernels/gemv_iq3_s.cu"),
    "\n",
    include_str!("cuda_qwen35_kernels/gemv_iq4_xs.cu"),
    "\n",
    include_str!("cuda_qwen35_kernels/deltanet_conv_silu.cu"),
    "\n",
    include_str!("cuda_qwen35_kernels/deltanet_recurrence.cu"),
    "\n",
    include_str!("cuda_qwen35_kernels/deltanet_chunk.cu"),
    "\n",
    include_str!("cuda_qwen35_kernels/deltanet_gated_norm.cu"),
    "\n",
    include_str!("cuda_qwen35_kernels/full_attn_qkv_rope.cu"),
    "\n",
    include_str!("cuda_qwen35_kernels/full_attn_gqa_gate.cu"),
    "\n",
    include_str!("cuda_qwen35_kernels/argmax_f32.cu"),
    "\n",
    include_str!("cuda_qwen35_kernels/gemv_dp4a_q8_1.cu"),
    "\n",
);

fn compile_qwen35_ptx() -> KernelResult<Ptx> {
    let opts_sm89 = CompileOptions {
        arch: Some("sm_89"),
        options: vec!["--use_fast_math".to_string()],
        ..Default::default()
    };
    let opts_compute89 = CompileOptions {
        arch: Some("compute_89"),
        options: vec!["--use_fast_math".to_string()],
        ..Default::default()
    };
    let opts_fast_default = CompileOptions {
        options: vec!["--use_fast_math".to_string()],
        ..Default::default()
    };
    compile_ptx_with_opts(CUDA_QWEN35_COMBINED_SRC, opts_sm89)
        .or_else(|_| compile_ptx_with_opts(CUDA_QWEN35_COMBINED_SRC, opts_compute89))
        .or_else(|_| compile_ptx_with_opts(CUDA_QWEN35_COMBINED_SRC, opts_fast_default))
        .or_else(|_| compile_ptx_with_opts(CUDA_QWEN35_COMBINED_SRC, CompileOptions::default()))
        .map_err(KernelError::from)
}

/// GPU-resident copies of all 9 GGML IQ codebook and lookup tables, uploaded once per runner.
pub struct CudaIqTables {
    pub iq1s_grid: CudaSlice<u64>,
    pub iq2xxs_grid: CudaSlice<u64>,
    pub iq2xs_grid: CudaSlice<u64>,
    pub iq2s_grid: CudaSlice<u64>,
    pub iq3xxs_grid: CudaSlice<u32>,
    pub iq3s_grid: CudaSlice<u32>,
    pub ksigns_iq2xs: CudaSlice<u8>,
    pub kmask_iq2xs: CudaSlice<u8>,
    pub kvalues_iq4nl: CudaSlice<i8>,
}

impl CudaIqTables {
    pub fn upload(device: &Arc<CudaDevice>) -> KernelResult<Self> {
        Ok(Self {
            iq1s_grid: device.htod_sync_copy(&IQ1S_GRID)?,
            iq2xxs_grid: device.htod_sync_copy(&IQ2XXS_GRID)?,
            iq2xs_grid: device.htod_sync_copy(&IQ2XS_GRID)?,
            iq2s_grid: device.htod_sync_copy(&IQ2S_GRID)?,
            iq3xxs_grid: device.htod_sync_copy(&IQ3XXS_GRID)?,
            iq3s_grid: device.htod_sync_copy(&IQ3S_GRID)?,
            ksigns_iq2xs: device.htod_sync_copy(&KSIGNS_IQ2XS)?,
            kmask_iq2xs: device.htod_sync_copy(&KMASK_IQ2XS)?,
            kvalues_iq4nl: device.htod_sync_copy(&KVALUES_IQ4NL)?,
        })
    }
}

struct CachedQwen35Kernels {
    rmsnorm: CudaFunction,
    residual_add: CudaFunction,
    swiglu: CudaFunction,
    embed_std: CudaFunction,
    embed_q2_k: CudaFunction,
    gemv_f32: CudaFunction,
    gemv_f16: CudaFunction,
    gemv_q8_0: CudaFunction,
    gemv_q4_k: CudaFunction,
    gemv_q6_k: CudaFunction,
    gemv_q2_k: CudaFunction,
    gemv_q3_k: CudaFunction,
    gemv_q5_k: CudaFunction,
    gemv_iq1_s: CudaFunction,
    gemv_iq1_m: CudaFunction,
    gemv_iq2_xxs: CudaFunction,
    gemv_iq2_xs: CudaFunction,
    gemv_iq2_s: CudaFunction,
    gemv_iq3_xxs: CudaFunction,
    gemv_iq3_s: CudaFunction,
    gemv_iq4_xs: CudaFunction,
    conv1d_step_silu: CudaFunction,
    l2_norm_qk: CudaFunction,
    deltanet_step: CudaFunction,
    deltanet_linear_chain: CudaFunction,
    gated_rmsnorm: CudaFunction,
    split_q_gate_norm_rope: CudaFunction,
    k_norm_rope_store_f16: CudaFunction,
    gqa_attn_gated_f16kv: CudaFunction,
    argmax_batch: CudaFunction,
    quantize_q8_1: CudaFunction,
    gemv_iq3_xxs_q8_1: CudaFunction,
    gemv_iq3_s_q8_1: CudaFunction,
    gemv_q8_0_q8_1: CudaFunction,
    gemv_q4_k_q8_1: CudaFunction,
}

impl CachedQwen35Kernels {
    fn resolve(device: &Arc<CudaDevice>) -> KernelResult<Self> {
        let get = |name: &'static str| {
            device
                .get_func(CUDA_QWEN35_MODULE_NAME, name)
                .ok_or(KernelError::MissingKernelSymbol(name, 0))
        };
        Ok(Self {
            rmsnorm: get("dn_q35_rmsnorm_f32")?,
            residual_add: get("dn_q35_residual_add_f32")?,
            swiglu: get("dn_q35_swiglu_f32")?,
            embed_std: get("dn_q35_embed_std_f32")?,
            embed_q2_k: get("dn_q35_embed_q2_k_f32")?,
            gemv_f32: get("dn_q35_gemv_f32_f32")?,
            gemv_f16: get("dn_q35_gemv_f16_f32")?,
            gemv_q8_0: get("dn_q35_gemv_q8_0_f32")?,
            gemv_q4_k: get("dn_q35_gemv_q4_k_f32")?,
            gemv_q6_k: get("dn_q35_gemv_q6_k_f32")?,
            gemv_q2_k: get("dn_q35_gemv_q2_k_f32")?,
            gemv_q3_k: get("dn_q35_gemv_q3_k_f32")?,
            gemv_q5_k: get("dn_q35_gemv_q5_k_f32")?,
            gemv_iq1_s: get("dn_q35_gemv_iq1_s_f32")?,
            gemv_iq1_m: get("dn_q35_gemv_iq1_m_f32")?,
            gemv_iq2_xxs: get("dn_q35_gemv_iq2_xxs_f32")?,
            gemv_iq2_xs: get("dn_q35_gemv_iq2_xs_f32")?,
            gemv_iq2_s: get("dn_q35_gemv_iq2_s_f32")?,
            gemv_iq3_xxs: get("dn_q35_gemv_iq3_xxs_f32")?,
            gemv_iq3_s: get("dn_q35_gemv_iq3_s_f32")?,
            gemv_iq4_xs: get("dn_q35_gemv_iq4_xs_f32")?,
            conv1d_step_silu: get("dn_q35_conv1d_step_silu_f32")?,
            l2_norm_qk: get("dn_q35_l2_norm_qk_f32")?,
            deltanet_step: get("dn_q35_deltanet_step_f32")?,
            deltanet_linear_chain: get("dn_q35_deltanet_linear_chain_f32")?,
            gated_rmsnorm: get("dn_q35_gated_rmsnorm_f32")?,
            split_q_gate_norm_rope: get("dn_q35_split_q_gate_norm_rope_f32")?,
            k_norm_rope_store_f16: get("dn_q35_k_norm_rope_store_f16")?,
            gqa_attn_gated_f16kv: get("dn_q35_gqa_attn_gated_f16kv_f32")?,
            argmax_batch: get("dn_q35_argmax_batch_f32")?,
            quantize_q8_1: get("dn_q35_quantize_q8_1_f32")?,
            gemv_iq3_xxs_q8_1: get("dn_q35_gemv_iq3_xxs_q8_1_f32")?,
            gemv_iq3_s_q8_1: get("dn_q35_gemv_iq3_s_q8_1_f32")?,
            gemv_q8_0_q8_1: get("dn_q35_gemv_q8_0_q8_1_f32")?,
            gemv_q4_k_q8_1: get("dn_q35_gemv_q4_k_q8_1_f32")?,
        })
    }
}

/// Bounded per-sequence GPU state: FP16 KV caches ONLY for full-attention layers,
/// plus FP32 Gated DeltaNet recurrent matrices and conv1d shift-register histories
/// ONLY for SSM layers.
struct CudaQwen35SeqState {
    verified_len: usize,
    max_seq_len: usize,
    kv_k: Vec<CudaSlice<u16>>,
    kv_v: Vec<CudaSlice<u16>>,
    ssm_state: Vec<CudaSlice<f32>>,
    conv_hist: Vec<CudaSlice<f32>>,
}

impl CudaQwen35SeqState {
    fn new(
        device: &Arc<CudaDevice>,
        cfg: &Qwen35ArchConfig,
        max_seq_len: usize,
    ) -> KernelResult<Self> {
        let n_full = cfg.num_full_attn_layers();
        let n_ssm = cfg.num_ssm_layers();
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let kv_elems = max_seq_len * kv_dim;
        let ssm_state_len = cfg.ssm_time_step_rank * cfg.ssm_head_v_dim() * cfg.ssm_state_size;
        let conv_hist_len = cfg.ssm_conv_channels() * (cfg.ssm_conv_kernel - 1);

        let mut kv_k = Vec::with_capacity(n_full);
        let mut kv_v = Vec::with_capacity(n_full);
        for _ in 0..n_full {
            kv_k.push(device.alloc_zeros::<u16>(kv_elems)?);
            kv_v.push(device.alloc_zeros::<u16>(kv_elems)?);
        }

        let mut ssm_state = Vec::with_capacity(n_ssm);
        let mut conv_hist = Vec::with_capacity(n_ssm);
        for _ in 0..n_ssm {
            ssm_state.push(device.alloc_zeros::<f32>(ssm_state_len)?);
            conv_hist.push(device.alloc_zeros::<f32>(conv_hist_len)?);
        }

        Ok(Self {
            verified_len: 0,
            max_seq_len,
            kv_k,
            kv_v,
            ssm_state,
            conv_hist,
        })
    }
}

/// Reusable per-sequence GPU buffers holding per-tree-node FP16 K/V and per-tree-node
/// post-step Gated DeltaNet recurrent + conv1d states for branch-exact speculative
/// verification and rollback.
struct CudaPendingSeqTree {
    capacity: usize,
    valid_nodes: usize,
    /// Per full-attention layer: `[capacity * kv_dim]` FP16.
    node_k: Vec<CudaSlice<u16>>,
    node_v: Vec<CudaSlice<u16>>,
    /// Per SSM layer: `[capacity * ssm_state_len]` FP32.
    node_ssm_state: Vec<CudaSlice<f32>>,
    /// Per SSM layer: `[capacity * conv_hist_len]` FP32.
    node_conv_hist: Vec<CudaSlice<f32>>,
    /// True when a single-node step (`tree_len == 1`) updated `seq_state` SSM/conv in-place,
    /// avoiding ~300 MiB of redundant D2D state copies per token.
    in_place_ssm_committed: bool,
}

impl CudaPendingSeqTree {
    fn new(
        device: &Arc<CudaDevice>,
        cfg: &Qwen35ArchConfig,
        capacity: usize,
    ) -> KernelResult<Self> {
        let cap = capacity.max(1);
        let n_full = cfg.num_full_attn_layers();
        let n_ssm = cfg.num_ssm_layers();
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let ssm_state_len = cfg.ssm_time_step_rank * cfg.ssm_head_v_dim() * cfg.ssm_state_size;
        let conv_hist_len = cfg.ssm_conv_channels() * (cfg.ssm_conv_kernel - 1);

        let mut node_k = Vec::with_capacity(n_full);
        let mut node_v = Vec::with_capacity(n_full);
        for _ in 0..n_full {
            node_k.push(device.alloc_zeros::<u16>(cap * kv_dim)?);
            node_v.push(device.alloc_zeros::<u16>(cap * kv_dim)?);
        }

        let mut node_ssm_state = Vec::with_capacity(n_ssm);
        let mut node_conv_hist = Vec::with_capacity(n_ssm);
        if cap > 1 {
            for _ in 0..n_ssm {
                node_ssm_state.push(device.alloc_zeros::<f32>(cap * ssm_state_len)?);
                node_conv_hist.push(device.alloc_zeros::<f32>(cap * conv_hist_len)?);
            }
        }

        Ok(Self {
            capacity: cap,
            valid_nodes: 0,
            node_k,
            node_v,
            node_ssm_state,
            node_conv_hist,
            in_place_ssm_committed: false,
        })
    }

    fn ensure_capacity(
        &mut self,
        device: &Arc<CudaDevice>,
        cfg: &Qwen35ArchConfig,
        needed: usize,
    ) -> KernelResult<()> {
        if needed <= self.capacity && (needed <= 1 || !self.node_ssm_state.is_empty()) {
            return Ok(());
        }
        *self = Self::new(device, cfg, needed)?;
        Ok(())
    }
}

/// Maximum autoregressive linear draft rollout depth stored in `DraftScratchState`.
const MAX_DRAFT_ROLLOUT_DEPTH: usize = 16;

/// Lazily-allocated rollout working state for `DraftModelRunner::forward_draft_frontier`
/// so draft evaluation never mutates committed sequence state and target-only runners pay
/// zero VRAM for it.
struct DraftScratchState {
    cur_k: Vec<CudaSlice<u16>>,
    cur_v: Vec<CudaSlice<u16>>,
    work_ssm_state: Vec<CudaSlice<f32>>,
    work_conv_hist: Vec<CudaSlice<f32>>,
    last_seq_id: u64,
    last_prefix_len: usize,
    last_depth: usize,
}

impl DraftScratchState {
    fn new(device: &Arc<CudaDevice>, cfg: &Qwen35ArchConfig) -> KernelResult<Self> {
        let n_full = cfg.num_full_attn_layers();
        let n_ssm = cfg.num_ssm_layers();
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let ssm_state_len = cfg.ssm_time_step_rank * cfg.ssm_head_v_dim() * cfg.ssm_state_size;
        let conv_hist_len = cfg.ssm_conv_channels() * (cfg.ssm_conv_kernel - 1);

        let mut cur_k = Vec::with_capacity(n_full);
        let mut cur_v = Vec::with_capacity(n_full);
        for _ in 0..n_full {
            cur_k.push(device.alloc_zeros::<u16>(MAX_DRAFT_ROLLOUT_DEPTH * kv_dim)?);
            cur_v.push(device.alloc_zeros::<u16>(MAX_DRAFT_ROLLOUT_DEPTH * kv_dim)?);
        }

        let mut work_ssm_state = Vec::with_capacity(n_ssm);
        let mut work_conv_hist = Vec::with_capacity(n_ssm);
        for _ in 0..n_ssm {
            work_ssm_state.push(device.alloc_zeros::<f32>(ssm_state_len)?);
            work_conv_hist.push(device.alloc_zeros::<f32>(conv_hist_len)?);
        }

        Ok(Self {
            cur_k,
            cur_v,
            work_ssm_state,
            work_conv_hist,
            last_seq_id: u64::MAX,
            last_prefix_len: usize::MAX,
            last_depth: usize::MAX,
        })
    }
}

/// Maximum batch size processed in a single weight-read pass (`launch_gemv_batch`).
const MAX_VERIFY_BATCH: usize = 8;

/// Compact batched GPU scratch buffers (`MAX_VERIFY_BATCH = 8`, total ~25 MiB for 27B).
struct CudaQwen35Scratch {
    d_hidden: CudaSlice<f32>,
    d_norm: CudaSlice<f32>,
    d_qkv_mixed: CudaSlice<f32>,
    d_z: CudaSlice<f32>,
    d_alpha: CudaSlice<f32>,
    d_beta: CudaSlice<f32>,
    d_conv_out: CudaSlice<f32>,
    d_head_o: CudaSlice<f32>,
    d_gated_out: CudaSlice<f32>,
    d_qg_full: CudaSlice<f32>,
    d_q: CudaSlice<f32>,
    d_gate_attn: CudaSlice<f32>,
    d_k: CudaSlice<f32>,
    d_v: CudaSlice<f32>,
    d_attn_out: CudaSlice<f32>,
    d_proj: CudaSlice<f32>,
    d_ffn_gate: CudaSlice<f32>,
    d_ffn_up: CudaSlice<f32>,
    d_ffn_out: CudaSlice<f32>,
    d_logits: CudaSlice<f32>,
    d_argmax_out: CudaSlice<u32>,
    d_ancestors: CudaSlice<i32>,
    /// Split Q8_1 quantized activation scratch for __dp4a INT8 GEMV kernels.
    d_act_q8: CudaSlice<i32>,
    d_act_ds: CudaSlice<f32>,
}

impl CudaQwen35Scratch {
    fn new(
        device: &Arc<CudaDevice>,
        cfg: &Qwen35ArchConfig,
        vocab_size: usize,
    ) -> KernelResult<Self> {
        let b = MAX_VERIFY_BATCH;
        let h = cfg.hidden_size;
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let conv_channels = cfg.ssm_conv_channels().max(1);
        let d_inner = cfg.ssm_inner_size.max(1);
        let num_v_heads = cfg.ssm_time_step_rank.max(1);
        let max_k = h.max(q_dim).max(d_inner).max(cfg.intermediate_size).max(32);

        Ok(Self {
            d_hidden: device.alloc_zeros::<f32>(b * h)?,
            d_norm: device.alloc_zeros::<f32>(b * h)?,
            d_qkv_mixed: device.alloc_zeros::<f32>(b * conv_channels)?,
            d_z: device.alloc_zeros::<f32>(b * d_inner)?,
            d_alpha: device.alloc_zeros::<f32>(b * num_v_heads)?,
            d_beta: device.alloc_zeros::<f32>(b * num_v_heads)?,
            d_conv_out: device.alloc_zeros::<f32>(b * conv_channels)?,
            d_head_o: device.alloc_zeros::<f32>(b * d_inner)?,
            d_gated_out: device.alloc_zeros::<f32>(b * d_inner)?,
            d_qg_full: device.alloc_zeros::<f32>(b * 2 * q_dim)?,
            d_q: device.alloc_zeros::<f32>(q_dim)?,
            d_gate_attn: device.alloc_zeros::<f32>(q_dim)?,
            d_k: device.alloc_zeros::<f32>(b * kv_dim)?,
            d_v: device.alloc_zeros::<f32>(b * kv_dim)?,
            d_attn_out: device.alloc_zeros::<f32>(b * q_dim)?,
            d_proj: device.alloc_zeros::<f32>(b * h)?,
            d_ffn_gate: device.alloc_zeros::<f32>(b * cfg.intermediate_size)?,
            d_ffn_up: device.alloc_zeros::<f32>(b * cfg.intermediate_size)?,
            d_ffn_out: device.alloc_zeros::<f32>(b * h)?,
            d_logits: device.alloc_zeros::<f32>(b * vocab_size)?,
            d_argmax_out: device.alloc_zeros::<u32>(b)?,
            d_ancestors: device.alloc_zeros::<i32>(64)?,
            d_act_q8: device.alloc_zeros::<i32>(b * (max_k.div_ceil(4)))?,
            d_act_ds: device.alloc_zeros::<f32>(b * (max_k.div_ceil(32)) * 2)?,
        })
    }
}

struct CudaQwen35MutableState {
    scratch: CudaQwen35Scratch,
    seqs: AHashMap<u64, CudaQwen35SeqState>,
    pending_trees: AHashMap<u64, CudaPendingSeqTree>,
    free_seq_pool: Vec<CudaQwen35SeqState>,
    draft_scratch: Option<DraftScratchState>,
}

impl CudaQwen35SeqState {
    fn reset_for_reuse(&mut self, device: &Arc<CudaDevice>) -> KernelResult<()> {
        let stream = *device.cu_stream();
        for buf in &mut self.ssm_state {
            let bytes = buf.len() * std::mem::size_of::<f32>();
            if bytes > 0 {
                unsafe {
                    cudarc::driver::result::memset_d8_async(*buf.device_ptr_mut(), 0, bytes, stream)?;
                }
            }
        }
        for buf in &mut self.conv_hist {
            let bytes = buf.len() * std::mem::size_of::<f32>();
            if bytes > 0 {
                unsafe {
                    cudarc::driver::result::memset_d8_async(*buf.device_ptr_mut(), 0, bytes, stream)?;
                }
            }
        }
        self.verified_len = 0;
        Ok(())
    }
}

/// GPU-native Qwen3.5 / Qwen3.8 Hybrid Model Runner implementing both
/// `TargetTreeRunner` and `DraftModelRunner` with bounded FP16 KV caches and
/// branch-exact GPU D2D state snapshot/restore/commit.
pub struct CudaQwen35Runner {
    device: Arc<CudaDevice>,
    cfg: Qwen35ArchConfig,
    weights: Qwen35ModelWeights,
    max_seq_len: usize,
    iq_tables: CudaIqTables,
    kernels: CachedQwen35Kernels,
    state: Mutex<CudaQwen35MutableState>,
}

impl CudaQwen35Runner {
    pub fn new(
        device: Arc<CudaDevice>,
        cfg: Qwen35ArchConfig,
        weights: Qwen35ModelWeights,
        max_seq_len: usize,
    ) -> KernelResult<Self> {
        cfg.validate()?;
        if max_seq_len == 0 {
            return Err(KernelError::InvalidDimension(
                "CudaQwen35Runner max_seq_len must be > 0",
            ));
        }
        if cfg.head_dim > 256 {
            return Err(KernelError::InvalidDimension(
                "CudaQwen35Runner supports head_dim <= 256",
            ));
        }
        if !weights.arena.is_cuda_resident() {
            return Err(KernelError::InvalidDimension(
                "CudaQwen35Runner requires a CUDA-resident WeightArena (upload_from_mmap_cuda)",
            ));
        }

        if !device.has_func(CUDA_QWEN35_MODULE_NAME, "dn_q35_gqa_attn_gated_f16kv_f32") {
            let ptx = compile_qwen35_ptx()?;
            device.load_ptx(ptx, CUDA_QWEN35_MODULE_NAME, CUDA_QWEN35_KERNEL_NAMES)?;
        }
        let kernels = CachedQwen35Kernels::resolve(&device)?;
        let iq_tables = CudaIqTables::upload(&device)?;
        let scratch = CudaQwen35Scratch::new(&device, &cfg, weights.vocab_size)?;

        Ok(Self {
            device,
            cfg,
            weights,
            max_seq_len,
            iq_tables,
            kernels,
            state: Mutex::new(CudaQwen35MutableState {
                scratch,
                seqs: AHashMap::new(),
                pending_trees: AHashMap::new(),
                free_seq_pool: Vec::new(),
                draft_scratch: None,
            }),
        })
    }

    pub fn config(&self) -> &Qwen35ArchConfig {
        &self.cfg
    }

    pub fn vocab_size(&self) -> usize {
        self.weights.vocab_size
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Releases all GPU KV, SSM recurrent, conv1d, and pending tree state for a sequence.
    pub fn release_sequence(&self, seq_id: u64) {
        let mut st = self.state.lock();
        st.seqs.remove(&seq_id);
        st.pending_trees.remove(&seq_id);
    }

    /// Directly prefills a linear sequence of prompt tokens on GPU in-place, updating
    /// committed KV and Gated DeltaNet states and returning the final token's logits.
    pub fn prefill_sequence(
        &self,
        seq_id: u64,
        tokens: &[u32],
        start_pos: u32,
    ) -> KernelResult<Vec<f32>> {
        if tokens.is_empty() {
            return Err(KernelError::InvalidDimension(
                "prefill_sequence requires at least one token",
            ));
        }
        let mut st = self.state.lock();
        let CudaQwen35MutableState {
            scratch,
            seqs,
            pending_trees,
            free_seq_pool,
            ..
        } = &mut *st;
        pending_trees.remove(&seq_id);

        let seq_state = match seqs.entry(seq_id) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let s = if let Some(mut pooled) = free_seq_pool.pop() {
                    pooled.reset_for_reuse(&self.device)?;
                    pooled
                } else {
                    CudaQwen35SeqState::new(&self.device, &self.cfg, self.max_seq_len)?
                };
                e.insert(s)
            }
        };

        let end_len = seq_state.verified_len + tokens.len();
        if end_len > seq_state.max_seq_len {
            return Err(KernelError::InvalidDimension(
                "prefill_sequence exceeds max_seq_len",
            ));
        }

        let n_full = self.cfg.num_full_attn_layers();
        let n_ssm = self.cfg.num_ssm_layers();
        let mut kv_k_ptrs = Vec::with_capacity(n_full);
        let mut kv_v_ptrs = Vec::with_capacity(n_full);
        for l in 0..n_full {
            kv_k_ptrs.push(*seq_state.kv_k[l].device_ptr_mut());
            kv_v_ptrs.push(*seq_state.kv_v[l].device_ptr_mut());
        }
        let mut ssm_state_ptrs = Vec::with_capacity(n_ssm);
        let mut conv_hist_ptrs = Vec::with_capacity(n_ssm);
        for s in 0..n_ssm {
            ssm_state_ptrs.push(*seq_state.ssm_state[s].device_ptr_mut());
            conv_hist_ptrs.push(*seq_state.conv_hist[s].device_ptr_mut());
        }

        for (idx, &tok) in tokens.iter().enumerate() {
            let cur_slot = seq_state.verified_len;
            let pos = start_pos + (idx as u32);
            let compute_logits = idx + 1 == tokens.len();
            self.forward_single_token_gpu(
                scratch,
                tok,
                pos,
                cur_slot,
                &kv_k_ptrs,
                &kv_v_ptrs,
                &kv_k_ptrs,
                &kv_v_ptrs,
                0,
                cur_slot,
                &ssm_state_ptrs,
                &conv_hist_ptrs,
                compute_logits,
            )?;
            seq_state.verified_len += 1;
        }

        let logits = self
            .device
            .dtoh_sync_copy(&scratch.d_logits.slice(0..self.weights.vocab_size))?;
        Ok(logits)
    }

    #[inline]
    fn require_f32_ptr(binding: &DeviceTensorBinding) -> KernelResult<u64> {
        if binding.view.dtype != DType::F32 {
            return Err(KernelError::InvalidDimension(
                "Expected F32 1D/conv weight tensor in CudaQwen35Runner",
            ));
        }
        Ok(binding.view.device_ptr)
    }

    fn launch_embed(
        &self,
        token_id: u32,
        out_ptr: u64,
    ) -> KernelResult<()> {
        let emb = &self.weights.token_embd;
        let h = self.cfg.hidden_size;
        let grid_x = (h.div_ceil(256) as u32).max(1);
        let cfg = LaunchConfig {
            grid_dim: (grid_x, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        if emb.view.dtype == DType::Q2K {
            unsafe {
                self.kernels.embed_q2_k.clone().launch(
                    cfg,
                    (emb.view.device_ptr, token_id, out_ptr, h as i32),
                )?;
            }
            return Ok(());
        }
        let dtype_code: i32 = match emb.view.dtype {
            DType::F32 => 0,
            DType::F16 => 1,
            DType::BF16 => 2,
            DType::Q8_0 => 3,
            DType::Q4KM => 4,
            DType::Q6K => 5,
            _ => {
                return Err(KernelError::InvalidDimension(
                    "Unsupported token_embd DType in CudaQwen35Runner",
                ));
            }
        };
        unsafe {
            self.kernels.embed_std.clone().launch(
                cfg,
                (emb.view.device_ptr, dtype_code, token_id, out_ptr, h as i32),
            )?;
        }
        Ok(())
    }

    fn launch_rmsnorm(
        &self,
        x_ptr: u64,
        w_binding: &DeviceTensorBinding,
        out_ptr: u64,
        dim: usize,
    ) -> KernelResult<()> {
        let w_ptr = Self::require_f32_ptr(w_binding)?;
        unsafe {
            self.kernels.rmsnorm.clone().launch(
                LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                (x_ptr, w_ptr, out_ptr, dim as i32, self.cfg.rms_norm_eps),
            )?;
        }
        Ok(())
    }

    fn launch_residual_add(&self, a_ptr: u64, b_ptr: u64, n: usize) -> KernelResult<()> {
        let grid_x = (n.div_ceil(256) as u32).max(1);
        unsafe {
            self.kernels.residual_add.clone().launch(
                LaunchConfig {
                    grid_dim: (grid_x, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                (a_ptr, b_ptr, n as i32),
            )?;
        }
        Ok(())
    }

    fn launch_swiglu(&self, gate_ptr: u64, up_ptr: u64, n: usize) -> KernelResult<()> {
        let grid_x = (n.div_ceil(256) as u32).max(1);
        unsafe {
            self.kernels.swiglu.clone().launch(
                LaunchConfig {
                    grid_dim: (grid_x, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                (gate_ptr, up_ptr, n as i32),
            )?;
        }
        Ok(())
    }

    fn launch_argmax_batch(
        &self,
        logits_ptr: u64,
        out_tokens_ptr: u64,
        batch_size: usize,
    ) -> KernelResult<()> {
        debug_assert!((1..=MAX_VERIFY_BATCH).contains(&batch_size));
        unsafe {
            self.kernels.argmax_batch.clone().launch(
                LaunchConfig {
                    grid_dim: (batch_size as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                (
                    logits_ptr,
                    out_tokens_ptr,
                    self.weights.vocab_size as i32,
                    batch_size as i32,
                ),
            )?;
        }
        Ok(())
    }

    #[inline]
    fn supports_dp4a_q8_1(dtype: DType, k: usize) -> bool {
        k.is_multiple_of(32)
            && matches!(
                dtype,
                DType::IQ3XXS | DType::IQ3S | DType::Q8_0 | DType::Q4KM
            )
    }

    fn launch_quantize_q8_1(
        &self,
        x_ptr: u64,
        act_q8_ptr: u64,
        act_ds_ptr: u64,
        k: usize,
        batch_size: usize,
    ) -> KernelResult<()> {
        debug_assert!(k.is_multiple_of(32));
        let total_blocks = (batch_size * (k / 32)) as i32;
        if total_blocks <= 0 {
            return Ok(());
        }
        unsafe {
            self.kernels.quantize_q8_1.clone().launch(
                LaunchConfig {
                    grid_dim: (total_blocks as u32, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                },
                (x_ptr, act_q8_ptr, act_ds_ptr, total_blocks),
            )?;
        }
        Ok(())
    }

    /// Dispatches `__dp4a` INT8-activation GEMV for `IQ3_XXS`, `IQ3_S`, `Q8_0`, and `Q4_K`
    /// using pre-quantized `(act_q8_ptr, act_ds_ptr)`, falling back seamlessly to FP32
    /// `launch_gemv_batch` for all other GGML dtypes.
    #[allow(clippy::too_many_arguments)]
    fn launch_gemv_batch_q8(
        &self,
        x_ptr: u64,
        act_q8_ptr: u64,
        act_ds_ptr: u64,
        w: &DeviceTensorBinding,
        y_ptr: u64,
        k: usize,
        n: usize,
        batch_size: usize,
    ) -> KernelResult<()> {
        if !Self::supports_dp4a_q8_1(w.view.dtype, k) {
            return self.launch_gemv_batch(x_ptr, w, y_ptr, k, n, batch_size);
        }
        debug_assert!((1..=MAX_VERIFY_BATCH).contains(&batch_size));
        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(4).max(1), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let w_ptr = w.view.device_ptr;
        let k_i = k as i32;
        let n_i = n as i32;
        let b_i = batch_size as i32;

        unsafe {
            match w.view.dtype {
                DType::IQ3XXS => self.kernels.gemv_iq3_xxs_q8_1.clone().launch(
                    cfg,
                    (
                        act_q8_ptr,
                        act_ds_ptr,
                        w_ptr,
                        y_ptr,
                        k_i,
                        n_i,
                        *self.iq_tables.iq3xxs_grid.device_ptr(),
                        *self.iq_tables.ksigns_iq2xs.device_ptr(),
                        b_i,
                    ),
                )?,
                DType::IQ3S => self.kernels.gemv_iq3_s_q8_1.clone().launch(
                    cfg,
                    (
                        act_q8_ptr,
                        act_ds_ptr,
                        w_ptr,
                        y_ptr,
                        k_i,
                        n_i,
                        *self.iq_tables.iq3s_grid.device_ptr(),
                        b_i,
                    ),
                )?,
                DType::Q8_0 => self.kernels.gemv_q8_0_q8_1.clone().launch(
                    cfg,
                    (act_q8_ptr, act_ds_ptr, w_ptr, y_ptr, k_i, n_i, b_i),
                )?,
                DType::Q4KM => self.kernels.gemv_q4_k_q8_1.clone().launch(
                    cfg,
                    (act_q8_ptr, act_ds_ptr, w_ptr, y_ptr, k_i, n_i, b_i),
                )?,
                _ => unreachable!("checked by supports_dp4a_q8_1"),
            }
        }
        Ok(())
    }

    /// Dispatches 4-warp-per-block Batched GEMV `y[B, N] = W[N, K] * x[B, K]` (`1 <= B <= 8`),
    /// reading quantized weight matrix `W` from VRAM once per batch.
    fn launch_gemv_batch(
        &self,
        x_ptr: u64,
        w: &DeviceTensorBinding,
        y_ptr: u64,
        k: usize,
        n: usize,
        batch_size: usize,
    ) -> KernelResult<()> {
        debug_assert!((1..=MAX_VERIFY_BATCH).contains(&batch_size));
        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(4).max(1), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let w_ptr = w.view.device_ptr;
        let k_i = k as i32;
        let n_i = n as i32;
        let b_i = batch_size as i32;

        unsafe {
            match w.view.dtype {
                DType::F32 => self
                    .kernels
                    .gemv_f32
                    .clone()
                    .launch(cfg, (x_ptr, w_ptr, y_ptr, k_i, n_i, b_i))?,
                DType::F16 => self
                    .kernels
                    .gemv_f16
                    .clone()
                    .launch(cfg, (x_ptr, w_ptr, y_ptr, k_i, n_i, b_i))?,
                DType::Q8_0 => self
                    .kernels
                    .gemv_q8_0
                    .clone()
                    .launch(cfg, (x_ptr, w_ptr, y_ptr, k_i, n_i, b_i))?,
                DType::Q4KM => self
                    .kernels
                    .gemv_q4_k
                    .clone()
                    .launch(cfg, (x_ptr, w_ptr, y_ptr, k_i, n_i, b_i))?,
                DType::Q6K => self
                    .kernels
                    .gemv_q6_k
                    .clone()
                    .launch(cfg, (x_ptr, w_ptr, y_ptr, k_i, n_i, b_i))?,
                DType::Q2K => self
                    .kernels
                    .gemv_q2_k
                    .clone()
                    .launch(cfg, (x_ptr, w_ptr, y_ptr, k_i, n_i, b_i))?,
                DType::Q3K => self
                    .kernels
                    .gemv_q3_k
                    .clone()
                    .launch(cfg, (x_ptr, w_ptr, y_ptr, k_i, n_i, b_i))?,
                DType::Q5K => self
                    .kernels
                    .gemv_q5_k
                    .clone()
                    .launch(cfg, (x_ptr, w_ptr, y_ptr, k_i, n_i, b_i))?,
                DType::IQ1S => self.kernels.gemv_iq1_s.clone().launch(
                    cfg,
                    (
                        x_ptr,
                        w_ptr,
                        y_ptr,
                        k_i,
                        n_i,
                        *self.iq_tables.iq1s_grid.device_ptr(),
                        b_i,
                    ),
                )?,
                DType::IQ1M => self.kernels.gemv_iq1_m.clone().launch(
                    cfg,
                    (
                        x_ptr,
                        w_ptr,
                        y_ptr,
                        k_i,
                        n_i,
                        *self.iq_tables.iq1s_grid.device_ptr(),
                        b_i,
                    ),
                )?,
                DType::IQ2XXS => self.kernels.gemv_iq2_xxs.clone().launch(
                    cfg,
                    (
                        x_ptr,
                        w_ptr,
                        y_ptr,
                        k_i,
                        n_i,
                        *self.iq_tables.iq2xxs_grid.device_ptr(),
                        *self.iq_tables.ksigns_iq2xs.device_ptr(),
                        b_i,
                    ),
                )?,
                DType::IQ2XS => self.kernels.gemv_iq2_xs.clone().launch(
                    cfg,
                    (
                        x_ptr,
                        w_ptr,
                        y_ptr,
                        k_i,
                        n_i,
                        *self.iq_tables.iq2xs_grid.device_ptr(),
                        *self.iq_tables.ksigns_iq2xs.device_ptr(),
                        b_i,
                    ),
                )?,
                DType::IQ2S => self.kernels.gemv_iq2_s.clone().launch(
                    cfg,
                    (
                        x_ptr,
                        w_ptr,
                        y_ptr,
                        k_i,
                        n_i,
                        *self.iq_tables.iq2s_grid.device_ptr(),
                        b_i,
                    ),
                )?,
                DType::IQ3XXS => self.kernels.gemv_iq3_xxs.clone().launch(
                    cfg,
                    (
                        x_ptr,
                        w_ptr,
                        y_ptr,
                        k_i,
                        n_i,
                        *self.iq_tables.iq3xxs_grid.device_ptr(),
                        *self.iq_tables.ksigns_iq2xs.device_ptr(),
                        b_i,
                    ),
                )?,
                DType::IQ3S => self.kernels.gemv_iq3_s.clone().launch(
                    cfg,
                    (
                        x_ptr,
                        w_ptr,
                        y_ptr,
                        k_i,
                        n_i,
                        *self.iq_tables.iq3s_grid.device_ptr(),
                        b_i,
                    ),
                )?,
                DType::IQ4XS => self.kernels.gemv_iq4_xs.clone().launch(
                    cfg,
                    (
                        x_ptr,
                        w_ptr,
                        y_ptr,
                        k_i,
                        n_i,
                        *self.iq_tables.kvalues_iq4nl.device_ptr(),
                        b_i,
                    ),
                )?,
                _ => {
                    return Err(KernelError::InvalidDimension(
                        "Unsupported weight DType for CudaQwen35Runner GEMV",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Executes a complete single-token forward pass across all active hybrid layers on GPU.
    ///
    /// - Full-attention layers store K/V into `tree_k_ptrs[l]` / `tree_v_ptrs[l]` at
    ///   `cur_tree_node`, and attend over `prefix_k_ptrs[l][0..prefix_len]` +
    ///   `tree_k_ptrs[l][ancestors[0..num_ancestors]]` + `tree_k_ptrs[l][cur_tree_node]`.
    /// - Gated DeltaNet layers update `ssm_state_ptrs[s]` and `conv_hist_ptrs[s]` in place.
    #[allow(clippy::too_many_arguments)]
    fn forward_single_token_gpu(
        &self,
        scratch: &mut CudaQwen35Scratch,
        token_id: u32,
        pos: u32,
        prefix_len: usize,
        prefix_k_ptrs: &[u64],
        prefix_v_ptrs: &[u64],
        tree_k_ptrs: &[u64],
        tree_v_ptrs: &[u64],
        num_ancestors: usize,
        cur_tree_node: usize,
        ssm_state_ptrs: &[u64],
        conv_hist_ptrs: &[u64],
        compute_logits: bool,
    ) -> KernelResult<()> {
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let conv_channels = cfg.ssm_conv_channels();
        let d_inner = cfg.ssm_inner_size;
        let num_k_heads = cfg.ssm_group_count;
        let num_v_heads = cfg.ssm_time_step_rank;
        let s_k = cfg.ssm_state_size;
        let s_v = cfg.ssm_head_v_dim();
        let k_conv = cfg.ssm_conv_kernel;

        let hidden_ptr = *scratch.d_hidden.device_ptr_mut();
        let norm_ptr = *scratch.d_norm.device_ptr_mut();
        let qkv_mixed_ptr = *scratch.d_qkv_mixed.device_ptr_mut();
        let z_ptr = *scratch.d_z.device_ptr_mut();
        let alpha_ptr = *scratch.d_alpha.device_ptr_mut();
        let beta_ptr = *scratch.d_beta.device_ptr_mut();
        let conv_out_ptr = *scratch.d_conv_out.device_ptr_mut();
        let head_o_ptr = *scratch.d_head_o.device_ptr_mut();
        let gated_out_ptr = *scratch.d_gated_out.device_ptr_mut();
        let qg_full_ptr = *scratch.d_qg_full.device_ptr_mut();
        let q_ptr = *scratch.d_q.device_ptr_mut();
        let gate_attn_ptr = *scratch.d_gate_attn.device_ptr_mut();
        let k_ptr = *scratch.d_k.device_ptr_mut();
        let v_ptr = *scratch.d_v.device_ptr_mut();
        let attn_out_ptr = *scratch.d_attn_out.device_ptr_mut();
        let proj_ptr = *scratch.d_proj.device_ptr_mut();
        let ffn_gate_ptr = *scratch.d_ffn_gate.device_ptr_mut();
        let ffn_up_ptr = *scratch.d_ffn_up.device_ptr_mut();
        let ffn_out_ptr = *scratch.d_ffn_out.device_ptr_mut();
        let logits_ptr = *scratch.d_logits.device_ptr_mut();
        let ancestors_ptr = *scratch.d_ancestors.device_ptr();
        let act_q8_ptr = *scratch.d_act_q8.device_ptr_mut();
        let act_ds_ptr = *scratch.d_act_ds.device_ptr_mut();

        // 1. Token embedding lookup
        self.launch_embed(token_id, hidden_ptr)?;

        // 2. Hybrid transformer layers
        for layer in &self.weights.layers {
            self.launch_rmsnorm(hidden_ptr, &layer.attn_norm, norm_ptr, h)?;
            if h.is_multiple_of(32) {
                self.launch_quantize_q8_1(norm_ptr, act_q8_ptr, act_ds_ptr, h, 1)?;
            }

            match &layer.attn {
                Qwen35LayerAttnBindings::GatedDeltaNet {
                    ssm_idx,
                    attn_qkv,
                    attn_gate,
                    ssm_a,
                    ssm_alpha,
                    ssm_beta,
                    ssm_conv1d,
                    ssm_dt_bias,
                    ssm_norm,
                    ssm_out,
                } => {
                    let s_idx = *ssm_idx;
                    let ssm_state_p = ssm_state_ptrs[s_idx];
                    let conv_hist_p = conv_hist_ptrs[s_idx];

                    self.launch_gemv_batch_q8(norm_ptr, act_q8_ptr, act_ds_ptr, attn_qkv, qkv_mixed_ptr, h, conv_channels, 1)?;
                    self.launch_gemv_batch_q8(norm_ptr, act_q8_ptr, act_ds_ptr, attn_gate, z_ptr, h, d_inner, 1)?;
                    self.launch_gemv_batch_q8(norm_ptr, act_q8_ptr, act_ds_ptr, ssm_alpha, alpha_ptr, h, num_v_heads, 1)?;
                    self.launch_gemv_batch_q8(norm_ptr, act_q8_ptr, act_ds_ptr, ssm_beta, beta_ptr, h, num_v_heads, 1)?;

                    let conv_w_ptr = Self::require_f32_ptr(ssm_conv1d)?;
                    let ssm_a_ptr = Self::require_f32_ptr(ssm_a)?;
                    let dt_bias_ptr = Self::require_f32_ptr(ssm_dt_bias)?;
                    let ssm_norm_ptr = Self::require_f32_ptr(ssm_norm)?;

                    // Causal depthwise conv1d + shift register update + SiLU
                    unsafe {
                        self.kernels.conv1d_step_silu.clone().launch(
                            LaunchConfig {
                                grid_dim: (conv_channels.div_ceil(256) as u32, 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            },
                            (
                                qkv_mixed_ptr,
                                conv_w_ptr,
                                conv_hist_p,
                                conv_out_ptr,
                                conv_channels as i32,
                                k_conv as i32,
                            ),
                        )?;
                    }

                    // Per-head L2 norm on Q and K slices inside conv_out
                    unsafe {
                        self.kernels.l2_norm_qk.clone().launch(
                            LaunchConfig {
                                grid_dim: ((2 * num_k_heads) as u32, 1, 1),
                                block_dim: (128, 1, 1),
                                shared_mem_bytes: 0,
                            },
                            (
                                conv_out_ptr,
                                num_k_heads as i32,
                                s_k as i32,
                                cfg.rms_norm_eps,
                            ),
                        )?;
                    }

                    // Gated DeltaNet recurrent matrix step (4 warps/block, 1 warp per vi row)
                    unsafe {
                        let dn_blocks = (num_v_heads * s_v.div_ceil(4)).max(1) as u32;
                        self.kernels.deltanet_step.clone().launch(
                            LaunchConfig {
                                grid_dim: (dn_blocks, 1, 1),
                                block_dim: (128, 1, 1),
                                shared_mem_bytes: 0,
                            },
                            (
                                conv_out_ptr,
                                alpha_ptr,
                                beta_ptr,
                                ssm_a_ptr,
                                dt_bias_ptr,
                                ssm_state_p,
                                head_o_ptr,
                                num_k_heads as i32,
                                num_v_heads as i32,
                                s_k as i32,
                                s_v as i32,
                            ),
                        )?;
                    }

                    // Per-head RMSNorm * SiLU(z)
                    unsafe {
                        self.kernels.gated_rmsnorm.clone().launch(
                            LaunchConfig {
                                grid_dim: (num_v_heads as u32, 1, 1),
                                block_dim: (128, 1, 1),
                                shared_mem_bytes: 0,
                            },
                            (
                                head_o_ptr,
                                ssm_norm_ptr,
                                z_ptr,
                                gated_out_ptr,
                                num_v_heads as i32,
                                s_v as i32,
                                cfg.rms_norm_eps,
                            ),
                        )?;
                    }

                    // Output projection
                    if Self::supports_dp4a_q8_1(ssm_out.view.dtype, d_inner) {
                        self.launch_quantize_q8_1(gated_out_ptr, act_q8_ptr, act_ds_ptr, d_inner, 1)?;
                    }
                    self.launch_gemv_batch_q8(gated_out_ptr, act_q8_ptr, act_ds_ptr, ssm_out, proj_ptr, d_inner, h, 1)?;
                }
                Qwen35LayerAttnBindings::FullAttention {
                    full_attn_idx,
                    attn_q,
                    attn_q_norm,
                    attn_k,
                    attn_k_norm,
                    attn_v,
                    attn_output,
                } => {
                    let f_idx = *full_attn_idx;
                    let pk_ptr = prefix_k_ptrs[f_idx];
                    let pv_ptr = prefix_v_ptrs[f_idx];
                    let tk_ptr = tree_k_ptrs[f_idx];
                    let tv_ptr = tree_v_ptrs[f_idx];

                    let q_norm_ptr = Self::require_f32_ptr(attn_q_norm)?;
                    let k_norm_ptr = Self::require_f32_ptr(attn_k_norm)?;

                    self.launch_gemv_batch_q8(norm_ptr, act_q8_ptr, act_ds_ptr, attn_q, qg_full_ptr, h, 2 * q_dim, 1)?;
                    self.launch_gemv_batch_q8(norm_ptr, act_q8_ptr, act_ds_ptr, attn_k, k_ptr, h, kv_dim, 1)?;
                    self.launch_gemv_batch_q8(norm_ptr, act_q8_ptr, act_ds_ptr, attn_v, v_ptr, h, kv_dim, 1)?;

                    // Split Q + gate, per-head RMSNorm(Q), partial NeoX RoPE(Q)
                    unsafe {
                        self.kernels.split_q_gate_norm_rope.clone().launch(
                            LaunchConfig {
                                grid_dim: (cfg.num_q_heads as u32, 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            },
                            (
                                qg_full_ptr,
                                q_norm_ptr,
                                q_ptr,
                                gate_attn_ptr,
                                cfg.num_q_heads as i32,
                                cfg.head_dim as i32,
                                cfg.rope_dim as i32,
                                pos,
                                cfg.rope_theta,
                                cfg.rms_norm_eps,
                            ),
                        )?;
                    }

                    // Per-head RMSNorm(K), partial NeoX RoPE(K), store K/V as FP16 at cur_tree_node
                    unsafe {
                        self.kernels.k_norm_rope_store_f16.clone().launch(
                            LaunchConfig {
                                grid_dim: (cfg.num_kv_heads as u32, 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            },
                            (
                                k_ptr,
                                v_ptr,
                                k_norm_ptr,
                                tk_ptr,
                                tv_ptr,
                                cfg.num_kv_heads as i32,
                                cfg.head_dim as i32,
                                cfg.rope_dim as i32,
                                pos,
                                cfg.rope_theta,
                                cfg.rms_norm_eps,
                                cur_tree_node as i32,
                            ),
                        )?;
                    }

                    // GQA attention over FP16 prefix + tree ancestors + cur_tree_node, fused with sigmoid(gate)
                    // 14 parameters -> launch via raw parameter pointer slice
                    let mut p_q = q_ptr;
                    let mut p_gate = gate_attn_ptr;
                    let mut p_pk = pk_ptr;
                    let mut p_pv = pv_ptr;
                    let mut p_plen = prefix_len as i32;
                    let mut p_tk = tk_ptr;
                    let mut p_tv = tv_ptr;
                    let mut p_anc = ancestors_ptr;
                    let mut p_nanc = num_ancestors as i32;
                    let mut p_cur = cur_tree_node as i32;
                    let mut p_out = attn_out_ptr;
                    let mut p_nqh = cfg.num_q_heads as i32;
                    let mut p_nkvh = cfg.num_kv_heads as i32;
                    let mut p_hdim = cfg.head_dim as i32;
                    let mut params: [*mut c_void; 14] = [
                        (&mut p_q as *mut u64).cast(),
                        (&mut p_gate as *mut u64).cast(),
                        (&mut p_pk as *mut u64).cast(),
                        (&mut p_pv as *mut u64).cast(),
                        (&mut p_plen as *mut i32).cast(),
                        (&mut p_tk as *mut u64).cast(),
                        (&mut p_tv as *mut u64).cast(),
                        (&mut p_anc as *mut u64).cast(),
                        (&mut p_nanc as *mut i32).cast(),
                        (&mut p_cur as *mut i32).cast(),
                        (&mut p_out as *mut u64).cast(),
                        (&mut p_nqh as *mut i32).cast(),
                        (&mut p_nkvh as *mut i32).cast(),
                        (&mut p_hdim as *mut i32).cast(),
                    ];
                    unsafe {
                        self.kernels.gqa_attn_gated_f16kv.clone().launch(
                            LaunchConfig {
                                grid_dim: (cfg.num_q_heads as u32, 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            },
                            &mut params[..],
                        )?;
                    }

                    if Self::supports_dp4a_q8_1(attn_output.view.dtype, q_dim) {
                        self.launch_quantize_q8_1(attn_out_ptr, act_q8_ptr, act_ds_ptr, q_dim, 1)?;
                    }
                    self.launch_gemv_batch_q8(attn_out_ptr, act_q8_ptr, act_ds_ptr, attn_output, proj_ptr, q_dim, h, 1)?;
                }
            }

            // Attention residual
            self.launch_residual_add(hidden_ptr, proj_ptr, h)?;

            // Post-attention RMSNorm + SwiGLU FFN + residual
            self.launch_rmsnorm(hidden_ptr, &layer.post_attention_norm, norm_ptr, h)?;
            if h.is_multiple_of(32) {
                self.launch_quantize_q8_1(norm_ptr, act_q8_ptr, act_ds_ptr, h, 1)?;
            }
            self.launch_gemv_batch_q8(norm_ptr, act_q8_ptr, act_ds_ptr, &layer.ffn_gate, ffn_gate_ptr, h, cfg.intermediate_size, 1)?;
            self.launch_gemv_batch_q8(norm_ptr, act_q8_ptr, act_ds_ptr, &layer.ffn_up, ffn_up_ptr, h, cfg.intermediate_size, 1)?;
            self.launch_swiglu(ffn_gate_ptr, ffn_up_ptr, cfg.intermediate_size)?;
            if Self::supports_dp4a_q8_1(layer.ffn_down.view.dtype, cfg.intermediate_size) {
                self.launch_quantize_q8_1(ffn_gate_ptr, act_q8_ptr, act_ds_ptr, cfg.intermediate_size, 1)?;
            }
            self.launch_gemv_batch_q8(
                ffn_gate_ptr,
                act_q8_ptr,
                act_ds_ptr,
                &layer.ffn_down,
                ffn_out_ptr,
                cfg.intermediate_size,
                h,
                1,
            )?;
            self.launch_residual_add(hidden_ptr, ffn_out_ptr, h)?;
        }

        // 3. Final RMSNorm + LM head
        if compute_logits {
            self.launch_rmsnorm(hidden_ptr, &self.weights.output_norm, norm_ptr, h)?;
            if Self::supports_dp4a_q8_1(self.weights.lm_head.view.dtype, h) {
                self.launch_quantize_q8_1(norm_ptr, act_q8_ptr, act_ds_ptr, h, 1)?;
            }
            self.launch_gemv_batch_q8(
                norm_ptr,
                act_q8_ptr,
                act_ds_ptr,
                &self.weights.lm_head,
                logits_ptr,
                h,
                self.weights.vocab_size,
                1,
            )?;
        }
        Ok(())
    }

    /// Executes a batched forward pass of `1 <= items.len() <= MAX_VERIFY_BATCH` tokens across
    /// all hybrid layers, reading each quantized weight matrix from VRAM **once** per batch.
    #[allow(clippy::too_many_arguments)]
    fn forward_token_batch_gpu(
        &self,
        scratch: &mut CudaQwen35Scratch,
        items: &[BatchTokenItem<'_>],
        prefix_k_ptrs: &[u64],
        prefix_v_ptrs: &[u64],
        tree_k_ptrs: &[u64],
        tree_v_ptrs: &[u64],
        committed_ssm_ptrs: &[u64],
        committed_conv_ptrs: &[u64],
        pending_ssm_base_ptrs: &[u64],
        pending_conv_base_ptrs: &[u64],
        in_place_ssm: bool,
        logits_mode: BatchLogitsMode,
    ) -> KernelResult<()> {
        let b = items.len();
        debug_assert!((1..=MAX_VERIFY_BATCH).contains(&b));
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let conv_channels = cfg.ssm_conv_channels();
        let d_inner = cfg.ssm_inner_size;
        let num_k_heads = cfg.ssm_group_count;
        let num_v_heads = cfg.ssm_time_step_rank;
        let s_k = cfg.ssm_state_size;
        let s_v = cfg.ssm_head_v_dim();
        let k_conv = cfg.ssm_conv_kernel;
        let inter = cfg.intermediate_size;
        let f32_bytes = std::mem::size_of::<f32>() as u64;
        let ssm_state_bytes = num_v_heads * s_v * s_k * std::mem::size_of::<f32>();
        let conv_hist_bytes = conv_channels * (k_conv - 1) * std::mem::size_of::<f32>();
        let stream = *self.device.cu_stream();

        let hidden_base = *scratch.d_hidden.device_ptr_mut();
        let norm_base = *scratch.d_norm.device_ptr_mut();
        let qkv_base = *scratch.d_qkv_mixed.device_ptr_mut();
        let z_base = *scratch.d_z.device_ptr_mut();
        let alpha_base = *scratch.d_alpha.device_ptr_mut();
        let beta_base = *scratch.d_beta.device_ptr_mut();
        let conv_out_base = *scratch.d_conv_out.device_ptr_mut();
        let head_o_base = *scratch.d_head_o.device_ptr_mut();
        let gated_out_base = *scratch.d_gated_out.device_ptr_mut();
        let qg_full_base = *scratch.d_qg_full.device_ptr_mut();
        let q_ptr = *scratch.d_q.device_ptr_mut();
        let gate_attn_ptr = *scratch.d_gate_attn.device_ptr_mut();
        let k_base = *scratch.d_k.device_ptr_mut();
        let v_base = *scratch.d_v.device_ptr_mut();
        let attn_out_base = *scratch.d_attn_out.device_ptr_mut();
        let proj_base = *scratch.d_proj.device_ptr_mut();
        let ffn_gate_base = *scratch.d_ffn_gate.device_ptr_mut();
        let ffn_up_base = *scratch.d_ffn_up.device_ptr_mut();
        let ffn_out_base = *scratch.d_ffn_out.device_ptr_mut();
        let logits_base = *scratch.d_logits.device_ptr_mut();
        let ancestors_ptr = *scratch.d_ancestors.device_ptr_mut();
        let act_q8_ptr = *scratch.d_act_q8.device_ptr_mut();
        let act_ds_ptr = *scratch.d_act_ds.device_ptr_mut();

        let is_linear_chain = s_k <= 256
            && (in_place_ssm
                || (items[0].parent_node.is_none()
                    && (1..b).all(|i| {
                        items[i].parent_node == Some(items[i - 1].cur_tree_node)
                            && items[i].cur_tree_node == items[0].cur_tree_node + i
                    })));

        // 1. Token embeddings for all B tokens
        for (t, item) in items.iter().enumerate() {
            let dst = hidden_base + (t * h) as u64 * f32_bytes;
            self.launch_embed(item.token_id, dst)?;
        }

        // 2. Transformer / Gated DeltaNet hybrid layers
        for layer in &self.weights.layers {
            for t in 0..b {
                let h_t = hidden_base + (t * h) as u64 * f32_bytes;
                let n_t = norm_base + (t * h) as u64 * f32_bytes;
                self.launch_rmsnorm(h_t, &layer.attn_norm, n_t, h)?;
            }
            if h.is_multiple_of(32) {
                self.launch_quantize_q8_1(norm_base, act_q8_ptr, act_ds_ptr, h, b)?;
            }

            match &layer.attn {
                Qwen35LayerAttnBindings::GatedDeltaNet {
                    ssm_idx,
                    attn_qkv,
                    attn_gate,
                    ssm_a,
                    ssm_alpha,
                    ssm_beta,
                    ssm_conv1d,
                    ssm_dt_bias,
                    ssm_norm,
                    ssm_out,
                } => {
                    let s_idx = *ssm_idx;
                    let conv_w_ptr = Self::require_f32_ptr(ssm_conv1d)?;
                    let ssm_a_ptr = Self::require_f32_ptr(ssm_a)?;
                    let dt_bias_ptr = Self::require_f32_ptr(ssm_dt_bias)?;
                    let ssm_norm_ptr = Self::require_f32_ptr(ssm_norm)?;

                    // Batched input projections (1x weight read + __dp4a for all B tokens)
                    self.launch_gemv_batch_q8(norm_base, act_q8_ptr, act_ds_ptr, attn_qkv, qkv_base, h, conv_channels, b)?;
                    self.launch_gemv_batch_q8(norm_base, act_q8_ptr, act_ds_ptr, attn_gate, z_base, h, d_inner, b)?;
                    self.launch_gemv_batch_q8(norm_base, act_q8_ptr, act_ds_ptr, ssm_alpha, alpha_base, h, num_v_heads, b)?;
                    self.launch_gemv_batch_q8(norm_base, act_q8_ptr, act_ds_ptr, ssm_beta, beta_base, h, num_v_heads, b)?;

                    // Sequential recurrent updates across t = 0..B
                    let conv_grid = (conv_channels.div_ceil(256) as u32).max(1);
                    let dn_blocks = (num_v_heads * s_v.div_ceil(4)).max(1) as u32;
                    if is_linear_chain {
                        // Fused linear-chain fast path:
                        // 1) conv1d_step_silu + l2_norm_qk for t = 0..B (tiny conv_hist only)
                        for (t, item) in items.iter().enumerate() {
                            let conv_p = if in_place_ssm {
                                committed_conv_ptrs[s_idx]
                            } else {
                                let base_c = pending_conv_base_ptrs[s_idx];
                                let dst_c = base_c + (item.cur_tree_node * conv_hist_bytes) as u64;
                                let src_c = if let Some(p_idx) = item.parent_node {
                                    base_c + (p_idx * conv_hist_bytes) as u64
                                } else {
                                    committed_conv_ptrs[s_idx]
                                };
                                if conv_hist_bytes > 0 {
                                    unsafe {
                                        cudarc::driver::result::memcpy_dtod_async(
                                            dst_c,
                                            src_c,
                                            conv_hist_bytes,
                                            stream,
                                        )?;
                                    }
                                }
                                dst_c
                            };

                            let qkv_t = qkv_base + (t * conv_channels) as u64 * f32_bytes;
                            let conv_out_t = conv_out_base + (t * conv_channels) as u64 * f32_bytes;

                            unsafe {
                                self.kernels.conv1d_step_silu.clone().launch(
                                    LaunchConfig {
                                        grid_dim: (conv_grid, 1, 1),
                                        block_dim: (256, 1, 1),
                                        shared_mem_bytes: 0,
                                    },
                                    (
                                        qkv_t,
                                        conv_w_ptr,
                                        conv_p,
                                        conv_out_t,
                                        conv_channels as i32,
                                        k_conv as i32,
                                    ),
                                )?;
                                self.kernels.l2_norm_qk.clone().launch(
                                    LaunchConfig {
                                        grid_dim: ((2 * num_k_heads) as u32, 1, 1),
                                        block_dim: (128, 1, 1),
                                        shared_mem_bytes: 0,
                                    },
                                    (
                                        conv_out_t,
                                        num_k_heads as i32,
                                        s_k as i32,
                                        cfg.rms_norm_eps,
                                    ),
                                )?;
                            }
                        }

                        // 2) Single fused linear-chain Gated DeltaNet kernel across all B tokens
                        //    (16 parameters -> launch via raw parameter pointer slice)
                        let mut p_conv_out = conv_out_base;
                        let mut p_alpha = alpha_base;
                        let mut p_beta = beta_base;
                        let mut p_ssm_a = ssm_a_ptr;
                        let mut p_dt_bias = dt_bias_ptr;
                        let mut p_committed_ssm = committed_ssm_ptrs[s_idx];
                        let mut p_node_ssm_base = if in_place_ssm {
                            0u64
                        } else {
                            pending_ssm_base_ptrs[s_idx]
                        };
                        let mut p_out_o = head_o_base;
                        let mut p_nkh = num_k_heads as i32;
                        let mut p_nvh = num_v_heads as i32;
                        let mut p_sk = s_k as i32;
                        let mut p_sv = s_v as i32;
                        let mut p_conv_ch = conv_channels as i32;
                        let mut p_b = b as i32;
                        let mut p_start_node = items[0].cur_tree_node as i32;
                        let mut p_save_snaps = if in_place_ssm { 0i32 } else { 1i32 };
                        let mut params: [*mut c_void; 16] = [
                            (&mut p_conv_out as *mut u64).cast(),
                            (&mut p_alpha as *mut u64).cast(),
                            (&mut p_beta as *mut u64).cast(),
                            (&mut p_ssm_a as *mut u64).cast(),
                            (&mut p_dt_bias as *mut u64).cast(),
                            (&mut p_committed_ssm as *mut u64).cast(),
                            (&mut p_node_ssm_base as *mut u64).cast(),
                            (&mut p_out_o as *mut u64).cast(),
                            (&mut p_nkh as *mut i32).cast(),
                            (&mut p_nvh as *mut i32).cast(),
                            (&mut p_sk as *mut i32).cast(),
                            (&mut p_sv as *mut i32).cast(),
                            (&mut p_conv_ch as *mut i32).cast(),
                            (&mut p_b as *mut i32).cast(),
                            (&mut p_start_node as *mut i32).cast(),
                            (&mut p_save_snaps as *mut i32).cast(),
                        ];
                        unsafe {
                            self.kernels.deltanet_linear_chain.clone().launch(
                                LaunchConfig {
                                    grid_dim: (dn_blocks, 1, 1),
                                    block_dim: (128, 1, 1),
                                    shared_mem_bytes: 0,
                                },
                                &mut params[..],
                            )?;
                        }

                        // 3) gated_rmsnorm for t = 0..B
                        for t in 0..b {
                            let head_o_t = head_o_base + (t * d_inner) as u64 * f32_bytes;
                            let z_t = z_base + (t * d_inner) as u64 * f32_bytes;
                            let gated_out_t = gated_out_base + (t * d_inner) as u64 * f32_bytes;
                            unsafe {
                                self.kernels.gated_rmsnorm.clone().launch(
                                    LaunchConfig {
                                        grid_dim: (num_v_heads as u32, 1, 1),
                                        block_dim: (128, 1, 1),
                                        shared_mem_bytes: 0,
                                    },
                                    (
                                        head_o_t,
                                        ssm_norm_ptr,
                                        z_t,
                                        gated_out_t,
                                        num_v_heads as i32,
                                        s_v as i32,
                                        cfg.rms_norm_eps,
                                    ),
                                )?;
                            }
                        }
                    } else {
                        for (t, item) in items.iter().enumerate() {
                            let (ssm_p, conv_p) = if in_place_ssm {
                                (committed_ssm_ptrs[s_idx], committed_conv_ptrs[s_idx])
                            } else {
                                let base_s = pending_ssm_base_ptrs[s_idx];
                                let base_c = pending_conv_base_ptrs[s_idx];
                                let dst_s = base_s + (item.cur_tree_node * ssm_state_bytes) as u64;
                                let dst_c = base_c + (item.cur_tree_node * conv_hist_bytes) as u64;
                                let (src_s, src_c) = if let Some(p_idx) = item.parent_node {
                                    (
                                        base_s + (p_idx * ssm_state_bytes) as u64,
                                        base_c + (p_idx * conv_hist_bytes) as u64,
                                    )
                                } else {
                                    (committed_ssm_ptrs[s_idx], committed_conv_ptrs[s_idx])
                                };
                                unsafe {
                                    if ssm_state_bytes > 0 {
                                        cudarc::driver::result::memcpy_dtod_async(
                                            dst_s,
                                            src_s,
                                            ssm_state_bytes,
                                            stream,
                                        )?;
                                    }
                                    if conv_hist_bytes > 0 {
                                        cudarc::driver::result::memcpy_dtod_async(
                                            dst_c,
                                            src_c,
                                            conv_hist_bytes,
                                            stream,
                                        )?;
                                    }
                                }
                                (dst_s, dst_c)
                            };

                            let qkv_t = qkv_base + (t * conv_channels) as u64 * f32_bytes;
                            let conv_out_t = conv_out_base + (t * conv_channels) as u64 * f32_bytes;
                            let alpha_t = alpha_base + (t * num_v_heads) as u64 * f32_bytes;
                            let beta_t = beta_base + (t * num_v_heads) as u64 * f32_bytes;
                            let head_o_t = head_o_base + (t * d_inner) as u64 * f32_bytes;
                            let z_t = z_base + (t * d_inner) as u64 * f32_bytes;
                            let gated_out_t = gated_out_base + (t * d_inner) as u64 * f32_bytes;

                            unsafe {
                                self.kernels.conv1d_step_silu.clone().launch(
                                    LaunchConfig {
                                        grid_dim: (conv_grid, 1, 1),
                                        block_dim: (256, 1, 1),
                                        shared_mem_bytes: 0,
                                    },
                                    (
                                        qkv_t,
                                        conv_w_ptr,
                                        conv_p,
                                        conv_out_t,
                                        conv_channels as i32,
                                        k_conv as i32,
                                    ),
                                )?;
                                self.kernels.l2_norm_qk.clone().launch(
                                    LaunchConfig {
                                        grid_dim: ((2 * num_k_heads) as u32, 1, 1),
                                        block_dim: (128, 1, 1),
                                        shared_mem_bytes: 0,
                                    },
                                    (
                                        conv_out_t,
                                        num_k_heads as i32,
                                        s_k as i32,
                                        cfg.rms_norm_eps,
                                    ),
                                )?;
                                self.kernels.deltanet_step.clone().launch(
                                    LaunchConfig {
                                        grid_dim: (dn_blocks, 1, 1),
                                        block_dim: (128, 1, 1),
                                        shared_mem_bytes: 0,
                                    },
                                    (
                                        conv_out_t,
                                        alpha_t,
                                        beta_t,
                                        ssm_a_ptr,
                                        dt_bias_ptr,
                                        ssm_p,
                                        head_o_t,
                                        num_k_heads as i32,
                                        num_v_heads as i32,
                                        s_k as i32,
                                        s_v as i32,
                                    ),
                                )?;
                                self.kernels.gated_rmsnorm.clone().launch(
                                    LaunchConfig {
                                        grid_dim: (num_v_heads as u32, 1, 1),
                                        block_dim: (128, 1, 1),
                                        shared_mem_bytes: 0,
                                    },
                                    (
                                        head_o_t,
                                        ssm_norm_ptr,
                                        z_t,
                                        gated_out_t,
                                        num_v_heads as i32,
                                        s_v as i32,
                                        cfg.rms_norm_eps,
                                    ),
                                )?;
                            }
                        }
                    }

                    // Batched output projection (1x weight read + __dp4a)
                    if Self::supports_dp4a_q8_1(ssm_out.view.dtype, d_inner) {
                        self.launch_quantize_q8_1(gated_out_base, act_q8_ptr, act_ds_ptr, d_inner, b)?;
                    }
                    self.launch_gemv_batch_q8(gated_out_base, act_q8_ptr, act_ds_ptr, ssm_out, proj_base, d_inner, h, b)?;
                }
                Qwen35LayerAttnBindings::FullAttention {
                    full_attn_idx,
                    attn_q,
                    attn_q_norm,
                    attn_k,
                    attn_k_norm,
                    attn_v,
                    attn_output,
                } => {
                    let f_idx = *full_attn_idx;
                    let pk_ptr = prefix_k_ptrs[f_idx];
                    let pv_ptr = prefix_v_ptrs[f_idx];
                    let tk_ptr = tree_k_ptrs[f_idx];
                    let tv_ptr = tree_v_ptrs[f_idx];
                    let q_norm_ptr = Self::require_f32_ptr(attn_q_norm)?;
                    let k_norm_ptr = Self::require_f32_ptr(attn_k_norm)?;

                    // Batched Q, K, V projections (1x weight read + __dp4a)
                    self.launch_gemv_batch_q8(norm_base, act_q8_ptr, act_ds_ptr, attn_q, qg_full_base, h, 2 * q_dim, b)?;
                    self.launch_gemv_batch_q8(norm_base, act_q8_ptr, act_ds_ptr, attn_k, k_base, h, kv_dim, b)?;
                    self.launch_gemv_batch_q8(norm_base, act_q8_ptr, act_ds_ptr, attn_v, v_base, h, kv_dim, b)?;

                    for (t, item) in items.iter().enumerate() {
                        let qg_t = qg_full_base + (t * 2 * q_dim) as u64 * f32_bytes;
                        let k_t = k_base + (t * kv_dim) as u64 * f32_bytes;
                        let v_t = v_base + (t * kv_dim) as u64 * f32_bytes;
                        let attn_out_t = attn_out_base + (t * q_dim) as u64 * f32_bytes;

                        if !item.ancestors.is_empty() {
                            unsafe {
                                cudarc::driver::result::memcpy_htod_async(
                                    ancestors_ptr,
                                    item.ancestors,
                                    stream,
                                )?;
                            }
                        }

                        unsafe {
                            self.kernels.split_q_gate_norm_rope.clone().launch(
                                LaunchConfig {
                                    grid_dim: (cfg.num_q_heads as u32, 1, 1),
                                    block_dim: (256, 1, 1),
                                    shared_mem_bytes: 0,
                                },
                                (
                                    qg_t,
                                    q_norm_ptr,
                                    q_ptr,
                                    gate_attn_ptr,
                                    cfg.num_q_heads as i32,
                                    cfg.head_dim as i32,
                                    cfg.rope_dim as i32,
                                    item.pos,
                                    cfg.rope_theta,
                                    cfg.rms_norm_eps,
                                ),
                            )?;
                            self.kernels.k_norm_rope_store_f16.clone().launch(
                                LaunchConfig {
                                    grid_dim: (cfg.num_kv_heads as u32, 1, 1),
                                    block_dim: (256, 1, 1),
                                    shared_mem_bytes: 0,
                                },
                                (
                                    k_t,
                                    v_t,
                                    k_norm_ptr,
                                    tk_ptr,
                                    tv_ptr,
                                    cfg.num_kv_heads as i32,
                                    cfg.head_dim as i32,
                                    cfg.rope_dim as i32,
                                    item.pos,
                                    cfg.rope_theta,
                                    cfg.rms_norm_eps,
                                    item.cur_tree_node as i32,
                                ),
                            )?;
                        }

                        let mut p_q = q_ptr;
                        let mut p_gate = gate_attn_ptr;
                        let mut p_pk = pk_ptr;
                        let mut p_pv = pv_ptr;
                        let mut p_plen = item.prefix_len as i32;
                        let mut p_tk = tk_ptr;
                        let mut p_tv = tv_ptr;
                        let mut p_anc = ancestors_ptr;
                        let mut p_nanc = item.ancestors.len() as i32;
                        let mut p_cur = item.cur_tree_node as i32;
                        let mut p_out = attn_out_t;
                        let mut p_nqh = cfg.num_q_heads as i32;
                        let mut p_nkvh = cfg.num_kv_heads as i32;
                        let mut p_hdim = cfg.head_dim as i32;
                        let mut params: [*mut c_void; 14] = [
                            (&mut p_q as *mut u64).cast(),
                            (&mut p_gate as *mut u64).cast(),
                            (&mut p_pk as *mut u64).cast(),
                            (&mut p_pv as *mut u64).cast(),
                            (&mut p_plen as *mut i32).cast(),
                            (&mut p_tk as *mut u64).cast(),
                            (&mut p_tv as *mut u64).cast(),
                            (&mut p_anc as *mut u64).cast(),
                            (&mut p_nanc as *mut i32).cast(),
                            (&mut p_cur as *mut i32).cast(),
                            (&mut p_out as *mut u64).cast(),
                            (&mut p_nqh as *mut i32).cast(),
                            (&mut p_nkvh as *mut i32).cast(),
                            (&mut p_hdim as *mut i32).cast(),
                        ];
                        unsafe {
                            self.kernels.gqa_attn_gated_f16kv.clone().launch(
                                LaunchConfig {
                                    grid_dim: (cfg.num_q_heads as u32, 1, 1),
                                    block_dim: (256, 1, 1),
                                    shared_mem_bytes: 0,
                                },
                                &mut params[..],
                            )?;
                        }
                    }

                    // Batched output projection (1x weight read + __dp4a)
                    if Self::supports_dp4a_q8_1(attn_output.view.dtype, q_dim) {
                        self.launch_quantize_q8_1(attn_out_base, act_q8_ptr, act_ds_ptr, q_dim, b)?;
                    }
                    self.launch_gemv_batch_q8(attn_out_base, act_q8_ptr, act_ds_ptr, attn_output, proj_base, q_dim, h, b)?;
                }
            }

            // Attention residual (1 launch for all B tokens)
            self.launch_residual_add(hidden_base, proj_base, b * h)?;

            // Post-attention RMSNorm + Batched SwiGLU FFN + residual
            for t in 0..b {
                let h_t = hidden_base + (t * h) as u64 * f32_bytes;
                let n_t = norm_base + (t * h) as u64 * f32_bytes;
                self.launch_rmsnorm(h_t, &layer.post_attention_norm, n_t, h)?;
            }
            if h.is_multiple_of(32) {
                self.launch_quantize_q8_1(norm_base, act_q8_ptr, act_ds_ptr, h, b)?;
            }
            self.launch_gemv_batch_q8(norm_base, act_q8_ptr, act_ds_ptr, &layer.ffn_gate, ffn_gate_base, h, inter, b)?;
            self.launch_gemv_batch_q8(norm_base, act_q8_ptr, act_ds_ptr, &layer.ffn_up, ffn_up_base, h, inter, b)?;
            self.launch_swiglu(ffn_gate_base, ffn_up_base, b * inter)?;
            if Self::supports_dp4a_q8_1(layer.ffn_down.view.dtype, inter) {
                self.launch_quantize_q8_1(ffn_gate_base, act_q8_ptr, act_ds_ptr, inter, b)?;
            }
            self.launch_gemv_batch_q8(ffn_gate_base, act_q8_ptr, act_ds_ptr, &layer.ffn_down, ffn_out_base, inter, h, b)?;
            self.launch_residual_add(hidden_base, ffn_out_base, b * h)?;
        }

        // 3. Final RMSNorm + LM Head
        match logits_mode {
            BatchLogitsMode::None => {}
            BatchLogitsMode::LastOnly => {
                let last_h = hidden_base + ((b - 1) * h) as u64 * f32_bytes;
                self.launch_rmsnorm(last_h, &self.weights.output_norm, norm_base, h)?;
                if Self::supports_dp4a_q8_1(self.weights.lm_head.view.dtype, h) {
                    self.launch_quantize_q8_1(norm_base, act_q8_ptr, act_ds_ptr, h, 1)?;
                }
                self.launch_gemv_batch_q8(
                    norm_base,
                    act_q8_ptr,
                    act_ds_ptr,
                    &self.weights.lm_head,
                    logits_base,
                    h,
                    self.weights.vocab_size,
                    1,
                )?;
            }
            BatchLogitsMode::All => {
                for t in 0..b {
                    let h_t = hidden_base + (t * h) as u64 * f32_bytes;
                    let n_t = norm_base + (t * h) as u64 * f32_bytes;
                    self.launch_rmsnorm(h_t, &self.weights.output_norm, n_t, h)?;
                }
                if Self::supports_dp4a_q8_1(self.weights.lm_head.view.dtype, h) {
                    self.launch_quantize_q8_1(norm_base, act_q8_ptr, act_ds_ptr, h, b)?;
                }
                self.launch_gemv_batch_q8(
                    norm_base,
                    act_q8_ptr,
                    act_ds_ptr,
                    &self.weights.lm_head,
                    logits_base,
                    h,
                    self.weights.vocab_size,
                    b,
                )?;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BatchLogitsMode {
    None,
    LastOnly,
    All,
}

struct BatchTokenItem<'a> {
    token_id: u32,
    pos: u32,
    prefix_len: usize,
    cur_tree_node: usize,
    ancestors: &'a [i32],
    parent_node: Option<usize>,
}

fn map_kernel_err(tag: &'static str, err: KernelError) -> DreadnoughtError {
    DreadnoughtError::WeightFormat {
        format: tag,
        reason: err.to_string(),
    }
}

impl TargetTreeRunner for CudaQwen35Runner {
    fn verify_packed_trees(&self, packed: &PackedTreeBatch) -> CoreResult<Vec<Vec<f32>>> {
        let mut st = self.state.lock();
        let CudaQwen35MutableState {
            scratch,
            seqs,
            pending_trees,
            free_seq_pool,
            ..
        } = &mut *st;

        let n_full = self.cfg.num_full_attn_layers();
        let n_ssm = self.cfg.num_ssm_layers();

        let mut all_logits = Vec::with_capacity(packed.packed_tokens.len());
        let mut prefix_k_ptrs = Vec::with_capacity(n_full);
        let mut prefix_v_ptrs = Vec::with_capacity(n_full);
        let mut tree_k_ptrs = Vec::with_capacity(n_full);
        let mut tree_v_ptrs = Vec::with_capacity(n_full);
        let mut node_ssm_ptrs = Vec::with_capacity(n_ssm);
        let mut node_conv_ptrs = Vec::with_capacity(n_ssm);

        for slice in &packed.slices {
            let seq_id = slice.seq_id;
            let start = slice.token_offset as usize;
            let tree_len = slice.num_nodes as usize;

            let seq_state = match seqs.entry(seq_id) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let s = if let Some(mut pooled) = free_seq_pool.pop() {
                        pooled
                            .reset_for_reuse(&self.device)
                            .map_err(|err| map_kernel_err("CudaQwen35Verify", err))?;
                        pooled
                    } else {
                        CudaQwen35SeqState::new(&self.device, &self.cfg, self.max_seq_len)
                            .map_err(|err| map_kernel_err("CudaQwen35Verify", err))?
                    };
                    e.insert(s)
                }
            };

            let pending = match pending_trees.entry(seq_id) {
                std::collections::hash_map::Entry::Occupied(e) => {
                    let p = e.into_mut();
                    p.ensure_capacity(&self.device, &self.cfg, tree_len)
                        .map_err(|err| map_kernel_err("CudaQwen35Verify", err))?;
                    p
                }
                std::collections::hash_map::Entry::Vacant(e) => e.insert(
                    CudaPendingSeqTree::new(&self.device, &self.cfg, tree_len)
                        .map_err(|err| map_kernel_err("CudaQwen35Verify", err))?,
                ),
            };

            prefix_k_ptrs.clear();
            prefix_v_ptrs.clear();
            tree_k_ptrs.clear();
            tree_v_ptrs.clear();
            for l in 0..n_full {
                prefix_k_ptrs.push(*seq_state.kv_k[l].device_ptr());
                prefix_v_ptrs.push(*seq_state.kv_v[l].device_ptr());
                tree_k_ptrs.push(*pending.node_k[l].device_ptr_mut());
                tree_v_ptrs.push(*pending.node_v[l].device_ptr_mut());
            }

            let prefix_len = seq_state.verified_len;

            if tree_len == 1 {
                // Fast-path for single-token verification (`tree_len == 1`): mutate
                // `seq_state.ssm_state` and `seq_state.conv_hist` directly in-place,
                // avoiding ~300 MiB of redundant D2D copies per token.
                let tok = packed.packed_tokens[start];
                let pos = packed.packed_positions[start];
                node_ssm_ptrs.clear();
                node_conv_ptrs.clear();
                for s in 0..n_ssm {
                    node_ssm_ptrs.push(*seq_state.ssm_state[s].device_ptr_mut());
                    node_conv_ptrs.push(*seq_state.conv_hist[s].device_ptr_mut());
                }
                pending.in_place_ssm_committed = true;

                self.forward_single_token_gpu(
                    scratch,
                    tok,
                    pos,
                    prefix_len,
                    &prefix_k_ptrs,
                    &prefix_v_ptrs,
                    &tree_k_ptrs,
                    &tree_v_ptrs,
                    0,
                    0,
                    &node_ssm_ptrs,
                    &node_conv_ptrs,
                    true,
                )
                .map_err(|err| map_kernel_err("CudaQwen35Verify", err))?;

                let logits = self
                    .device
                    .dtoh_sync_copy(&scratch.d_logits.slice(0..self.weights.vocab_size))
                    .map_err(|err| map_kernel_err("CudaQwen35Verify", err.into()))?;
                all_logits.push(logits);
            } else {
                // Batched speculative tree verification: verify up to `MAX_VERIFY_BATCH = 8`
                // tree nodes in a single pass over the 27B quantized weights!
                pending.in_place_ssm_committed = false;
                let mut committed_ssm_ptrs = Vec::with_capacity(n_ssm);
                let mut committed_conv_ptrs = Vec::with_capacity(n_ssm);
                let mut pending_ssm_base_ptrs = Vec::with_capacity(n_ssm);
                let mut pending_conv_base_ptrs = Vec::with_capacity(n_ssm);
                for s in 0..n_ssm {
                    committed_ssm_ptrs.push(*seq_state.ssm_state[s].device_ptr());
                    committed_conv_ptrs.push(*seq_state.conv_hist[s].device_ptr());
                    pending_ssm_base_ptrs.push(*pending.node_ssm_state[s].device_ptr_mut());
                    pending_conv_base_ptrs.push(*pending.node_conv_hist[s].device_ptr_mut());
                }

                let mut chunk_start = 0usize;
                while chunk_start < tree_len {
                    let chunk_len = (tree_len - chunk_start).min(MAX_VERIFY_BATCH);
                    let mut anc_vecs: Vec<Vec<i32>> = Vec::with_capacity(chunk_len);
                    for i in 0..chunk_len {
                        let local_idx = chunk_start + i;
                        let mask = packed.causal_ancestor_mask[start + local_idx];
                        let mut anc = Vec::new();
                        for a in 0..local_idx {
                            if a < 64 && ((mask >> a) & 1) != 0 {
                                anc.push(a as i32);
                            }
                        }
                        anc_vecs.push(anc);
                    }
                    let items: Vec<BatchTokenItem<'_>> = (0..chunk_len)
                        .map(|i| {
                            let local_idx = chunk_start + i;
                            let global_idx = start + local_idx;
                            let parent_node = anc_vecs[i].last().map(|&a| a as usize);
                            BatchTokenItem {
                                token_id: packed.packed_tokens[global_idx],
                                pos: packed.packed_positions[global_idx],
                                prefix_len,
                                cur_tree_node: local_idx,
                                ancestors: &anc_vecs[i],
                                parent_node,
                            }
                        })
                        .collect();

                    self.forward_token_batch_gpu(
                        scratch,
                        &items,
                        &prefix_k_ptrs,
                        &prefix_v_ptrs,
                        &tree_k_ptrs,
                        &tree_v_ptrs,
                        &committed_ssm_ptrs,
                        &committed_conv_ptrs,
                        &pending_ssm_base_ptrs,
                        &pending_conv_base_ptrs,
                        false,
                        BatchLogitsMode::All,
                    )
                    .map_err(|err| map_kernel_err("CudaQwen35Verify", err))?;

                    let vocab = self.weights.vocab_size;
                    let flat_logits = self
                        .device
                        .dtoh_sync_copy(&scratch.d_logits.slice(0..chunk_len * vocab))
                        .map_err(|err| map_kernel_err("CudaQwen35Verify", err.into()))?;
                    for i in 0..chunk_len {
                        all_logits.push(flat_logits[i * vocab..(i + 1) * vocab].to_vec());
                    }

                    chunk_start += chunk_len;
                }
            }

            pending.valid_nodes = tree_len;
        }

        Ok(all_logits)
    }

    fn verify_packed_trees_greedy(&self, packed: &PackedTreeBatch) -> CoreResult<Vec<u32>> {
        let mut st = self.state.lock();
        let CudaQwen35MutableState {
            scratch,
            seqs,
            pending_trees,
            free_seq_pool,
            ..
        } = &mut *st;

        let n_full = self.cfg.num_full_attn_layers();
        let n_ssm = self.cfg.num_ssm_layers();

        let mut all_tokens = Vec::with_capacity(packed.packed_tokens.len());
        let mut prefix_k_ptrs = Vec::with_capacity(n_full);
        let mut prefix_v_ptrs = Vec::with_capacity(n_full);
        let mut tree_k_ptrs = Vec::with_capacity(n_full);
        let mut tree_v_ptrs = Vec::with_capacity(n_full);
        let mut node_ssm_ptrs = Vec::with_capacity(n_ssm);
        let mut node_conv_ptrs = Vec::with_capacity(n_ssm);

        for slice in &packed.slices {
            let seq_id = slice.seq_id;
            let start = slice.token_offset as usize;
            let tree_len = slice.num_nodes as usize;

            let seq_state = match seqs.entry(seq_id) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let s = if let Some(mut pooled) = free_seq_pool.pop() {
                        pooled
                            .reset_for_reuse(&self.device)
                            .map_err(|err| map_kernel_err("CudaQwen35VerifyGreedy", err))?;
                        pooled
                    } else {
                        CudaQwen35SeqState::new(&self.device, &self.cfg, self.max_seq_len)
                            .map_err(|err| map_kernel_err("CudaQwen35VerifyGreedy", err))?
                    };
                    e.insert(s)
                }
            };

            let pending = match pending_trees.entry(seq_id) {
                std::collections::hash_map::Entry::Occupied(e) => {
                    let p = e.into_mut();
                    p.ensure_capacity(&self.device, &self.cfg, tree_len)
                        .map_err(|err| map_kernel_err("CudaQwen35VerifyGreedy", err))?;
                    p
                }
                std::collections::hash_map::Entry::Vacant(e) => e.insert(
                    CudaPendingSeqTree::new(&self.device, &self.cfg, tree_len)
                        .map_err(|err| map_kernel_err("CudaQwen35VerifyGreedy", err))?,
                ),
            };

            prefix_k_ptrs.clear();
            prefix_v_ptrs.clear();
            tree_k_ptrs.clear();
            tree_v_ptrs.clear();
            for l in 0..n_full {
                prefix_k_ptrs.push(*seq_state.kv_k[l].device_ptr());
                prefix_v_ptrs.push(*seq_state.kv_v[l].device_ptr());
                tree_k_ptrs.push(*pending.node_k[l].device_ptr_mut());
                tree_v_ptrs.push(*pending.node_v[l].device_ptr_mut());
            }

            let prefix_len = seq_state.verified_len;

            if tree_len == 1 {
                let tok = packed.packed_tokens[start];
                let pos = packed.packed_positions[start];
                node_ssm_ptrs.clear();
                node_conv_ptrs.clear();
                for s in 0..n_ssm {
                    node_ssm_ptrs.push(*seq_state.ssm_state[s].device_ptr_mut());
                    node_conv_ptrs.push(*seq_state.conv_hist[s].device_ptr_mut());
                }
                pending.in_place_ssm_committed = true;

                self.forward_single_token_gpu(
                    scratch,
                    tok,
                    pos,
                    prefix_len,
                    &prefix_k_ptrs,
                    &prefix_v_ptrs,
                    &tree_k_ptrs,
                    &tree_v_ptrs,
                    0,
                    0,
                    &node_ssm_ptrs,
                    &node_conv_ptrs,
                    true,
                )
                .map_err(|err| map_kernel_err("CudaQwen35VerifyGreedy", err))?;

                let logits_ptr = *scratch.d_logits.device_ptr();
                let argmax_ptr = *scratch.d_argmax_out.device_ptr_mut();
                self.launch_argmax_batch(logits_ptr, argmax_ptr, 1)
                    .map_err(|err| map_kernel_err("CudaQwen35VerifyGreedy", err))?;
                let tok_out = self
                    .device
                    .dtoh_sync_copy(&scratch.d_argmax_out.slice(0..1))
                    .map_err(|err| map_kernel_err("CudaQwen35VerifyGreedy", err.into()))?;
                all_tokens.push(tok_out[0]);
            } else {
                pending.in_place_ssm_committed = false;
                let mut committed_ssm_ptrs = Vec::with_capacity(n_ssm);
                let mut committed_conv_ptrs = Vec::with_capacity(n_ssm);
                let mut pending_ssm_base_ptrs = Vec::with_capacity(n_ssm);
                let mut pending_conv_base_ptrs = Vec::with_capacity(n_ssm);
                for s in 0..n_ssm {
                    committed_ssm_ptrs.push(*seq_state.ssm_state[s].device_ptr());
                    committed_conv_ptrs.push(*seq_state.conv_hist[s].device_ptr());
                    pending_ssm_base_ptrs.push(*pending.node_ssm_state[s].device_ptr_mut());
                    pending_conv_base_ptrs.push(*pending.node_conv_hist[s].device_ptr_mut());
                }

                let mut chunk_start = 0usize;
                while chunk_start < tree_len {
                    let chunk_len = (tree_len - chunk_start).min(MAX_VERIFY_BATCH);
                    let mut anc_vecs: Vec<Vec<i32>> = Vec::with_capacity(chunk_len);
                    for i in 0..chunk_len {
                        let local_idx = chunk_start + i;
                        let mask = packed.causal_ancestor_mask[start + local_idx];
                        let mut anc = Vec::new();
                        for a in 0..local_idx {
                            if a < 64 && ((mask >> a) & 1) != 0 {
                                anc.push(a as i32);
                            }
                        }
                        anc_vecs.push(anc);
                    }
                    let items: Vec<BatchTokenItem<'_>> = (0..chunk_len)
                        .map(|i| {
                            let local_idx = chunk_start + i;
                            let global_idx = start + local_idx;
                            let parent_node = anc_vecs[i].last().map(|&a| a as usize);
                            BatchTokenItem {
                                token_id: packed.packed_tokens[global_idx],
                                pos: packed.packed_positions[global_idx],
                                prefix_len,
                                cur_tree_node: local_idx,
                                ancestors: &anc_vecs[i],
                                parent_node,
                            }
                        })
                        .collect();

                    self.forward_token_batch_gpu(
                        scratch,
                        &items,
                        &prefix_k_ptrs,
                        &prefix_v_ptrs,
                        &tree_k_ptrs,
                        &tree_v_ptrs,
                        &committed_ssm_ptrs,
                        &committed_conv_ptrs,
                        &pending_ssm_base_ptrs,
                        &pending_conv_base_ptrs,
                        false,
                        BatchLogitsMode::All,
                    )
                    .map_err(|err| map_kernel_err("CudaQwen35VerifyGreedy", err))?;

                    let logits_ptr = *scratch.d_logits.device_ptr();
                    let argmax_ptr = *scratch.d_argmax_out.device_ptr_mut();
                    self.launch_argmax_batch(logits_ptr, argmax_ptr, chunk_len)
                        .map_err(|err| map_kernel_err("CudaQwen35VerifyGreedy", err))?;
                    let chunk_toks = self
                        .device
                        .dtoh_sync_copy(&scratch.d_argmax_out.slice(0..chunk_len))
                        .map_err(|err| map_kernel_err("CudaQwen35VerifyGreedy", err.into()))?;
                    all_tokens.extend_from_slice(&chunk_toks);

                    chunk_start += chunk_len;
                }
            }

            pending.valid_nodes = tree_len;
        }

        Ok(all_tokens)
    }

    fn commit_accepted_kv_path(
        &self,
        seq_id: u64,
        verified_kv_len: u32,
        accepted_tree_nodes: &[u16],
    ) -> CoreResult<()> {
        let mut st = self.state.lock();
        let CudaQwen35MutableState {
            seqs,
            pending_trees,
            ..
        } = &mut *st;

        let Some(pending) = pending_trees.get_mut(&seq_id) else {
            return Ok(());
        };
        if pending.valid_nodes == 0 {
            return Ok(());
        }

        let seq_state = match seqs.entry(seq_id) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => e.insert(
                CudaQwen35SeqState::new(&self.device, &self.cfg, self.max_seq_len)
                    .map_err(|err| map_kernel_err("CudaQwen35Commit", err))?,
            ),
        };

        let base_len = verified_kv_len as usize;
        let new_len = base_len + accepted_tree_nodes.len();
        if new_len > seq_state.max_seq_len {
            return Err(DreadnoughtError::WeightFormat {
                format: "CudaQwen35Commit",
                reason: format!(
                    "committed KV length {new_len} exceeds max_seq_len {}",
                    seq_state.max_seq_len
                ),
            });
        }

        let n_full = self.cfg.num_full_attn_layers();
        let n_ssm = self.cfg.num_ssm_layers();
        let kv_slot_bytes = self.cfg.num_kv_heads * self.cfg.head_dim * std::mem::size_of::<u16>();
        let ssm_state_bytes = self.cfg.ssm_time_step_rank
            * self.cfg.ssm_head_v_dim()
            * self.cfg.ssm_state_size
            * std::mem::size_of::<f32>();
        let conv_hist_bytes = self.cfg.ssm_conv_channels()
            * (self.cfg.ssm_conv_kernel - 1)
            * std::mem::size_of::<f32>();
        let stream = *self.device.cu_stream();

        // Commit accepted FP16 K/V slots via D2D copy
        for (step, &node_u16) in accepted_tree_nodes.iter().enumerate() {
            let node = node_u16 as usize;
            if node >= pending.valid_nodes {
                continue;
            }
            let dst_slot = base_len + step;
            for l in 0..n_full {
                let src_k = *pending.node_k[l].device_ptr() + (node * kv_slot_bytes) as u64;
                let dst_k = *seq_state.kv_k[l].device_ptr_mut() + (dst_slot * kv_slot_bytes) as u64;
                let src_v = *pending.node_v[l].device_ptr() + (node * kv_slot_bytes) as u64;
                let dst_v = *seq_state.kv_v[l].device_ptr_mut() + (dst_slot * kv_slot_bytes) as u64;
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(dst_k, src_k, kv_slot_bytes, stream)
                        .map_err(|err| map_kernel_err("CudaQwen35Commit", err.into()))?;
                    cudarc::driver::result::memcpy_dtod_async(dst_v, src_v, kv_slot_bytes, stream)
                        .map_err(|err| map_kernel_err("CudaQwen35Commit", err.into()))?;
                }
            }
        }

        // Commit the final accepted node's Gated DeltaNet recurrent + conv1d states via D2D copy
        // (skipped when `tree_len == 1` already updated `seq_state` in-place).
        if !pending.in_place_ssm_committed {
            if let Some(&last_node_u16) = accepted_tree_nodes.last() {
                let last_node = last_node_u16 as usize;
                if last_node < pending.valid_nodes {
                    for s in 0..n_ssm {
                        let src_ssm = *pending.node_ssm_state[s].device_ptr()
                            + (last_node * ssm_state_bytes) as u64;
                        let dst_ssm = *seq_state.ssm_state[s].device_ptr_mut();
                        let src_conv = *pending.node_conv_hist[s].device_ptr()
                            + (last_node * conv_hist_bytes) as u64;
                        let dst_conv = *seq_state.conv_hist[s].device_ptr_mut();
                        unsafe {
                            if ssm_state_bytes > 0 {
                                cudarc::driver::result::memcpy_dtod_async(
                                    dst_ssm,
                                    src_ssm,
                                    ssm_state_bytes,
                                    stream,
                                )
                                .map_err(|err| map_kernel_err("CudaQwen35Commit", err.into()))?;
                            }
                            if conv_hist_bytes > 0 {
                                cudarc::driver::result::memcpy_dtod_async(
                                    dst_conv,
                                    src_conv,
                                    conv_hist_bytes,
                                    stream,
                                )
                                .map_err(|err| map_kernel_err("CudaQwen35Commit", err.into()))?;
                            }
                        }
                    }
                }
            }
        }

        seq_state.verified_len = new_len;
        pending.valid_nodes = 0;
        pending.in_place_ssm_committed = false;

        Ok(())
    }

    fn prefill_tokens(
        &self,
        seq_id: u64,
        start_pos: u32,
        tokens: &[u32],
        return_last_logits: bool,
    ) -> CoreResult<Option<Vec<f32>>> {
        if tokens.is_empty() {
            return Ok(None);
        }
        let mut st = self.state.lock();
        let CudaQwen35MutableState {
            scratch,
            seqs,
            free_seq_pool,
            ..
        } = &mut *st;

        let seq_state = match seqs.entry(seq_id) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let s = if let Some(mut pooled) = free_seq_pool.pop() {
                    pooled
                        .reset_for_reuse(&self.device)
                        .map_err(|err| map_kernel_err("CudaQwen35Prefill", err))?;
                    pooled
                } else {
                    CudaQwen35SeqState::new(&self.device, &self.cfg, self.max_seq_len)
                        .map_err(|err| map_kernel_err("CudaQwen35Prefill", err))?
                };
                e.insert(s)
            }
        };

        let end_len = (start_pos as usize) + tokens.len();
        if end_len > seq_state.max_seq_len {
            return Err(DreadnoughtError::WeightFormat {
                format: "CudaQwen35Prefill",
                reason: format!(
                    "prefill length {end_len} exceeds max_seq_len {}",
                    seq_state.max_seq_len
                ),
            });
        }

        let n_full = self.cfg.num_full_attn_layers();
        let n_ssm = self.cfg.num_ssm_layers();
        let mut kv_k_ptrs = Vec::with_capacity(n_full);
        let mut kv_v_ptrs = Vec::with_capacity(n_full);
        for l in 0..n_full {
            kv_k_ptrs.push(*seq_state.kv_k[l].device_ptr_mut());
            kv_v_ptrs.push(*seq_state.kv_v[l].device_ptr_mut());
        }
        let mut ssm_ptrs = Vec::with_capacity(n_ssm);
        let mut conv_ptrs = Vec::with_capacity(n_ssm);
        for s in 0..n_ssm {
            ssm_ptrs.push(*seq_state.ssm_state[s].device_ptr_mut());
            conv_ptrs.push(*seq_state.conv_hist[s].device_ptr_mut());
        }

        // Batched in-place prefill in chunks of up to `MAX_VERIFY_BATCH = 8`:
        // 1x weight read per 8 prompt tokens, zero D2D SSM copies, zero intermediate LM-head runs.
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(MAX_VERIFY_BATCH);
            let is_last_chunk = offset + chunk_len == tokens.len();
            let items: Vec<BatchTokenItem<'_>> = (0..chunk_len)
                .map(|i| {
                    let pos = start_pos + (offset + i) as u32;
                    BatchTokenItem {
                        token_id: tokens[offset + i],
                        pos,
                        prefix_len: pos as usize,
                        cur_tree_node: pos as usize,
                        ancestors: &[],
                        parent_node: None,
                    }
                })
                .collect();
            let logits_mode = if is_last_chunk && return_last_logits {
                BatchLogitsMode::LastOnly
            } else {
                BatchLogitsMode::None
            };
            self.forward_token_batch_gpu(
                scratch,
                &items,
                &kv_k_ptrs,
                &kv_v_ptrs,
                &kv_k_ptrs,
                &kv_v_ptrs,
                &ssm_ptrs,
                &conv_ptrs,
                &[],
                &[],
                true,
                logits_mode,
            )
            .map_err(|err| map_kernel_err("CudaQwen35Prefill", err))?;
            offset += chunk_len;
        }

        seq_state.verified_len = end_len;

        if return_last_logits {
            let logits = self
                .device
                .dtoh_sync_copy(&scratch.d_logits.slice(0..self.weights.vocab_size))
                .map_err(|err| map_kernel_err("CudaQwen35Prefill", err.into()))?;
            Ok(Some(logits))
        } else {
            Ok(None)
        }
    }

    fn prefill_tokens_greedy(
        &self,
        seq_id: u64,
        start_pos: u32,
        tokens: &[u32],
    ) -> CoreResult<u32> {
        if tokens.is_empty() {
            return Ok(0);
        }
        let mut st = self.state.lock();
        let CudaQwen35MutableState {
            scratch,
            seqs,
            free_seq_pool,
            ..
        } = &mut *st;

        let seq_state = match seqs.entry(seq_id) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let s = if let Some(mut pooled) = free_seq_pool.pop() {
                    pooled
                        .reset_for_reuse(&self.device)
                        .map_err(|err| map_kernel_err("CudaQwen35PrefillGreedy", err))?;
                    pooled
                } else {
                    CudaQwen35SeqState::new(&self.device, &self.cfg, self.max_seq_len)
                        .map_err(|err| map_kernel_err("CudaQwen35PrefillGreedy", err))?
                };
                e.insert(s)
            }
        };

        let end_len = (start_pos as usize) + tokens.len();
        if end_len > seq_state.max_seq_len {
            return Err(DreadnoughtError::WeightFormat {
                format: "CudaQwen35PrefillGreedy",
                reason: format!(
                    "prefill length {end_len} exceeds max_seq_len {}",
                    seq_state.max_seq_len
                ),
            });
        }

        let n_full = self.cfg.num_full_attn_layers();
        let n_ssm = self.cfg.num_ssm_layers();
        let mut kv_k_ptrs = Vec::with_capacity(n_full);
        let mut kv_v_ptrs = Vec::with_capacity(n_full);
        for l in 0..n_full {
            kv_k_ptrs.push(*seq_state.kv_k[l].device_ptr_mut());
            kv_v_ptrs.push(*seq_state.kv_v[l].device_ptr_mut());
        }
        let mut ssm_ptrs = Vec::with_capacity(n_ssm);
        let mut conv_ptrs = Vec::with_capacity(n_ssm);
        for s in 0..n_ssm {
            ssm_ptrs.push(*seq_state.ssm_state[s].device_ptr_mut());
            conv_ptrs.push(*seq_state.conv_hist[s].device_ptr_mut());
        }

        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(MAX_VERIFY_BATCH);
            let is_last_chunk = offset + chunk_len == tokens.len();
            let items: Vec<BatchTokenItem<'_>> = (0..chunk_len)
                .map(|i| {
                    let pos = start_pos + (offset + i) as u32;
                    BatchTokenItem {
                        token_id: tokens[offset + i],
                        pos,
                        prefix_len: pos as usize,
                        cur_tree_node: pos as usize,
                        ancestors: &[],
                        parent_node: None,
                    }
                })
                .collect();
            let logits_mode = if is_last_chunk {
                BatchLogitsMode::LastOnly
            } else {
                BatchLogitsMode::None
            };
            self.forward_token_batch_gpu(
                scratch,
                &items,
                &kv_k_ptrs,
                &kv_v_ptrs,
                &kv_k_ptrs,
                &kv_v_ptrs,
                &ssm_ptrs,
                &conv_ptrs,
                &[],
                &[],
                true,
                logits_mode,
            )
            .map_err(|err| map_kernel_err("CudaQwen35PrefillGreedy", err))?;
            offset += chunk_len;
        }

        seq_state.verified_len = end_len;

        let logits_ptr = *scratch.d_logits.device_ptr();
        let argmax_ptr = *scratch.d_argmax_out.device_ptr_mut();
        self.launch_argmax_batch(logits_ptr, argmax_ptr, 1)
            .map_err(|err| map_kernel_err("CudaQwen35PrefillGreedy", err))?;
        let tok_out = self
            .device
            .dtoh_sync_copy(&scratch.d_argmax_out.slice(0..1))
            .map_err(|err| map_kernel_err("CudaQwen35PrefillGreedy", err.into()))?;
        Ok(tok_out[0])
    }

    fn retain_active_sequences(&self, active_seq_ids: &[u64]) {
        let mut st = self.state.lock();
        let CudaQwen35MutableState {
            seqs,
            pending_trees,
            free_seq_pool,
            ..
        } = &mut *st;

        let finished: Vec<u64> = seqs
            .keys()
            .copied()
            .filter(|id| !active_seq_ids.contains(id))
            .collect();
        for id in finished {
            pending_trees.remove(&id);
            if let Some(seq_state) = seqs.remove(&id) {
                // Keep at most 1 pre-allocated sequence state in the reuse pool to eliminate
                // allocation jitter while bounding VRAM strictly to active concurrency + 1.
                if free_seq_pool.is_empty() {
                    free_seq_pool.push(seq_state);
                }
            }
        }
    }
}

impl DraftModelRunner for CudaQwen35Runner {
    fn forward_draft_frontier(
        &self,
        seq_id: u64,
        frontier: &[(u16, u32, u32)],
    ) -> CoreResult<Vec<Vec<f32>>> {
        let mut st = self.state.lock();
        let CudaQwen35MutableState {
            scratch,
            seqs,
            draft_scratch,
            ..
        } = &mut *st;

        if draft_scratch.is_none() {
            *draft_scratch = Some(
                DraftScratchState::new(&self.device, &self.cfg)
                    .map_err(|err| map_kernel_err("CudaQwen35Draft", err))?,
            );
        }
        let dscratch = draft_scratch.as_mut().expect("draft_scratch initialized");

        let seq_state = match seqs.entry(seq_id) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => e.insert(
                CudaQwen35SeqState::new(&self.device, &self.cfg, self.max_seq_len)
                    .map_err(|err| map_kernel_err("CudaQwen35Draft", err))?,
            ),
        };

        let n_full = self.cfg.num_full_attn_layers();
        let n_ssm = self.cfg.num_ssm_layers();
        let ssm_state_bytes = self.cfg.ssm_time_step_rank
            * self.cfg.ssm_head_v_dim()
            * self.cfg.ssm_state_size
            * std::mem::size_of::<f32>();
        let conv_hist_bytes = self.cfg.ssm_conv_channels()
            * (self.cfg.ssm_conv_kernel - 1)
            * std::mem::size_of::<f32>();
        let stream = *self.device.cu_stream();

        let mut prefix_k_ptrs = Vec::with_capacity(n_full);
        let mut prefix_v_ptrs = Vec::with_capacity(n_full);
        let mut cur_k_ptrs = Vec::with_capacity(n_full);
        let mut cur_v_ptrs = Vec::with_capacity(n_full);
        for l in 0..n_full {
            prefix_k_ptrs.push(*seq_state.kv_k[l].device_ptr());
            prefix_v_ptrs.push(*seq_state.kv_v[l].device_ptr());
            cur_k_ptrs.push(*dscratch.cur_k[l].device_ptr_mut());
            cur_v_ptrs.push(*dscratch.cur_v[l].device_ptr_mut());
        }

        let mut work_ssm_ptrs = Vec::with_capacity(n_ssm);
        let mut work_conv_ptrs = Vec::with_capacity(n_ssm);
        for s in 0..n_ssm {
            work_ssm_ptrs.push(*dscratch.work_ssm_state[s].device_ptr_mut());
            work_conv_ptrs.push(*dscratch.work_conv_hist[s].device_ptr_mut());
        }

        let prefix_len = seq_state.verified_len;
        let mut results = Vec::with_capacity(frontier.len());
        let mut host_ancestors = Vec::<i32>::with_capacity(MAX_DRAFT_ROLLOUT_DEPTH);

        if frontier.len() == 1 {
            let (_node_id, tok, pos) = frontier[0];
            let depth = (pos as usize)
                .saturating_sub(prefix_len)
                .min(MAX_DRAFT_ROLLOUT_DEPTH - 1);
            let continuing_chain = depth > 0
                && dscratch.last_seq_id == seq_id
                && dscratch.last_prefix_len == prefix_len
                && dscratch.last_depth + 1 == depth;

            if !continuing_chain {
                // Start of a new linear rollout from committed `seq_state`
                for s in 0..n_ssm {
                    unsafe {
                        if ssm_state_bytes > 0 {
                            cudarc::driver::result::memcpy_dtod_async(
                                work_ssm_ptrs[s],
                                *seq_state.ssm_state[s].device_ptr(),
                                ssm_state_bytes,
                                stream,
                            )
                            .map_err(|err| map_kernel_err("CudaQwen35Draft", err.into()))?;
                        }
                        if conv_hist_bytes > 0 {
                            cudarc::driver::result::memcpy_dtod_async(
                                work_conv_ptrs[s],
                                *seq_state.conv_hist[s].device_ptr(),
                                conv_hist_bytes,
                                stream,
                            )
                            .map_err(|err| map_kernel_err("CudaQwen35Draft", err.into()))?;
                        }
                    }
                }
            }

            let cur_slot = if continuing_chain { depth } else { 0 };
            host_ancestors.clear();
            for a in 0..cur_slot {
                host_ancestors.push(a as i32);
            }
            if !host_ancestors.is_empty() {
                unsafe {
                    cudarc::driver::result::memcpy_htod_async(
                        *scratch.d_ancestors.device_ptr_mut(),
                        &host_ancestors,
                        stream,
                    )
                    .map_err(|err| map_kernel_err("CudaQwen35Draft", err.into()))?;
                }
            }

            self.forward_single_token_gpu(
                scratch,
                tok,
                pos,
                prefix_len,
                &prefix_k_ptrs,
                &prefix_v_ptrs,
                &cur_k_ptrs,
                &cur_v_ptrs,
                host_ancestors.len(),
                cur_slot,
                &work_ssm_ptrs,
                &work_conv_ptrs,
                true,
            )
            .map_err(|err| map_kernel_err("CudaQwen35Draft", err))?;

            dscratch.last_seq_id = seq_id;
            dscratch.last_prefix_len = prefix_len;
            dscratch.last_depth = cur_slot;

            let logits = self
                .device
                .dtoh_sync_copy(&scratch.d_logits.slice(0..self.weights.vocab_size))
                .map_err(|err| map_kernel_err("CudaQwen35Draft", err.into()))?;
            results.push(logits);
            return Ok(results);
        }

        dscratch.last_seq_id = u64::MAX;
        for &(_node_id, tok, pos) in frontier {
            // Snapshot committed SSM state into scratch so frontier evaluation is non-mutating
            for s in 0..n_ssm {
                unsafe {
                    if ssm_state_bytes > 0 {
                        cudarc::driver::result::memcpy_dtod_async(
                            work_ssm_ptrs[s],
                            *seq_state.ssm_state[s].device_ptr(),
                            ssm_state_bytes,
                            stream,
                        )
                        .map_err(|err| map_kernel_err("CudaQwen35Draft", err.into()))?;
                    }
                    if conv_hist_bytes > 0 {
                        cudarc::driver::result::memcpy_dtod_async(
                            work_conv_ptrs[s],
                            *seq_state.conv_hist[s].device_ptr(),
                            conv_hist_bytes,
                            stream,
                        )
                        .map_err(|err| map_kernel_err("CudaQwen35Draft", err.into()))?;
                    }
                }
            }

            self.forward_single_token_gpu(
                scratch,
                tok,
                pos,
                prefix_len,
                &prefix_k_ptrs,
                &prefix_v_ptrs,
                &cur_k_ptrs,
                &cur_v_ptrs,
                0,
                0,
                &work_ssm_ptrs,
                &work_conv_ptrs,
                true,
            )
            .map_err(|err| map_kernel_err("CudaQwen35Draft", err))?;

            let logits = self
                .device
                .dtoh_sync_copy(&scratch.d_logits.slice(0..self.weights.vocab_size))
                .map_err(|err| map_kernel_err("CudaQwen35Draft", err.into()))?;
            results.push(logits);
        }

        Ok(results)
    }

    fn forward_draft_greedy_token(
        &self,
        seq_id: u64,
        _node_idx: u16,
        token_id: u32,
        pos: u32,
    ) -> CoreResult<u32> {
        let mut st = self.state.lock();
        let CudaQwen35MutableState {
            scratch,
            seqs,
            draft_scratch,
            ..
        } = &mut *st;

        if draft_scratch.is_none() {
            *draft_scratch = Some(
                DraftScratchState::new(&self.device, &self.cfg)
                    .map_err(|err| map_kernel_err("CudaQwen35DraftGreedy", err))?,
            );
        }
        let dscratch = draft_scratch.as_mut().expect("draft_scratch initialized");

        let seq_state = match seqs.entry(seq_id) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => e.insert(
                CudaQwen35SeqState::new(&self.device, &self.cfg, self.max_seq_len)
                    .map_err(|err| map_kernel_err("CudaQwen35DraftGreedy", err))?,
            ),
        };

        let n_full = self.cfg.num_full_attn_layers();
        let n_ssm = self.cfg.num_ssm_layers();
        let ssm_state_bytes = self.cfg.ssm_time_step_rank
            * self.cfg.ssm_head_v_dim()
            * self.cfg.ssm_state_size
            * std::mem::size_of::<f32>();
        let conv_hist_bytes = self.cfg.ssm_conv_channels()
            * (self.cfg.ssm_conv_kernel - 1)
            * std::mem::size_of::<f32>();
        let stream = *self.device.cu_stream();

        let mut prefix_k_ptrs = Vec::with_capacity(n_full);
        let mut prefix_v_ptrs = Vec::with_capacity(n_full);
        let mut cur_k_ptrs = Vec::with_capacity(n_full);
        let mut cur_v_ptrs = Vec::with_capacity(n_full);
        for l in 0..n_full {
            prefix_k_ptrs.push(*seq_state.kv_k[l].device_ptr());
            prefix_v_ptrs.push(*seq_state.kv_v[l].device_ptr());
            cur_k_ptrs.push(*dscratch.cur_k[l].device_ptr_mut());
            cur_v_ptrs.push(*dscratch.cur_v[l].device_ptr_mut());
        }

        let mut work_ssm_ptrs = Vec::with_capacity(n_ssm);
        let mut work_conv_ptrs = Vec::with_capacity(n_ssm);
        for s in 0..n_ssm {
            work_ssm_ptrs.push(*dscratch.work_ssm_state[s].device_ptr_mut());
            work_conv_ptrs.push(*dscratch.work_conv_hist[s].device_ptr_mut());
        }

        let prefix_len = seq_state.verified_len;
        let depth = (pos as usize)
            .saturating_sub(prefix_len)
            .min(MAX_DRAFT_ROLLOUT_DEPTH - 1);
        let continuing_chain = depth > 0
            && dscratch.last_seq_id == seq_id
            && dscratch.last_prefix_len == prefix_len
            && dscratch.last_depth + 1 == depth;

        if !continuing_chain {
            for s in 0..n_ssm {
                unsafe {
                    if ssm_state_bytes > 0 {
                        cudarc::driver::result::memcpy_dtod_async(
                            work_ssm_ptrs[s],
                            *seq_state.ssm_state[s].device_ptr(),
                            ssm_state_bytes,
                            stream,
                        )
                        .map_err(|err| map_kernel_err("CudaQwen35DraftGreedy", err.into()))?;
                    }
                    if conv_hist_bytes > 0 {
                        cudarc::driver::result::memcpy_dtod_async(
                            work_conv_ptrs[s],
                            *seq_state.conv_hist[s].device_ptr(),
                            conv_hist_bytes,
                            stream,
                        )
                        .map_err(|err| map_kernel_err("CudaQwen35DraftGreedy", err.into()))?;
                    }
                }
            }
        }

        let cur_slot = if continuing_chain { depth } else { 0 };
        let mut host_ancestors = Vec::<i32>::with_capacity(cur_slot);
        for a in 0..cur_slot {
            host_ancestors.push(a as i32);
        }
        if !host_ancestors.is_empty() {
            unsafe {
                cudarc::driver::result::memcpy_htod_async(
                    *scratch.d_ancestors.device_ptr_mut(),
                    &host_ancestors,
                    stream,
                )
                .map_err(|err| map_kernel_err("CudaQwen35DraftGreedy", err.into()))?;
            }
        }

        self.forward_single_token_gpu(
            scratch,
            token_id,
            pos,
            prefix_len,
            &prefix_k_ptrs,
            &prefix_v_ptrs,
            &cur_k_ptrs,
            &cur_v_ptrs,
            host_ancestors.len(),
            cur_slot,
            &work_ssm_ptrs,
            &work_conv_ptrs,
            true,
        )
        .map_err(|err| map_kernel_err("CudaQwen35DraftGreedy", err))?;

        dscratch.last_seq_id = seq_id;
        dscratch.last_prefix_len = prefix_len;
        dscratch.last_depth = cur_slot;

        let logits_ptr = *scratch.d_logits.device_ptr();
        let argmax_ptr = *scratch.d_argmax_out.device_ptr_mut();
        self.launch_argmax_batch(logits_ptr, argmax_ptr, 1)
            .map_err(|err| map_kernel_err("CudaQwen35DraftGreedy", err))?;
        let tok_out = self
            .device
            .dtoh_sync_copy(&scratch.d_argmax_out.slice(0..1))
            .map_err(|err| map_kernel_err("CudaQwen35DraftGreedy", err.into()))?;
        Ok(tok_out[0])
    }

    fn prefill_draft_tokens(
        &self,
        seq_id: u64,
        start_pos: u32,
        tokens: &[u32],
    ) -> CoreResult<()> {
        let _ = <Self as TargetTreeRunner>::prefill_tokens(self, seq_id, start_pos, tokens, false)?;
        Ok(())
    }

    fn commit_draft_tokens(
        &self,
        seq_id: u64,
        prefix_kv_len: u32,
        accepted_tokens: &[u32],
    ) -> CoreResult<()> {
        let _ = <Self as TargetTreeRunner>::prefill_tokens(
            self,
            seq_id,
            prefix_kv_len,
            accepted_tokens,
            false,
        )?;
        Ok(())
    }

    fn retain_active_draft_sequences(&self, active_seq_ids: &[u64]) {
        <Self as TargetTreeRunner>::retain_active_sequences(self, active_seq_ids);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen35_runner::Qwen35HybridModelRunner;
    use crate::weights::WeightArena;
    use dreadnought_core::MappedWeights;
    use dreadnought_speculate::DraftTree;

    #[test]
    fn test_cuda_qwen35_nvrtc_compile_and_cpu_parity_hybrid_tree_speculation() {
        let device = CudaDevice::new(0).expect("CUDA device 0");

        let cfg = Qwen35ArchConfig {
            hidden_size: 256,
            intermediate_size: 256,
            block_count: 2,
            nextn_predict_layers: 0,
            full_attention_interval: 2, // blk.0 = GatedDeltaNet, blk.1 = FullAttention
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            rope_dim: 32,
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-6,
            ssm_conv_kernel: 4,
            ssm_state_size: 32,
            ssm_group_count: 2,
            ssm_time_step_rank: 4,
            ssm_inner_size: 128,
        };
        cfg.validate().expect("valid test config");

        let make_f32_mat = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
            let mut vals = Vec::with_capacity(rows * cols);
            for i in 0..(rows * cols) {
                let v = ((((i * 31 + seed * 17) % 29) as f32) - 14.0) * 0.02;
                vals.push(v);
            }
            bytemuck::cast_slice(&vals).to_vec()
        };
        let make_f32_vec = |len: usize, val: f32| -> Vec<u8> {
            bytemuck::cast_slice(&vec![val; len]).to_vec()
        };

        let vocab = 16usize;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let conv_ch = cfg.ssm_conv_channels();
        let d_inner = cfg.ssm_inner_size;
        let n_vh = cfg.ssm_time_step_rank;
        let s_v = cfg.ssm_head_v_dim();
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;

        // Build synthetic 2-layer hybrid GGUF v3
        let tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)> = vec![
            ("token_embd.weight".into(), vec![vocab, h], 0, make_f32_mat(vocab, h, 1)),
            ("output_norm.weight".into(), vec![h], 0, make_f32_vec(h, 1.0)),
            ("output.weight".into(), vec![vocab, h], 0, make_f32_mat(vocab, h, 2)),
            // blk.0: Gated DeltaNet
            ("blk.0.attn_norm.weight".into(), vec![h], 0, make_f32_vec(h, 1.0)),
            ("blk.0.attn_qkv.weight".into(), vec![conv_ch, h], 0, make_f32_mat(conv_ch, h, 3)),
            ("blk.0.attn_gate.weight".into(), vec![d_inner, h], 0, make_f32_mat(d_inner, h, 4)),
            ("blk.0.ssm_a".into(), vec![n_vh], 0, make_f32_vec(n_vh, -0.5)),
            ("blk.0.ssm_alpha.weight".into(), vec![n_vh, h], 0, make_f32_mat(n_vh, h, 5)),
            ("blk.0.ssm_beta.weight".into(), vec![n_vh, h], 0, make_f32_mat(n_vh, h, 6)),
            ("blk.0.ssm_conv1d.weight".into(), vec![conv_ch, cfg.ssm_conv_kernel], 0, make_f32_mat(conv_ch, cfg.ssm_conv_kernel, 7)),
            ("blk.0.ssm_dt.bias".into(), vec![n_vh], 0, make_f32_vec(n_vh, 0.1)),
            ("blk.0.ssm_norm.weight".into(), vec![s_v], 0, make_f32_vec(s_v, 1.0)),
            ("blk.0.ssm_out.weight".into(), vec![h, d_inner], 0, make_f32_mat(h, d_inner, 8)),
            ("blk.0.post_attention_norm.weight".into(), vec![h], 0, make_f32_vec(h, 1.0)),
            ("blk.0.ffn_gate.weight".into(), vec![inter, h], 0, make_f32_mat(inter, h, 9)),
            ("blk.0.ffn_up.weight".into(), vec![inter, h], 0, make_f32_mat(inter, h, 10)),
            ("blk.0.ffn_down.weight".into(), vec![h, inter], 0, make_f32_mat(h, inter, 11)),
            // blk.1: Gated Full Attention
            ("blk.1.attn_norm.weight".into(), vec![h], 0, make_f32_vec(h, 1.0)),
            ("blk.1.attn_q.weight".into(), vec![2 * q_dim, h], 0, make_f32_mat(2 * q_dim, h, 12)),
            ("blk.1.attn_q_norm.weight".into(), vec![cfg.head_dim], 0, make_f32_vec(cfg.head_dim, 1.0)),
            ("blk.1.attn_k.weight".into(), vec![kv_dim, h], 0, make_f32_mat(kv_dim, h, 13)),
            ("blk.1.attn_k_norm.weight".into(), vec![cfg.head_dim], 0, make_f32_vec(cfg.head_dim, 1.0)),
            ("blk.1.attn_v.weight".into(), vec![kv_dim, h], 0, make_f32_mat(kv_dim, h, 14)),
            ("blk.1.attn_output.weight".into(), vec![h, q_dim], 0, make_f32_mat(h, q_dim, 15)),
            ("blk.1.post_attention_norm.weight".into(), vec![h], 0, make_f32_vec(h, 1.0)),
            ("blk.1.ffn_gate.weight".into(), vec![inter, h], 0, make_f32_mat(inter, h, 16)),
            ("blk.1.ffn_up.weight".into(), vec![inter, h], 0, make_f32_mat(inter, h, 17)),
            ("blk.1.ffn_down.weight".into(), vec![h, inter], 0, make_f32_mat(h, inter, 18)),
        ];

        let tmp = std::env::temp_dir().join(format!(
            "dn_cuda_qwen35_parity_{}.gguf",
            std::process::id()
        ));
        let mut gguf = Vec::new();
        gguf.extend_from_slice(b"GGUF");
        gguf.extend_from_slice(&3u32.to_le_bytes());
        gguf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        gguf.extend_from_slice(&0u64.to_le_bytes());
        let mut blob = Vec::new();
        for (name, shape, gtype, raw) in &tensors {
            while blob.len() % 32 != 0 {
                blob.push(0);
            }
            let off = blob.len() as u64;
            blob.extend_from_slice(raw);
            gguf.extend_from_slice(&(name.len() as u64).to_le_bytes());
            gguf.extend_from_slice(name.as_bytes());
            gguf.extend_from_slice(&(shape.len() as u32).to_le_bytes());
            for &d in shape.iter().rev() {
                gguf.extend_from_slice(&(d as u64).to_le_bytes());
            }
            gguf.extend_from_slice(&gtype.to_le_bytes());
            gguf.extend_from_slice(&off.to_le_bytes());
        }
        while gguf.len() % 32 != 0 {
            gguf.push(0);
        }
        gguf.extend_from_slice(&blob);
        std::fs::write(&tmp, &gguf).expect("write gguf");

        let mapped = MappedWeights::open(&tmp).expect("open gguf");
        let cpu_arena = Arc::new(WeightArena::upload_from_mmap(&mapped).expect("host arena"));
        let gpu_arena =
            Arc::new(WeightArena::upload_from_mmap_cuda(&mapped, &device).expect("cuda arena"));

        let cpu_weights = Qwen35ModelWeights::from_arena(cpu_arena, &cfg).expect("cpu weights");
        let gpu_weights = Qwen35ModelWeights::from_arena(gpu_arena, &cfg).expect("gpu weights");

        let cpu_runner = Qwen35HybridModelRunner::new(cfg.clone(), cpu_weights).expect("cpu runner");
        let gpu_runner =
            CudaQwen35Runner::new(device, cfg, gpu_weights, 64).expect("cuda qwen35 runner");

        // Build branching draft tree: root(0:tok=1) -> c1(1:tok=4) -> c3(3:tok=9), root -> c2(2:tok=7)
        let mut tree = DraftTree::new_root(1);
        let c1 = tree.push_child(0, 4, 0.7).unwrap();
        let _c2 = tree.push_child(0, 7, 0.2).unwrap();
        let _c3 = tree.push_child(c1, 9, 0.8).unwrap();
        let mut packed = PackedTreeBatch::with_capacity(1);
        packed.append_tree(77, 0, &tree);

        let cpu_logits = cpu_runner.verify_packed_trees(&packed).expect("cpu verify");
        let gpu_logits = gpu_runner.verify_packed_trees(&packed).expect("gpu verify");
        assert_eq!(cpu_logits.len(), gpu_logits.len());
        for (node_idx, (cl, gl)) in cpu_logits.iter().zip(gpu_logits.iter()).enumerate() {
            for (v_idx, (&c, &g)) in cl.iter().zip(gl.iter()).enumerate() {
                assert!(
                    (c - g).abs() < 2e-3,
                    "Tree step 1 parity mismatch at node {node_idx} vocab {v_idx}: cpu={c} gpu={g}"
                );
            }
        }

        // Commit accepted path [0, 1, 3] (discarding sibling node 2!)
        cpu_runner.commit_accepted_kv_path(77, 0, &[0, 1, 3]).unwrap();
        gpu_runner.commit_accepted_kv_path(77, 0, &[0, 1, 3]).unwrap();

        // Verify next step after commit to confirm both FP16 KV and SSM states match!
        let mut tree2 = DraftTree::new_root(12);
        let _ = tree2.push_child(0, 5, 0.6).unwrap();
        let mut packed2 = PackedTreeBatch::with_capacity(1);
        packed2.append_tree(77, 3, &tree2);

        let cpu_logits2 = cpu_runner.verify_packed_trees(&packed2).expect("cpu verify 2");
        let gpu_logits2 = gpu_runner.verify_packed_trees(&packed2).expect("gpu verify 2");
        for (node_idx, (cl, gl)) in cpu_logits2.iter().zip(gpu_logits2.iter()).enumerate() {
            for (v_idx, (&c, &g)) in cl.iter().zip(gl.iter()).enumerate() {
                assert!(
                    (c - g).abs() < 2e-3,
                    "Post-commit parity mismatch at node {node_idx} vocab {v_idx}: cpu={c} gpu={g}"
                );
            }
        }

        // Verify DraftModelRunner::forward_draft_frontier parity
        let frontier = [(0u16, 3u32, 3u32), (1u16, 8u32, 3u32)];
        let cpu_draft = cpu_runner.forward_draft_frontier(77, &frontier).unwrap();
        let gpu_draft = gpu_runner.forward_draft_frontier(77, &frontier).unwrap();
        for (i, (cl, gl)) in cpu_draft.iter().zip(gpu_draft.iter()).enumerate() {
            for (v_idx, (&c, &g)) in cl.iter().zip(gl.iter()).enumerate() {
                assert!(
                    (c - g).abs() < 2e-3,
                    "Draft frontier parity mismatch at idx {i} vocab {v_idx}: cpu={c} gpu={g}"
                );
            }
        }

        gpu_runner.release_sequence(77);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_cuda_qwen35_greedy_argmax_and_deltanet_linear_chain_parity() {
        let device = CudaDevice::new(0).expect("CUDA device 0");

        // Test both s_k == 128 (register-resident float4 fast path in dn_q35_deltanet_linear_chain_f32)
        // and s_k == 32 (general fallback path).
        for &ssm_state_size in &[128usize, 32usize] {
            let cfg = Qwen35ArchConfig {
                hidden_size: 256,
                intermediate_size: 256,
                block_count: 2,
                nextn_predict_layers: 0,
                full_attention_interval: 2, // blk.0 = GatedDeltaNet, blk.1 = FullAttention
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 64,
                rope_dim: 32,
                rope_theta: 10_000_000.0,
                rms_norm_eps: 1e-6,
                ssm_conv_kernel: 4,
                ssm_state_size,
                ssm_group_count: 2,
                ssm_time_step_rank: 4,
                ssm_inner_size: 4 * ssm_state_size,
            };
            cfg.validate().expect("valid test config");

            let make_f32_mat = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
                let mut vals = Vec::with_capacity(rows * cols);
                for i in 0..(rows * cols) {
                    let v = ((((i * 37 + seed * 19 + ssm_state_size) % 31) as f32) - 15.0) * 0.018;
                    vals.push(v);
                }
                bytemuck::cast_slice(&vals).to_vec()
            };
            let make_f32_vec = |len: usize, val: f32| -> Vec<u8> {
                bytemuck::cast_slice(&vec![val; len]).to_vec()
            };

            let vocab = 320usize; // > 256 so argmax exercises multi-stride warp + block reduction
            let h = cfg.hidden_size;
            let inter = cfg.intermediate_size;
            let conv_ch = cfg.ssm_conv_channels();
            let d_inner = cfg.ssm_inner_size;
            let n_vh = cfg.ssm_time_step_rank;
            let s_v = cfg.ssm_head_v_dim();
            let q_dim = cfg.num_q_heads * cfg.head_dim;
            let kv_dim = cfg.num_kv_heads * cfg.head_dim;

            let tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)> = vec![
                ("token_embd.weight".into(), vec![vocab, h], 0, make_f32_mat(vocab, h, 1)),
                ("output_norm.weight".into(), vec![h], 0, make_f32_vec(h, 1.0)),
                ("output.weight".into(), vec![vocab, h], 0, make_f32_mat(vocab, h, 2)),
                // blk.0: Gated DeltaNet
                ("blk.0.attn_norm.weight".into(), vec![h], 0, make_f32_vec(h, 1.0)),
                ("blk.0.attn_qkv.weight".into(), vec![conv_ch, h], 0, make_f32_mat(conv_ch, h, 3)),
                ("blk.0.attn_gate.weight".into(), vec![d_inner, h], 0, make_f32_mat(d_inner, h, 4)),
                ("blk.0.ssm_a".into(), vec![n_vh], 0, make_f32_vec(n_vh, -0.5)),
                ("blk.0.ssm_alpha.weight".into(), vec![n_vh, h], 0, make_f32_mat(n_vh, h, 5)),
                ("blk.0.ssm_beta.weight".into(), vec![n_vh, h], 0, make_f32_mat(n_vh, h, 6)),
                ("blk.0.ssm_conv1d.weight".into(), vec![conv_ch, cfg.ssm_conv_kernel], 0, make_f32_mat(conv_ch, cfg.ssm_conv_kernel, 7)),
                ("blk.0.ssm_dt.bias".into(), vec![n_vh], 0, make_f32_vec(n_vh, 0.1)),
                ("blk.0.ssm_norm.weight".into(), vec![s_v], 0, make_f32_vec(s_v, 1.0)),
                ("blk.0.ssm_out.weight".into(), vec![h, d_inner], 0, make_f32_mat(h, d_inner, 8)),
                ("blk.0.post_attention_norm.weight".into(), vec![h], 0, make_f32_vec(h, 1.0)),
                ("blk.0.ffn_gate.weight".into(), vec![inter, h], 0, make_f32_mat(inter, h, 9)),
                ("blk.0.ffn_up.weight".into(), vec![inter, h], 0, make_f32_mat(inter, h, 10)),
                ("blk.0.ffn_down.weight".into(), vec![h, inter], 0, make_f32_mat(h, inter, 11)),
                // blk.1: Gated Full Attention
                ("blk.1.attn_norm.weight".into(), vec![h], 0, make_f32_vec(h, 1.0)),
                ("blk.1.attn_q.weight".into(), vec![2 * q_dim, h], 0, make_f32_mat(2 * q_dim, h, 12)),
                ("blk.1.attn_q_norm.weight".into(), vec![cfg.head_dim], 0, make_f32_vec(cfg.head_dim, 1.0)),
                ("blk.1.attn_k.weight".into(), vec![kv_dim, h], 0, make_f32_mat(kv_dim, h, 13)),
                ("blk.1.attn_k_norm.weight".into(), vec![cfg.head_dim], 0, make_f32_vec(cfg.head_dim, 1.0)),
                ("blk.1.attn_v.weight".into(), vec![kv_dim, h], 0, make_f32_mat(kv_dim, h, 14)),
                ("blk.1.attn_output.weight".into(), vec![h, q_dim], 0, make_f32_mat(h, q_dim, 15)),
                ("blk.1.post_attention_norm.weight".into(), vec![h], 0, make_f32_vec(h, 1.0)),
                ("blk.1.ffn_gate.weight".into(), vec![inter, h], 0, make_f32_mat(inter, h, 16)),
                ("blk.1.ffn_up.weight".into(), vec![inter, h], 0, make_f32_mat(inter, h, 17)),
                ("blk.1.ffn_down.weight".into(), vec![h, inter], 0, make_f32_mat(h, inter, 18)),
            ];

            let tmp = std::env::temp_dir().join(format!(
                "dn_cuda_qwen35_greedy_sk{}_{}.gguf",
                ssm_state_size,
                std::process::id()
            ));
            let mut gguf = Vec::new();
            gguf.extend_from_slice(b"GGUF");
            gguf.extend_from_slice(&3u32.to_le_bytes());
            gguf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
            gguf.extend_from_slice(&0u64.to_le_bytes());
            let mut blob = Vec::new();
            for (name, shape, gtype, raw) in &tensors {
                while blob.len() % 32 != 0 {
                    blob.push(0);
                }
                let off = blob.len() as u64;
                blob.extend_from_slice(raw);
                gguf.extend_from_slice(&(name.len() as u64).to_le_bytes());
                gguf.extend_from_slice(name.as_bytes());
                gguf.extend_from_slice(&(shape.len() as u32).to_le_bytes());
                for &d in shape.iter().rev() {
                    gguf.extend_from_slice(&(d as u64).to_le_bytes());
                }
                gguf.extend_from_slice(&gtype.to_le_bytes());
                gguf.extend_from_slice(&off.to_le_bytes());
            }
            while gguf.len() % 32 != 0 {
                gguf.push(0);
            }
            gguf.extend_from_slice(&blob);
            std::fs::write(&tmp, &gguf).expect("write gguf");

            let mapped = MappedWeights::open(&tmp).expect("open gguf");
            let cpu_arena = Arc::new(WeightArena::upload_from_mmap(&mapped).expect("host arena"));
            let gpu_arena =
                Arc::new(WeightArena::upload_from_mmap_cuda(&mapped, &device).expect("cuda arena"));

            let cpu_weights =
                Qwen35ModelWeights::from_arena(cpu_arena, &cfg).expect("cpu weights");
            let gpu_weights =
                Qwen35ModelWeights::from_arena(gpu_arena, &cfg).expect("gpu weights");

            let cpu_runner =
                Qwen35HybridModelRunner::new(cfg.clone(), cpu_weights).expect("cpu runner");
            let gpu_runner =
                CudaQwen35Runner::new(device.clone(), cfg, gpu_weights, 64).expect("gpu runner");

            // 1. Batched prefill_tokens_greedy (exercises dn_q35_deltanet_linear_chain_f32 in-place
            //    + dn_q35_argmax_batch_f32)
            let prompt = [3u32, 17, 42, 105, 211, 299];
            let cpu_prefill_tok = cpu_runner
                .prefill_tokens_greedy(88, 0, &prompt)
                .expect("cpu prefill greedy");
            let gpu_prefill_tok = gpu_runner
                .prefill_tokens_greedy(88, 0, &prompt)
                .expect("gpu prefill greedy");
            assert_eq!(
                cpu_prefill_tok, gpu_prefill_tok,
                "prefill_tokens_greedy mismatch for s_k={ssm_state_size}"
            );

            // 2. Linear-chain speculative tree verification via verify_packed_trees_greedy
            //    (exercises dn_q35_deltanet_linear_chain_f32 with save_snapshots=1 + batched argmax)
            let mut chain = DraftTree::new_root(gpu_prefill_tok);
            let c1 = chain.push_child(0, 12, 1.0).unwrap();
            let c2 = chain.push_child(c1, 77, 1.0).unwrap();
            let c3 = chain.push_child(c2, 150, 1.0).unwrap();
            let _c4 = chain.push_child(c3, 280, 1.0).unwrap();
            let mut packed = PackedTreeBatch::with_capacity(1);
            packed.append_tree(88, prompt.len() as u32, &chain);

            let cpu_chain_toks = cpu_runner
                .verify_packed_trees_greedy(&packed)
                .expect("cpu verify greedy");
            let gpu_chain_toks = gpu_runner
                .verify_packed_trees_greedy(&packed)
                .expect("gpu verify greedy");
            assert_eq!(
                cpu_chain_toks, gpu_chain_toks,
                "verify_packed_trees_greedy linear chain mismatch for s_k={ssm_state_size}"
            );

            // Commit partial linear path [0, 1, 2] to verify snapshot fidelity!
            cpu_runner
                .commit_accepted_kv_path(88, prompt.len() as u32, &[0, 1, 2])
                .unwrap();
            gpu_runner
                .commit_accepted_kv_path(88, prompt.len() as u32, &[0, 1, 2])
                .unwrap();

            // 3. Verify single-node verify_packed_trees_greedy + logit parity after snapshot commit
            let single_tree = DraftTree::new_root(99);
            let mut packed_single = PackedTreeBatch::with_capacity(1);
            packed_single.append_tree(88, (prompt.len() + 3) as u32, &single_tree);
            let cpu_single_tok = cpu_runner
                .verify_packed_trees_greedy(&packed_single)
                .expect("cpu single greedy");
            let gpu_single_tok = gpu_runner
                .verify_packed_trees_greedy(&packed_single)
                .expect("gpu single greedy");
            assert_eq!(
                cpu_single_tok, gpu_single_tok,
                "post-snapshot-commit verify_packed_trees_greedy mismatch for s_k={ssm_state_size}"
            );
            cpu_runner
                .commit_accepted_kv_path(88, (prompt.len() + 3) as u32, &[0])
                .unwrap();
            gpu_runner
                .commit_accepted_kv_path(88, (prompt.len() + 3) as u32, &[0])
                .unwrap();

            // 4. Verify DraftModelRunner::forward_draft_greedy_token parity
            let draft_pos = (prompt.len() + 4) as u32;
            let cpu_d0 = cpu_runner
                .forward_draft_greedy_token(88, 0, 55, draft_pos)
                .expect("cpu draft greedy 0");
            let gpu_d0 = gpu_runner
                .forward_draft_greedy_token(88, 0, 55, draft_pos)
                .expect("gpu draft greedy 0");
            assert_eq!(
                cpu_d0, gpu_d0,
                "forward_draft_greedy_token step 0 mismatch for s_k={ssm_state_size}"
            );

            gpu_runner.release_sequence(88);
            let _ = std::fs::remove_file(&tmp);
        }
    }
}
