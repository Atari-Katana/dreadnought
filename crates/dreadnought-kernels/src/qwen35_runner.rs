//! Native Qwen3.5 / Qwen3.8 Hybrid Architecture Runner (`qwen35`).
//!
//! Implements both:
//! - **Gated DeltaNet** linear-attention SSM layers (causal conv1d, SiLU, L2-normalized Q/K,
//!   exponential decay gate `-exp(A_log) * softplus(alpha + dt_bias)`, sigmoid beta update,
//!   delta-rule recurrent matrix state, gated RMSNorm with SiLU(z), `ssm_out` projection).
//! - **Gated Full-Attention** layers (joint Q+gate projection, per-head Q/K RMSNorm,
//!   partial NeoX/IMRoPE over `rope_dim` dimensions, GQA scaled dot-product attention,
//!   sigmoid output gating, `attn_output` projection).
//! - **Branch-exact hybrid speculative state** (per-node recurrent + conv1d state inheritance
//!   during tree verification, committing only the accepted continuation and discarding
//!   rejected branches without state corruption).

use crate::error::{KernelError, KernelResult};
use crate::ggml_quants::dequantize_row_to_f32;
use crate::model_runner::gather_token_embeddings_f32;
use crate::quant_matmul::quantized_linear_f32;
use crate::weights::{DeviceTensorBinding, WeightArena};
use ahash::AHashMap;
use dreadnought_core::{DreadnoughtError, MappedWeights, MetadataValue, Result as CoreResult};
use dreadnought_speculate::{DraftModelRunner, PackedTreeBatch, TargetTreeRunner};
use half::f16;
use parking_lot::Mutex;
use std::sync::Arc;

/// Complete Qwen3.5 / Qwen3.8 hybrid architecture hyperparameters parsed from `qwen35.*` GGUF metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen35ArchConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub block_count: usize,
    pub nextn_predict_layers: usize,
    pub full_attention_interval: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub ssm_conv_kernel: usize,
    pub ssm_state_size: usize,
    pub ssm_group_count: usize,
    pub ssm_time_step_rank: usize,
    pub ssm_inner_size: usize,
}

impl Qwen35ArchConfig {
    /// Active transformer layers excluding trailing MTP (`nextn_predict_layers`).
    #[inline]
    pub fn num_active_layers(&self) -> usize {
        self.block_count.saturating_sub(self.nextn_predict_layers)
    }

    /// Returns `true` if layer `il` is a Gated DeltaNet recurrent layer, `false` if full attention.
    #[inline]
    pub fn is_recurrent_layer(&self, il: usize) -> bool {
        if self.full_attention_interval == 0 {
            return false;
        }
        !(il + 1).is_multiple_of(self.full_attention_interval)
    }

    #[inline]
    pub fn num_full_attn_layers(&self) -> usize {
        (0..self.num_active_layers())
            .filter(|&il| !self.is_recurrent_layer(il))
            .count()
    }

    #[inline]
    pub fn num_ssm_layers(&self) -> usize {
        (0..self.num_active_layers())
            .filter(|&il| self.is_recurrent_layer(il))
            .count()
    }

    #[inline]
    pub fn ssm_head_v_dim(&self) -> usize {
        self.ssm_inner_size / self.ssm_time_step_rank.max(1)
    }

    #[inline]
    pub fn ssm_conv_channels(&self) -> usize {
        self.ssm_inner_size + 2 * self.ssm_group_count * self.ssm_state_size
    }

    pub fn validate(&self) -> KernelResult<()> {
        if self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_active_layers() == 0
            || self.num_q_heads == 0
            || self.num_kv_heads == 0
            || !self.num_q_heads.is_multiple_of(self.num_kv_heads)
            || self.head_dim == 0
            || self.rope_dim > self.head_dim
            || !self.rope_dim.is_multiple_of(2)
        {
            return Err(KernelError::InvalidDimension(
                "Invalid Qwen3.5 full-attention dimensions",
            ));
        }
        if self.num_ssm_layers() > 0
            && (self.ssm_conv_kernel < 2
                || self.ssm_state_size == 0
                || self.ssm_group_count == 0
                || self.ssm_time_step_rank == 0
                || !self.ssm_inner_size.is_multiple_of(self.ssm_time_step_rank)
                || !self.ssm_time_step_rank.is_multiple_of(self.ssm_group_count)
                || self.ssm_head_v_dim() != self.ssm_state_size)
            {
                return Err(KernelError::InvalidDimension(
                    "Invalid Qwen3.5 Gated DeltaNet SSM dimensions",
                ));
            }
        Ok(())
    }

    /// Parses `Qwen35ArchConfig` from a `qwen35` GGUF archive.
    pub fn from_gguf_metadata(mapped: &MappedWeights) -> KernelResult<Self> {
        let meta = mapped.metadata();
        let arch = match meta.get("general.architecture") {
            Some(MetadataValue::String(s)) => s.as_str(),
            _ => "",
        };
        if !arch.eq_ignore_ascii_case("qwen35") && !arch.eq_ignore_ascii_case("qwen3_5") {
            return Err(KernelError::Core(DreadnoughtError::WeightFormat {
                format: "GGUF",
                reason: format!("expected general.architecture=qwen35, got '{arch}'"),
            }));
        }

        let req_usize = |key: &str| -> KernelResult<usize> {
            match meta.get(key) {
                Some(MetadataValue::UInt32(v)) => Ok(*v as usize),
                Some(MetadataValue::UInt64(v)) => Ok(*v as usize),
                Some(MetadataValue::Int32(v)) if *v >= 0 => Ok(*v as usize),
                _ => Err(KernelError::Core(DreadnoughtError::WeightFormat {
                    format: "GGUF",
                    reason: format!("missing required qwen35 metadata key '{key}'"),
                })),
            }
        };
        let opt_usize = |key: &str, default: usize| -> usize {
            match meta.get(key) {
                Some(MetadataValue::UInt32(v)) => *v as usize,
                Some(MetadataValue::UInt64(v)) => *v as usize,
                Some(MetadataValue::Int32(v)) if *v >= 0 => *v as usize,
                _ => default,
            }
        };
        let opt_f32 = |key: &str, default: f32| -> f32 {
            match meta.get(key) {
                Some(MetadataValue::Float32(v)) => *v,
                Some(MetadataValue::Float64(v)) => *v as f32,
                _ => default,
            }
        };

        let hidden_size = req_usize("qwen35.embedding_length")?;
        let intermediate_size = req_usize("qwen35.feed_forward_length")?;
        let block_count = req_usize("qwen35.block_count")?;
        let nextn_predict_layers = opt_usize("qwen35.nextn_predict_layers", 0);
        let full_attention_interval = opt_usize("qwen35.full_attention_interval", 4);
        let num_q_heads = req_usize("qwen35.attention.head_count")?;
        let num_kv_heads = opt_usize("qwen35.attention.head_count_kv", num_q_heads);
        let head_dim = opt_usize("qwen35.attention.key_length", hidden_size / num_q_heads);
        let rope_dim = opt_usize("qwen35.rope.dimension_count", head_dim);
        let rope_theta = opt_f32("qwen35.rope.freq_base", 10_000_000.0);
        let rms_norm_eps = opt_f32("qwen35.attention.layer_norm_rms_epsilon", 1e-6);

        let ssm_conv_kernel = opt_usize("qwen35.ssm.conv_kernel", 4);
        let ssm_state_size = opt_usize("qwen35.ssm.state_size", 128);
        let ssm_group_count = opt_usize("qwen35.ssm.group_count", 16);
        let ssm_time_step_rank = opt_usize("qwen35.ssm.time_step_rank", 16);
        let ssm_inner_size = opt_usize("qwen35.ssm.inner_size", ssm_time_step_rank * ssm_state_size);

        let cfg = Self {
            hidden_size,
            intermediate_size,
            block_count,
            nextn_predict_layers,
            full_attention_interval,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rope_dim,
            rope_theta,
            rms_norm_eps,
            ssm_conv_kernel,
            ssm_state_size,
            ssm_group_count,
            ssm_time_step_rank,
            ssm_inner_size,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

pub enum Qwen35LayerAttnBindings {
    FullAttention {
        full_attn_idx: usize,
        attn_q: DeviceTensorBinding, // [2 * num_q_heads * head_dim, hidden_size] (Q + gate)
        attn_q_norm: DeviceTensorBinding,
        attn_k: DeviceTensorBinding,
        attn_k_norm: DeviceTensorBinding,
        attn_v: DeviceTensorBinding,
        attn_output: DeviceTensorBinding,
    },
    GatedDeltaNet {
        ssm_idx: usize,
        attn_qkv: DeviceTensorBinding,
        attn_gate: DeviceTensorBinding,
        ssm_a: DeviceTensorBinding,
        ssm_alpha: DeviceTensorBinding,
        ssm_beta: DeviceTensorBinding,
        ssm_conv1d: DeviceTensorBinding,
        ssm_dt_bias: DeviceTensorBinding,
        ssm_norm: DeviceTensorBinding,
        ssm_out: DeviceTensorBinding,
    },
}

pub struct Qwen35LayerBindings {
    pub attn_norm: DeviceTensorBinding,
    pub attn: Qwen35LayerAttnBindings,
    pub post_attention_norm: DeviceTensorBinding,
    pub ffn_gate: DeviceTensorBinding,
    pub ffn_up: DeviceTensorBinding,
    pub ffn_down: DeviceTensorBinding,
}

pub struct Qwen35ModelWeights {
    pub arena: Arc<WeightArena>,
    pub token_embd: DeviceTensorBinding,
    pub layers: Vec<Qwen35LayerBindings>,
    pub output_norm: DeviceTensorBinding,
    pub lm_head: DeviceTensorBinding,
    pub tied_embeddings: bool,
    pub vocab_size: usize,
}

impl Qwen35ModelWeights {
    pub fn from_arena(arena: Arc<WeightArena>, cfg: &Qwen35ArchConfig) -> KernelResult<Self> {
        cfg.validate()?;
        let token_embd = arena.get("token_embd.weight")?.clone();
        if token_embd.shape.0.len() != 2 || token_embd.shape.0[1] != cfg.hidden_size {
            return Err(KernelError::InvalidDimension(
                "Qwen3.5 token_embd.weight shape mismatch with hidden_size",
            ));
        }
        let vocab_size = token_embd.shape.0[0];
        let output_norm = arena.get("output_norm.weight")?.clone();
        let (lm_head, tied_embeddings) = match arena.get("output.weight") {
            Ok(w) => (w.clone(), false),
            Err(_) => (token_embd.clone(), true),
        };

        let mut layers = Vec::with_capacity(cfg.num_active_layers());
        let mut full_attn_idx = 0usize;
        let mut ssm_idx = 0usize;

        for il in 0..cfg.num_active_layers() {
            let attn_norm = arena.get(&format!("blk.{il}.attn_norm.weight"))?.clone();
            let post_attention_norm = arena
                .get(&format!("blk.{il}.post_attention_norm.weight"))?
                .clone();
            let ffn_gate = arena.get(&format!("blk.{il}.ffn_gate.weight"))?.clone();
            let ffn_up = arena.get(&format!("blk.{il}.ffn_up.weight"))?.clone();
            let ffn_down = arena.get(&format!("blk.{il}.ffn_down.weight"))?.clone();

            let attn = if cfg.is_recurrent_layer(il) {
                let idx = ssm_idx;
                ssm_idx += 1;
                Qwen35LayerAttnBindings::GatedDeltaNet {
                    ssm_idx: idx,
                    attn_qkv: arena.get(&format!("blk.{il}.attn_qkv.weight"))?.clone(),
                    attn_gate: arena.get(&format!("blk.{il}.attn_gate.weight"))?.clone(),
                    ssm_a: arena.get(&format!("blk.{il}.ssm_a"))?.clone(),
                    ssm_alpha: arena.get(&format!("blk.{il}.ssm_alpha.weight"))?.clone(),
                    ssm_beta: arena.get(&format!("blk.{il}.ssm_beta.weight"))?.clone(),
                    ssm_conv1d: arena.get(&format!("blk.{il}.ssm_conv1d.weight"))?.clone(),
                    ssm_dt_bias: arena.get(&format!("blk.{il}.ssm_dt.bias"))?.clone(),
                    ssm_norm: arena.get(&format!("blk.{il}.ssm_norm.weight"))?.clone(),
                    ssm_out: arena.get(&format!("blk.{il}.ssm_out.weight"))?.clone(),
                }
            } else {
                let idx = full_attn_idx;
                full_attn_idx += 1;
                Qwen35LayerAttnBindings::FullAttention {
                    full_attn_idx: idx,
                    attn_q: arena.get(&format!("blk.{il}.attn_q.weight"))?.clone(),
                    attn_q_norm: arena.get(&format!("blk.{il}.attn_q_norm.weight"))?.clone(),
                    attn_k: arena.get(&format!("blk.{il}.attn_k.weight"))?.clone(),
                    attn_k_norm: arena.get(&format!("blk.{il}.attn_k_norm.weight"))?.clone(),
                    attn_v: arena.get(&format!("blk.{il}.attn_v.weight"))?.clone(),
                    attn_output: arena.get(&format!("blk.{il}.attn_output.weight"))?.clone(),
                }
            };

            layers.push(Qwen35LayerBindings {
                attn_norm,
                attn,
                post_attention_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        Ok(Self {
            arena,
            token_embd,
            layers,
            output_norm,
            lm_head,
            tied_embeddings,
            vocab_size,
        })
    }
}

/// Per-layer Gated DeltaNet recurrent + conv1d state snapshot (cloneable for speculative branches).
#[derive(Clone)]
pub struct SsmLayerState {
    /// Conv1d history: `[conv_channels, conv_kernel - 1]` in channel-major order.
    pub conv_hist: Vec<f32>,
    /// DeltaNet recurrent matrix: `[num_v_heads, head_v_dim, state_size]`.
    pub ssm_state: Vec<f32>,
}

impl SsmLayerState {
    pub fn new(cfg: &Qwen35ArchConfig) -> Self {
        let conv_len = cfg.ssm_conv_channels() * (cfg.ssm_conv_kernel - 1);
        let state_len = cfg.ssm_time_step_rank * cfg.ssm_head_v_dim() * cfg.ssm_state_size;
        Self {
            conv_hist: vec![0.0f32; conv_len],
            ssm_state: vec![0.0f32; state_len],
        }
    }
}

/// Complete hybrid state for one active sequence (FP16 KV for full-attention layers +
/// FP32 recurrent/conv1d state for Gated DeltaNet layers).
#[derive(Clone)]
pub struct Qwen35SeqState {
    pub verified_len: usize,
    /// Per full-attention layer: K and V stored as FP16 `[seq_len * num_kv_heads * head_dim]`.
    pub kv_k: Vec<Vec<f16>>,
    pub kv_v: Vec<Vec<f16>>,
    /// Per Gated DeltaNet layer: committed recurrent + conv1d state at `verified_len`.
    pub ssm_layers: Vec<SsmLayerState>,
}

impl Qwen35SeqState {
    pub fn new(cfg: &Qwen35ArchConfig) -> Self {
        let n_full = cfg.num_full_attn_layers();
        let n_ssm = cfg.num_ssm_layers();
        Self {
            verified_len: 0,
            kv_k: (0..n_full).map(|_| Vec::new()).collect(),
            kv_v: (0..n_full).map(|_| Vec::new()).collect(),
            ssm_layers: (0..n_ssm).map(|_| SsmLayerState::new(cfg)).collect(),
        }
    }

    pub fn truncate_kv(&mut self, kv_len: usize, kv_dim: usize) {
        let elems = kv_len * kv_dim;
        for k in &mut self.kv_k {
            k.truncate(elems);
        }
        for v in &mut self.kv_v {
            v.truncate(elems);
        }
        self.verified_len = kv_len;
    }
}

/// Pending speculative tree state for one sequence, storing per-tree-node K/V and
/// per-tree-node post-step Gated DeltaNet states so ANY accepted branch commits cleanly
/// and rejected branches are discarded without corrupting committed state.
struct PendingSeqTree {
    /// Per full-attention layer: `[tree_len * kv_dim]` in FP16.
    node_k: Vec<Vec<f16>>,
    node_v: Vec<Vec<f16>>,
    /// Per tree node: post-step SSM state across all SSM layers.
    node_ssm: Vec<Vec<SsmLayerState>>,
}

struct Qwen35MutableState {
    seqs: AHashMap<u64, Qwen35SeqState>,
    pending_trees: AHashMap<u64, PendingSeqTree>,
}

/// Pure-Rust Qwen3.5 / Qwen3.8 Hybrid Model Runner implementing BOTH
/// `TargetTreeRunner` and `DraftModelRunner` with exact hybrid speculative state rollback.
pub struct Qwen35HybridModelRunner {
    cfg: Qwen35ArchConfig,
    weights: Qwen35ModelWeights,
    state: Mutex<Qwen35MutableState>,
}

impl Qwen35HybridModelRunner {
    pub fn new(cfg: Qwen35ArchConfig, weights: Qwen35ModelWeights) -> KernelResult<Self> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            weights,
            state: Mutex::new(Qwen35MutableState {
                seqs: AHashMap::new(),
                pending_trees: AHashMap::new(),
            }),
        })
    }

    pub fn config(&self) -> &Qwen35ArchConfig {
        &self.cfg
    }

    pub fn vocab_size(&self) -> usize {
        self.weights.vocab_size
    }

    /// Releases all KV and recurrent state for a finished or cancelled sequence.
    pub fn release_sequence(&self, seq_id: u64) {
        let mut st = self.state.lock();
        st.seqs.remove(&seq_id);
        st.pending_trees.remove(&seq_id);
    }

    /// Reads a 1D F32/F16/BF16 weight tensor into `out`.
    fn read_1d_f32(binding: &DeviceTensorBinding, out: &mut [f32]) -> KernelResult<()> {
        let raw = unsafe {
            std::slice::from_raw_parts(binding.view.device_ptr as *const u8, binding.view.byte_len)
        };
        dequantize_row_to_f32(binding.view.dtype, raw, out)
    }

    fn rmsnorm_1d(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
        let mut ss = 0.0f32;
        for &v in x {
            ss += v * v;
        }
        let inv = 1.0f32 / (ss / (x.len() as f32) + eps).sqrt();
        for ((o, &xv), &wv) in out.iter_mut().zip(x.iter()).zip(w.iter()) {
            *o = xv * inv * wv;
        }
    }

    #[inline]
    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    #[inline]
    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    #[inline]
    fn softplus(x: f32) -> f32 {
        if x > 20.0 {
            x
        } else {
            (1.0 + x.exp()).ln()
        }
    }

    /// Partial NeoX/IMRoPE over the first `rope_dim` dimensions of a `[n_heads, head_dim]` buffer.
    fn apply_partial_neox_rope(
        buf: &mut [f32],
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: u32,
        theta: f32,
    ) {
        let half = rope_dim / 2;
        let pos_f = pos as f32;
        for h in 0..n_heads {
            let head = &mut buf[h * head_dim..(h + 1) * head_dim];
            for i in 0..half {
                let freq = 1.0f32 / theta.powf((2 * i) as f32 / (rope_dim as f32));
                let angle = pos_f * freq;
                let (sin_a, cos_a) = angle.sin_cos();
                let x0 = head[i];
                let x1 = head[i + half];
                head[i] = x0 * cos_a - x1 * sin_a;
                head[i + half] = x0 * sin_a + x1 * cos_a;
            }
        }
    }

    /// Executes a single-token step through one Gated DeltaNet layer, mutating `ssm_state` in place.
    #[allow(clippy::too_many_arguments)]
    fn step_gated_deltanet_token(
        &self,
        norm_in: &[f32],
        attn_qkv: &DeviceTensorBinding,
        attn_gate: &DeviceTensorBinding,
        ssm_a: &DeviceTensorBinding,
        ssm_alpha: &DeviceTensorBinding,
        ssm_beta: &DeviceTensorBinding,
        ssm_conv1d: &DeviceTensorBinding,
        ssm_dt_bias: &DeviceTensorBinding,
        ssm_norm: &DeviceTensorBinding,
        ssm_out: &DeviceTensorBinding,
        ssm_state: &mut SsmLayerState,
        out_hidden: &mut [f32],
    ) -> KernelResult<()> {
        let cfg = &self.cfg;
        let conv_channels = cfg.ssm_conv_channels();
        let d_inner = cfg.ssm_inner_size;
        let num_k_heads = cfg.ssm_group_count;
        let num_v_heads = cfg.ssm_time_step_rank;
        let s_k = cfg.ssm_state_size;
        let s_v = cfg.ssm_head_v_dim();
        let k_conv = cfg.ssm_conv_kernel;
        let hist_len = k_conv - 1;

        let mut qkv_mixed = vec![0.0f32; conv_channels];
        quantized_linear_f32(norm_in, 1, attn_qkv, None, &mut qkv_mixed)?;

        let mut z = vec![0.0f32; d_inner];
        quantized_linear_f32(norm_in, 1, attn_gate, None, &mut z)?;

        let mut alpha = vec![0.0f32; num_v_heads];
        quantized_linear_f32(norm_in, 1, ssm_alpha, None, &mut alpha)?;

        let mut beta = vec![0.0f32; num_v_heads];
        quantized_linear_f32(norm_in, 1, ssm_beta, None, &mut beta)?;

        let mut a_vec = vec![0.0f32; num_v_heads];
        Self::read_1d_f32(ssm_a, &mut a_vec)?;
        let mut dt_bias = vec![0.0f32; num_v_heads];
        Self::read_1d_f32(ssm_dt_bias, &mut dt_bias)?;

        // Compute causal depthwise conv1d + update conv_hist shift register.
        // GGUF ssm_conv1d.weight has shape [conv_channels, k_conv] in row-major (ne[0]=k_conv, ne[1]=conv_channels).
        let mut conv_w = vec![0.0f32; conv_channels * k_conv];
        Self::read_1d_f32(ssm_conv1d, &mut conv_w)?;

        let mut conv_out = vec![0.0f32; conv_channels];
        for c in 0..conv_channels {
            let h_base = c * hist_len;
            let w_base = c * k_conv;
            let mut acc = 0.0f32;
            for j in 0..hist_len {
                acc += ssm_state.conv_hist[h_base + j] * conv_w[w_base + j];
            }
            acc += qkv_mixed[c] * conv_w[w_base + hist_len];
            // Shift history left by 1 and push new qkv_mixed[c]
            for j in 0..hist_len.saturating_sub(1) {
                ssm_state.conv_hist[h_base + j] = ssm_state.conv_hist[h_base + j + 1];
            }
            if hist_len > 0 {
                ssm_state.conv_hist[h_base + hist_len - 1] = qkv_mixed[c];
            }
            conv_out[c] = Self::silu(acc);
        }

        // Split convolved Q, K, V and L2-normalize Q and K per key head.
        let qk_total = num_k_heads * s_k;
        let q_slice = &mut conv_out[0..qk_total];
        for hk in 0..num_k_heads {
            let head = &mut q_slice[hk * s_k..(hk + 1) * s_k];
            let mut ss = 0.0f32;
            for &v in head.iter() {
                ss += v * v;
            }
            let inv = 1.0f32 / (ss + cfg.rms_norm_eps).sqrt();
            for v in head.iter_mut() {
                *v *= inv;
            }
        }
        let k_slice = &mut conv_out[qk_total..2 * qk_total];
        for hk in 0..num_k_heads {
            let head = &mut k_slice[hk * s_k..(hk + 1) * s_k];
            let mut ss = 0.0f32;
            for &v in head.iter() {
                ss += v * v;
            }
            let inv = 1.0f32 / (ss + cfg.rms_norm_eps).sqrt();
            for v in head.iter_mut() {
                *v *= inv;
            }
        }

        let q_norm = &conv_out[0..qk_total];
        let k_norm = &conv_out[qk_total..2 * qk_total];
        let v_conv = &conv_out[2 * qk_total..2 * qk_total + d_inner];

        let q_scale = 1.0f32 / (s_k as f32).sqrt();
        let mut norm_w = vec![0.0f32; s_v];
        Self::read_1d_f32(ssm_norm, &mut norm_w)?;

        let mut gated_out = vec![0.0f32; d_inner];
        let mut head_o = vec![0.0f32; s_v];
        let mut head_o_norm = vec![0.0f32; s_v];

        for hv in 0..num_v_heads {
            let hk = hv % num_k_heads;
            let qh = &q_norm[hk * s_k..(hk + 1) * s_k];
            let kh = &k_norm[hk * s_k..(hk + 1) * s_k];
            let vh = &v_conv[hv * s_v..(hv + 1) * s_v];

            let b_val = Self::sigmoid(beta[hv]);
            let g_val = Self::softplus(alpha[hv] + dt_bias[hv]) * a_vec[hv];
            let decay = g_val.exp();

            let s_base = hv * s_v * s_k;
            let s_mat = &mut ssm_state.ssm_state[s_base..s_base + s_v * s_k];

            // S *= decay; sk = S @ k; delta = beta * (v - sk); S += outer(delta, k); o = S @ (q * scale)
            for vi in 0..s_v {
                let row = &mut s_mat[vi * s_k..(vi + 1) * s_k];
                let mut sk = 0.0f32;
                for ki in 0..s_k {
                    row[ki] *= decay;
                    sk += row[ki] * kh[ki];
                }
                let delta = b_val * (vh[vi] - sk);
                let mut ov = 0.0f32;
                for ki in 0..s_k {
                    row[ki] += kh[ki] * delta;
                    ov += row[ki] * (qh[ki] * q_scale);
                }
                head_o[vi] = ov;
            }

            Self::rmsnorm_1d(&head_o, &norm_w, cfg.rms_norm_eps, &mut head_o_norm);
            let zh = &z[hv * s_v..(hv + 1) * s_v];
            let dst = &mut gated_out[hv * s_v..(hv + 1) * s_v];
            for vi in 0..s_v {
                dst[vi] = head_o_norm[vi] * Self::silu(zh[vi]);
            }
        }

        quantized_linear_f32(&gated_out, 1, ssm_out, None, out_hidden)
    }

    /// Executes a single-token forward pass through all active layers, updating `working_ssm`
    /// and appending K/V to `working_kv` (or writing into per-node tree buffers).
    /// Returns logits `[vocab_size]`.
    #[allow(clippy::too_many_arguments)]
    fn forward_single_token_with_state(
        &self,
        token_id: u32,
        pos: u32,
        prefix_kv_k: &[Vec<f16>],
        prefix_kv_v: &[Vec<f16>],
        ancestor_indices: &[usize],
        working_ssm: &mut [SsmLayerState],
        tree_kv_k: &mut [Vec<f16>],
        tree_kv_v: &mut [Vec<f16>],
    ) -> KernelResult<Vec<f32>> {
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let q_dim = cfg.num_q_heads * cfg.head_dim;

        let mut hidden = vec![0.0f32; h];
        gather_token_embeddings_f32(&self.weights.token_embd, &[token_id], h, &mut hidden)?;

        let mut norm_buf = vec![0.0f32; h];
        let mut norm_w = vec![0.0f32; h];
        let mut attn_out_proj = vec![0.0f32; h];
        let mut gate_buf = vec![0.0f32; cfg.intermediate_size];
        let mut up_buf = vec![0.0f32; cfg.intermediate_size];
        let mut ffn_out = vec![0.0f32; h];

        for layer in &self.weights.layers {
            Self::read_1d_f32(&layer.attn_norm, &mut norm_w)?;
            Self::rmsnorm_1d(&hidden, &norm_w, cfg.rms_norm_eps, &mut norm_buf);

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
                    self.step_gated_deltanet_token(
                        &norm_buf,
                        attn_qkv,
                        attn_gate,
                        ssm_a,
                        ssm_alpha,
                        ssm_beta,
                        ssm_conv1d,
                        ssm_dt_bias,
                        ssm_norm,
                        ssm_out,
                        &mut working_ssm[*ssm_idx],
                        &mut attn_out_proj,
                    )?;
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
                    let mut qg_full = vec![0.0f32; 2 * q_dim];
                    quantized_linear_f32(&norm_buf, 1, attn_q, None, &mut qg_full)?;

                    let mut q_vec = vec![0.0f32; q_dim];
                    let mut gate_vec = vec![0.0f32; q_dim];
                    let mut q_norm_w = vec![0.0f32; cfg.head_dim];
                    Self::read_1d_f32(attn_q_norm, &mut q_norm_w)?;

                    for head in 0..cfg.num_q_heads {
                        let q_src = &qg_full[head * 2 * cfg.head_dim..head * 2 * cfg.head_dim + cfg.head_dim];
                        let g_src = &qg_full[head * 2 * cfg.head_dim + cfg.head_dim..(head + 1) * 2 * cfg.head_dim];
                        Self::rmsnorm_1d(
                            q_src,
                            &q_norm_w,
                            cfg.rms_norm_eps,
                            &mut q_vec[head * cfg.head_dim..(head + 1) * cfg.head_dim],
                        );
                        gate_vec[head * cfg.head_dim..(head + 1) * cfg.head_dim]
                            .copy_from_slice(g_src);
                    }

                    let mut k_raw = vec![0.0f32; kv_dim];
                    let mut v_vec = vec![0.0f32; kv_dim];
                    quantized_linear_f32(&norm_buf, 1, attn_k, None, &mut k_raw)?;
                    quantized_linear_f32(&norm_buf, 1, attn_v, None, &mut v_vec)?;

                    let mut k_vec = vec![0.0f32; kv_dim];
                    let mut k_norm_w = vec![0.0f32; cfg.head_dim];
                    Self::read_1d_f32(attn_k_norm, &mut k_norm_w)?;
                    for kh in 0..cfg.num_kv_heads {
                        Self::rmsnorm_1d(
                            &k_raw[kh * cfg.head_dim..(kh + 1) * cfg.head_dim],
                            &k_norm_w,
                            cfg.rms_norm_eps,
                            &mut k_vec[kh * cfg.head_dim..(kh + 1) * cfg.head_dim],
                        );
                    }

                    Self::apply_partial_neox_rope(
                        &mut q_vec,
                        cfg.num_q_heads,
                        cfg.head_dim,
                        cfg.rope_dim,
                        pos,
                        cfg.rope_theta,
                    );
                    Self::apply_partial_neox_rope(
                        &mut k_vec,
                        cfg.num_kv_heads,
                        cfg.head_dim,
                        cfg.rope_dim,
                        pos,
                        cfg.rope_theta,
                    );

                    // Save current token K/V in FP16
                    let cur_k_f16: Vec<f16> = k_vec.iter().map(|&v| f16::from_f32(v)).collect();
                    let cur_v_f16: Vec<f16> = v_vec.iter().map(|&v| f16::from_f32(v)).collect();
                    tree_kv_k[*full_attn_idx].extend_from_slice(&cur_k_f16);
                    tree_kv_v[*full_attn_idx].extend_from_slice(&cur_v_f16);

                    // GQA attention over prefix_kv + tree_ancestors + current token
                    let p_k = &prefix_kv_k[*full_attn_idx];
                    let p_v = &prefix_kv_v[*full_attn_idx];
                    let p_len = p_k.len() / kv_dim;
                    let a_k = &tree_kv_k[*full_attn_idx];
                    let a_v = &tree_kv_v[*full_attn_idx];
                    let total_keys = p_len + ancestor_indices.len() + 1;

                    let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
                    let q_per_kv = cfg.num_q_heads / cfg.num_kv_heads;
                    let mut attn_concat = vec![0.0f32; q_dim];
                    let mut scores = vec![0.0f32; total_keys];

                    for qh in 0..cfg.num_q_heads {
                        let kvh = qh / q_per_kv;
                        let q_head = &q_vec[qh * cfg.head_dim..(qh + 1) * cfg.head_dim];
                        let mut max_s = f32::NEG_INFINITY;

                        for (t, score_slot) in scores.iter_mut().enumerate().take(p_len) {
                            let k_off = t * kv_dim + kvh * cfg.head_dim;
                            let mut dot = 0.0f32;
                            for d in 0..cfg.head_dim {
                                dot += q_head[d] * p_k[k_off + d].to_f32();
                            }
                            let s = dot * scale;
                            *score_slot = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }
                        for (ai, &anc_node) in ancestor_indices.iter().enumerate() {
                            let k_off = anc_node * kv_dim + kvh * cfg.head_dim;
                            let mut dot = 0.0f32;
                            for d in 0..cfg.head_dim {
                                dot += q_head[d] * a_k[k_off + d].to_f32();
                            }
                            let s = dot * scale;
                            scores[p_len + ai] = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }
                        {
                            let mut dot = 0.0f32;
                            let k_off = kvh * cfg.head_dim;
                            for d in 0..cfg.head_dim {
                                dot += q_head[d] * k_vec[k_off + d];
                            }
                            let s = dot * scale;
                            scores[total_keys - 1] = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }

                        let mut sum_exp = 0.0f32;
                        for s in &mut scores {
                            *s = (*s - max_s).exp();
                            sum_exp += *s;
                        }
                        let inv_sum = 1.0f32 / sum_exp.max(1e-12);
                        let out_head = &mut attn_concat[qh * cfg.head_dim..(qh + 1) * cfg.head_dim];
                        for (t, &score) in scores.iter().enumerate().take(p_len) {
                            let w = score * inv_sum;
                            let v_off = t * kv_dim + kvh * cfg.head_dim;
                            for d in 0..cfg.head_dim {
                                out_head[d] += w * p_v[v_off + d].to_f32();
                            }
                        }
                        for (ai, &anc_node) in ancestor_indices.iter().enumerate() {
                            let w = scores[p_len + ai] * inv_sum;
                            let v_off = anc_node * kv_dim + kvh * cfg.head_dim;
                            for d in 0..cfg.head_dim {
                                out_head[d] += w * a_v[v_off + d].to_f32();
                            }
                        }
                        {
                            let w = scores[total_keys - 1] * inv_sum;
                            let v_off = kvh * cfg.head_dim;
                            for d in 0..cfg.head_dim {
                                out_head[d] += w * v_vec[v_off + d];
                            }
                        }
                    }

                    // Output gate: cur *= sigmoid(gate)
                    for i in 0..q_dim {
                        attn_concat[i] *= Self::sigmoid(gate_vec[i]);
                    }
                    quantized_linear_f32(&attn_concat, 1, attn_output, None, &mut attn_out_proj)?;
                }
            }

            // Attention residual
            for i in 0..h {
                hidden[i] += attn_out_proj[i];
            }

            // Post-attention norm + SwiGLU FFN + residual
            Self::read_1d_f32(&layer.post_attention_norm, &mut norm_w)?;
            Self::rmsnorm_1d(&hidden, &norm_w, cfg.rms_norm_eps, &mut norm_buf);
            quantized_linear_f32(&norm_buf, 1, &layer.ffn_gate, None, &mut gate_buf)?;
            quantized_linear_f32(&norm_buf, 1, &layer.ffn_up, None, &mut up_buf)?;
            for i in 0..cfg.intermediate_size {
                gate_buf[i] = Self::silu(gate_buf[i]) * up_buf[i];
            }
            quantized_linear_f32(&gate_buf, 1, &layer.ffn_down, None, &mut ffn_out)?;
            for i in 0..h {
                hidden[i] += ffn_out[i];
            }
        }

        // Final norm + LM head
        Self::read_1d_f32(&self.weights.output_norm, &mut norm_w)?;
        Self::rmsnorm_1d(&hidden, &norm_w, cfg.rms_norm_eps, &mut norm_buf);
        let mut logits = vec![0.0f32; self.weights.vocab_size];
        quantized_linear_f32(&norm_buf, 1, &self.weights.lm_head, None, &mut logits)?;
        Ok(logits)
    }
}

impl TargetTreeRunner for Qwen35HybridModelRunner {
    fn verify_packed_trees(&self, packed: &PackedTreeBatch) -> CoreResult<Vec<Vec<f32>>> {
        let mut st = self.state.lock();
        let n_full = self.cfg.num_full_attn_layers();
        let mut all_logits = Vec::with_capacity(packed.packed_tokens.len());

        for slice in &packed.slices {
            let seq_id = slice.seq_id;
            let start = slice.token_offset as usize;
            let tree_len = slice.num_nodes as usize;

            let seq_state = st
                .seqs
                .entry(seq_id)
                .or_insert_with(|| Qwen35SeqState::new(&self.cfg))
                .clone();

            let mut pending = PendingSeqTree {
                node_k: (0..n_full).map(|_| Vec::new()).collect(),
                node_v: (0..n_full).map(|_| Vec::new()).collect(),
                node_ssm: Vec::with_capacity(tree_len),
            };

            for local_idx in 0..tree_len {
                let global_idx = start + local_idx;
                let tok = packed.packed_tokens[global_idx];
                let pos = packed.packed_positions[global_idx];
                let mask = packed.causal_ancestor_mask[global_idx];

                // Extract strict ancestor indices (< local_idx) from the packed u64 tree mask.
                let mut ancestors = Vec::new();
                for a in 0..local_idx {
                    if a < 64 && ((mask >> a) & 1) != 0 {
                        ancestors.push(a);
                    }
                }
                // Direct parent is the deepest ancestor (highest index < local_idx in the mask).
                let mut working_ssm = if let Some(&parent_idx) = ancestors.last() {
                    pending.node_ssm[parent_idx].clone()
                } else {
                    seq_state.ssm_layers.clone()
                };

                let logits = self
                    .forward_single_token_with_state(
                        tok,
                        pos,
                        &seq_state.kv_k,
                        &seq_state.kv_v,
                        &ancestors,
                        &mut working_ssm,
                        &mut pending.node_k,
                        &mut pending.node_v,
                    )
                    .map_err(|e| DreadnoughtError::WeightFormat {
                        format: "Qwen35Hybrid",
                        reason: e.to_string(),
                    })?;

                pending.node_ssm.push(working_ssm);
                all_logits.push(logits);
            }

            st.pending_trees.insert(seq_id, pending);
        }

        Ok(all_logits)
    }

    fn commit_accepted_kv_path(
        &self,
        seq_id: u64,
        verified_kv_len: u32,
        accepted_tree_nodes: &[u16],
    ) -> CoreResult<()> {
        let mut st = self.state.lock();
        let Some(pending) = st.pending_trees.remove(&seq_id) else {
            return Ok(());
        };
        let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;
        let seq_state = st
            .seqs
            .entry(seq_id)
            .or_insert_with(|| Qwen35SeqState::new(&self.cfg));

        seq_state.truncate_kv(verified_kv_len as usize, kv_dim);

        for &node_u16 in accepted_tree_nodes {
            let node = node_u16 as usize;
            let src_start = node * kv_dim;
            let src_end = src_start + kv_dim;
            for l in 0..seq_state.kv_k.len() {
                if src_end <= pending.node_k[l].len() {
                    seq_state.kv_k[l].extend_from_slice(&pending.node_k[l][src_start..src_end]);
                    seq_state.kv_v[l].extend_from_slice(&pending.node_v[l][src_start..src_end]);
                }
            }
        }
        if let Some(&last_node) = accepted_tree_nodes.last() {
            let idx = last_node as usize;
            if idx < pending.node_ssm.len() {
                seq_state.ssm_layers = pending.node_ssm[idx].clone();
            }
        }
        seq_state.verified_len = (verified_kv_len as usize) + accepted_tree_nodes.len();
        Ok(())
    }
}

impl DraftModelRunner for Qwen35HybridModelRunner {
    fn forward_draft_frontier(
        &self,
        seq_id: u64,
        frontier: &[(u16, u32, u32)],
    ) -> CoreResult<Vec<Vec<f32>>> {
        // Evaluate each frontier token branching from the committed sequence state
        // without mutating committed state until target commits accepted tokens.
        let st = self.state.lock();
        let seq_state = st
            .seqs
            .get(&seq_id)
            .cloned()
            .unwrap_or_else(|| Qwen35SeqState::new(&self.cfg));
        let n_full = self.cfg.num_full_attn_layers();
        let mut results = Vec::with_capacity(frontier.len());

        for &(_node_id, tok, pos) in frontier {
            let mut working_ssm = seq_state.ssm_layers.clone();
            let mut scratch_k: Vec<Vec<f16>> = (0..n_full).map(|_| Vec::new()).collect();
            let mut scratch_v: Vec<Vec<f16>> = (0..n_full).map(|_| Vec::new()).collect();
            let logits = self
                .forward_single_token_with_state(
                    tok,
                    pos,
                    &seq_state.kv_k,
                    &seq_state.kv_v,
                    &[],
                    &mut working_ssm,
                    &mut scratch_k,
                    &mut scratch_v,
                )
                .map_err(|e| DreadnoughtError::WeightFormat {
                    format: "Qwen35HybridDraft",
                    reason: e.to_string(),
                })?;
            results.push(logits);
        }
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_quants::dequantize_row_to_f32;
    use dreadnought_core::DType;

    #[test]
    fn test_all_eleven_ggml_k_and_iq_dequantizers_produce_finite_values() {
        let dtypes = [
            DType::Q2K,
            DType::Q3K,
            DType::Q5K,
            DType::IQ1S,
            DType::IQ1M,
            DType::IQ2XXS,
            DType::IQ2XS,
            DType::IQ2S,
            DType::IQ3XXS,
            DType::IQ3S,
            DType::IQ4XS,
        ];
        for dt in dtypes {
            let bytes = dt.storage_bytes_for_numel(256).expect("256-elem block");
            let mut raw = vec![0u8; bytes];
            // Seed valid F16 scale (1.0 = 0x3C00) and deterministic payload bytes
            for (i, b) in raw.iter_mut().enumerate() {
                *b = ((i * 37 + 13) & 0xFF) as u8;
            }
            if dt == DType::Q2K {
                raw[80] = 0x00;
                raw[81] = 0x3C;
                raw[82] = 0x00;
                raw[83] = 0x38;
            } else if dt == DType::Q3K {
                raw[108] = 0x00;
                raw[109] = 0x3C;
            } else if dt == DType::IQ1M {
                // Ensure F16 scale packed into top nibbles of scales[0..8] is 0x3C00
                raw[49] &= 0x0F;
                raw[51] &= 0x0F;
                raw[53] = (raw[53] & 0x0F) | 0xC0;
                raw[55] = (raw[55] & 0x0F) | 0x30;
            } else {
                raw[0] = 0x00;
                raw[1] = 0x3C;
                if dt == DType::Q5K {
                    raw[2] = 0x00;
                    raw[3] = 0x38;
                }
            }
            let mut out = vec![0.0f32; 256];
            dequantize_row_to_f32(dt, &raw, &mut out).expect("dequantize");
            assert!(
                out.iter().all(|v| v.is_finite()),
                "non-finite output for {dt:?}"
            );
            assert!(
                out.iter().any(|&v| v != 0.0),
                "all-zero output for {dt:?}"
            );
        }
    }

    #[test]
    fn test_qwen35_hybrid_config_layer_partitioning() {
        let cfg_27b = Qwen35ArchConfig {
            hidden_size: 5120,
            intermediate_size: 17408,
            block_count: 65,
            nextn_predict_layers: 1,
            full_attention_interval: 4,
            num_q_heads: 24,
            num_kv_heads: 4,
            head_dim: 256,
            rope_dim: 64,
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-6,
            ssm_conv_kernel: 4,
            ssm_state_size: 128,
            ssm_group_count: 16,
            ssm_time_step_rank: 48,
            ssm_inner_size: 6144,
        };
        cfg_27b.validate().expect("27B config valid");
        assert_eq!(cfg_27b.num_active_layers(), 64);
        assert_eq!(cfg_27b.num_full_attn_layers(), 16);
        assert_eq!(cfg_27b.num_ssm_layers(), 48);
        assert!(cfg_27b.is_recurrent_layer(0));
        assert!(cfg_27b.is_recurrent_layer(2));
        assert!(!cfg_27b.is_recurrent_layer(3));

        let cfg_draft = Qwen35ArchConfig {
            hidden_size: 1024,
            intermediate_size: 3584,
            block_count: 24,
            nextn_predict_layers: 0,
            full_attention_interval: 4,
            num_q_heads: 8,
            num_kv_heads: 2,
            head_dim: 256,
            rope_dim: 64,
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-6,
            ssm_conv_kernel: 4,
            ssm_state_size: 128,
            ssm_group_count: 16,
            ssm_time_step_rank: 16,
            ssm_inner_size: 2048,
        };
        cfg_draft.validate().expect("0.8B draft config valid");
        assert_eq!(cfg_draft.num_active_layers(), 24);
        assert_eq!(cfg_draft.num_full_attn_layers(), 6);
        assert_eq!(cfg_draft.num_ssm_layers(), 18);
    }
}
