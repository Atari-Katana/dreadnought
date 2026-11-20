use crate::error::{KernelError, KernelResult};
use crate::ops::{fused_swiglu_f32, paged_tree_attention_f32, PagedTreeAttentionParams};
use crate::quant_matmul::quantized_linear_f32;
use crate::weights::{DeviceTensorBinding, WeightArena};
use dreadnought_core::{DType, PageId};
use half::f16;

#[derive(Clone, Debug)]
pub struct TransformerArchConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub tokens_per_page: usize,
}

impl TransformerArchConfig {
    pub fn validate(&self) -> KernelResult<()> {
        if self.hidden_size != self.num_q_heads * self.head_dim {
            return Err(KernelError::InvalidDimension(
                "hidden_size must equal num_q_heads * head_dim",
            ));
        }
        if self.num_kv_heads == 0 || !self.num_q_heads.is_multiple_of(self.num_kv_heads) {
            return Err(KernelError::InvalidDimension(
                "num_q_heads must be divisible by num_kv_heads",
            ));
        }
        if !self.head_dim.is_multiple_of(2) {
            return Err(KernelError::InvalidDimension(
                "head_dim must be even for RoPE",
            ));
        }
        Ok(())
    }
}

/// Resolved `WeightArena` bindings for a single Transformer block (`layer_idx`),
/// supporting both GGUF (`blk.{i}.*`) and HuggingFace Safetensors (`model.layers.{i}.*`) schemas,
/// plus optional Qwen-2.5 QKV biases.
#[derive(Clone, Debug)]
pub struct TransformerLayerBindings {
    pub attn_norm: DeviceTensorBinding,
    pub wq: DeviceTensorBinding,
    pub bq: Option<DeviceTensorBinding>,
    pub wk: DeviceTensorBinding,
    pub bk: Option<DeviceTensorBinding>,
    pub wv: DeviceTensorBinding,
    pub bv: Option<DeviceTensorBinding>,
    pub wo: DeviceTensorBinding,
    pub ffn_norm: DeviceTensorBinding,
    pub w_gate: DeviceTensorBinding,
    pub w_up: DeviceTensorBinding,
    pub w_down: DeviceTensorBinding,
}

impl TransformerLayerBindings {
    pub fn from_arena(arena: &WeightArena, layer: usize) -> KernelResult<Self> {
        let get_either = |gguf_suffix: &str, hf_suffix: &str| -> KernelResult<DeviceTensorBinding> {
            let gguf_name = format!("blk.{layer}.{gguf_suffix}");
            if let Ok(b) = arena.get(&gguf_name) {
                return Ok(b.clone());
            }
            let hf_name = format!("model.layers.{layer}.{hf_suffix}");
            arena.get(&hf_name).cloned()
        };
        let get_opt = |gguf_suffix: &str, hf_suffix: &str| -> Option<DeviceTensorBinding> {
            arena
                .get(&format!("blk.{layer}.{gguf_suffix}"))
                .or_else(|_| arena.get(&format!("model.layers.{layer}.{hf_suffix}")))
                .ok()
                .cloned()
        };

        Ok(Self {
            attn_norm: get_either("attn_norm.weight", "input_layernorm.weight")?,
            wq: get_either("attn_q.weight", "self_attn.q_proj.weight")?,
            bq: get_opt("attn_q.bias", "self_attn.q_proj.bias"),
            wk: get_either("attn_k.weight", "self_attn.k_proj.weight")?,
            bk: get_opt("attn_k.bias", "self_attn.k_proj.bias"),
            wv: get_either("attn_v.weight", "self_attn.v_proj.weight")?,
            bv: get_opt("attn_v.bias", "self_attn.v_proj.bias"),
            wo: get_either("attn_output.weight", "self_attn.o_proj.weight")?,
            ffn_norm: get_either("ffn_norm.weight", "post_attention_layernorm.weight")?,
            w_gate: get_either("ffn_gate.weight", "mlp.gate_proj.weight")?,
            w_up: get_either("ffn_up.weight", "mlp.up_proj.weight")?,
            w_down: get_either("ffn_down.weight", "mlp.down_proj.weight")?,
        })
    }
}

/// Pre-allocated reusable activation workspace shared across all layers in a forward pass.
pub struct LayerScratch {
    pub normed: Vec<f32>,
    pub q: Vec<f32>,
    pub tree_k: Vec<f32>,
    pub tree_v: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub proj_out: Vec<f32>,
    pub mlp_gate: Vec<f32>,
    pub mlp_up: Vec<f32>,
    pub mlp_act: Vec<f32>,
}

impl LayerScratch {
    pub fn with_capacity(max_tokens: usize, cfg: &TransformerArchConfig) -> Self {
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        Self {
            normed: vec![0.0; max_tokens * cfg.hidden_size],
            q: vec![0.0; max_tokens * cfg.hidden_size],
            tree_k: vec![0.0; max_tokens * kv_dim],
            tree_v: vec![0.0; max_tokens * kv_dim],
            attn_out: vec![0.0; max_tokens * cfg.hidden_size],
            proj_out: vec![0.0; max_tokens * cfg.hidden_size],
            mlp_gate: vec![0.0; max_tokens * cfg.intermediate_size],
            mlp_up: vec![0.0; max_tokens * cfg.intermediate_size],
            mlp_act: vec![0.0; max_tokens * cfg.intermediate_size],
        }
    }
}

/// Batch topology passed into `forward_transformer_layer_f32`.
pub struct LayerBatchTopology<'a> {
    pub positions: &'a [u32],
    pub page_table: &'a [PageId],
    pub page_indptr: &'a [u32],
    pub prefix_lens: &'a [u32],
    pub tree_indptr: &'a [u32],
    pub causal_ancestor_mask: &'a [u64],
}

/// Executes a complete Llama-3 / Qwen-2.5 Transformer Decoder Layer in-place on `hidden_states`.
pub fn forward_transformer_layer_f32(
    cfg: &TransformerArchConfig,
    weights: &TransformerLayerBindings,
    topo: &LayerBatchTopology<'_>,
    layer_kv_slab: &[f32],
    hidden_states: &mut [f32],
    scratch: &mut LayerScratch,
) -> KernelResult<()> {
    cfg.validate()?;
    let num_tokens = topo.positions.len();
    if num_tokens == 0 {
        return Ok(());
    }
    let h_dim = cfg.hidden_size;
    let kv_dim = cfg.num_kv_heads * cfg.head_dim;
    let inter_dim = cfg.intermediate_size;
    if hidden_states.len() != num_tokens * h_dim {
        return Err(KernelError::InvalidDimension(
            "hidden_states length != num_tokens * hidden_size",
        ));
    }

    let normed = &mut scratch.normed[..num_tokens * h_dim];
    let q = &mut scratch.q[..num_tokens * h_dim];
    let k = &mut scratch.tree_k[..num_tokens * kv_dim];
    let v = &mut scratch.tree_v[..num_tokens * kv_dim];
    let attn_out = &mut scratch.attn_out[..num_tokens * h_dim];
    let proj_out = &mut scratch.proj_out[..num_tokens * h_dim];

    // 1. Pre-Attention Full-Hidden RMSNorm
    rmsnorm_hidden_f32(
        hidden_states,
        &weights.attn_norm,
        normed,
        num_tokens,
        h_dim,
        cfg.rms_norm_eps,
    )?;

    // 2. Block-Quantized Q, K, V Projections (+ Optional Qwen-2.5 QKV Biases)
    quantized_linear_f32(normed, num_tokens, &weights.wq, weights.bq.as_ref(), q)?;
    quantized_linear_f32(normed, num_tokens, &weights.wk, weights.bk.as_ref(), k)?;
    quantized_linear_f32(normed, num_tokens, &weights.wv, weights.bv.as_ref(), v)?;

    // 3. Split-Half Rotary Position Embeddings on Q & K
    rope_in_place_f32(q, topo.positions, cfg.num_q_heads, cfg.head_dim, cfg.rope_theta)?;
    rope_in_place_f32(k, topo.positions, cfg.num_kv_heads, cfg.head_dim, cfg.rope_theta)?;

    // 4. Unified Paged Prefix + 64-Bit Speculative Tree GQA
    paged_tree_attention_f32(
        &PagedTreeAttentionParams {
            q,
            kv_slab: layer_kv_slab,
            tree_k: k,
            tree_v: v,
            page_table: topo.page_table,
            page_indptr: topo.page_indptr,
            prefix_lens: topo.prefix_lens,
            tree_indptr: topo.tree_indptr,
            causal_ancestor_mask: topo.causal_ancestor_mask,
            tokens_per_page: cfg.tokens_per_page,
            num_q_heads: cfg.num_q_heads,
            num_kv_heads: cfg.num_kv_heads,
            head_dim: cfg.head_dim,
        },
        attn_out,
    )?;

    // 5. O-Projection + First Residual Connection
    quantized_linear_f32(attn_out, num_tokens, &weights.wo, None, proj_out)?;
    for (h, &po) in hidden_states.iter_mut().zip(proj_out.iter()) {
        *h += po;
    }

    // 6. Post-Attention Full-Hidden RMSNorm
    rmsnorm_hidden_f32(
        hidden_states,
        &weights.ffn_norm,
        normed,
        num_tokens,
        h_dim,
        cfg.rms_norm_eps,
    )?;

    // 7. Block-Quantized Gate & Up Projections + Fused SwiGLU
    let gate = &mut scratch.mlp_gate[..num_tokens * inter_dim];
    let up = &mut scratch.mlp_up[..num_tokens * inter_dim];
    let act = &mut scratch.mlp_act[..num_tokens * inter_dim];
    quantized_linear_f32(normed, num_tokens, &weights.w_gate, None, gate)?;
    quantized_linear_f32(normed, num_tokens, &weights.w_up, None, up)?;
    fused_swiglu_f32(gate, up, act)?;

    // 8. Down-Projection + Second Residual Connection
    quantized_linear_f32(act, num_tokens, &weights.w_down, None, proj_out)?;
    for (h, &po) in hidden_states.iter_mut().zip(proj_out.iter()) {
        *h += po;
    }
    Ok(())
}

/// Commits ONLY the accepted speculative branch nodes from `scratch.tree_k` and `scratch.tree_v`
/// into the canonical `layer_kv_slab` pages starting at `prefix_kv_len`.
pub fn commit_accepted_tree_kv_to_slab(
    cfg: &TransformerArchConfig,
    layer_kv_slab: &mut [f32],
    seq_page_table: &[PageId],
    prefix_kv_len: usize,
    seq_tree_start_node: usize,
    accepted_local_nodes: &[u16],
    scratch: &LayerScratch,
) -> KernelResult<()> {
    let kv_dim = cfg.num_kv_heads * cfg.head_dim;
    let plane_elems = cfg.tokens_per_page * kv_dim;
    for (step_offset, &local_node) in accepted_local_nodes.iter().enumerate() {
        let abs_pos = prefix_kv_len + step_offset;
        let page_idx = abs_pos / cfg.tokens_per_page;
        let page_off = abs_pos % cfg.tokens_per_page;
        let page_id = seq_page_table
            .get(page_idx)
            .ok_or(KernelError::InvalidDimension(
                "seq_page_table too short for committed KV path",
            ))?
            .0 as usize;
        let global_node = seq_tree_start_node + (local_node as usize);
        let src_base = global_node * kv_dim;
        let dst_k_base = page_id * (2 * plane_elems) + page_off * kv_dim;
        let dst_v_base = dst_k_base + plane_elems;
        layer_kv_slab[dst_k_base..dst_k_base + kv_dim]
            .copy_from_slice(&scratch.tree_k[src_base..src_base + kv_dim]);
        layer_kv_slab[dst_v_base..dst_v_base + kv_dim]
            .copy_from_slice(&scratch.tree_v[src_base..src_base + kv_dim]);
    }
    Ok(())
}

/// Full-vector RMSNorm (`F32` or `F16` scale weights directly from `WeightArena`).
pub fn rmsnorm_hidden_f32(
    x: &[f32],
    weight: &DeviceTensorBinding,
    out: &mut [f32],
    num_tokens: usize,
    hidden_size: usize,
    eps: f32,
) -> KernelResult<()> {
    if weight.shape.numel() != hidden_size {
        return Err(KernelError::InvalidDimension(
            "RMSNorm weight != hidden_size",
        ));
    }
    let raw_w = unsafe {
        std::slice::from_raw_parts(weight.view.device_ptr as *const u8, weight.view.byte_len)
    };
    for t in 0..num_tokens {
        let row = &x[t * hidden_size..(t + 1) * hidden_size];
        let dst = &mut out[t * hidden_size..(t + 1) * hidden_size];
        let sum_sq: f32 = row.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0f32 / (sum_sq / (hidden_size as f32) + eps).sqrt();
        match weight.view.dtype {
            DType::F32 => {
                let w: &[f32] = bytemuck::cast_slice(raw_w);
                for i in 0..hidden_size {
                    dst[i] = row[i] * inv_rms * w[i];
                }
            }
            DType::F16 => {
                let w: &[f16] = bytemuck::cast_slice(raw_w);
                for i in 0..hidden_size {
                    dst[i] = row[i] * inv_rms * w[i].to_f32();
                }
            }
            _ => {
                return Err(KernelError::InvalidDimension(
                    "RMSNorm weight must be F32 or F16",
                ))
            }
        }
    }
    Ok(())
}

/// Split-half NeoX/Llama/Qwen Rotary Position Embedding applied in-place after Q/K bias addition.
pub fn rope_in_place_f32(
    qk: &mut [f32],
    positions: &[u32],
    num_heads: usize,
    head_dim: usize,
    rope_theta: f32,
) -> KernelResult<()> {
    if positions.is_empty() || num_heads == 0 {
        return Ok(());
    }
    let half = head_dim / 2;
    let mut inv_freq_stack = [0.0f32; 128];
    let mut inv_freq_heap;
    let inv_freq: &mut [f32] = if half <= 128 {
        &mut inv_freq_stack[..half]
    } else {
        inv_freq_heap = vec![0.0f32; half];
        &mut inv_freq_heap[..half]
    };
    for (i, slot) in inv_freq.iter_mut().enumerate() {
        let exponent = (2.0f32 * (i as f32)) / (head_dim as f32);
        *slot = rope_theta.powf(-exponent);
    }

    let mut sin_stack = [0.0f32; 128];
    let mut cos_stack = [0.0f32; 128];
    let mut sin_heap;
    let mut cos_heap;
    let (sin_buf, cos_buf): (&mut [f32], &mut [f32]) = if half <= 128 {
        (&mut sin_stack[..half], &mut cos_stack[..half])
    } else {
        sin_heap = vec![0.0f32; half];
        cos_heap = vec![0.0f32; half];
        (&mut sin_heap[..half], &mut cos_heap[..half])
    };

    for (tok_idx, &pos_u32) in positions.iter().enumerate() {
        let pos = pos_u32 as f32;
        for i in 0..half {
            let (sin_a, cos_a) = (pos * inv_freq[i]).sin_cos();
            sin_buf[i] = sin_a;
            cos_buf[i] = cos_a;
        }
        for h in 0..num_heads {
            let base = (tok_idx * num_heads + h) * head_dim;
            let (first, second) = qk[base..base + head_dim].split_at_mut(half);
            for i in 0..half {
                let sin_a = sin_buf[i];
                let cos_a = cos_buf[i];
                let x0 = first[i];
                let x1 = second[i];
                first[i] = x0 * cos_a - x1 * sin_a;
                second[i] = x1 * cos_a + x0 * sin_a;
            }
        }
    }
    Ok(())
}
