use crate::error::{KernelError, KernelResult};
use dreadnought_core::{PageId, PageRelocation};
use tokio_util::sync::CancellationToken;

/// Fused RMSNorm + Split-Half Rotary Position Embedding (exact mathematical twin of `fused_rmsnorm_rope_f32`).
#[allow(clippy::too_many_arguments)]
pub fn fused_rmsnorm_rope_f32(
    x: &[f32],
    norm_weight: &[f32],
    positions: &[u32],
    out: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    eps: f32,
    rope_theta: f32,
) -> KernelResult<()> {
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(KernelError::InvalidDimension(
            "head_dim must be non-zero and even",
        ));
    }
    let num_tokens = positions.len();
    let expected_len = num_tokens * num_heads * head_dim;
    if x.len() != expected_len || out.len() != expected_len || norm_weight.len() != head_dim {
        return Err(KernelError::InvalidDimension(
            "buffer length mismatch in fused_rmsnorm_rope_f32",
        ));
    }
    if num_tokens == 0 || num_heads == 0 {
        return Ok(());
    }
    let half_dim = head_dim / 2;
    let mut inv_freq_stack = [0.0f32; 128];
    let mut inv_freq_heap;
    let inv_freq: &mut [f32] = if half_dim <= 128 {
        &mut inv_freq_stack[..half_dim]
    } else {
        inv_freq_heap = vec![0.0f32; half_dim];
        &mut inv_freq_heap[..half_dim]
    };
    for (i, slot) in inv_freq.iter_mut().enumerate() {
        let exponent = (2.0f32 * (i as f32)) / (head_dim as f32);
        *slot = rope_theta.powf(-exponent);
    }

    let mut sin_stack = [0.0f32; 128];
    let mut cos_stack = [0.0f32; 128];
    let mut sin_heap;
    let mut cos_heap;
    let (sin_buf, cos_buf): (&mut [f32], &mut [f32]) = if half_dim <= 128 {
        (&mut sin_stack[..half_dim], &mut cos_stack[..half_dim])
    } else {
        sin_heap = vec![0.0f32; half_dim];
        cos_heap = vec![0.0f32; half_dim];
        (&mut sin_heap[..half_dim], &mut cos_heap[..half_dim])
    };

    let (w0_slice, w1_slice) = norm_weight.split_at(half_dim);
    for (tok_idx, &pos_u32) in positions.iter().enumerate() {
        let pos = pos_u32 as f32;
        for i in 0..half_dim {
            let (sin_a, cos_a) = (pos * inv_freq[i]).sin_cos();
            sin_buf[i] = sin_a;
            cos_buf[i] = cos_a;
        }
        for h in 0..num_heads {
            let base = (tok_idx * num_heads + h) * head_dim;
            let slice = &x[base..base + head_dim];
            let sum_sq: f32 = slice.iter().map(|&v| v * v).sum();
            let inv_rms = 1.0f32 / (sum_sq / (head_dim as f32) + eps).sqrt();
            let (x0_slice, x1_slice) = slice.split_at(half_dim);
            let (o0_slice, o1_slice) = out[base..base + head_dim].split_at_mut(half_dim);
            for i in 0..half_dim {
                let n0 = x0_slice[i] * inv_rms * w0_slice[i];
                let n1 = x1_slice[i] * inv_rms * w1_slice[i];
                let sin_a = sin_buf[i];
                let cos_a = cos_buf[i];
                o0_slice[i] = n0 * cos_a - n1 * sin_a;
                o1_slice[i] = n1 * cos_a + n0 * sin_a;
            }
        }
    }
    Ok(())
}

/// Fused SwiGLU MLP gate (`silu(gate) * up`).
pub fn fused_swiglu_f32(gate: &[f32], up: &[f32], out: &mut [f32]) -> KernelResult<()> {
    if gate.len() != up.len() || gate.len() != out.len() {
        return Err(KernelError::InvalidDimension("SwiGLU slice length mismatch"));
    }
    for ((&g, &u), dst) in gate.iter().zip(up.iter()).zip(out.iter_mut()) {
        let silu = g / (1.0f32 + (-g).exp());
        *dst = silu * u;
    }
    Ok(())
}

/// Applies packed `u32` FSM vocabulary bitmasks across `[num_rows, vocab_size]` logits in-place.
pub fn apply_vocab_bitmask_in_place(
    logits: &mut [f32],
    vocab_size: usize,
    bitmask_words: &[u32],
    stride_words: usize,
    row_to_mask_idx: &[Option<u32>],
) -> KernelResult<()> {
    let num_rows = row_to_mask_idx.len();
    if logits.len() != num_rows * vocab_size {
        return Err(KernelError::InvalidDimension(
            "logits shape mismatch in bitmask op",
        ));
    }
    for (row, &maybe_mask_row) in row_to_mask_idx.iter().enumerate() {
        let Some(mask_row) = maybe_mask_row else {
            continue;
        };
        let mask_base = (mask_row as usize) * stride_words;
        let words = &bitmask_words[mask_base..mask_base + stride_words];
        let row_logits = &mut logits[row * vocab_size..(row + 1) * vocab_size];
        for (tok, logit) in row_logits.iter_mut().enumerate() {
            let allowed = ((words[tok >> 5] >> (tok & 31)) & 1) == 1;
            if !allowed {
                *logit = f32::NEG_INFINITY;
            }
        }
    }
    Ok(())
}

/// Inputs for single-pass Grouped-Query Paged Prefix + 64-Bit Speculative Tree Attention.
pub struct PagedTreeAttentionParams<'a> {
    pub q: &'a [f32],
    pub kv_slab: &'a [f32],
    pub tree_k: &'a [f32],
    pub tree_v: &'a [f32],
    pub page_table: &'a [PageId],
    pub page_indptr: &'a [u32],
    pub prefix_lens: &'a [u32],
    pub tree_indptr: &'a [u32],
    pub causal_ancestor_mask: &'a [u64],
    pub tokens_per_page: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
}

/// Executes online-softmax Grouped-Query Attention across both `KvSlabAllocator` paged prefixes
/// AND packed 64-bit speculative `DraftTree` candidate branches in one unified pass.
pub fn paged_tree_attention_f32(
    params: &PagedTreeAttentionParams<'_>,
    out: &mut [f32],
) -> KernelResult<()> {
    let d_dim = params.head_dim;
    if params.num_kv_heads == 0 || !params.num_q_heads.is_multiple_of(params.num_kv_heads) {
        return Err(KernelError::InvalidDimension(
            "num_q_heads must be an integer multiple of num_kv_heads (GQA)",
        ));
    }
    let num_seqs = params.prefix_lens.len();
    let total_nodes = *params.tree_indptr.last().unwrap_or(&0) as usize;
    if out.len() != total_nodes * params.num_q_heads * d_dim {
        return Err(KernelError::InvalidDimension(
            "attention output buffer mismatch",
        ));
    }
    let gqa_group = params.num_q_heads / params.num_kv_heads;
    let sm_scale = 1.0f32 / (d_dim as f32).sqrt();
    let kv_stride = params.num_kv_heads * d_dim;
    let plane_elems = params.tokens_per_page * kv_stride;
    let page_stride = 2 * plane_elems;

    for seq_idx in 0..num_seqs {
        let prefix_len = params.prefix_lens[seq_idx] as usize;
        let pt_base = params.page_indptr[seq_idx] as usize;
        let tree_start = params.tree_indptr[seq_idx] as usize;
        let tree_end = params.tree_indptr[seq_idx + 1] as usize;
        let tree_count = tree_end - tree_start;
        let num_prefix_pages = if prefix_len == 0 {
            0
        } else {
            prefix_len.div_ceil(params.tokens_per_page)
        };

        for local_i in 0..tree_count {
            let global_node = tree_start + local_i;
            let my_mask = params.causal_ancestor_mask[global_node];

            for q_head in 0..params.num_q_heads {
                let kv_head = q_head / gqa_group;
                let head_off = kv_head * d_dim;
                let q_base = (global_node * params.num_q_heads + q_head) * d_dim;
                let q_vec = &params.q[q_base..q_base + d_dim];

                let mut m_i = f32::NEG_INFINITY;
                let mut l_i = 0.0f32;
                let acc_o = &mut out[q_base..q_base + d_dim];
                acc_o.fill(0.0);

                // Region A: Paged KV Prefix (page-by-page to hoist page_table & div/mod)
                for p_idx in 0..num_prefix_pages {
                    let page_id = params.page_table[pt_base + p_idx].0 as usize;
                    let page_head_base = page_id * page_stride + head_off;
                    let tokens_in_page =
                        (prefix_len - p_idx * params.tokens_per_page).min(params.tokens_per_page);
                    for slot in 0..tokens_in_page {
                        let k_base = page_head_base + slot * kv_stride;
                        let v_base = k_base + plane_elems;

                        let dot: f32 = q_vec
                            .iter()
                            .zip(&params.kv_slab[k_base..k_base + d_dim])
                            .map(|(&qv, &kv)| qv * kv)
                            .sum();
                        let score = dot * sm_scale;
                        let v_slice = &params.kv_slab[v_base..v_base + d_dim];
                        if score > m_i {
                            let alpha = (m_i - score).exp();
                            for (acc, &vv) in acc_o.iter_mut().zip(v_slice) {
                                *acc = (*acc) * alpha + vv;
                            }
                            l_i = l_i * alpha + 1.0;
                            m_i = score;
                        } else {
                            let p = (score - m_i).exp();
                            for (acc, &vv) in acc_o.iter_mut().zip(v_slice) {
                                *acc += p * vv;
                            }
                            l_i += p;
                        }
                    }
                }

                // Region B: 64-Bit Ancestor-Masked Speculative DraftTree Scratch (set-bit scan)
                let mut m = my_mask;
                while m != 0 {
                    let local_j = m.trailing_zeros() as usize;
                    m &= m - 1;
                    if local_j >= tree_count {
                        break;
                    }
                    let cand_node = tree_start + local_j;
                    let tk_base = cand_node * kv_stride + head_off;
                    let dot: f32 = q_vec
                        .iter()
                        .zip(&params.tree_k[tk_base..tk_base + d_dim])
                        .map(|(&qv, &kv)| qv * kv)
                        .sum();
                    let score = dot * sm_scale;
                    let v_slice = &params.tree_v[tk_base..tk_base + d_dim];
                    if score > m_i {
                        let alpha = (m_i - score).exp();
                        for (acc, &vv) in acc_o.iter_mut().zip(v_slice) {
                            *acc = (*acc) * alpha + vv;
                        }
                        l_i = l_i * alpha + 1.0;
                        m_i = score;
                    } else {
                        let p = (score - m_i).exp();
                        for (acc, &vv) in acc_o.iter_mut().zip(v_slice) {
                            *acc += p * vv;
                        }
                        l_i += p;
                    }
                }

                if l_i > 0.0 {
                    let inv_l = 1.0 / l_i;
                    for acc in acc_o.iter_mut() {
                        *acc *= inv_l;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Hardware VRAM page mover implementing `dreadnought_warden::PhysicalVramMover`.
pub struct SlabMemoryMover {
    #[cfg(feature = "cuda")]
    stream: Option<cudarc::driver::CudaStream>,
}

#[cfg(feature = "cuda")]
unsafe impl Send for SlabMemoryMover {}
#[cfg(feature = "cuda")]
unsafe impl Sync for SlabMemoryMover {}

impl SlabMemoryMover {
    pub fn new_host() -> Self {
        Self {
            #[cfg(feature = "cuda")]
            stream: None,
        }
    }

    #[cfg(feature = "cuda")]
    pub fn new_cuda(stream: cudarc::driver::CudaStream) -> Self {
        Self {
            stream: Some(stream),
        }
    }
}

impl dreadnought_warden::PhysicalVramMover for SlabMemoryMover {
    fn execute_page_relocations(
        &self,
        relocations: &[PageRelocation],
        cancel: &CancellationToken,
    ) -> dreadnought_core::Result<usize> {
        let mut moved = 0usize;
        for rel in relocations {
            if cancel.is_cancelled() {
                break;
            }
            #[cfg(feature = "cuda")]
            if let Some(ref stream) = self.stream {
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(
                        rel.dst_device_ptr,
                        rel.src_device_ptr,
                        rel.byte_len,
                        stream.stream,
                    )
                    .map_err(dreadnought_core::DreadnoughtError::CudaDriver)?;
                }
            } else {
                let _ = rel;
            }
            #[cfg(not(feature = "cuda"))]
            unsafe {
                std::ptr::copy_nonoverlapping(
                    rel.src_device_ptr as *const u8,
                    rel.dst_device_ptr as *mut u8,
                    rel.byte_len,
                );
            }
            moved += 1;
        }
        Ok(moved)
    }
}
