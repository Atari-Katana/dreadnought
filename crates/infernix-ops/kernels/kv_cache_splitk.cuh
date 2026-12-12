// Single-pass and Split-K FlashDecoding kernels for quantized paged KV attention.

extern "C" __global__ void paged_softmax_attention_quant_kernel(
    const u16* __restrict__ q,
    const u8* __restrict__ k_data,
    const u8* __restrict__ v_data,
    const u8* __restrict__ k_scale,
    const u8* __restrict__ v_scale,
    const int* __restrict__ page_table,
    const float* __restrict__ sink_logits,
    u16* __restrict__ out,
    u32 q_tokens,
    u32 past_len,
    u32 n_heads,
    u32 n_kv_heads,
    u32 head_dim,
    float scale,
    u32 sliding_window,
    u32 storage,
    const int* __restrict__ pos_ptr
) {
    __shared__ __align__(16) float bf16p_smem[KV_QUANT_WARPS][256];

    u32 warp_local = threadIdx.x >> 5;
    u64 warp_id = ((u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x) >> 5;
    u64 total_warps = (u64)q_tokens * (u64)n_heads;
    int lane = (int)(threadIdx.x & 31u);
    if (warp_id >= total_warps) {
        return;
    }

    u32 qt = (u32)(warp_id / (u64)n_heads);
    u32 qh = (u32)(warp_id % (u64)n_heads);
    u32 kv_h = qh / (n_heads / n_kv_heads);
    u32 eff_past = (pos_ptr != nullptr) ? (u32)(*pos_ptr) : past_len;
    u32 q_pos = eff_past + qt;

    u32 kv_begin = 0u;
    if (sliding_window > 0u && q_pos + 1u > sliding_window) {
        kv_begin = q_pos + 1u - sliding_window;
    }
    u32 kv_end = q_pos + 1u;

    const u16* q_vec = q + ((u64)qt * (u64)n_heads + (u64)qh) * (u64)head_dim;
    float q_reg[8];
    float out_reg[8];
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {
        u32 d = (u32)lane + i * 32u;
        q_reg[i] = (d < head_dim) ? bf16_to_f32(q_vec[d]) : 0.0f;
        out_reg[i] = 0.0f;
    }

    if (storage >= 1u && storage <= 6u) {
        normalized_hadamard_d256_inplace(q_reg, lane);
    }

    float m_val = INFERNIX_NEG_INF;
    float l_val = 0.0f;
    if (sink_logits != nullptr) {
        m_val = sink_logits[qh];
        l_val = 1.0f;
    }

    paged_quant_attend_range(
        q_reg, k_data, v_data, k_scale, v_scale, page_table, kv_begin, kv_end,
        kv_h, n_kv_heads, head_dim, scale, storage, lane, bf16p_smem[warp_local],
        m_val, l_val, out_reg
    );

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out_reg[i] *= inv_l;
    }
    if (storage >= 3u && storage <= 6u) {
        normalized_hadamard_d256_inplace(out_reg, lane);
    }

    u16* out_vec = out + ((u64)qt * (u64)n_heads + (u64)qh) * (u64)head_dim;
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {
        u32 d = (u32)lane + i * 32u;
        if (d < head_dim) {
            out_vec[d] = f32_to_bf16_rn(out_reg[i]);
        }
    }
}

extern "C" __global__ void paged_softmax_attention_quant_splitk_stage1_kernel(
    const u16* __restrict__ q,
    const u8* __restrict__ k_data,
    const u8* __restrict__ v_data,
    const u8* __restrict__ k_scale,
    const u8* __restrict__ v_scale,
    const int* __restrict__ page_table,
    const float* __restrict__ sink_logits,
    float* __restrict__ partial,
    u32 q_tokens,
    u32 past_len,
    u32 n_heads,
    u32 n_kv_heads,
    u32 head_dim,
    float scale,
    u32 sliding_window,
    u32 storage,
    u32 num_splits,
    const int* __restrict__ pos_ptr
) {
    __shared__ __align__(16) float bf16p_smem[KV_QUANT_WARPS][256];

    u32 warp_local = threadIdx.x >> 5;
    u64 warp_id = ((u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x) >> 5;
    u64 total_warps = (u64)q_tokens * (u64)n_heads * (u64)num_splits;
    int lane = (int)(threadIdx.x & 31u);
    if (warp_id >= total_warps) {
        return;
    }

    u32 sp = (u32)(warp_id % (u64)num_splits);
    u64 q_warp = warp_id / (u64)num_splits;
    u32 qt = (u32)(q_warp / (u64)n_heads);
    u32 qh = (u32)(q_warp % (u64)n_heads);
    u32 kv_h = qh / (n_heads / n_kv_heads);
    u32 eff_past = (pos_ptr != nullptr) ? (u32)(*pos_ptr) : past_len;
    u32 q_pos = eff_past + qt;

    u32 kv_begin = 0u;
    if (sliding_window > 0u && q_pos + 1u > sliding_window) {
        kv_begin = q_pos + 1u - sliding_window;
    }
    u32 kv_end = q_pos + 1u;
    u32 span = kv_end - kv_begin;
    u32 chunk = (span + num_splits - 1u) / num_splits;
    u32 c_begin = kv_begin + sp * chunk;
    u32 c_end = c_begin + chunk;
    if (c_end > kv_end) {
        c_end = kv_end;
    }

    const u16* q_vec = q + ((u64)qt * (u64)n_heads + (u64)qh) * (u64)head_dim;
    float q_reg[8];
    float out_reg[8];
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {
        u32 d = (u32)lane + i * 32u;
        q_reg[i] = (d < head_dim) ? bf16_to_f32(q_vec[d]) : 0.0f;
        out_reg[i] = 0.0f;
    }

    if (storage >= 1u && storage <= 6u) {
        normalized_hadamard_d256_inplace(q_reg, lane);
    }

    float m_val = INFERNIX_NEG_INF;
    float l_val = 0.0f;
    if (sp == 0u && sink_logits != nullptr) {
        m_val = sink_logits[qh];
        l_val = 1.0f;
    }

    if (c_begin < c_end) {
        paged_quant_attend_range(
            q_reg, k_data, v_data, k_scale, v_scale, page_table, c_begin, c_end,
            kv_h, n_kv_heads, head_dim, scale, storage, lane, bf16p_smem[warp_local],
            m_val, l_val, out_reg
        );
    }

    u64 p_base = warp_id * (u64)(head_dim + 2u);
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {
        u32 d = (u32)lane + i * 32u;
        if (d < head_dim) {
            partial[p_base + d] = out_reg[i];
        }
    }
    if (lane == 0) {
        partial[p_base + head_dim] = m_val;
        partial[p_base + head_dim + 1u] = l_val;
    }
}

extern "C" __global__ void paged_softmax_attention_quant_splitk_combine_kernel(
    const float* __restrict__ partial,
    u16* __restrict__ out,
    u32 q_tokens,
    u32 n_heads,
    u32 head_dim,
    u32 storage,
    u32 num_splits
) {
    u64 q_warp = ((u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x) >> 5;
    int lane = (int)(threadIdx.x & 31u);
    if (q_warp >= (u64)q_tokens * (u64)n_heads) {
        return;
    }

    u64 stride = (u64)(head_dim + 2u);
    u64 warp_base = q_warp * (u64)num_splits * stride;

    float m_global = INFERNIX_NEG_INF;
    for (u32 sp = 0u; sp < num_splits; ++sp) {
        u64 p_base = warp_base + (u64)sp * stride;
        float l_sp = partial[p_base + head_dim + 1u];
        if (l_sp > 0.0f) {
            m_global = fmaxf(m_global, partial[p_base + head_dim]);
        }
    }

    float l_global = 0.0f;
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] = 0.0f;
    }

    for (u32 sp = 0u; sp < num_splits; ++sp) {
        u64 p_base = warp_base + (u64)sp * stride;
        float l_sp = partial[p_base + head_dim + 1u];
        if (l_sp <= 0.0f) {
            continue;
        }
        float m_sp = partial[p_base + head_dim];
        float w = (m_sp == m_global) ? 1.0f : expf(m_sp - m_global);
        l_global += l_sp * w;
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) {
            u32 d = (u32)lane + i * 32u;
            if (d < head_dim) {
                acc[i] += partial[p_base + d] * w;
            }
        }
    }

    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] *= inv_l;
    }
    if (storage >= 3u && storage <= 6u) {
        normalized_hadamard_d256_inplace(acc, lane);
    }

    u16* out_vec = out + q_warp * (u64)head_dim;
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {
        u32 d = (u32)lane + i * 32u;
        if (d < head_dim) {
            out_vec[d] = f32_to_bf16_rn(acc[i]);
        }
    }
}
