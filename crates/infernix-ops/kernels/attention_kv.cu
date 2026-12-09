// P=64 Paged KV cache append and online-softmax GQA attention CUDA kernels.

extern "C" __global__ void kv_cache_append_bf16_kernel(
    const u16* __restrict__ k_in,
    const u16* __restrict__ v_in,
    u16* __restrict__ k_cache,
    u16* __restrict__ v_cache,
    const int* __restrict__ page_table,
    u32 start_pos,
    u32 tokens,
    u32 n_kv_heads,
    u32 head_dim
) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = (u64)tokens * (u64)n_kv_heads * (u64)head_dim;
    if (idx >= total) {
        return;
    }

    u32 d = (u32)(idx % (u64)head_dim);
    u64 rem = idx / (u64)head_dim;
    u32 h = (u32)(rem % (u64)n_kv_heads);
    u32 t = (u32)(rem / (u64)n_kv_heads);

    u32 seq_pos = start_pos + t;
    u32 page_idx = seq_pos >> 6;
    u32 slot = seq_pos & 63u;
    int phys_page = page_table[page_idx];
    if (phys_page < 0) {
        return;
    }
    u64 dst_idx = (((u64)phys_page * (u64)n_kv_heads + h) * 64u + slot) * (u64)head_dim + d;
    k_cache[dst_idx] = k_in[idx];
    v_cache[dst_idx] = v_in[idx];
}

extern "C" __global__ void paged_softmax_attention_bf16_kernel(
    const u16* __restrict__ q,
    const u16* __restrict__ k_cache,
    const u16* __restrict__ v_cache,
    const int* __restrict__ page_table,
    const float* __restrict__ sink_logits,
    u16* __restrict__ out,
    u32 q_tokens,
    u32 past_len,
    u32 n_heads,
    u32 n_kv_heads,
    u32 head_dim,
    float scale,
    u32 sliding_window
) {
    // One warp (32 lanes) handles one (q_token, q_head) pair cleanly, supporting head_dim <= 256.
    u32 warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    u32 lane = threadIdx.x & 31u;
    if (warp_id >= q_tokens * n_heads) {
        return;
    }

    u32 qt = warp_id / n_heads;
    u32 qh = warp_id % n_heads;
    u32 kv_h = qh / (n_heads / n_kv_heads);
    u32 q_pos = past_len + qt;

    u32 kv_begin = 0u;
    if (sliding_window > 0u && q_pos + 1u > sliding_window) {
        kv_begin = q_pos + 1u - sliding_window;
    }
    u32 kv_end = q_pos + 1u;

    const u16* q_vec = q + ((u64)qt * (u64)n_heads + qh) * (u64)head_dim;

    float q_reg[8];
    float out_reg[8];
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {
        u32 d = lane + i * 32u;
        q_reg[i] = (d < head_dim) ? bf16_to_f32(q_vec[d]) : 0.0f;
        out_reg[i] = 0.0f;
    }

    float m_val = INFERNIX_NEG_INF;
    float l_val = 0.0f;
    if (sink_logits != nullptr) {
        m_val = sink_logits[qh];
        l_val = 1.0f;
    }

    for (u32 kv_pos = kv_begin; kv_pos < kv_end; ++kv_pos) {
        int phys_page = page_table[kv_pos >> 6];
        u32 slot = kv_pos & 63u;
        u64 kv_base = (((u64)phys_page * (u64)n_kv_heads + kv_h) * 64u + slot) * (u64)head_dim;

        float qk = 0.0f;
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) {
            u32 d = lane + i * 32u;
            if (d < head_dim) {
                qk += q_reg[i] * bf16_to_f32(k_cache[kv_base + d]);
            }
        }
        qk = warp_broadcast_f32(warp_reduce_sum(qk) * scale, 0);

        float m_new = fmaxf(m_val, qk);
        float alpha = (m_val == INFERNIX_NEG_INF) ? 0.0f : expf(m_val - m_new);
        float beta = expf(qk - m_new);

        l_val = l_val * alpha + beta;
        m_val = m_new;

        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) {
            u32 d = lane + i * 32u;
            float v_d = (d < head_dim) ? bf16_to_f32(v_cache[kv_base + d]) : 0.0f;
            out_reg[i] = out_reg[i] * alpha + beta * v_d;
        }
    }

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    u16* out_vec = out + ((u64)qt * (u64)n_heads + qh) * (u64)head_dim;
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {
        u32 d = lane + i * 32u;
        if (d < head_dim) {
            out_vec[d] = f32_to_bf16_rn(out_reg[i] * inv_l);
        }
    }
}

extern "C" __global__ void bidirectional_softmax_attention_bf16_kernel(
    const u16* __restrict__ q,
    const u16* __restrict__ k,
    const u16* __restrict__ v,
    u16* __restrict__ out,
    u32 n_tokens,
    u32 n_heads,
    u32 head_dim,
    float scale
) {
    u32 warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 total_warps = n_tokens * n_heads;
    if (warp_global >= total_warps) {
        return;
    }
    u32 qt = warp_global / n_heads;
    u32 qh = warp_global % n_heads;
    u64 q_base = ((u64)qt * n_heads + qh) * head_dim;

    float q_reg[8];
    float out_reg[8];
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {
        u32 d = lane + i * 32u;
        q_reg[i] = (d < head_dim) ? bf16_to_f32(q[q_base + d]) : 0.0f;
        out_reg[i] = 0.0f;
    }

    float m_val = INFERNIX_NEG_INF;
    float l_val = 0.0f;
    for (u32 j = 0u; j < n_tokens; ++j) {
        u64 kv_base = ((u64)j * n_heads + qh) * head_dim;
        float qk = 0.0f;
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) {
            u32 d = lane + i * 32u;
            if (d < head_dim) {
                qk += q_reg[i] * bf16_to_f32(k[kv_base + d]);
            }
        }
        qk = warp_broadcast_f32(warp_reduce_sum(qk) * scale, 0);
        float m_new = fmaxf(m_val, qk);
        float alpha = (m_val == INFERNIX_NEG_INF) ? 0.0f : expf(m_val - m_new);
        float beta = expf(qk - m_new);
        l_val = l_val * alpha + beta;
        m_val = m_new;
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) {
            u32 d = lane + i * 32u;
            float vd = (d < head_dim) ? bf16_to_f32(v[kv_base + d]) : 0.0f;
            out_reg[i] = out_reg[i] * alpha + beta * vd;
        }
    }

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    u16* out_vec = out + q_base;
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {
        u32 d = lane + i * 32u;
        if (d < head_dim) {
            out_vec[d] = f32_to_bf16_rn(out_reg[i] * inv_l);
        }
    }
}
