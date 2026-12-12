// P=64 Paged KV cache append and online-softmax GQA attention CUDA kernels.

struct __align__(16) AV128 {
    u32 w0;
    u32 w1;
    u32 w2;
    u32 w3;
};

__device__ __forceinline__ void paged_bf16_attend_range(
    const float (&q_reg)[8],
    const u16* __restrict__ k_cache,
    const u16* __restrict__ v_cache,
    const int* __restrict__ page_table,
    u32 kv_begin,
    u32 kv_end,
    u32 kv_h,
    u32 n_kv_heads,
    u32 head_dim,
    float scale,
    u32 lane,
    float& m_val,
    float& l_val,
    float (&out_reg)[8]
) {
    if (kv_begin >= kv_end) {
        return;
    }
    const bool vec8 = (head_dim == 256u);
    u32 first_page = kv_begin >> 6;
    u32 last_page = (kv_end - 1u) >> 6;

    for (u32 page_idx = first_page; page_idx <= last_page; ++page_idx) {
        int phys_page = (lane == 0u) ? page_table[page_idx] : 0;
        phys_page = warp_broadcast_i32(phys_page, 0);
        if (phys_page < 0) {
            continue;
        }
        u32 p_start = (page_idx == first_page) ? (kv_begin & 63u) : 0u;
        u32 p_end = (page_idx == last_page) ? ((kv_end - 1u) & 63u) + 1u : 64u;
        u64 page_head_base = ((u64)phys_page * (u64)n_kv_heads + (u64)kv_h) * 64ull;

        for (u32 slot = p_start; slot < p_end; ++slot) {
            u64 kv_base = (page_head_base + (u64)slot) * (u64)head_dim;
            float qk = 0.0f;
            if (vec8) {
                AV128 kv = ((const AV128*)(k_cache + kv_base))[lane];
                qk += q_reg[0] * bf16_lo_to_f32(kv.w0) + q_reg[1] * bf16_hi_to_f32(kv.w0);
                qk += q_reg[2] * bf16_lo_to_f32(kv.w1) + q_reg[3] * bf16_hi_to_f32(kv.w1);
                qk += q_reg[4] * bf16_lo_to_f32(kv.w2) + q_reg[5] * bf16_hi_to_f32(kv.w2);
                qk += q_reg[6] * bf16_lo_to_f32(kv.w3) + q_reg[7] * bf16_hi_to_f32(kv.w3);
            } else {
                #pragma unroll
                for (u32 i = 0u; i < 8u; ++i) {
                    u32 d = lane + i * 32u;
                    if (d < head_dim) {
                        qk += q_reg[i] * bf16_to_f32(k_cache[kv_base + d]);
                    }
                }
            }
            qk = warp_broadcast_f32(warp_reduce_sum(qk) * scale, 0);

            float m_new = fmaxf(m_val, qk);
            float alpha = (m_val == INFERNIX_NEG_INF) ? 0.0f : expf(m_val - m_new);
            float beta = expf(qk - m_new);
            l_val = l_val * alpha + beta;
            m_val = m_new;

            if (vec8) {
                AV128 vv = ((const AV128*)(v_cache + kv_base))[lane];
                out_reg[0] = out_reg[0] * alpha + beta * bf16_lo_to_f32(vv.w0);
                out_reg[1] = out_reg[1] * alpha + beta * bf16_hi_to_f32(vv.w0);
                out_reg[2] = out_reg[2] * alpha + beta * bf16_lo_to_f32(vv.w1);
                out_reg[3] = out_reg[3] * alpha + beta * bf16_hi_to_f32(vv.w1);
                out_reg[4] = out_reg[4] * alpha + beta * bf16_lo_to_f32(vv.w2);
                out_reg[5] = out_reg[5] * alpha + beta * bf16_hi_to_f32(vv.w2);
                out_reg[6] = out_reg[6] * alpha + beta * bf16_lo_to_f32(vv.w3);
                out_reg[7] = out_reg[7] * alpha + beta * bf16_hi_to_f32(vv.w3);
            } else {
                #pragma unroll
                for (u32 i = 0u; i < 8u; ++i) {
                    u32 d = lane + i * 32u;
                    float v_d = (d < head_dim) ? bf16_to_f32(v_cache[kv_base + d]) : 0.0f;
                    out_reg[i] = out_reg[i] * alpha + beta * v_d;
                }
            }
        }
    }
}

__device__ __forceinline__ void load_q_bf16_regs(
    const u16* __restrict__ q_vec,
    u32 head_dim,
    u32 lane,
    float (&q_reg)[8],
    float (&out_reg)[8]
) {
    if (head_dim == 256u) {
        AV128 qv = ((const AV128*)q_vec)[lane];
        q_reg[0] = bf16_lo_to_f32(qv.w0);
        q_reg[1] = bf16_hi_to_f32(qv.w0);
        q_reg[2] = bf16_lo_to_f32(qv.w1);
        q_reg[3] = bf16_hi_to_f32(qv.w1);
        q_reg[4] = bf16_lo_to_f32(qv.w2);
        q_reg[5] = bf16_hi_to_f32(qv.w2);
        q_reg[6] = bf16_lo_to_f32(qv.w3);
        q_reg[7] = bf16_hi_to_f32(qv.w3);
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) {
            out_reg[i] = 0.0f;
        }
    } else {
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) {
            u32 d = lane + i * 32u;
            q_reg[i] = (d < head_dim) ? bf16_to_f32(q_vec[d]) : 0.0f;
            out_reg[i] = 0.0f;
        }
    }
}

__device__ __forceinline__ void store_out_bf16_regs(
    u16* __restrict__ out_vec,
    u32 head_dim,
    u32 lane,
    float inv_l,
    const float (&acc)[8]
) {
    if (head_dim == 256u) {
        AV128 ov;
        ov.w0 = f32x2_to_bf16x2(acc[0] * inv_l, acc[1] * inv_l);
        ov.w1 = f32x2_to_bf16x2(acc[2] * inv_l, acc[3] * inv_l);
        ov.w2 = f32x2_to_bf16x2(acc[4] * inv_l, acc[5] * inv_l);
        ov.w3 = f32x2_to_bf16x2(acc[6] * inv_l, acc[7] * inv_l);
        ((AV128*)out_vec)[lane] = ov;
    } else {
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) {
            u32 d = lane + i * 32u;
            if (d < head_dim) {
                out_vec[d] = f32_to_bf16_rn(acc[i] * inv_l);
            }
        }
    }
}

extern "C" __global__ void kv_cache_append_bf16_kernel(
    const u16* __restrict__ k_in,
    const u16* __restrict__ v_in,
    u16* __restrict__ k_cache,
    u16* __restrict__ v_cache,
    const int* __restrict__ page_table,
    u32 start_pos,
    u32 tokens,
    u32 n_kv_heads,
    u32 head_dim,
    const int* __restrict__ pos_ptr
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

    u32 eff_pos = (pos_ptr != nullptr) ? (u32)(*pos_ptr) : start_pos;
    u32 seq_pos = eff_pos + t;
    int phys_page = page_table[seq_pos >> 6];
    if (phys_page < 0) {
        return;
    }
    u64 dst_idx = (((u64)phys_page * (u64)n_kv_heads + h) * 64u + (seq_pos & 63u)) * (u64)head_dim + d;
    k_cache[dst_idx] = k_in[idx];
    v_cache[dst_idx] = v_in[idx];
}

extern "C" __global__ void kv_cache_append_bf16_vec8_kernel(
    const u16* __restrict__ k_in,
    const u16* __restrict__ v_in,
    u16* __restrict__ k_cache,
    u16* __restrict__ v_cache,
    const int* __restrict__ page_table,
    u32 start_pos,
    u32 tokens,
    u32 n_kv_heads,
    u32 head_dim,
    const int* __restrict__ pos_ptr
) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u32 hd_vec = head_dim >> 3;
    u64 total_vec = (u64)tokens * (u64)n_kv_heads * (u64)hd_vec;
    if (idx >= total_vec) {
        return;
    }

    u32 dv = (u32)(idx % (u64)hd_vec);
    u64 rem = idx / (u64)hd_vec;
    u32 h = (u32)(rem % (u64)n_kv_heads);
    u32 t = (u32)(rem / (u64)n_kv_heads);

    u32 eff_pos = (pos_ptr != nullptr) ? (u32)(*pos_ptr) : start_pos;
    u32 seq_pos = eff_pos + t;
    int phys_page = page_table[seq_pos >> 6];
    if (phys_page < 0) {
        return;
    }
    u64 dst_vec = (((u64)phys_page * (u64)n_kv_heads + h) * 64u + (seq_pos & 63u)) * (u64)hd_vec + dv;
    ((AV128*)k_cache)[dst_vec] = ((const AV128*)k_in)[idx];
    ((AV128*)v_cache)[dst_vec] = ((const AV128*)v_in)[idx];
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
    u32 sliding_window,
    const int* __restrict__ pos_ptr
) {
    u32 warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    u32 lane = threadIdx.x & 31u;
    if (warp_id >= q_tokens * n_heads) {
        return;
    }

    u32 qt = warp_id / n_heads;
    u32 qh = warp_id % n_heads;
    u32 kv_h = qh / (n_heads / n_kv_heads);
    u32 eff_past = (pos_ptr != nullptr) ? (u32)(*pos_ptr) : past_len;
    u32 q_pos = eff_past + qt;

    u32 kv_begin = 0u;
    if (sliding_window > 0u && q_pos + 1u > sliding_window) {
        kv_begin = q_pos + 1u - sliding_window;
    }
    u32 kv_end = q_pos + 1u;

    const u16* q_vec = q + ((u64)qt * (u64)n_heads + qh) * (u64)head_dim;
    float q_reg[8];
    float out_reg[8];
    load_q_bf16_regs(q_vec, head_dim, lane, q_reg, out_reg);

    float m_val = INFERNIX_NEG_INF;
    float l_val = 0.0f;
    if (sink_logits != nullptr) {
        m_val = sink_logits[qh];
        l_val = 1.0f;
    }

    paged_bf16_attend_range(
        q_reg, k_cache, v_cache, page_table, kv_begin, kv_end,
        kv_h, n_kv_heads, head_dim, scale, lane, m_val, l_val, out_reg
    );

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    u16* out_vec = out + ((u64)qt * (u64)n_heads + qh) * (u64)head_dim;
    store_out_bf16_regs(out_vec, head_dim, lane, inv_l, out_reg);
}

extern "C" __global__ void paged_softmax_attention_bf16_splitk_stage1_kernel(
    const u16* __restrict__ q,
    const u16* __restrict__ k_cache,
    const u16* __restrict__ v_cache,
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
    u32 num_splits,
    const int* __restrict__ pos_ptr
) {
    u64 warp_id = ((u64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    u32 lane = threadIdx.x & 31u;
    u64 total_warps = (u64)q_tokens * (u64)n_heads * (u64)num_splits;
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

    const u16* q_vec = q + ((u64)qt * (u64)n_heads + qh) * (u64)head_dim;
    float q_reg[8];
    float out_reg[8];
    load_q_bf16_regs(q_vec, head_dim, lane, q_reg, out_reg);

    float m_val = INFERNIX_NEG_INF;
    float l_val = 0.0f;
    if (sp == 0u && sink_logits != nullptr) {
        m_val = sink_logits[qh];
        l_val = 1.0f;
    }

    if (c_begin < c_end) {
        paged_bf16_attend_range(
            q_reg, k_cache, v_cache, page_table, c_begin, c_end,
            kv_h, n_kv_heads, head_dim, scale, lane, m_val, l_val, out_reg
        );
    }

    u64 p_base = warp_id * (u64)(head_dim + 2u);
    if (head_dim == 256u) {
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) {
            partial[p_base + lane * 8u + i] = out_reg[i];
        }
    } else {
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) {
            u32 d = lane + i * 32u;
            if (d < head_dim) {
                partial[p_base + d] = out_reg[i];
            }
        }
    }
    if (lane == 0u) {
        partial[p_base + head_dim] = m_val;
        partial[p_base + head_dim + 1u] = l_val;
    }
}

extern "C" __global__ void paged_softmax_attention_bf16_splitk_combine_kernel(
    const float* __restrict__ partial,
    u16* __restrict__ out,
    u32 q_tokens,
    u32 n_heads,
    u32 head_dim,
    u32 num_splits
) {
    u64 q_warp = ((u64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    u32 lane = threadIdx.x & 31u;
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
    for (u32 i = 0u; i < 8u; ++i) {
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
        if (head_dim == 256u) {
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) {
                acc[i] += partial[p_base + lane * 8u + i] * w;
            }
        } else {
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) {
                u32 d = lane + i * 32u;
                if (d < head_dim) {
                    acc[i] += partial[p_base + d] * w;
                }
            }
        }
    }

    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    u16* out_vec = out + q_warp * (u64)head_dim;
    store_out_bf16_regs(out_vec, head_dim, lane, inv_l, acc);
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
    if (warp_global >= n_tokens * n_heads) {
        return;
    }
    u32 qt = warp_global / n_heads;
    u32 qh = warp_global % n_heads;
    u64 q_base = ((u64)qt * n_heads + qh) * head_dim;

    float q_reg[8];
    float out_reg[8];
    load_q_bf16_regs(q + q_base, head_dim, lane, q_reg, out_reg);
    const bool vec8 = (head_dim == 256u);

    float m_val = INFERNIX_NEG_INF;
    float l_val = 0.0f;
    for (u32 j = 0u; j < n_tokens; ++j) {
        u64 kv_base = ((u64)j * n_heads + qh) * head_dim;
        float qk = 0.0f;
        if (vec8) {
            AV128 kv = ((const AV128*)(k + kv_base))[lane];
            qk += q_reg[0] * bf16_lo_to_f32(kv.w0) + q_reg[1] * bf16_hi_to_f32(kv.w0);
            qk += q_reg[2] * bf16_lo_to_f32(kv.w1) + q_reg[3] * bf16_hi_to_f32(kv.w1);
            qk += q_reg[4] * bf16_lo_to_f32(kv.w2) + q_reg[5] * bf16_hi_to_f32(kv.w2);
            qk += q_reg[6] * bf16_lo_to_f32(kv.w3) + q_reg[7] * bf16_hi_to_f32(kv.w3);
        } else {
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) {
                u32 d = lane + i * 32u;
                if (d < head_dim) {
                    qk += q_reg[i] * bf16_to_f32(k[kv_base + d]);
                }
            }
        }
        qk = warp_broadcast_f32(warp_reduce_sum(qk) * scale, 0);
        float m_new = fmaxf(m_val, qk);
        float alpha = (m_val == INFERNIX_NEG_INF) ? 0.0f : expf(m_val - m_new);
        float beta = expf(qk - m_new);
        l_val = l_val * alpha + beta;
        m_val = m_new;
        if (vec8) {
            AV128 vv = ((const AV128*)(v + kv_base))[lane];
            out_reg[0] = out_reg[0] * alpha + beta * bf16_lo_to_f32(vv.w0);
            out_reg[1] = out_reg[1] * alpha + beta * bf16_hi_to_f32(vv.w0);
            out_reg[2] = out_reg[2] * alpha + beta * bf16_lo_to_f32(vv.w1);
            out_reg[3] = out_reg[3] * alpha + beta * bf16_hi_to_f32(vv.w1);
            out_reg[4] = out_reg[4] * alpha + beta * bf16_lo_to_f32(vv.w2);
            out_reg[5] = out_reg[5] * alpha + beta * bf16_hi_to_f32(vv.w2);
            out_reg[6] = out_reg[6] * alpha + beta * bf16_lo_to_f32(vv.w3);
            out_reg[7] = out_reg[7] * alpha + beta * bf16_hi_to_f32(vv.w3);
        } else {
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) {
                u32 d = lane + i * 32u;
                float vd = (d < head_dim) ? bf16_to_f32(v[kv_base + d]) : 0.0f;
                out_reg[i] = out_reg[i] * alpha + beta * vd;
            }
        }
    }

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    store_out_bf16_regs(out + q_base, head_dim, lane, inv_l, out_reg);
}
