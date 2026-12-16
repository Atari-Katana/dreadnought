// CUDA kernels for Activation Beacon Q-only 1D RoPE, stepwise-expansion GQA attention,
// and race-free two-pass staged P=64 paged KV-cache compaction across arbitrary plane byte widths.

struct __align__(16) BAV128 {
    u32 w0;
    u32 w1;
    u32 w2;
    u32 w3;
};

__device__ __forceinline__ int beacon_warp_broadcast_i32(int v, int src) {
    return __shfl_sync(0xffffffffu, v, src);
}

__device__ __forceinline__ float beacon_warp_broadcast_f32(float v, int src) {
    return __shfl_sync(0xffffffffu, v, src);
}

// Applies 1D RoPE strictly to Q vectors, leaving beacon K keys in RoPE-free latent space.
extern "C" __global__ void rope_1d_q_only_bf16_kernel(
    const int* __restrict__ positions,
    u16* __restrict__ q,
    u32 tokens,
    u32 q_heads,
    u32 head_dim,
    u32 rotary_dim,
    float theta
) {
    u32 half = rotary_dim >> 1;
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total_pairs = (u64)tokens * (u64)half;
    if (idx >= total_pairs) {
        return;
    }

    u32 p = (u32)(idx % (u64)half);
    u32 t = (u32)(idx / (u64)half);

    float pos = (float)positions[t];
    float inv_freq = powf(theta, -(float)(2u * p) / (float)rotary_dim);
    float s, c;
    sincosf(pos * inv_freq, &s, &c);

    u16* q_t = q + (u64)t * (u64)q_heads * (u64)head_dim + p;
    for (u32 h = 0u; h < q_heads; ++h) {
        u16* base = q_t + (u64)h * (u64)head_dim;
        float x0 = bf16_to_f32(base[0]);
        float x1 = bf16_to_f32(base[half]);
        base[0] = f32_to_bf16_rn(x0 * c - x1 * s);
        base[half] = f32_to_bf16_rn(x1 * c + x0 * s);
    }
}

__device__ __forceinline__ void beacon_bf16_attend_range(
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
        phys_page = beacon_warp_broadcast_i32(phys_page, 0);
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
                BAV128 kv = ((const BAV128*)(k_cache + kv_base))[lane];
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
            qk = beacon_warp_broadcast_f32(warp_reduce_sum(qk) * scale, 0);

            float m_new = fmaxf(m_val, qk);
            float alpha = (m_val == INFERNIX_NEG_INF) ? 0.0f : expf(m_val - m_new);
            float beta = expf(qk - m_new);
            l_val = l_val * alpha + beta;
            m_val = m_new;

            if (vec8) {
                BAV128 vv = ((const BAV128*)(v_cache + kv_base))[lane];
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

// Stepwise-expansion GQA for `beacon_count` beacon queries placed immediately after `raw_len`.
// Beacon `qt` attends to:
//   1) accumulated prefix beacons `[0, prev_beacons)` + stepwise raw `[prev_beacons, prev_beacons + raw_end)`,
//   2) causal beacons of the current interval `[prev_beacons + raw_len, prev_beacons + raw_len + qt + 1)`.
extern "C" __global__ void beacon_stepwise_attention_bf16_kernel(
    const u16* __restrict__ q,
    const u16* __restrict__ k_cache,
    const u16* __restrict__ v_cache,
    const int* __restrict__ page_table,
    u16* __restrict__ out,
    u32 prev_beacons,
    u32 raw_len,
    u32 beacon_count,
    u32 ratio,
    u32 n_heads,
    u32 n_kv_heads,
    u32 head_dim,
    float scale
) {
    u64 warp_id = ((u64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    u32 lane = threadIdx.x & 31u;
    if (warp_id >= (u64)beacon_count * (u64)n_heads) {
        return;
    }

    u32 qt = (u32)(warp_id / (u64)n_heads);
    u32 qh = (u32)(warp_id % (u64)n_heads);
    u32 kv_h = qh / (n_heads / n_kv_heads);

    const u16* q_vec = q + ((u64)qt * (u64)n_heads + qh) * (u64)head_dim;
    float q_reg[8];
    float out_reg[8];
    if (head_dim == 256u) {
        BAV128 qv = ((const BAV128*)q_vec)[lane];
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

    u32 step_raw = (qt + 1u) * ratio;
    u32 raw_end = (qt + 1u == beacon_count || step_raw > raw_len) ? raw_len : step_raw;

    float m_val = INFERNIX_NEG_INF;
    float l_val = 0.0f;

    beacon_bf16_attend_range(
        q_reg, k_cache, v_cache, page_table,
        0u, prev_beacons + raw_end,
        kv_h, n_kv_heads, head_dim, scale, lane, m_val, l_val, out_reg
    );

    u32 cur_base = prev_beacons + raw_len;
    beacon_bf16_attend_range(
        q_reg, k_cache, v_cache, page_table,
        cur_base, cur_base + qt + 1u,
        kv_h, n_kv_heads, head_dim, scale, lane, m_val, l_val, out_reg
    );

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    u16* out_vec = out + ((u64)qt * (u64)n_heads + qh) * (u64)head_dim;
    if (head_dim == 256u) {
        BAV128 ov;
        ov.w0 = f32x2_to_bf16x2(out_reg[0] * inv_l, out_reg[1] * inv_l);
        ov.w1 = f32x2_to_bf16x2(out_reg[2] * inv_l, out_reg[3] * inv_l);
        ov.w2 = f32x2_to_bf16x2(out_reg[4] * inv_l, out_reg[5] * inv_l);
        ov.w3 = f32x2_to_bf16x2(out_reg[6] * inv_l, out_reg[7] * inv_l);
        ((BAV128*)out_vec)[lane] = ov;
    } else {
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) {
            u32 d = lane + i * 32u;
            if (d < head_dim) {
                out_vec[d] = f32_to_bf16_rn(out_reg[i] * inv_l);
            }
        }
    }
}

extern "C" __global__ void kv_cache_stage_read_bytes_kernel(
    const u8* __restrict__ plane,
    const int* __restrict__ page_table,
    u8* __restrict__ stage_out,
    u32 src_start,
    u32 count,
    u32 n_kv_heads,
    u32 slot_bytes
) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = (u64)count * (u64)n_kv_heads * (u64)slot_bytes;
    if (idx >= total) {
        return;
    }
    u32 b = (u32)(idx % (u64)slot_bytes);
    u64 rem = idx / (u64)slot_bytes;
    u32 h = (u32)(rem % (u64)n_kv_heads);
    u32 s = (u32)(rem / (u64)n_kv_heads);

    u32 seq_pos = src_start + s;
    int phys_page = page_table[seq_pos >> 6];
    if (phys_page < 0) {
        return;
    }
    u64 src_idx = (((u64)phys_page * (u64)n_kv_heads + (u64)h) * 64ull + (u64)(seq_pos & 63u)) * (u64)slot_bytes + (u64)b;
    stage_out[idx] = plane[src_idx];
}

extern "C" __global__ void kv_cache_stage_write_bytes_kernel(
    const u8* __restrict__ stage_in,
    const int* __restrict__ page_table,
    u8* __restrict__ plane,
    u32 dst_start,
    u32 count,
    u32 n_kv_heads,
    u32 slot_bytes
) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = (u64)count * (u64)n_kv_heads * (u64)slot_bytes;
    if (idx >= total) {
        return;
    }
    u32 b = (u32)(idx % (u64)slot_bytes);
    u64 rem = idx / (u64)slot_bytes;
    u32 h = (u32)(rem % (u64)n_kv_heads);
    u32 s = (u32)(rem / (u64)n_kv_heads);

    u32 seq_pos = dst_start + s;
    int phys_page = page_table[seq_pos >> 6];
    if (phys_page < 0) {
        return;
    }
    u64 dst_idx = (((u64)phys_page * (u64)n_kv_heads + (u64)h) * 64ull + (u64)(seq_pos & 63u)) * (u64)slot_bytes + (u64)b;
    plane[dst_idx] = stage_in[idx];
}
