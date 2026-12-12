// Vectorized 4-byte (`u32`) paged KV attention fast paths for `Fp8E4M3Row256` and `Int8Group64`.
// Concatenated after `kv_cache_codecs.cuh` and before `kv_cache_quant.cu`.

#ifndef INFERNIX_KV_CACHE_FAST_CUH
#define INFERNIX_KV_CACHE_FAST_CUH

__device__ __forceinline__ void kv_perm_strided_to_contig(
    const float (&in_reg)[8],
    float (&out_c)[8],
    int lane
) {
    int src_r = lane >> 3;
    int base_l = (lane & 7) * 4;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int sl = base_l + k;
        float v0 = __shfl_sync(0xffffffffu, in_reg[0], sl);
        float v1 = __shfl_sync(0xffffffffu, in_reg[1], sl);
        float v2 = __shfl_sync(0xffffffffu, in_reg[2], sl);
        float v3 = __shfl_sync(0xffffffffu, in_reg[3], sl);
        out_c[k] = (src_r == 0) ? v0 : ((src_r == 1) ? v1 : ((src_r == 2) ? v2 : v3));
        float u0 = __shfl_sync(0xffffffffu, in_reg[4], sl);
        float u1 = __shfl_sync(0xffffffffu, in_reg[5], sl);
        float u2 = __shfl_sync(0xffffffffu, in_reg[6], sl);
        float u3 = __shfl_sync(0xffffffffu, in_reg[7], sl);
        out_c[4 + k] = (src_r == 0) ? u0 : ((src_r == 1) ? u1 : ((src_r == 2) ? u2 : u3));
    }
}

__device__ __forceinline__ void kv_perm_contig_to_strided(
    const float (&in_c)[8],
    float (&out_reg)[8],
    int lane
) {
    int ck = lane & 3;
    int l_lo = lane >> 2;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int sl = (r << 3) + l_lo;
        float x0 = __shfl_sync(0xffffffffu, in_c[0], sl);
        float x1 = __shfl_sync(0xffffffffu, in_c[1], sl);
        float x2 = __shfl_sync(0xffffffffu, in_c[2], sl);
        float x3 = __shfl_sync(0xffffffffu, in_c[3], sl);
        out_reg[r] = (ck == 0) ? x0 : ((ck == 1) ? x1 : ((ck == 2) ? x2 : x3));
        float y0 = __shfl_sync(0xffffffffu, in_c[4], sl);
        float y1 = __shfl_sync(0xffffffffu, in_c[5], sl);
        float y2 = __shfl_sync(0xffffffffu, in_c[6], sl);
        float y3 = __shfl_sync(0xffffffffu, in_c[7], sl);
        out_reg[4 + r] = (ck == 0) ? y0 : ((ck == 1) ? y1 : ((ck == 2) ? y2 : y3));
    }
}

__device__ __forceinline__ void paged_quant_attend_range_fp8(
    const float (&q_reg)[8],
    const u8* __restrict__ k_data,
    const u8* __restrict__ v_data,
    const u8* __restrict__ k_scale,
    const u8* __restrict__ v_scale,
    const int* __restrict__ page_table,
    u32 kv_begin,
    u32 kv_end,
    u32 kv_h,
    u32 n_kv_heads,
    float scale,
    int lane,
    float& m_val,
    float& l_val,
    float (&out_reg)[8]
) {
    float q_c[8];
    float o_c[8];
    kv_perm_strided_to_contig(q_reg, q_c, lane);
    kv_perm_strided_to_contig(out_reg, o_c, lane);

    u32 first_page = kv_begin >> 6;
    u32 last_page = (kv_end - 1u) >> 6;
    for (u32 page_idx = first_page; page_idx <= last_page; ++page_idx) {
        int phys_page = (lane == 0) ? page_table[page_idx] : 0;
        phys_page = warp_broadcast_i32(phys_page, 0);
        if (phys_page < 0) {
            continue;
        }
        u32 p_start = (page_idx == first_page) ? (kv_begin & 63u) : 0u;
        u32 p_end = (page_idx == last_page) ? ((kv_end - 1u) & 63u) + 1u : 64u;
        u64 page_head_base = ((u64)phys_page * (u64)n_kv_heads + (u64)kv_h) * 64ull;

        for (u32 slot = p_start; slot < p_end; ++slot) {
            u64 slot_base = page_head_base + (u64)slot;
            const u32* kc4 = (const u32*)(k_data + slot_base * 256ull);
            const u32* vc4 = (const u32*)(v_data + slot_base * 256ull);
            u32 kw0 = kc4[lane];
            u32 kw1 = kc4[32 + lane];
            float k_sc = fp16_to_f32(((const u16*)k_scale)[slot_base]);
            float qk0 = fmaf(q_c[0], e4m3fn_to_f32((u8)(kw0 & 0xffu)),
                        fmaf(q_c[1], e4m3fn_to_f32((u8)((kw0 >> 8) & 0xffu)),
                        fmaf(q_c[2], e4m3fn_to_f32((u8)((kw0 >> 16) & 0xffu)),
                             q_c[3] * e4m3fn_to_f32((u8)(kw0 >> 24)))));
            float qk1 = fmaf(q_c[4], e4m3fn_to_f32((u8)(kw1 & 0xffu)),
                        fmaf(q_c[5], e4m3fn_to_f32((u8)((kw1 >> 8) & 0xffu)),
                        fmaf(q_c[6], e4m3fn_to_f32((u8)((kw1 >> 16) & 0xffu)),
                             q_c[7] * e4m3fn_to_f32((u8)(kw1 >> 24)))));
            float qk = warp_broadcast_f32(warp_reduce_sum(qk0 + qk1) * (scale * k_sc), 0);

            float m_new = fmaxf(m_val, qk);
            float alpha = (m_val == INFERNIX_NEG_INF) ? 0.0f : expf(m_val - m_new);
            float beta = expf(qk - m_new);
            l_val = l_val * alpha + beta;
            m_val = m_new;

            u32 vw0 = vc4[lane];
            u32 vw1 = vc4[32 + lane];
            float v_sc = fp16_to_f32(((const u16*)v_scale)[slot_base]);
            float bv = beta * v_sc;
            o_c[0] = fmaf(bv, e4m3fn_to_f32((u8)(vw0 & 0xffu)), o_c[0] * alpha);
            o_c[1] = fmaf(bv, e4m3fn_to_f32((u8)((vw0 >> 8) & 0xffu)), o_c[1] * alpha);
            o_c[2] = fmaf(bv, e4m3fn_to_f32((u8)((vw0 >> 16) & 0xffu)), o_c[2] * alpha);
            o_c[3] = fmaf(bv, e4m3fn_to_f32((u8)(vw0 >> 24)), o_c[3] * alpha);
            o_c[4] = fmaf(bv, e4m3fn_to_f32((u8)(vw1 & 0xffu)), o_c[4] * alpha);
            o_c[5] = fmaf(bv, e4m3fn_to_f32((u8)((vw1 >> 8) & 0xffu)), o_c[5] * alpha);
            o_c[6] = fmaf(bv, e4m3fn_to_f32((u8)((vw1 >> 16) & 0xffu)), o_c[6] * alpha);
            o_c[7] = fmaf(bv, e4m3fn_to_f32((u8)(vw1 >> 24)), o_c[7] * alpha);
        }
    }

    kv_perm_contig_to_strided(o_c, out_reg, lane);
}

__device__ __forceinline__ void paged_quant_attend_range_int8(
    const float (&q_reg)[8],
    const u8* __restrict__ k_data,
    const u8* __restrict__ v_data,
    const u8* __restrict__ k_scale,
    const u8* __restrict__ v_scale,
    const int* __restrict__ page_table,
    u32 kv_begin,
    u32 kv_end,
    u32 kv_h,
    u32 n_kv_heads,
    float scale,
    int lane,
    float& m_val,
    float& l_val,
    float (&out_reg)[8]
) {
    float q_c[8];
    float o_c[8];
    kv_perm_strided_to_contig(q_reg, q_c, lane);
    kv_perm_strided_to_contig(out_reg, o_c, lane);

    bool hi_g = (lane >= 16);
    u32 first_page = kv_begin >> 6;
    u32 last_page = (kv_end - 1u) >> 6;
    for (u32 page_idx = first_page; page_idx <= last_page; ++page_idx) {
        int phys_page = (lane == 0) ? page_table[page_idx] : 0;
        phys_page = warp_broadcast_i32(phys_page, 0);
        if (phys_page < 0) {
            continue;
        }
        u32 p_start = (page_idx == first_page) ? (kv_begin & 63u) : 0u;
        u32 p_end = (page_idx == last_page) ? ((kv_end - 1u) & 63u) + 1u : 64u;
        u64 page_head_base = ((u64)phys_page * (u64)n_kv_heads + (u64)kv_h) * 64ull;

        for (u32 slot = p_start; slot < p_end; ++slot) {
            u64 slot_base = page_head_base + (u64)slot;
            const u32* kc4 = (const u32*)(k_data + slot_base * 256ull);
            const u32* vc4 = (const u32*)(v_data + slot_base * 256ull);
            u32 kw0 = kc4[lane];
            u32 kw1 = kc4[32 + lane];
            const u16* ks = (const u16*)k_scale + slot_base * 4ull;
            float ksc0 = fp16_to_f32(hi_g ? ks[1] : ks[0]);
            float ksc1 = fp16_to_f32(hi_g ? ks[3] : ks[2]);
            float d0 = fmaf(q_c[0], (float)(signed char)(u8)(kw0 & 0xffu),
                       fmaf(q_c[1], (float)(signed char)(u8)((kw0 >> 8) & 0xffu),
                       fmaf(q_c[2], (float)(signed char)(u8)((kw0 >> 16) & 0xffu),
                            q_c[3] * (float)(signed char)(u8)(kw0 >> 24))));
            float d1 = fmaf(q_c[4], (float)(signed char)(u8)(kw1 & 0xffu),
                       fmaf(q_c[5], (float)(signed char)(u8)((kw1 >> 8) & 0xffu),
                       fmaf(q_c[6], (float)(signed char)(u8)((kw1 >> 16) & 0xffu),
                            q_c[7] * (float)(signed char)(u8)(kw1 >> 24))));
            float qk = warp_broadcast_f32(
                warp_reduce_sum(fmaf(d0, ksc0, d1 * ksc1)) * scale, 0
            );

            float m_new = fmaxf(m_val, qk);
            float alpha = (m_val == INFERNIX_NEG_INF) ? 0.0f : expf(m_val - m_new);
            float beta = expf(qk - m_new);
            l_val = l_val * alpha + beta;
            m_val = m_new;

            u32 vw0 = vc4[lane];
            u32 vw1 = vc4[32 + lane];
            const u16* vs = (const u16*)v_scale + slot_base * 4ull;
            float bv0 = beta * fp16_to_f32(hi_g ? vs[1] : vs[0]);
            float bv1 = beta * fp16_to_f32(hi_g ? vs[3] : vs[2]);
            o_c[0] = fmaf(bv0, (float)(signed char)(u8)(vw0 & 0xffu), o_c[0] * alpha);
            o_c[1] = fmaf(bv0, (float)(signed char)(u8)((vw0 >> 8) & 0xffu), o_c[1] * alpha);
            o_c[2] = fmaf(bv0, (float)(signed char)(u8)((vw0 >> 16) & 0xffu), o_c[2] * alpha);
            o_c[3] = fmaf(bv0, (float)(signed char)(u8)(vw0 >> 24), o_c[3] * alpha);
            o_c[4] = fmaf(bv1, (float)(signed char)(u8)(vw1 & 0xffu), o_c[4] * alpha);
            o_c[5] = fmaf(bv1, (float)(signed char)(u8)((vw1 >> 8) & 0xffu), o_c[5] * alpha);
            o_c[6] = fmaf(bv1, (float)(signed char)(u8)((vw1 >> 16) & 0xffu), o_c[6] * alpha);
            o_c[7] = fmaf(bv1, (float)(signed char)(u8)(vw1 >> 24), o_c[7] * alpha);
        }
    }

    kv_perm_contig_to_strided(o_c, out_reg, lane);
}

#endif
