// P=64 Paged KV cache append and online-softmax GQA attention for all 8 KvCacheStorage profiles.
// Storage enum ids: 0=BFloat16, 1=Int8Group64, 2=Fp8E4M3Row256, 3=Nvfp4Group16,
//                   4=Fp8KeyNvfp4Value, 5=Vq2, 6=Q4KeyVq2Value, 7=Bf16Packed.

#ifndef KV_QUANT_WARPS
#define KV_QUANT_WARPS 8u
#endif

__device__ __forceinline__ u64 kv_page_slot_base(
    int phys_page,
    u32 kv_head,
    u32 n_kv_heads,
    u32 page_offset,
    u32 leading_extent
) {
    return (((u64)phys_page * (u64)n_kv_heads + (u64)kv_head) * 64ull + (u64)page_offset) *
           (u64)leading_extent;
}

extern "C" __global__ void kv_cache_append_quant_kernel(
    const u16* __restrict__ k_in,
    const u16* __restrict__ v_in,
    u8* __restrict__ k_data,
    u8* __restrict__ v_data,
    u8* __restrict__ k_scale,
    u8* __restrict__ v_scale,
    const int* __restrict__ page_table,
    u32 start_pos,
    u32 tokens,
    u32 n_kv_heads,
    u32 head_dim,
    u32 storage,
    const int* __restrict__ pos_ptr
) {
    __shared__ __align__(16) u32 scratch[KV_QUANT_WARPS][256];

    u32 warp = threadIdx.x >> 5;
    int lane = (int)(threadIdx.x & 31u);
    u64 unit = (u64)blockIdx.x * (u64)KV_QUANT_WARPS + (u64)warp;
    u64 total_units = (u64)tokens * (u64)n_kv_heads;
    if (unit >= total_units) {
        return;
    }

    u32 kv_head = (u32)(unit % (u64)n_kv_heads);
    u32 token = (u32)(unit / (u64)n_kv_heads);
    u32 eff_pos = (pos_ptr != nullptr) ? (u32)(*pos_ptr) : start_pos;
    u32 seq_pos = eff_pos + token;
    int phys_page = (lane == 0) ? page_table[seq_pos >> 6] : 0;
    phys_page = warp_broadcast_i32(phys_page, 0);
    if (phys_page < 0) {
        return;
    }
    u32 page_off = seq_pos & 63u;
    const u16* k_src = k_in + unit * (u64)head_dim;
    const u16* v_src = v_in + unit * (u64)head_dim;

    if (storage == 0u) {
        u16* kc = (u16*)k_data + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, head_dim);
        u16* vc = (u16*)v_data + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, head_dim);
        #pragma unroll
        for (u32 r = 0u; r < 8u; ++r) {
            u32 d = (u32)lane + 32u * r;
            if (d < head_dim) {
                kc[d] = k_src[d];
                vc[d] = f32_to_fp16_rn(bf16_to_f32(v_src[d]));
            }
        }
        return;
    }

    if (storage == 7u) {
        u8* kr = k_data + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 384u);
        u8* ks = k_scale + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 8u);
        u8* vr = v_data + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 384u);
        u8* vs = v_scale + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 8u);
        kv_bf16p_encode_row(k_src, lane, scratch[warp], kr, ks);
        kv_bf16p_encode_row(v_src, lane, scratch[warp], vr, vs);
        return;
    }

    float kv[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        kv[r] = bf16_to_f32(k_src[lane + 32 * r]);
    }
    normalized_hadamard_d256_inplace(kv, lane);

    if (storage == 1u) {
        signed char* kc = (signed char*)k_data + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 256u);
        signed char* vc = (signed char*)v_data + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 256u);
        u16* ks = (u16*)k_scale + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 4u);
        u16* vs = (u16*)v_scale + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 4u);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int d0 = g * 64 + lane;
            int d1 = d0 + 32;
            float k0 = kv[2 * g];
            float k1 = kv[2 * g + 1];
            float v0 = bf16_to_f32(v_src[d0]);
            float v1 = bf16_to_f32(v_src[d1]);
            float k_abs = warp_max_f32(fmaxf(fabsf(k0), fabsf(k1)));
            float v_abs = warp_max_f32(fmaxf(fabsf(v0), fabsf(v1)));
            u16 k_sf, v_sf;
            float k_inv, v_inv;
            kv_int8_params(k_abs, k_sf, k_inv);
            kv_int8_params(v_abs, v_sf, v_inv);
            kc[d0] = kv_int8_code(k0, k_inv);
            kc[d1] = kv_int8_code(k1, k_inv);
            vc[d0] = kv_int8_code(v0, v_inv);
            vc[d1] = kv_int8_code(v1, v_inv);
            if (lane == 0) {
                ks[g] = k_sf;
                vs[g] = v_sf;
            }
        }
        return;
    }

    if (storage == 2u || storage == 4u) {
        float local_abs = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) local_abs = fmaxf(local_abs, fabsf(kv[r]));
        u16 k_sf;
        float k_inv;
        kv_fp8_params(warp_max_f32(local_abs), k_sf, k_inv);
        u8* kc = k_data + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 256u);
        u16* ks = (u16*)k_scale + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 1u);
        #pragma unroll
        for (int r = 0; r < 8; ++r) kc[lane + 32 * r] = kv_fp8_code(kv[r], k_inv);
        if (lane == 0) ks[0] = k_sf;

        if (storage == 2u) {
            float v_vals[8];
            float v_abs = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                v_vals[r] = bf16_to_f32(v_src[lane + 32 * r]);
                v_abs = fmaxf(v_abs, fabsf(v_vals[r]));
            }
            u16 v_sf;
            float v_inv;
            kv_fp8_params(warp_max_f32(v_abs), v_sf, v_inv);
            u8* vc = v_data + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 256u);
            u16* vs = (u16*)v_scale + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 1u);
            #pragma unroll
            for (int r = 0; r < 8; ++r) vc[lane + 32 * r] = kv_fp8_code(v_vals[r], v_inv);
            if (lane == 0) vs[0] = v_sf;
        } else {
            float* row_s = (float*)scratch[warp];
            float vv[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) vv[r] = bf16_to_f32(v_src[lane + 32 * r]);
            normalized_hadamard_d256_inplace(vv, lane);
            #pragma unroll
            for (int r = 0; r < 8; ++r) row_s[lane + 32 * r] = vv[r];
            __syncwarp();
            u8* vc = v_data + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 128u);
            u8* vs = v_scale + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 16u);
            kv_nvfp4_encode_warp(row_s, lane, vc, vs);
        }
        return;
    }

    if (storage == 3u) {
        float* row_s = (float*)scratch[warp];
        #pragma unroll
        for (int r = 0; r < 8; ++r) row_s[lane + 32 * r] = kv[r];
        __syncwarp();
        u8* kc = k_data + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 128u);
        u8* ks = k_scale + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 16u);
        kv_nvfp4_encode_warp(row_s, lane, kc, ks);
        __syncwarp();

        float vv[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) vv[r] = bf16_to_f32(v_src[lane + 32 * r]);
        normalized_hadamard_d256_inplace(vv, lane);
        #pragma unroll
        for (int r = 0; r < 8; ++r) row_s[lane + 32 * r] = vv[r];
        __syncwarp();
        u8* vc = v_data + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 128u);
        u8* vs = v_scale + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 16u);
        kv_nvfp4_encode_warp(row_s, lane, vc, vs);
        return;
    }

    float* row_s = (float*)scratch[warp];
    float k_sq = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        row_s[lane + 32 * r] = kv[r];
        k_sq = __fmaf_rn(kv[r], kv[r], k_sq);
    }
    k_sq = warp_sum_xor_f32(k_sq);
    __syncwarp();
    if (storage == 5u) {
        u8* kc = k_data + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 64u);
        u16* ks = (u16*)k_scale + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 1u);
        kv_vq2_encode_warp(row_s, k_sq, lane, kc, ks);
    } else {
        u8* kc = k_data + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 128u);
        u16* ks = (u16*)k_scale + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 1u);
        kv_q4_encode_warp(row_s, k_sq, lane, kc, ks);
    }
    __syncwarp();

    float vv[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) vv[r] = bf16_to_f32(v_src[lane + 32 * r]);
    normalized_hadamard_d256_inplace(vv, lane);
    float v_sq = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        row_s[lane + 32 * r] = vv[r];
        v_sq = __fmaf_rn(vv[r], vv[r], v_sq);
    }
    v_sq = warp_sum_xor_f32(v_sq);
    __syncwarp();
    u8* vc = v_data + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 64u);
    u16* vs = (u16*)v_scale + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 1u);
    kv_vq2_encode_warp(row_s, v_sq, lane, vc, vs);
}

__device__ __forceinline__ void kv_quant_decode_k_row(
    const u8* __restrict__ k_data,
    const u8* __restrict__ k_scale,
    u64 slot_base,
    int lane,
    u32 head_dim,
    u32 storage,
    float* bf16p_warp_smem,
    float (&k_reg)[8],
    float& k_row_scale
) {
    if (storage == 0u) {
        k_row_scale = 1.0f;
        const u16* kc = (const u16*)k_data + slot_base * (u64)head_dim;
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) {
            u32 d = (u32)lane + i * 32u;
            k_reg[i] = (d < head_dim) ? bf16_to_f32(kc[d]) : 0.0f;
        }
    } else if (storage == 1u) {
        k_row_scale = 1.0f;
        const signed char* kc = (const signed char*)k_data + slot_base * 256ull;
        const u16* ks = (const u16*)k_scale + slot_base * 4ull;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float sc = fp16_to_f32(ks[g]);
            k_reg[2 * g] = (float)kc[g * 64 + lane] * sc;
            k_reg[2 * g + 1] = (float)kc[g * 64 + 32 + lane] * sc;
        }
    } else if (storage == 2u || storage == 4u) {
        const u8* kc = k_data + slot_base * 256ull;
        k_row_scale = fp16_to_f32(((const u16*)k_scale)[slot_base]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            k_reg[r] = e4m3fn_to_f32(kc[lane + 32 * r]);
        }
    } else if (storage == 3u) {
        k_row_scale = 1.0f;
        const u8* kc = k_data + slot_base * 128ull;
        const u8* ks = k_scale + slot_base * 16ull;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int d = lane + 32 * r;
            u8 b = kc[d >> 1];
            u32 nib = (d & 1) ? (b >> 4) : (b & 0xfu);
            k_reg[r] = e2m1_to_f32(nib) * e4m3fn_to_f32(ks[d >> 4]);
        }
    } else if (storage == 5u) {
        const u8* kc = k_data + slot_base * 64ull;
        k_row_scale = fp16_to_f32(((const u16*)k_scale)[slot_base]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            k_reg[r] = kv_vq2_decode_coord(kc, lane + 32 * r);
        }
    } else if (storage == 6u) {
        const u8* kc = k_data + slot_base * 128ull;
        k_row_scale = fp16_to_f32(((const u16*)k_scale)[slot_base]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int d = lane + 32 * r;
            u8 b = kc[d >> 1];
            u32 nib = (d & 1) ? (b >> 4) : (b & 0xfu);
            k_reg[r] = kv_q4_decode_nibble(nib);
        }
    } else {
        k_row_scale = 1.0f;
        const u8* kc = k_data + slot_base * 384ull;
        const u8* ks = k_scale + slot_base * 8ull;
        kv_bf16p_decode_row(kc, ks, lane, false, bf16p_warp_smem);
        const volatile float* ksm = (const volatile float*)bf16p_warp_smem;
        #pragma unroll
        for (int r = 0; r < 8; ++r) k_reg[r] = ksm[lane + 32 * r];
        __syncwarp(0xffffffffu);
    }
}

__device__ __forceinline__ void kv_quant_decode_v_row(
    const u8* __restrict__ v_data,
    const u8* __restrict__ v_scale,
    u64 slot_base,
    int lane,
    u32 head_dim,
    u32 storage,
    float* bf16p_warp_smem,
    float (&v_reg)[8],
    float& v_row_scale
) {
    if (storage == 0u) {
        v_row_scale = 1.0f;
        const u16* vc = (const u16*)v_data + slot_base * (u64)head_dim;
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) {
            u32 d = (u32)lane + i * 32u;
            v_reg[i] = (d < head_dim) ? fp16_to_f32(vc[d]) : 0.0f;
        }
    } else if (storage == 1u) {
        v_row_scale = 1.0f;
        const signed char* vc = (const signed char*)v_data + slot_base * 256ull;
        const u16* vs = (const u16*)v_scale + slot_base * 4ull;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float sc = fp16_to_f32(vs[g]);
            v_reg[2 * g] = (float)vc[g * 64 + lane] * sc;
            v_reg[2 * g + 1] = (float)vc[g * 64 + 32 + lane] * sc;
        }
    } else if (storage == 2u) {
        const u8* vc = v_data + slot_base * 256ull;
        v_row_scale = fp16_to_f32(((const u16*)v_scale)[slot_base]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            v_reg[r] = e4m3fn_to_f32(vc[lane + 32 * r]);
        }
    } else if (storage == 3u || storage == 4u) {
        v_row_scale = 1.0f;
        const u8* vc = v_data + slot_base * 128ull;
        const u8* vs = v_scale + slot_base * 16ull;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int d = lane + 32 * r;
            u8 b = vc[d >> 1];
            u32 nib = (d & 1) ? (b >> 4) : (b & 0xfu);
            v_reg[r] = e2m1_to_f32(nib) * e4m3fn_to_f32(vs[d >> 4]);
        }
    } else if (storage == 5u || storage == 6u) {
        const u8* vc = v_data + slot_base * 64ull;
        v_row_scale = fp16_to_f32(((const u16*)v_scale)[slot_base]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            v_reg[r] = kv_vq2_decode_coord(vc, lane + 32 * r);
        }
    } else {
        v_row_scale = 1.0f;
        const u8* vc = v_data + slot_base * 384ull;
        const u8* vs = v_scale + slot_base * 8ull;
        kv_bf16p_decode_row(vc, vs, lane, true, bf16p_warp_smem);
        const volatile float* vsm = (const volatile float*)bf16p_warp_smem;
        #pragma unroll
        for (int r = 0; r < 8; ++r) v_reg[r] = vsm[lane + 32 * r];
        __syncwarp(0xffffffffu);
    }
}

__device__ __forceinline__ void paged_quant_attend_range(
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
    u32 head_dim,
    float scale,
    u32 storage,
    int lane,
    float* bf16p_warp_smem,
    float& m_val,
    float& l_val,
    float (&out_reg)[8]
) {
    if (kv_begin >= kv_end) {
        return;
    }
    if (head_dim == 256u && (((u64)k_data & 3u) == 0u) && (((u64)v_data & 3u) == 0u) &&
        (((u64)k_scale & 1u) == 0u) && (((u64)v_scale & 1u) == 0u)) {
        if (storage == 2u) {
            paged_quant_attend_range_fp8(
                q_reg, k_data, v_data, k_scale, v_scale, page_table, kv_begin, kv_end,
                kv_h, n_kv_heads, scale, lane, m_val, l_val, out_reg
            );
            return;
        }
        if (storage == 1u) {
            paged_quant_attend_range_int8(
                q_reg, k_data, v_data, k_scale, v_scale, page_table, kv_begin, kv_end,
                kv_h, n_kv_heads, scale, lane, m_val, l_val, out_reg
            );
            return;
        }
    }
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
            float k_reg[8];
            float k_sc = 1.0f;
            kv_quant_decode_k_row(
                k_data, k_scale, slot_base, lane, head_dim, storage, bf16p_warp_smem, k_reg, k_sc
            );

            float qk = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) qk += q_reg[i] * k_reg[i];
            qk = warp_broadcast_f32(warp_reduce_sum(qk) * (scale * k_sc), 0);

            float m_new = fmaxf(m_val, qk);
            float alpha = (m_val == INFERNIX_NEG_INF) ? 0.0f : expf(m_val - m_new);
            float beta = expf(qk - m_new);
            l_val = l_val * alpha + beta;
            m_val = m_new;

            float v_reg[8];
            float v_sc = 1.0f;
            kv_quant_decode_v_row(
                v_data, v_scale, slot_base, lane, head_dim, storage, bf16p_warp_smem, v_reg, v_sc
            );
            float bv = beta * v_sc;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                out_reg[i] = out_reg[i] * alpha + bv * v_reg[i];
            }
        }
    }
}
