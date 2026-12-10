// P=64 Paged KV cache append and online-softmax GQA attention for all 8 KvCacheStorage profiles.
// Storage enum ids: 0=BFloat16, 1=Int8Group64, 2=Fp8E4M3Row256, 3=Nvfp4Group16,
//                   4=Fp8KeyNvfp4Value, 5=Vq2, 6=Q4KeyVq2Value, 7=Bf16Packed.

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
    u32 storage
) {
    __shared__ __align__(16) u32 scratch[8][256];

    u32 warp = threadIdx.x >> 5;
    int lane = (int)(threadIdx.x & 31u);
    u64 unit = (u64)blockIdx.x * 8ull + (u64)warp;
    u64 total_units = (u64)tokens * (u64)n_kv_heads;
    if (unit >= total_units) {
        return;
    }

    u32 kv_head = (u32)(unit % (u64)n_kv_heads);
    u32 token = (u32)(unit / (u64)n_kv_heads);
    u32 seq_pos = start_pos + token;
    int phys_page = (lane == 0) ? page_table[seq_pos >> 6] : 0;
    phys_page = warp_broadcast_i32(phys_page, 0);
    if (phys_page < 0) {
        return;
    }
    u32 page_off = seq_pos & 63u;
    const u16* k_src = k_in + unit * (u64)head_dim;
    const u16* v_src = v_in + unit * (u64)head_dim;

    if (storage == 0u) {
        // BFloat16: K as BF16, V as FP16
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
        // Bf16Packed: K and V stored as 384B data + 8B side record (no Hadamard)
        u8* kr = k_data + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 384u);
        u8* ks = k_scale + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 8u);
        u8* vr = v_data + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 384u);
        u8* vs = v_scale + kv_page_slot_base(phys_page, kv_head, n_kv_heads, page_off, 8u);
        kv_bf16p_encode_row(k_src, lane, scratch[warp], kr, ks);
        kv_bf16p_encode_row(v_src, lane, scratch[warp], vr, vs);
        return;
    }

    // All remaining quantized profiles have head_dim == 256 and rotate K by normalized H256.
    float kv[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        kv[r] = bf16_to_f32(k_src[lane + 32 * r]);
    }
    normalized_hadamard_d256_inplace(kv, lane);

    if (storage == 1u) {
        // Int8Group64: K rotated, V unrotated; 4 FP16 scales per row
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
        // K uses Fp8E4M3Row256 (rotated)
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
            // V unrotated Fp8E4M3Row256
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
            // storage == 4 (Fp8KeyNvfp4Value): V rotated Nvfp4Group16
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
        // Nvfp4Group16: both K and V rotated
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

    // storage == 5 (Vq2) or 6 (Q4KeyVq2Value): both K and V rotated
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
    u32 storage
) {
    __shared__ __align__(16) float bf16p_smem[8][256];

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
    u32 q_pos = past_len + qt;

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

    const bool rotates_k = (storage >= 1u && storage <= 6u);
    const bool rotates_v = (storage >= 3u && storage <= 6u);
    if (rotates_k) {
        normalized_hadamard_d256_inplace(q_reg, lane);
    }

    float m_val = INFERNIX_NEG_INF;
    float l_val = 0.0f;
    if (sink_logits != nullptr) {
        m_val = sink_logits[qh];
        l_val = 1.0f;
    }

    for (u32 kv_pos = kv_begin; kv_pos < kv_end; ++kv_pos) {
        int phys_page = page_table[kv_pos >> 6];
        if (phys_page < 0) {
            continue;
        }
        u32 page_off = kv_pos & 63u;

        float k_reg[8];
        if (storage == 0u) {
            const u16* kc = (const u16*)k_data + kv_page_slot_base(phys_page, kv_h, n_kv_heads, page_off, head_dim);
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) {
                u32 d = (u32)lane + i * 32u;
                k_reg[i] = (d < head_dim) ? bf16_to_f32(kc[d]) : 0.0f;
            }
        } else if (storage == 1u) {
            const signed char* kc = (const signed char*)k_data + kv_page_slot_base(phys_page, kv_h, n_kv_heads, page_off, 256u);
            const u16* ks = (const u16*)k_scale + kv_page_slot_base(phys_page, kv_h, n_kv_heads, page_off, 4u);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float sc = fp16_to_f32(ks[g]);
                k_reg[2 * g] = (float)kc[g * 64 + lane] * sc;
                k_reg[2 * g + 1] = (float)kc[g * 64 + 32 + lane] * sc;
            }
        } else if (storage == 2u || storage == 4u) {
            const u8* kc = k_data + kv_page_slot_base(phys_page, kv_h, n_kv_heads, page_off, 256u);
            float sc = fp16_to_f32(((const u16*)k_scale)[kv_page_slot_base(phys_page, kv_h, n_kv_heads, page_off, 1u)]);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                k_reg[r] = e4m3fn_to_f32(kc[lane + 32 * r]) * sc;
            }
        } else if (storage == 3u) {
            const u8* kc = k_data + kv_page_slot_base(phys_page, kv_h, n_kv_heads, page_off, 128u);
            const u8* ks = k_scale + kv_page_slot_base(phys_page, kv_h, n_kv_heads, page_off, 16u);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int d = lane + 32 * r;
                u8 b = kc[d >> 1];
                u32 nib = (d & 1) ? (b >> 4) : (b & 0xfu);
                k_reg[r] = e2m1_to_f32(nib) * e4m3fn_to_f32(ks[d >> 4]);
            }
        } else if (storage == 5u) {
            const u8* kc = k_data + kv_page_slot_base(phys_page, kv_h, n_kv_heads, page_off, 64u);
            float sc = fp16_to_f32(((const u16*)k_scale)[kv_page_slot_base(phys_page, kv_h, n_kv_heads, page_off, 1u)]);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                k_reg[r] = kv_vq2_decode_coord(kc, lane + 32 * r) * sc;
            }
        } else if (storage == 6u) {
            const u8* kc = k_data + kv_page_slot_base(phys_page, kv_h, n_kv_heads, page_off, 128u);
            float sc = fp16_to_f32(((const u16*)k_scale)[kv_page_slot_base(phys_page, kv_h, n_kv_heads, page_off, 1u)]);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int d = lane + 32 * r;
                u8 b = kc[d >> 1];
                u32 nib = (d & 1) ? (b >> 4) : (b & 0xfu);
                k_reg[r] = kv_q4_decode_nibble(nib) * sc;
            }
        } else {
            const u8* kc = k_data + kv_page_slot_base(phys_page, kv_h, n_kv_heads, page_off, 384u);
            const u8* ks = k_scale + kv_page_slot_base(phys_page, kv_h, n_kv_heads, page_off, 8u);
            kv_bf16p_decode_row(kc, ks, lane, false, bf16p_smem[warp_local]);
            #pragma unroll
            for (int r = 0; r < 8; ++r) k_reg[r] = bf16p_smem[warp_local][lane + 32 * r];
        }

        float qk = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) qk += q_reg[i] * k_reg[i];
        qk = warp_broadcast_f32(warp_reduce_sum(qk) * scale, 0);

        float m_new = fmaxf(m_val, qk);
        float alpha = (m_val == INFERNIX_NEG_INF) ? 0.0f : expf(m_val - m_new);
        float beta = expf(qk - m_new);
        l_val = l_val * alpha + beta;
        m_val = m_new;

        float v_reg[8];
        if (storage == 0u) {
            const u16* vc = (const u16*)v_data + kv_page_slot_base(phys_page, kv_h, n_kv_heads, page_off, head_dim);
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) {
                u32 d = (u32)lane + i * 32u;
                v_reg[i] = (d < head_dim) ? fp16_to_f32(vc[d]) : 0.0f;
            }
        } else if (storage == 1u) {
            const signed char* vc = (const signed char*)v_data + kv_page_slot_base(phys_page, kv_h, n_kv_heads, page_off, 256u);
            const u16* vs = (const u16*)v_scale + kv_page_slot_base(phys_page, kv_h, n_kv_heads, page_off, 4u);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float sc = fp16_to_f32(vs[g]);
                v_reg[2 * g] = (float)vc[g * 64 + lane] * sc;
                v_reg[2 * g + 1] = (float)vc[g * 64 + 32 + lane] * sc;
            }
        } else if (storage == 2u) {
            const u8* vc = v_data + kv_page_slot_base(phys_page, kv_h, n_kv_heads, page_off, 256u);
            float sc = fp16_to_f32(((const u16*)v_scale)[kv_page_slot_base(phys_page, kv_h, n_kv_heads, page_off, 1u)]);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                v_reg[r] = e4m3fn_to_f32(vc[lane + 32 * r]) * sc;
            }
        } else if (storage == 3u || storage == 4u) {
            const u8* vc = v_data + kv_page_slot_base(phys_page, kv_h, n_kv_heads, page_off, 128u);
            const u8* vs = v_scale + kv_page_slot_base(phys_page, kv_h, n_kv_heads, page_off, 16u);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int d = lane + 32 * r;
                u8 b = vc[d >> 1];
                u32 nib = (d & 1) ? (b >> 4) : (b & 0xfu);
                v_reg[r] = e2m1_to_f32(nib) * e4m3fn_to_f32(vs[d >> 4]);
            }
        } else if (storage == 5u || storage == 6u) {
            const u8* vc = v_data + kv_page_slot_base(phys_page, kv_h, n_kv_heads, page_off, 64u);
            float sc = fp16_to_f32(((const u16*)v_scale)[kv_page_slot_base(phys_page, kv_h, n_kv_heads, page_off, 1u)]);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                v_reg[r] = kv_vq2_decode_coord(vc, lane + 32 * r) * sc;
            }
        } else {
            const u8* vc = v_data + kv_page_slot_base(phys_page, kv_h, n_kv_heads, page_off, 384u);
            const u8* vs = v_scale + kv_page_slot_base(phys_page, kv_h, n_kv_heads, page_off, 8u);
            kv_bf16p_decode_row(vc, vs, lane, true, bf16p_smem[warp_local]);
            #pragma unroll
            for (int r = 0; r < 8; ++r) v_reg[r] = bf16p_smem[warp_local][lane + 32 * r];
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out_reg[i] = out_reg[i] * alpha + beta * v_reg[i];
        }
    }

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out_reg[i] *= inv_l;
    }
    if (rotates_v) {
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
