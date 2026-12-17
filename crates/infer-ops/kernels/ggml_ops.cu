// GGML 13-format block decoder, ggml_linear_bf16, and ggml_embed_bf16 kernels.
// fmt_id: 0=Q2_0, 1=Q4_K, 2=Q5_K, 3=Q6_K, 4=IQ2_S, 5=IQ3_XXS, 6=IQ3_S,
//         7=IQ4_XS, 8=IQ4_NL, 9=Q8_0, 10=IQ2_XXS, 11=IQ2_XS, 12=Q5_0.

__device__ __forceinline__ u16 ggml_u16_at(const u8* p) {
    return (u16)((u32)p[0] | ((u32)p[1] << 8));
}

__device__ __forceinline__ u32 ggml_u32_at(const u8* p) {
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}

__device__ __forceinline__ int ggml_kappa_log2(u32 fmt) {
    return (fmt == 4u || fmt == 10u || fmt == 11u) ? -3 : ((fmt == 5u) ? -2 : 0);
}

__device__ __forceinline__ void ggml_scale_min_k4(int j, const u8* q, int& sc, int& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ void ggml_apply_signs(int (&code)[8], u8 signs) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if ((signs >> j) & 1u) code[j] = -code[j];
    }
}

__device__ __forceinline__ void ggml_decode_chunk(
    u32 fmt,
    const u8* b,
    int part,
    int& sub,
    u16& d,
    int& min_sub,
    u16& dmin,
    int (&code)[8]
) {
    sub = 1;
    min_sub = 0;
    dmin = 0u;
    if (fmt == 0u) {
        // Q2_0
        d = ggml_u16_at(b);
        u8 q0 = b[2 + 2 * part], q1 = b[3 + 2 * part];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            code[j] = ((q0 >> (2 * j)) & 3) - 1;
            code[j + 4] = ((q1 >> (2 * j)) & 3) - 1;
        }
    } else if (fmt == 9u) {
        // Q8_0
        d = ggml_u16_at(b);
        #pragma unroll
        for (int j = 0; j < 8; ++j) code[j] = (int)((signed char)b[2 + 8 * part + j]);
    } else if (fmt == 8u) {
        // IQ4_NL
        d = ggml_u16_at(b);
        const u8* qs = b + 2 + 8 * (part & 1);
        int shift = (part >= 2) ? 4 : 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) code[j] = (int)k_kvalues_iq4nl[(qs[j] >> shift) & 0xF];
    } else if (fmt == 12u) {
        // Q5_0
        d = ggml_u16_at(b);
        u32 qh = ggml_u32_at(b + 2);
        const u8* qs = b + 6 + 8 * (part & 1);
        int shift = (part >= 2) ? 4 : 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            code[j] = (int)(((qs[j] >> shift) & 0xF) | (((qh >> (8 * part + j)) & 1u) << 4)) - 16;
        }
    } else if (fmt == 7u) {
        // IQ4_XS
        d = ggml_u16_at(b);
        int ib = part / 4, p = part % 4;
        u16 scales_h = ggml_u16_at(b + 2);
        int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4);
        sub = ls - 32;
        const u8* qs = b + 8 + 16 * ib + 8 * (p & 1);
        int shift = (p >= 2) ? 4 : 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) code[j] = (int)k_kvalues_iq4nl[(qs[j] >> shift) & 0xF];
    } else if (fmt == 1u || fmt == 2u) {
        // Q4_K (1) or Q5_K (2)
        d = ggml_u16_at(b);
        dmin = ggml_u16_at(b + 2);
        int e = 8 * part, ch = e / 64, l = e % 64, sb = 2 * ch + (l >= 32 ? 1 : 0), li = l % 32;
        ggml_scale_min_k4(sb, b + 4, sub, min_sub);
        const u8* qs = b + ((fmt == 1u) ? 16 : 48) + 32 * ch + li;
        int shift = (l >= 32) ? 4 : 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = (qs[j] >> shift) & 0xF;
            if (fmt == 2u) q += ((b[16 + li + j] >> sb) & 1) << 4;
            code[j] = q;
        }
    } else if (fmt == 3u) {
        // Q6_K
        d = ggml_u16_at(b + 208);
        int e = 8 * part, half = e / 128, r = e % 128, quarter = r / 32, l = r % 32;
        const u8* ql = b + 64 * half + (quarter & 1) * 32 + l;
        const u8* qh = b + 128 + 32 * half + l;
        int lshift = (quarter >= 2) ? 4 : 0, hshift = 2 * quarter;
        sub = (int)((signed char)b[192 + 8 * half + l / 16 + 2 * quarter]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            code[j] = (((ql[j] >> lshift) & 0xF) | (((qh[j] >> hshift) & 3) << 4)) - 32;
        }
    } else if (fmt == 4u) {
        // IQ2_S
        d = ggml_u16_at(b);
        int ib = part / 4, l = part % 4;
        int index = b[2 + 4 * ib + l] | ((b[66 + ib] << (8 - 2 * l)) & 0x300);
        u64 grid = k_iq2s_grid[index];
        #pragma unroll
        for (int j = 0; j < 8; ++j) code[j] = (int)((grid >> (8 * j)) & 0xFF);
        ggml_apply_signs(code, b[34 + 4 * ib + l]);
        sub = 2 * ((b[74 + ib] >> (4 * (l / 2))) & 0xF) + 1;
    } else if (fmt == 10u) {
        // IQ2_XXS
        d = ggml_u16_at(b);
        int ib = part / 4, l = part % 4;
        u32 aux = ggml_u32_at(b + 6 + 8 * ib);
        u64 grid = k_iq2xxs_grid[b[2 + 8 * ib + l]];
        #pragma unroll
        for (int j = 0; j < 8; ++j) code[j] = (int)((grid >> (8 * j)) & 0xFF);
        ggml_apply_signs(code, k_ksigns_iq2xs[(aux >> (7 * l)) & 127u]);
        sub = 2 * (int)(aux >> 28) + 1;
    } else if (fmt == 11u) {
        // IQ2_XS
        d = ggml_u16_at(b);
        int ib = part / 4, l = part % 4;
        u32 q = ggml_u16_at(b + 2 + 8 * ib + 2 * l);
        u64 grid = k_iq2xs_grid[q & 511u];
        #pragma unroll
        for (int j = 0; j < 8; ++j) code[j] = (int)((grid >> (8 * j)) & 0xFF);
        ggml_apply_signs(code, k_ksigns_iq2xs[q >> 9]);
        sub = 2 * ((b[66 + ib] >> (4 * (l / 2))) & 0xF) + 1;
    } else if (fmt == 5u) {
        // IQ3_XXS
        d = ggml_u16_at(b);
        int ib = part / 4, l = part % 4;
        u32 aux = ggml_u32_at(b + 66 + 4 * ib);
        u32 g1 = k_iq3xxs_grid[b[2 + 8 * ib + 2 * l]];
        u32 g2 = k_iq3xxs_grid[b[2 + 8 * ib + 2 * l + 1]];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            code[j] = (int)((g1 >> (8 * j)) & 0xFF);
            code[j + 4] = (int)((g2 >> (8 * j)) & 0xFF);
        }
        ggml_apply_signs(code, k_ksigns_iq2xs[(aux >> (7 * l)) & 127u]);
        sub = 2 * (int)(aux >> 28) + 1;
    } else {
        // IQ3_S (fmt == 6u)
        d = ggml_u16_at(b);
        int sb = part / 4, l = part % 4;
        int qh = b[66 + sb];
        int i1 = b[2 + 8 * sb + 2 * l] | ((qh << (8 - 2 * l)) & 256);
        int i2 = b[2 + 8 * sb + 2 * l + 1] | ((qh << (7 - 2 * l)) & 256);
        u32 g1 = k_iq3s_grid[i1];
        u32 g2 = k_iq3s_grid[i2];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            code[j] = (int)((g1 >> (8 * j)) & 0xFF);
            code[j + 4] = (int)((g2 >> (8 * j)) & 0xFF);
        }
        ggml_apply_signs(code, b[74 + 4 * sb + l]);
        sub = 2 * ((b[106 + sb / 2] >> (4 * (sb % 2))) & 0xF) + 1;
    }
}

__device__ __forceinline__ double warp_reduce_sum_f64(double val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

extern "C" __global__ void ggml_linear_bf16_kernel(
    const u16* __restrict__ x,
    const u8* __restrict__ w_base,
    void* __restrict__ out,
    u32 m_rows,
    u32 n_rows,
    u32 k_cols,
    u32 fmt,
    u32 block_elems,
    u32 block_bytes,
    int tiles16,
    int out_f32
) {
    u64 warp_id = ((u64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    u32 lane = threadIdx.x & 31u;
    u64 total = (u64)m_rows * (u64)n_rows;
    if (warp_id >= total) {
        return;
    }
    u32 m = (u32)(warp_id / (u64)n_rows);
    u32 n = (u32)(warp_id % (u64)n_rows);
    const u16* x_row = x + (u64)m * (u64)k_cols;
    u32 blocks_per_row = k_cols / block_elems;
    u32 parts = block_elems >> 3;
    u32 total_chunks = k_cols >> 3;
    int kappa = ggml_kappa_log2(fmt);

    double acc = 0.0;
    for (u32 chunk = lane; chunk < total_chunks; chunk += 32u) {
        u32 blk = chunk / parts;
        int part = (int)(chunk % parts);
        u64 blk_off;
        if (tiles16 != 0) {
            u32 tile = n >> 4;
            u32 row_in_tile = n & 15u;
            blk_off = (((u64)tile * (u64)blocks_per_row + (u64)blk) * 16ull + (u64)row_in_tile) *
                      (u64)block_bytes;
        } else {
            blk_off = ((u64)n * (u64)blocks_per_row + (u64)blk) * (u64)block_bytes;
        }

        int sub, min_sub;
        u16 d, dmin;
        int code[8];
        ggml_decode_chunk(fmt, w_base + blk_off, part, sub, d, min_sub, dmin, code);

        double dot = 0.0;
        double xsum = 0.0;
        const u16* xp = x_row + (u64)chunk * 8ull;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            double xv = (double)bf16_to_f32(xp[j]);
            dot = __dadd_rn(dot, __dmul_rn((double)code[j], xv));
            xsum = __dadd_rn(xsum, xv);
        }
        double d_val = (double)fp16_to_f32(d);
        double term = __dmul_rn(__dmul_rn(d_val, (double)sub), dot);
        if (min_sub != 0) {
            double dm_val = (double)fp16_to_f32(dmin);
            term = __dadd_rn(term, -__dmul_rn(__dmul_rn(dm_val, (double)min_sub), xsum));
        }
        acc = __dadd_rn(acc, ldexp(term, kappa));
    }

    acc = warp_reduce_sum_f64(acc);
    if (lane == 0u) {
        if (out_f32 != 0) {
            ((float*)out)[warp_id] = (float)acc;
        } else {
            ((u16*)out)[warp_id] = f32_to_bf16_rn((float)acc);
        }
    }
}

extern "C" __global__ void ggml_embed_bf16_kernel(
    const int* __restrict__ ids,
    const u8* __restrict__ table,
    u16* __restrict__ out,
    u32 tokens,
    u32 vocab,
    u32 hidden,
    u32 fmt,
    u32 block_elems,
    u32 block_bytes
) {
    u32 t = blockIdx.x;
    if (t >= tokens) {
        return;
    }
    int id = ids[t];
    u16* dst = out + (u64)t * (u64)hidden;
    if (id < 0 || (u32)id >= vocab) {
        for (u32 d = threadIdx.x; d < hidden; d += blockDim.x) {
            dst[d] = 0u;
        }
        return;
    }
    u32 blocks_per_row = hidden / block_elems;
    u64 row_bytes = (u64)blocks_per_row * (u64)block_bytes;
    const u8* row = table + (u64)id * row_bytes;
    u32 parts = block_elems >> 3;
    u32 total_chunks = hidden >> 3;
    int kappa = ggml_kappa_log2(fmt);

    for (u32 chunk = threadIdx.x; chunk < total_chunks; chunk += blockDim.x) {
        u32 blk = chunk / parts;
        int part = (int)(chunk % parts);
        int sub, min_sub;
        u16 d, dmin;
        int code[8];
        ggml_decode_chunk(fmt, row + (u64)blk * (u64)block_bytes, part, sub, d, min_sub, dmin, code);
        double d_val = (double)fp16_to_f32(d);
        double dm_val = (min_sub != 0) ? (double)fp16_to_f32(dmin) * (double)min_sub : 0.0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            double w = ldexp(d_val * (double)(sub * code[j]) - dm_val, kappa);
            dst[(u64)chunk * 8ull + (u64)j] = f32_to_bf16_rn((float)w);
        }
    }
}
