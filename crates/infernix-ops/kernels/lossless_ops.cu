// Lossless deterministic double-precision wide-accumulator GPU kernels with exact
// single-rounding BF16/FP32 output for lossless_linear, lossless_attention, and lossless_gated_delta_rule.

__device__ __forceinline__ u16 f64_to_bf16_rn(double v) {
    u64 bits = (u64)__double_as_longlong(v);
    u32 sign = (u32)(bits >> 63);
    u32 exp = (u32)((bits >> 52) & 0x7ffull);
    u64 mant = bits & 0x000fffffffffffffull;
    if (exp == 0x7ffu) {
        return (u16)((sign << 15) | 0x7f80u | ((mant != 0ull) ? 0x40u : 0u));
    }
    if (exp == 0u && mant == 0ull) {
        return (u16)(sign << 15);
    }
    int e_unbiased;
    u64 sig53;
    if (exp == 0u) {
        int lz = __clzll(mant) - 11;
        e_unbiased = 1 - 1023 - lz;
        sig53 = mant << lz;
    } else {
        e_unbiased = (int)exp - 1023;
        sig53 = (1ull << 52) | mant;
    }
    int e_bf = e_unbiased + 127;
    if (e_bf >= 255) {
        return (u16)((sign << 15) | 0x7f80u);
    }
    if (e_bf >= 1) {
        u64 frac7 = (sig53 >> 45) & 0x7full;
        u64 rem = sig53 & ((1ull << 45) - 1ull);
        u64 half = 1ull << 44;
        u32 round_up = (rem > half || (rem == half && (frac7 & 1ull) != 0ull)) ? 1u : 0u;
        u32 res = ((u32)e_bf << 7) | (u32)frac7;
        res += round_up;
        return (u16)((sign << 15) | res);
    }
    int shift = 1 - e_bf;
    if (shift > 8) {
        return (u16)(sign << 15);
    }
    int drop = 45 + shift;
    u64 frac7 = sig53 >> drop;
    u64 mask = (1ull << drop) - 1ull;
    u64 rem = sig53 & mask;
    u64 half = 1ull << (drop - 1);
    u32 round_up = (rem > half || (rem == half && (frac7 & 1ull) != 0ull)) ? 1u : 0u;
    u32 res = (u32)frac7 + round_up;
    return (u16)((sign << 15) | res);
}

__device__ __forceinline__ int ll_sign_extend_i32(u32 val, u32 bits) {
    u32 sign = 1u << (bits - 1u);
    return (val & sign) ? ((int)val - (int)(1u << bits)) : (int)val;
}

__device__ __forceinline__ double ll_decode_weight_f64(
    const u8* w_base,
    u32 n,
    u32 c,
    u32 k_cols,
    u32 quant_kind,
    u32 bits,
    u32 group_size,
    u64 code_row_bytes,
    u64 high_offset,
    u64 high_row_bytes,
    u64 scale_offset,
    u64 scale_row_bytes
) {
    if (quant_kind == 0u) {
        return (double)bf16_to_f32(((const u16*)w_base)[(u64)n * (u64)k_cols + (u64)c]);
    }
    if (quant_kind == 1u) {
        return (double)e4m3fn_to_f32(w_base[(u64)n * (u64)k_cols + (u64)c]);
    }
    if (quant_kind == 2u) {
        u32 groups = k_cols >> 5;
        u64 s_idx = (u64)(n >> 4) * (u64)groups * 16ull + (u64)(n & 15u) + (u64)(c >> 5) * 16ull;
        return __dmul_rn(
            (double)e4m3fn_to_f32(w_base[(u64)n * (u64)k_cols + (u64)c]),
            (double)ue8m0_to_f32(w_base[scale_offset + s_idx])
        );
    }
    if (quant_kind == 3u) {
        const u8* c_row = w_base + (u64)n * code_row_bytes;
        const u8* s_row = w_base + scale_offset + (u64)n * scale_row_bytes;
        u32 g = c / group_size;
        u32 elem = c % group_size;
        u16 s_bits = (u16)s_row[g * 2u] | ((u16)s_row[g * 2u + 1u] << 8);
        double scale = (double)fp16_to_f32(s_bits);
        int code = 0;
        if (bits == 8u) {
            code = (int)((signed char)c_row[c]);
        } else if (bits == 2u) {
            u8 b = c_row[g * 16u + (elem >> 2)];
            code = ll_sign_extend_i32((b >> ((elem & 3u) * 2u)) & 0x03u, 2u);
        } else if (bits == 4u) {
            u8 b = c_row[g * 32u + (elem >> 1)];
            u32 u = (elem & 1u) ? (b >> 4) : (b & 0x0Fu);
            code = ll_sign_extend_i32(u, 4u);
        } else if (bits == 5u) {
            const u8* h_row = w_base + high_offset + (u64)n * high_row_bytes;
            u8 b = c_row[g * 32u + (elem >> 1)];
            u32 lo = (elem & 1u) ? (b >> 4) : (b & 0x0Fu);
            u32 hi = (h_row[g * 8u + (elem >> 3)] >> (elem & 7u)) & 0x01u;
            code = ll_sign_extend_i32(lo | (hi << 4), 5u);
        } else {
            const u8* h_row = w_base + high_offset + (u64)n * high_row_bytes;
            u8 b = c_row[g * 32u + (elem >> 1)];
            u32 lo = (elem & 1u) ? (b >> 4) : (b & 0x0Fu);
            u32 bp = elem * 2u;
            u32 hi = (h_row[g * 16u + (bp >> 3)] >> (bp & 7u)) & 0x03u;
            code = ll_sign_extend_i32(lo | (hi << 4), 6u);
        }
        return __dmul_rn((double)code, scale);
    }
    if (quant_kind == 4u) {
        const u8* c_row = w_base + (u64)n * (u64)(k_cols >> 1);
        u8 b = c_row[c >> 1];
        u32 nib = (c & 1u) ? (b >> 4) : (b & 0x0Fu);
        u32 inner = n % 128u;
        u32 g = c >> 4;
        u64 s_off = scale_offset +
                    (u64)((n / 128u) * (k_cols / 64u) + (g >> 2)) * 512ull +
                    (u64)((inner % 32u) * 16u + (inner / 32u) * 4u + (g & 3u));
        return __dmul_rn((double)e2m1_to_f32(nib), (double)e4m3fn_to_f32(w_base[s_off]));
    }
    u32 grp = n >> 4;
    u32 r_in = n & 15u;
    u32 half = r_in >> 3;
    u32 row_half = r_in & 7u;
    u32 b_count = k_cols >> 4;
    u32 blk = c >> 4;
    u32 kin = c & 15u;
    const u8* unit = w_base + ((u64)grp * (u64)b_count + (u64)blk) * 144ull;
    u8 b = unit[(kin >> 2) * 32u + row_half * 4u + (kin & 3u)];
    u32 nib = (half != 0u) ? (b >> 4) : (b & 0x0Fu);
    return __dmul_rn((double)e2m1_to_f32(nib), (double)e4m3fn_to_f32(unit[128u + r_in]));
}

extern "C" __global__ void lossless_linear_kernel(
    const u16* __restrict__ x,
    const u8* __restrict__ w_base,
    void* __restrict__ out,
    u32 m_rows,
    u32 n_rows,
    u32 k_cols,
    u32 quant_kind,
    u32 bits,
    u32 group_size,
    u64 code_row_bytes,
    u64 high_offset,
    u64 high_row_bytes,
    u64 scale_offset,
    u64 scale_row_bytes,
    u64 coeff_offset,
    int flag_arg,
    int out_f32
) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = (u64)m_rows * (u64)n_rows;
    if (idx >= total) {
        return;
    }
    u32 m = (u32)(idx / (u64)n_rows);
    u32 n = (u32)(idx % (u64)n_rows);
    const u16* x_row = x + (u64)m * (u64)k_cols;

    double acc = 0.0;
    for (u32 c = 0u; c < k_cols; ++c) {
        double xv = (double)bf16_to_f32(x_row[c]);
        double wv = ll_decode_weight_f64(
            w_base, n, c, k_cols, quant_kind, bits, group_size,
            code_row_bytes, high_offset, high_row_bytes, scale_offset, scale_row_bytes
        );
        acc = __dadd_rn(acc, __dmul_rn(xv, wv));
    }

    if (quant_kind == 1u) {
        double sc = (flag_arg != 0)
            ? (double)((const float*)(w_base + scale_offset))[n]
            : (double)bf16_to_f32(((const u16*)(w_base + scale_offset))[n]);
        acc = __dmul_rn(acc, sc);
    } else if (quant_kind == 4u || quant_kind == 5u) {
        double coeff = (double)(*((const float*)(w_base + coeff_offset)));
        acc = (quant_kind == 5u || flag_arg != 0) ? __dmul_rn(acc, coeff) : __ddiv_rn(acc, coeff);
    }

    if (out_f32 != 0) {
        ((float*)out)[idx] = __double2float_rn(acc);
    } else {
        ((u16*)out)[idx] = f64_to_bf16_rn(acc);
    }
}

extern "C" __global__ void lossless_attention_kernel(
    const u16* __restrict__ q,
    const u16* __restrict__ k,
    const u16* __restrict__ v,
    const int* __restrict__ page_table,
    void* __restrict__ out,
    u32 q_tokens,
    u32 past_len,
    u32 n_heads,
    u32 n_kv_heads,
    u32 head_dim,
    double scale,
    u32 sliding_window,
    int out_f32
) {
    // One warp per (qt, qh); fixed deterministic sequential reduction over d and j.
    __shared__ double smem_partial[32][32];

    u32 warp_local = threadIdx.x >> 5;
    u64 warp_id = ((u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x) >> 5;
    u64 total_warps = (u64)q_tokens * (u64)n_heads;
    u32 lane = threadIdx.x & 31u;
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
    u32 slice = (head_dim + 31u) >> 5;
    u32 d_start = lane * slice;
    u32 d_end = d_start + slice;
    if (d_end > head_dim) d_end = head_dim;

    // Pass 1: find exact max score
    double m_val = -1.0 / 0.0;
    for (u32 j = kv_begin; j < kv_end; ++j) {
        const u16* k_vec;
        if (page_table != nullptr) {
            int phys_page = page_table[j >> 6];
            if (phys_page < 0) {
                continue;
            }
            u32 slot = j & 63u;
            k_vec = k + (((u64)phys_page * (u64)n_kv_heads + (u64)kv_h) * 64ull + (u64)slot) * (u64)head_dim;
        } else {
            k_vec = k + ((u64)j * (u64)n_kv_heads + (u64)kv_h) * (u64)head_dim;
        }
        double part = 0.0;
        for (u32 d = d_start; d < d_end; ++d) {
            part = __dadd_rn(part, __dmul_rn((double)bf16_to_f32(q_vec[d]), (double)bf16_to_f32(k_vec[d])));
        }
        smem_partial[warp_local][lane] = part;
        __syncwarp();
        if (lane == 0u) {
            double total_qk = 0.0;
            for (u32 l = 0u; l < 32u; ++l) {
                total_qk = __dadd_rn(total_qk, smem_partial[warp_local][l]);
            }
            double s = __dmul_rn(total_qk, scale);
            smem_partial[warp_local][0] = s;
        }
        __syncwarp();
        double s = smem_partial[warp_local][0];
        if (s > m_val) m_val = s;
    }

    // Pass 2: fixed sequential accumulation in j order
    double den = 0.0;
    double num[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) num[r] = 0.0;

    for (u32 j = kv_begin; j < kv_end; ++j) {
        const u16* k_vec;
        const u16* v_vec;
        if (page_table != nullptr) {
            int phys_page = page_table[j >> 6];
            if (phys_page < 0) {
                continue;
            }
            u32 slot = j & 63u;
            u64 off = (((u64)phys_page * (u64)n_kv_heads + (u64)kv_h) * 64ull + (u64)slot) * (u64)head_dim;
            k_vec = k + off;
            v_vec = v + off;
        } else {
            u64 off = ((u64)j * (u64)n_kv_heads + (u64)kv_h) * (u64)head_dim;
            k_vec = k + off;
            v_vec = v + off;
        }
        double part = 0.0;
        for (u32 d = d_start; d < d_end; ++d) {
            part = __dadd_rn(part, __dmul_rn((double)bf16_to_f32(q_vec[d]), (double)bf16_to_f32(k_vec[d])));
        }
        smem_partial[warp_local][lane] = part;
        __syncwarp();
        if (lane == 0u) {
            double total_qk = 0.0;
            for (u32 l = 0u; l < 32u; ++l) {
                total_qk = __dadd_rn(total_qk, smem_partial[warp_local][l]);
            }
            double s = __dmul_rn(total_qk, scale);
            smem_partial[warp_local][0] = exp(__dsub_rn(s, m_val));
        }
        __syncwarp();
        double p = smem_partial[warp_local][0];
        den = __dadd_rn(den, p);
        #pragma unroll
        for (u32 r = 0u; r < 8u; ++r) {
            u32 d = lane + r * 32u;
            if (d < head_dim) {
                num[r] = __dadd_rn(num[r], __dmul_rn(p, (double)bf16_to_f32(v_vec[d])));
            }
        }
    }

    u64 out_base = ((u64)qt * (u64)n_heads + (u64)qh) * (u64)head_dim;
    #pragma unroll
    for (u32 r = 0u; r < 8u; ++r) {
        u32 d = lane + r * 32u;
        if (d < head_dim) {
            double val = (den > 0.0) ? __ddiv_rn(num[r], den) : 0.0;
            if (out_f32 != 0) {
                ((float*)out)[out_base + d] = __double2float_rn(val);
            } else {
                ((u16*)out)[out_base + d] = f64_to_bf16_rn(val);
            }
        }
    }
}

extern "C" __global__ void lossless_gated_delta_rule_kernel(
    const u16* __restrict__ q,
    const u16* __restrict__ k,
    const u16* __restrict__ v,
    const float* __restrict__ g,
    const u16* __restrict__ beta,
    double* __restrict__ state_inout,
    void* __restrict__ out,
    u32 heads,
    u32 tokens,
    u32 d_k,
    u32 d_v,
    int normalize_qk,
    int out_f32
) {
    __shared__ double s_k[512];
    __shared__ double s_q[512];

    u32 h = blockIdx.x;
    if (h >= heads) {
        return;
    }
    double* st = state_inout + (u64)h * (u64)d_k * (u64)d_v;

    for (u32 t = 0u; t < tokens; ++t) {
        u64 th_k = ((u64)t * (u64)heads + (u64)h) * (u64)d_k;
        u64 th_v = ((u64)t * (u64)heads + (u64)h) * (u64)d_v;
        u64 th_s = (u64)t * (u64)heads + (u64)h;

        for (u32 i = threadIdx.x; i < d_k; i += blockDim.x) {
            s_k[i] = (double)bf16_to_f32(k[th_k + i]);
            s_q[i] = (double)bf16_to_f32(q[th_k + i]);
        }
        __syncthreads();

        if (normalize_qk != 0 && threadIdx.x == 0u) {
            double k_sq = 0.0, q_sq = 0.0;
            for (u32 i = 0u; i < d_k; ++i) {
                k_sq = __dadd_rn(k_sq, __dmul_rn(s_k[i], s_k[i]));
                q_sq = __dadd_rn(q_sq, __dmul_rn(s_q[i], s_q[i]));
            }
            double r_k = 1.0 / sqrt(__dadd_rn(k_sq, 1e-6));
            double r_q = 1.0 / (sqrt(__dadd_rn(q_sq, 1e-6)) * sqrt((double)d_k));
            for (u32 i = 0u; i < d_k; ++i) {
                s_k[i] = __dmul_rn(s_k[i], r_k);
                s_q[i] = __dmul_rn(s_q[i], r_q);
            }
        }
        __syncthreads();

        double decay = exp((double)g[th_s]);
        double beta_t = (double)bf16_to_f32(beta[th_s]);

        for (u32 j = threadIdx.x; j < d_v; j += blockDim.x) {
            double v_hat = 0.0;
            for (u32 i = 0u; i < d_k; ++i) {
                u64 s_idx = (u64)i * (u64)d_v + (u64)j;
                double s_val = __dmul_rn(st[s_idx], decay);
                st[s_idx] = s_val;
                v_hat = __dadd_rn(v_hat, __dmul_rn(s_val, s_k[i]));
            }
            double v_j = (double)bf16_to_f32(v[th_v + j]);
            double delta = __dmul_rn(beta_t, __dsub_rn(v_j, v_hat));
            double out_val = 0.0;
            for (u32 i = 0u; i < d_k; ++i) {
                u64 s_idx = (u64)i * (u64)d_v + (u64)j;
                double s_new = __dadd_rn(st[s_idx], __dmul_rn(s_k[i], delta));
                st[s_idx] = s_new;
                out_val = __dadd_rn(out_val, __dmul_rn(s_new, s_q[i]));
            }
            if (out_f32 != 0) {
                ((float*)out)[th_v + j] = __double2float_rn(out_val);
            } else {
                ((u16*)out)[th_v + j] = f64_to_bf16_rn(out_val);
            }
        }
        __syncthreads();
    }
}
