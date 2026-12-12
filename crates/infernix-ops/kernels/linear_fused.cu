// Fused linear epilogue kernels: linear_add (warp fallback for M<8), linear_pair, and linear_swiglu.
// Quant kind codes: 0=Bf16, 1=Fp8Row, 2=Fp8G32E8M0, 3=RowSplit, 4=Nvfp4Block, 5=Nvfp4Rg16.

__device__ __forceinline__ int fused_sign_extend_i32(u32 val, u32 bits) {
    u32 sign = 1u << (bits - 1u);
    return (val & sign) ? ((int)val - (int)(1u << bits)) : (int)val;
}

__device__ __forceinline__ float decode_elem_f32(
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
    u64 scale_row_bytes,
    u64 coeff_offset,
    int flag_arg
) {
    if (quant_kind == 0u) {
        return bf16_to_f32(((const u16*)w_base)[(u64)n * (u64)k_cols + (u64)c]);
    }
    if (quant_kind == 1u) {
        float sc = (flag_arg != 0)
            ? ((const float*)(w_base + scale_offset))[n]
            : bf16_to_f32(((const u16*)(w_base + scale_offset))[n]);
        return e4m3fn_to_f32(w_base[(u64)n * (u64)k_cols + (u64)c]) * sc;
    }
    if (quant_kind == 2u) {
        u32 groups = k_cols >> 5;
        u64 s_idx = (u64)(n >> 4) * (u64)groups * 16ull + (u64)(n & 15u) + (u64)(c >> 5) * 16ull;
        return e4m3fn_to_f32(w_base[(u64)n * (u64)k_cols + (u64)c]) *
               ue8m0_to_f32(w_base[scale_offset + s_idx]);
    }
    if (quant_kind == 3u) {
        const u8* c_row = w_base + (u64)n * code_row_bytes;
        const u8* s_row = w_base + scale_offset + (u64)n * scale_row_bytes;
        u32 g = c / group_size;
        u32 elem = c % group_size;
        u16 s_bits = (u16)s_row[g * 2u] | ((u16)s_row[g * 2u + 1u] << 8);
        float scale = fp16_to_f32(s_bits);
        int code = 0;
        if (bits == 8u) {
            code = (int)((signed char)c_row[c]);
        } else if (bits == 2u) {
            u8 b = c_row[g * 16u + (elem >> 2)];
            code = fused_sign_extend_i32((b >> ((elem & 3u) * 2u)) & 0x03u, 2u);
        } else if (bits == 4u) {
            u8 b = c_row[g * 32u + (elem >> 1)];
            u32 u = (elem & 1u) ? (b >> 4) : (b & 0x0Fu);
            code = fused_sign_extend_i32(u, 4u);
        } else if (bits == 5u) {
            const u8* h_row = w_base + high_offset + (u64)n * high_row_bytes;
            u8 b = c_row[g * 32u + (elem >> 1)];
            u32 lo = (elem & 1u) ? (b >> 4) : (b & 0x0Fu);
            u32 hi = (h_row[g * 8u + (elem >> 3)] >> (elem & 7u)) & 0x01u;
            code = fused_sign_extend_i32(lo | (hi << 4), 5u);
        } else {
            const u8* h_row = w_base + high_offset + (u64)n * high_row_bytes;
            u8 b = c_row[g * 32u + (elem >> 1)];
            u32 lo = (elem & 1u) ? (b >> 4) : (b & 0x0Fu);
            u32 bp = elem * 2u;
            u32 hi = (h_row[g * 16u + (bp >> 3)] >> (bp & 7u)) & 0x03u;
            code = fused_sign_extend_i32(lo | (hi << 4), 6u);
        }
        return (float)code * scale;
    }
    float coeff = *((const float*)(w_base + coeff_offset));
    if (quant_kind == 4u) {
        const u8* c_row = w_base + (u64)n * (u64)(k_cols >> 1);
        u8 b = c_row[c >> 1];
        u32 nib = (c & 1u) ? (b >> 4) : (b & 0x0Fu);
        u32 inner = n % 128u;
        u32 g = c >> 4;
        u64 s_off = scale_offset +
                    (u64)((n / 128u) * (k_cols / 64u) + (g >> 2)) * 512ull +
                    (u64)((inner % 32u) * 16u + (inner / 32u) * 4u + (g & 3u));
        float w = e2m1_to_f32(nib) * e4m3fn_to_f32(w_base[s_off]);
        return (flag_arg != 0) ? (w * coeff) : (w / coeff);
    }
    // quant_kind == 5u (Rg16)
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
    return e2m1_to_f32(nib) * e4m3fn_to_f32(unit[128u + r_in]) * coeff;
}

__device__ __forceinline__ float fused_dot_warp(
    const u16* __restrict__ x_row,
    const u8* __restrict__ w_base,
    u32 n,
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
    u32 lane
) {
    if (quant_kind == 4u) {
        return dot_nvfp4_block_warp(
            x_row, w_base, n, k_cols, scale_offset, coeff_offset, flag_arg, lane
        );
    }
    if (quant_kind == 0u) {
        return dot_bf16_vec4_warp(x_row, ((const u16*)w_base) + (u64)n * k_cols, k_cols, lane);
    }
    if (quant_kind == 1u) {
        return dot_fp8_row_warp(x_row, w_base, n, k_cols, scale_offset, flag_arg, lane);
    }
    if (quant_kind == 2u) {
        return dot_fp8_g32_warp(x_row, w_base, n, k_cols, scale_offset, lane);
    }
    if (quant_kind == 5u) {
        return dot_nvfp4_rg16_warp(x_row, w_base, n, k_cols, coeff_offset, lane);
    }
    float acc = 0.0f;
    for (u32 c = lane; c < k_cols; c += 32u) {
        float w = decode_elem_f32(
            w_base, n, c, k_cols, quant_kind, bits, group_size,
            code_row_bytes, high_offset, high_row_bytes, scale_offset,
            scale_row_bytes, coeff_offset, flag_arg
        );
        acc += bf16_to_f32(x_row[c]) * w;
    }
    return warp_reduce_sum(acc);
}

extern "C" __global__ void linear_add_warp_kernel(
    const u16* __restrict__ x,
    const u8* __restrict__ w_base,
    void* __restrict__ residual,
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
    u64 warp_id = ((u64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    u32 lane = threadIdx.x & 31u;
    u64 total = (u64)m_rows * (u64)n_rows;
    if (warp_id >= total) {
        return;
    }
    u32 m = (u32)(warp_id / (u64)n_rows);
    u32 n = (u32)(warp_id % (u64)n_rows);
    const u16* x_row = x + (u64)m * (u64)k_cols;

    float acc = fused_dot_warp(
        x_row, w_base, n, k_cols, quant_kind, bits, group_size,
        code_row_bytes, high_offset, high_row_bytes, scale_offset,
        scale_row_bytes, coeff_offset, flag_arg, lane
    );
    if (lane == 0u) {
        if (out_f32 != 0) {
            float* r = (float*)residual;
            r[warp_id] += acc;
        } else {
            u16* r = (u16*)residual;
            r[warp_id] = f32_to_bf16_rn(bf16_to_f32(r[warp_id]) + acc);
        }
    }
}

extern "C" __global__ void linear_add_nvfp4_2row_kernel(
    const u16* __restrict__ x,
    const u8* __restrict__ w_base,
    void* __restrict__ residual,
    u32 m_rows,
    u32 n_rows,
    u32 k_cols,
    u64 scale_offset,
    u64 coeff_offset,
    int multiply_coeff,
    int out_f32
) {
    u64 warp_id = ((u64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row_pairs = (n_rows + 1u) >> 1;
    u64 total_warps = (u64)m_rows * (u64)row_pairs;
    if (warp_id >= total_warps) {
        return;
    }
    u32 m = (u32)(warp_id / (u64)row_pairs);
    u32 n0 = ((u32)(warp_id % (u64)row_pairs)) << 1;
    u32 n1 = n0 + 1u;
    const u16* x_row = x + (u64)m * (u64)k_cols;

    if (n1 < n_rows) {
        float a0 = 0.0f;
        float a1 = 0.0f;
        dot_nvfp4_block_pair_warp(
            x_row, w_base, n0, w_base, n1, k_cols,
            scale_offset, coeff_offset, multiply_coeff, lane, &a0, &a1
        );
        if (lane == 0u) {
            u64 o0 = (u64)m * (u64)n_rows + (u64)n0;
            if (out_f32 != 0) {
                float* r = (float*)residual;
                r[o0] += a0;
                r[o0 + 1ull] += a1;
            } else {
                u16* r = (u16*)residual;
                r[o0] = f32_to_bf16_rn(bf16_to_f32(r[o0]) + a0);
                r[o0 + 1ull] = f32_to_bf16_rn(bf16_to_f32(r[o0 + 1ull]) + a1);
            }
        }
    } else {
        float acc = dot_nvfp4_block_warp(
            x_row, w_base, n0, k_cols, scale_offset, coeff_offset, multiply_coeff, lane
        );
        if (lane == 0u) {
            u64 o0 = (u64)m * (u64)n_rows + (u64)n0;
            if (out_f32 != 0) {
                float* r = (float*)residual;
                r[o0] += acc;
            } else {
                u16* r = (u16*)residual;
                r[o0] = f32_to_bf16_rn(bf16_to_f32(r[o0]) + acc);
            }
        }
    }
}

extern "C" __global__ void linear_pair_warp_kernel(
    const u16* __restrict__ x,
    const u8* __restrict__ w1_base,
    const u8* __restrict__ w2_base,
    void* __restrict__ out1,
    void* __restrict__ out2,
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
    u64 warp_id = ((u64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    u32 lane = threadIdx.x & 31u;
    u64 total = (u64)m_rows * (u64)n_rows;
    if (warp_id >= total) {
        return;
    }
    u32 m = (u32)(warp_id / (u64)n_rows);
    u32 n = (u32)(warp_id % (u64)n_rows);
    const u16* x_row = x + (u64)m * (u64)k_cols;

    float acc1 = 0.0f;
    float acc2 = 0.0f;
    if (quant_kind == 4u) {
        dot_nvfp4_block_pair_warp(
            x_row, w1_base, n, w2_base, n, k_cols, scale_offset, coeff_offset, flag_arg, lane,
            &acc1, &acc2
        );
    } else if (quant_kind != 3u) {
        acc1 = fused_dot_warp(
            x_row, w1_base, n, k_cols, quant_kind, bits, group_size,
            code_row_bytes, high_offset, high_row_bytes, scale_offset,
            scale_row_bytes, coeff_offset, flag_arg, lane
        );
        acc2 = fused_dot_warp(
            x_row, w2_base, n, k_cols, quant_kind, bits, group_size,
            code_row_bytes, high_offset, high_row_bytes, scale_offset,
            scale_row_bytes, coeff_offset, flag_arg, lane
        );
    } else {
        for (u32 c = lane; c < k_cols; c += 32u) {
            float xv = bf16_to_f32(x_row[c]);
            float w1 = decode_elem_f32(
                w1_base, n, c, k_cols, quant_kind, bits, group_size,
                code_row_bytes, high_offset, high_row_bytes, scale_offset,
                scale_row_bytes, coeff_offset, flag_arg
            );
            float w2 = decode_elem_f32(
                w2_base, n, c, k_cols, quant_kind, bits, group_size,
                code_row_bytes, high_offset, high_row_bytes, scale_offset,
                scale_row_bytes, coeff_offset, flag_arg
            );
            acc1 += xv * w1;
            acc2 += xv * w2;
        }
        acc1 = warp_reduce_sum(acc1);
        acc2 = warp_reduce_sum(acc2);
    }
    if (lane == 0u) {
        if (out_f32 != 0) {
            ((float*)out1)[warp_id] = acc1;
            ((float*)out2)[warp_id] = acc2;
        } else {
            ((u16*)out1)[warp_id] = f32_to_bf16_rn(acc1);
            ((u16*)out2)[warp_id] = f32_to_bf16_rn(acc2);
        }
    }
}

extern "C" __global__ void linear_swiglu_warp_kernel(
    const u16* __restrict__ x,
    const u8* __restrict__ w_base,
    void* __restrict__ out,
    u32 m_rows,
    u32 n_half,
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
    u64 warp_id = ((u64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    u32 lane = threadIdx.x & 31u;
    u64 total = (u64)m_rows * (u64)n_half;
    if (warp_id >= total) {
        return;
    }
    u32 m = (u32)(warp_id / (u64)n_half);
    u32 n = (u32)(warp_id % (u64)n_half);
    const u16* x_row = x + (u64)m * (u64)k_cols;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if (quant_kind == 4u) {
        dot_nvfp4_block_pair_warp(
            x_row, w_base, n, w_base, n + n_half, k_cols, scale_offset, coeff_offset, flag_arg,
            lane, &acc_g, &acc_u
        );
    } else if (quant_kind != 3u) {
        acc_g = fused_dot_warp(
            x_row, w_base, n, k_cols, quant_kind, bits, group_size,
            code_row_bytes, high_offset, high_row_bytes, scale_offset,
            scale_row_bytes, coeff_offset, flag_arg, lane
        );
        acc_u = fused_dot_warp(
            x_row, w_base, n + n_half, k_cols, quant_kind, bits, group_size,
            code_row_bytes, high_offset, high_row_bytes, scale_offset,
            scale_row_bytes, coeff_offset, flag_arg, lane
        );
    } else {
        for (u32 c = lane; c < k_cols; c += 32u) {
            float xv = bf16_to_f32(x_row[c]);
            float wg = decode_elem_f32(
                w_base, n, c, k_cols, quant_kind, bits, group_size,
                code_row_bytes, high_offset, high_row_bytes, scale_offset,
                scale_row_bytes, coeff_offset, flag_arg
            );
            float wu = decode_elem_f32(
                w_base, n + n_half, c, k_cols, quant_kind, bits, group_size,
                code_row_bytes, high_offset, high_row_bytes, scale_offset,
                scale_row_bytes, coeff_offset, flag_arg
            );
            acc_g += xv * wg;
            acc_u += xv * wu;
        }
        acc_g = warp_reduce_sum(acc_g);
        acc_u = warp_reduce_sum(acc_u);
    }
    if (lane == 0u) {
        float val = silu_f32(acc_g) * acc_u;
        if (out_f32 != 0) {
            ((float*)out)[warp_id] = val;
        } else {
            ((u16*)out)[warp_id] = f32_to_bf16_rn(val);
        }
    }
}
