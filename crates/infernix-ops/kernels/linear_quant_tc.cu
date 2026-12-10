// Decode vec4 BF16 GEMV (M < 8) and tiled PTX MMA quantized Tensor Core GEMM (M >= 8, sm_80+ / sm_120a).
// Quant kind codes for linear_quant_tiled_tc_kernel:
//   0 = Bf16 (Contiguous), 1 = Fp8Row (RowScale BF16/F32), 2 = Fp8G32E8M0 (G32ScaleRows16),
//   3 = RowSplit (Q2/Q4/Q5/Q6/Q8), 4 = Nvfp4Block (BlockScaleK16M128x4), 5 = Nvfp4Rg16 (Rg16).

struct __align__(16) U128 {
    u32 w0;
    u32 w1;
    u32 w2;
    u32 w3;
};

__device__ __forceinline__ int tc_sign_extend_i32(u32 val, u32 bits) {
    u32 sign = 1u << (bits - 1u);
    return (val & sign) ? ((int)val - (int)(1u << bits)) : (int)val;
}

__device__ __forceinline__ int decode_row_split_code(
    const u8* w_base,
    u32 n,
    u32 c,
    u32 bits,
    u32 group_size,
    u64 code_row_bytes,
    u64 high_offset,
    u64 high_row_bytes
) {
    const u8* c_row = w_base + (u64)n * code_row_bytes;
    if (bits == 8u) {
        return (int)((signed char)c_row[c]);
    }
    u32 g = c / group_size;
    u32 elem = c % group_size;
    if (bits == 2u) {
        u8 b = c_row[g * 16u + (elem >> 2)];
        return tc_sign_extend_i32((b >> ((elem & 3u) * 2u)) & 0x03u, 2u);
    }
    if (bits == 4u) {
        u8 b = c_row[g * 32u + (elem >> 1)];
        u32 u = (elem & 1u) ? (b >> 4) : (b & 0x0Fu);
        return tc_sign_extend_i32(u, 4u);
    }
    const u8* h_row = w_base + high_offset + (u64)n * high_row_bytes;
    u8 b = c_row[g * 32u + (elem >> 1)];
    u32 lo = (elem & 1u) ? (b >> 4) : (b & 0x0Fu);
    if (bits == 5u) {
        u32 hi = (h_row[g * 8u + (elem >> 3)] >> (elem & 7u)) & 0x01u;
        return tc_sign_extend_i32(lo | (hi << 4), 5u);
    }
    u32 bp = elem * 2u;
    u32 hi = (h_row[g * 16u + (bp >> 3)] >> (bp & 7u)) & 0x03u;
    return tc_sign_extend_i32(lo | (hi << 4), 6u);
}

__device__ __forceinline__ u16 decode_quant_elem_bf16(
    const u8* w_base,
    u32 gn,
    u32 gk,
    u32 k_cols,
    u32 quant_kind,
    u32 bits,
    u32 group_size,
    u64 code_row_bytes,
    u64 high_offset,
    u64 high_row_bytes,
    u64 scale_offset
) {
    if (quant_kind == 0u) {
        return ((const u16*)w_base)[(u64)gn * (u64)k_cols + (u64)gk];
    }
    if (quant_kind == 1u) {
        return f32_to_bf16_rn(e4m3fn_to_f32(w_base[(u64)gn * (u64)k_cols + (u64)gk]));
    }
    if (quant_kind == 2u) {
        u32 groups = k_cols >> 5;
        u64 s_idx = (u64)(gn >> 4) * (u64)groups * 16ull + (u64)(gn & 15u) + (u64)(gk >> 5) * 16ull;
        float w = e4m3fn_to_f32(w_base[(u64)gn * (u64)k_cols + (u64)gk]) *
                  ue8m0_to_f32(w_base[scale_offset + s_idx]);
        return f32_to_bf16_rn(w);
    }
    if (quant_kind == 3u) {
        int code = decode_row_split_code(
            w_base, gn, gk, bits, group_size, code_row_bytes, high_offset, high_row_bytes
        );
        return f32_to_bf16_rn((float)code);
    }
    if (quant_kind == 4u) {
        const u8* c_row = w_base + (u64)gn * (u64)(k_cols >> 1);
        u8 b = c_row[gk >> 1];
        u32 nib = (gk & 1u) ? (b >> 4) : (b & 0x0Fu);
        u32 inner = gn % 128u;
        u32 g = gk >> 4;
        u64 s_off = scale_offset +
                    (u64)((gn / 128u) * (k_cols / 64u) + (g >> 2)) * 512ull +
                    (u64)((inner % 32u) * 16u + (inner / 32u) * 4u + (g & 3u));
        return f32_to_bf16_rn(e2m1_to_f32(nib) * e4m3fn_to_f32(w_base[s_off]));
    }
    // quant_kind == 5u (Rg16)
    u32 grp = gn >> 4;
    u32 r_in = gn & 15u;
    u32 half = r_in >> 3;
    u32 row_half = r_in & 7u;
    u32 b_count = k_cols >> 4;
    u32 blk = gk >> 4;
    u32 kin = gk & 15u;
    const u8* unit = w_base + ((u64)grp * (u64)b_count + (u64)blk) * 144ull;
    u8 b = unit[(kin >> 2) * 32u + row_half * 4u + (kin & 3u)];
    u32 nib = (half != 0u) ? (b >> 4) : (b & 0x0Fu);
    return f32_to_bf16_rn(e2m1_to_f32(nib) * e4m3fn_to_f32(unit[128u + r_in]));
}

extern "C" __global__ void linear_bf16_gemv_vec4_kernel(
    const u16* __restrict__ x,
    const u16* __restrict__ w,
    void* __restrict__ out,
    u32 m_rows,
    u32 n_rows,
    u32 k_cols,
    int add_to_out,
    int out_f32
) {
    u64 warp_id = ((u64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    u32 lane = threadIdx.x & 31u;
    if (warp_id >= (u64)n_rows) {
        return;
    }
    u32 n = (u32)warp_id;
    u32 k_vecs = k_cols >> 3;
    const U128* w_vec = (const U128*)(w + (u64)n * (u64)k_cols);

    float acc[7];
    #pragma unroll
    for (u32 m = 0u; m < 7u; ++m) {
        acc[m] = 0.0f;
    }

    for (u32 v = lane; v < k_vecs; v += 32u) {
        U128 wv = w_vec[v];
        u32 w_words[4] = {wv.w0, wv.w1, wv.w2, wv.w3};
        float wf[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            wf[2 * i] = bf16_to_f32((u16)(w_words[i] & 0xffffu));
            wf[2 * i + 1] = bf16_to_f32((u16)(w_words[i] >> 16));
        }
        for (u32 m = 0u; m < m_rows; ++m) {
            const U128* x_vec = (const U128*)(x + (u64)m * (u64)k_cols);
            U128 xv = x_vec[v];
            u32 x_words[4] = {xv.w0, xv.w1, xv.w2, xv.w3};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float x0 = bf16_to_f32((u16)(x_words[i] & 0xffffu));
                float x1 = bf16_to_f32((u16)(x_words[i] >> 16));
                acc[m] += x0 * wf[2 * i] + x1 * wf[2 * i + 1];
            }
        }
    }

    for (u32 m = 0u; m < m_rows; ++m) {
        float sum = warp_reduce_sum(acc[m]);
        if (lane == 0u) {
            u64 o_idx = (u64)m * (u64)n_rows + (u64)n;
            if (out_f32 != 0) {
                float prev = (add_to_out != 0) ? ((float*)out)[o_idx] : 0.0f;
                ((float*)out)[o_idx] = prev + sum;
            } else {
                float prev = (add_to_out != 0) ? bf16_to_f32(((u16*)out)[o_idx]) : 0.0f;
                ((u16*)out)[o_idx] = f32_to_bf16_rn(prev + sum);
            }
        }
    }
}

extern "C" __global__ void linear_quant_tiled_tc_kernel(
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
    int add_to_out,
    int out_f32
) {
    __shared__ __align__(16) u16 As[32][72];
    __shared__ __align__(16) u16 Bs[64][72];

    const u32 tid = threadIdx.x;
    const u32 warp_id = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 warp_m = warp_id >> 1;
    const u32 warp_n = warp_id & 1u;

    const u32 block_n = blockIdx.x * 64u;
    const u32 block_m = blockIdx.y * 32u;

    const u32 group_id = lane >> 2;
    const u32 tid_in_group = lane & 3u;
    const u32 a_row0 = warp_m * 16u + group_id;
    const u32 a_row1 = a_row0 + 8u;
    const u32 k_pair0 = tid_in_group * 2u;
    const u32 k_pair1 = k_pair0 + 8u;

    float acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    const bool x_vec_ok = ((k_cols & 7u) == 0u) && (((u64)x & 15u) == 0u);
    const u32 load_row_base = tid >> 3;
    const u32 load_col = (tid & 7u) * 8u;
    const U128 zero128 = {0u, 0u, 0u, 0u};

    for (u64 k0 = 0ull; k0 < (u64)k_cols; k0 += 64ull) {
        if (x_vec_ok && ((u64)k_cols - k0 >= 64ull)) {
            #pragma unroll
            for (u32 it = 0u; it < 2u; ++it) {
                u32 r = load_row_base + it * 16u;
                u32 gm = block_m + r;
                U128 val = (gm < m_rows)
                    ? *(const U128*)(x + (u64)gm * k_cols + k0 + (u64)load_col)
                    : zero128;
                *(U128*)(&As[r][load_col]) = val;
            }
        } else {
            #pragma unroll
            for (u32 idx = tid; idx < 32u * 64u; idx += 128u) {
                u32 r = idx >> 6;
                u32 c = idx & 63u;
                u32 gm = block_m + r;
                u64 gk = k0 + (u64)c;
                As[r][c] = (gm < m_rows && gk < (u64)k_cols)
                    ? x[(u64)gm * k_cols + gk]
                    : (u16)0u;
            }
        }

        #pragma unroll
        for (u32 idx = tid; idx < 64u * 64u; idx += 128u) {
            u32 r = idx >> 6;
            u32 c = idx & 63u;
            u32 gn = block_n + r;
            u64 gk = k0 + (u64)c;
            Bs[r][c] = (gn < n_rows && gk < (u64)k_cols)
                ? decode_quant_elem_bf16(
                    w_base, gn, (u32)gk, k_cols, quant_kind, bits, group_size,
                    code_row_bytes, high_offset, high_row_bytes, scale_offset
                )
                : (u16)0u;
        }
        __syncthreads();

        if (quant_kind == 3u) {
            // RowSplit: exact integer codes in Bs, apply per-group FP16 scales per group (32 or 64)
            const u32 n_sub_groups = (group_size == 32u) ? 2u : 1u;
            const u32 subs_per_grp = (group_size == 32u) ? 2u : 4u;
            for (u32 sg = 0u; sg < n_sub_groups; ++sg) {
                if ((u64)k0 + (u64)sg * (u64)group_size >= (u64)k_cols) {
                    break;
                }
                float g_acc[4][4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    g_acc[nt][0] = 0.0f;
                    g_acc[nt][1] = 0.0f;
                    g_acc[nt][2] = 0.0f;
                    g_acc[nt][3] = 0.0f;
                }
                for (u32 ks = 0u; ks < subs_per_grp; ++ks) {
                    u32 k_sub = sg * 32u + ks * 16u;
                    u32 a0 = *(const u32*)(&As[a_row0][k_sub + k_pair0]);
                    u32 a1 = *(const u32*)(&As[a_row1][k_sub + k_pair0]);
                    u32 a2 = *(const u32*)(&As[a_row0][k_sub + k_pair1]);
                    u32 a3 = *(const u32*)(&As[a_row1][k_sub + k_pair1]);
                    #pragma unroll
                    for (u32 nt = 0u; nt < 4; ++nt) {
                        u32 b_col = warp_n * 32u + nt * 8u + group_id;
                        u32 b0 = *(const u32*)(&Bs[b_col][k_sub + k_pair0]);
                        u32 b1 = *(const u32*)(&Bs[b_col][k_sub + k_pair1]);
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=f"(g_acc[nt][0]), "=f"(g_acc[nt][1]), "=f"(g_acc[nt][2]), "=f"(g_acc[nt][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                              "f"(g_acc[nt][0]), "f"(g_acc[nt][1]), "f"(g_acc[nt][2]), "f"(g_acc[nt][3])
                        );
                    }
                }
                u32 g_idx = (u32)(k0 / (u64)group_size) + sg;
                const u8* s_plane = w_base + scale_offset;
                #pragma unroll
                for (u32 nt = 0u; nt < 4; ++nt) {
                    u32 n0 = block_n + warp_n * 32u + nt * 8u + tid_in_group * 2u;
                    u32 n1 = n0 + 1u;
                    float s0 = 0.0f, s1 = 0.0f;
                    if (n0 < n_rows) {
                        const u8* p = s_plane + (u64)n0 * scale_row_bytes + (u64)g_idx * 2ull;
                        s0 = fp16_to_f32((u16)p[0] | ((u16)p[1] << 8));
                    }
                    if (n1 < n_rows) {
                        const u8* p = s_plane + (u64)n1 * scale_row_bytes + (u64)g_idx * 2ull;
                        s1 = fp16_to_f32((u16)p[0] | ((u16)p[1] << 8));
                    }
                    acc[nt][0] += g_acc[nt][0] * s0;
                    acc[nt][1] += g_acc[nt][1] * s1;
                    acc[nt][2] += g_acc[nt][2] * s0;
                    acc[nt][3] += g_acc[nt][3] * s1;
                }
            }
        } else {
            #pragma unroll
            for (u32 k_sub = 0u; k_sub < 64u; k_sub += 16u) {
                u32 a0 = *(const u32*)(&As[a_row0][k_sub + k_pair0]);
                u32 a1 = *(const u32*)(&As[a_row1][k_sub + k_pair0]);
                u32 a2 = *(const u32*)(&As[a_row0][k_sub + k_pair1]);
                u32 a3 = *(const u32*)(&As[a_row1][k_sub + k_pair1]);
                #pragma unroll
                for (u32 nt = 0u; nt < 4; ++nt) {
                    u32 b_col = warp_n * 32u + nt * 8u + group_id;
                    u32 b0 = *(const u32*)(&Bs[b_col][k_sub + k_pair0]);
                    u32 b1 = *(const u32*)(&Bs[b_col][k_sub + k_pair1]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(acc[nt][0]), "=f"(acc[nt][1]), "=f"(acc[nt][2]), "=f"(acc[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                          "f"(acc[nt][0]), "f"(acc[nt][1]), "f"(acc[nt][2]), "f"(acc[nt][3])
                    );
                }
            }
        }
        __syncthreads();
    }

    const u32 m0 = block_m + warp_m * 16u + group_id;
    const u32 m1 = m0 + 8u;
    const u32 n_base = block_n + warp_n * 32u + tid_in_group * 2u;
    const float nv_coeff = (quant_kind == 4u || quant_kind == 5u) ? *((const float*)(w_base + coeff_offset)) : 1.0f;

    #pragma unroll
    for (u32 nt = 0u; nt < 4; ++nt) {
        u32 n0 = n_base + nt * 8u;
        u32 n1 = n0 + 1u;
        float mult0 = 1.0f, mult1 = 1.0f;
        if (quant_kind == 1u) {
            if (n0 < n_rows) {
                mult0 = (flag_arg != 0)
                    ? ((const float*)(w_base + scale_offset))[n0]
                    : bf16_to_f32(((const u16*)(w_base + scale_offset))[n0]);
            }
            if (n1 < n_rows) {
                mult1 = (flag_arg != 0)
                    ? ((const float*)(w_base + scale_offset))[n1]
                    : bf16_to_f32(((const u16*)(w_base + scale_offset))[n1]);
            }
        } else if (quant_kind == 4u || quant_kind == 5u) {
            float c = (quant_kind == 5u || flag_arg != 0) ? nv_coeff : (1.0f / nv_coeff);
            mult0 = c;
            mult1 = c;
        }
        float v00 = acc[nt][0] * mult0;
        float v01 = acc[nt][1] * mult1;
        float v10 = acc[nt][2] * mult0;
        float v11 = acc[nt][3] * mult1;
        if (out_f32 != 0) {
            float* out_f = (float*)out;
            if (m0 < m_rows) {
                if (n0 < n_rows) {
                    u64 idx = (u64)m0 * n_rows + n0;
                    out_f[idx] = ((add_to_out != 0) ? out_f[idx] : 0.0f) + v00;
                }
                if (n1 < n_rows) {
                    u64 idx = (u64)m0 * n_rows + n1;
                    out_f[idx] = ((add_to_out != 0) ? out_f[idx] : 0.0f) + v01;
                }
            }
            if (m1 < m_rows) {
                if (n0 < n_rows) {
                    u64 idx = (u64)m1 * n_rows + n0;
                    out_f[idx] = ((add_to_out != 0) ? out_f[idx] : 0.0f) + v10;
                }
                if (n1 < n_rows) {
                    u64 idx = (u64)m1 * n_rows + n1;
                    out_f[idx] = ((add_to_out != 0) ? out_f[idx] : 0.0f) + v11;
                }
            }
        } else {
            u16* out_b = (u16*)out;
            if (m0 < m_rows) {
                if (n0 < n_rows) {
                    u64 idx = (u64)m0 * n_rows + n0;
                    float prev = (add_to_out != 0) ? bf16_to_f32(out_b[idx]) : 0.0f;
                    out_b[idx] = f32_to_bf16_rn(prev + v00);
                }
                if (n1 < n_rows) {
                    u64 idx = (u64)m0 * n_rows + n1;
                    float prev = (add_to_out != 0) ? bf16_to_f32(out_b[idx]) : 0.0f;
                    out_b[idx] = f32_to_bf16_rn(prev + v01);
                }
            }
            if (m1 < m_rows) {
                if (n0 < n_rows) {
                    u64 idx = (u64)m1 * n_rows + n0;
                    float prev = (add_to_out != 0) ? bf16_to_f32(out_b[idx]) : 0.0f;
                    out_b[idx] = f32_to_bf16_rn(prev + v10);
                }
                if (n1 < n_rows) {
                    u64 idx = (u64)m1 * n_rows + n1;
                    float prev = (add_to_out != 0) ? bf16_to_f32(out_b[idx]) : 0.0f;
                    out_b[idx] = f32_to_bf16_rn(prev + v11);
                }
            }
        }
    }
}
