// Decode vec4 BF16 GEMV (M < 8) and tiled PTX MMA quantized Tensor Core GEMM (M >= 8, sm_80+ / sm_120a).
// Quant kind codes for linear_quant_tiled_tc_kernel:
//   0 = Bf16 (Contiguous), 1 = Fp8Row (RowScale BF16/F32), 2 = Fp8G32E8M0 (G32ScaleRows16),
//   3 = RowSplit (Q2/Q4/Q5/Q6/Q8), 4 = Nvfp4Block (BlockScaleK16M128x4), 5 = Nvfp4Rg16 (Rg16).

#ifndef GEMV_MAX_M
#define GEMV_MAX_M 7u
#endif
#ifndef QTC_BM
#define QTC_BM 32u
#endif
#ifndef QTC_BN
#define QTC_BN 64u
#endif
#ifndef QTC_BK
#define QTC_BK 64u
#endif
#ifndef QTC_WARPS_M
#define QTC_WARPS_M 2u
#endif
#ifndef QTC_WARPS_N
#define QTC_WARPS_N 2u
#endif

#define QTC_THREADS (32u * (QTC_WARPS_M) * (QTC_WARPS_N))
#define QTC_WM_TILES ((QTC_BM) / (16u * (QTC_WARPS_M)))
#define QTC_WN_TILES ((QTC_BN) / (8u * (QTC_WARPS_N)))
#define QTC_STRIDE ((QTC_BK) + 8u)
#define QTC_STAGE_BYTES (2u * ((QTC_BM) + (QTC_BN)) * (QTC_STRIDE))
#if (QTC_STAGE_BYTES * 2u) <= 49152u
#define QTC_STAGES 2u
#else
#define QTC_STAGES 1u
#endif

struct __align__(16) U128 {
    u32 w0;
    u32 w1;
    u32 w2;
    u32 w3;
};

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

    float acc[GEMV_MAX_M];
    #pragma unroll
    for (u32 m = 0u; m < GEMV_MAX_M; ++m) {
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

extern "C" __global__ void linear_bf16_gemv_m1_2row_kernel(
    const u16* __restrict__ x,
    const u16* __restrict__ w,
    void* __restrict__ out,
    u32 n_rows,
    u32 k_cols,
    int add_to_out,
    int out_f32
) {
    u64 warp_id = ((u64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 n0 = (u32)(warp_id << 1);
    if (n0 >= n_rows) {
        return;
    }
    u32 n1 = n0 + 1u;
    bool has_n1 = n1 < n_rows;
    u32 k_vecs = k_cols >> 3;
    const U128* x_vec = (const U128*)x;
    const U128* w0_vec = (const U128*)(w + (u64)n0 * (u64)k_cols);
    const U128* w1_vec = has_n1 ? (const U128*)(w + (u64)n1 * (u64)k_cols) : w0_vec;
    float a0_e = 0.0f, a0_o = 0.0f, a1_e = 0.0f, a1_o = 0.0f;
    for (u32 v = lane; v < k_vecs; v += 32u) {
        U128 xv = x_vec[v];
        U128 wv0 = w0_vec[v];
        u32 xw[4] = {xv.w0, xv.w1, xv.w2, xv.w3};
        u32 ww0[4] = {wv0.w0, wv0.w1, wv0.w2, wv0.w3};
        float xf[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            xf[2 * i] = bf16_to_f32((u16)(xw[i] & 0xffffu));
            xf[2 * i + 1] = bf16_to_f32((u16)(xw[i] >> 16));
            a0_e = fmaf(xf[2 * i], bf16_to_f32((u16)(ww0[i] & 0xffffu)), a0_e);
            a0_o = fmaf(xf[2 * i + 1], bf16_to_f32((u16)(ww0[i] >> 16)), a0_o);
        }
        if (has_n1) {
            U128 wv1 = w1_vec[v];
            u32 ww1[4] = {wv1.w0, wv1.w1, wv1.w2, wv1.w3};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                a1_e = fmaf(xf[2 * i], bf16_to_f32((u16)(ww1[i] & 0xffffu)), a1_e);
                a1_o = fmaf(xf[2 * i + 1], bf16_to_f32((u16)(ww1[i] >> 16)), a1_o);
            }
        }
    }
    float s0 = warp_reduce_sum(a0_e + a0_o);
    float s1 = has_n1 ? warp_reduce_sum(a1_e + a1_o) : 0.0f;
    if (lane == 0u) {
        if (out_f32 != 0) {
            float* out_f = (float*)out;
            out_f[n0] = ((add_to_out != 0) ? out_f[n0] : 0.0f) + s0;
            if (has_n1) out_f[n1] = ((add_to_out != 0) ? out_f[n1] : 0.0f) + s1;
        } else {
            u16* out_b = (u16*)out;
            float p0 = (add_to_out != 0) ? bf16_to_f32(out_b[n0]) : 0.0f;
            out_b[n0] = f32_to_bf16_rn(p0 + s0);
            if (has_n1) {
                float p1 = (add_to_out != 0) ? bf16_to_f32(out_b[n1]) : 0.0f;
                out_b[n1] = f32_to_bf16_rn(p1 + s1);
            }
        }
    }
}

__device__ __forceinline__ void qtc_load_tiles(
    u16 (*as)[QTC_STRIDE],
    u16 (*bs)[QTC_STRIDE],
    const u16* __restrict__ x,
    const u8* __restrict__ w_base,
    u32 block_m,
    u32 block_n,
    u32 m_rows,
    u32 n_rows,
    u64 k0,
    u32 k_cols,
    u32 tid,
    bool x_vec_ok,
    u32 quant_kind,
    u32 bits,
    u32 group_size,
    u64 code_row_bytes,
    u64 high_offset,
    u64 high_row_bytes,
    u64 scale_offset
) {
    const u32 vec_per_row = QTC_BK / 8u;
    const U128 zero128 = {0u, 0u, 0u, 0u};
    if (x_vec_ok && ((u64)k_cols - k0 >= (u64)QTC_BK)) {
        #pragma unroll
        for (u32 v = tid; v < QTC_BM * vec_per_row; v += QTC_THREADS) {
            u32 r = v / vec_per_row;
            u32 col = (v % vec_per_row) * 8u;
            u32 gm = block_m + r;
            U128 val = (gm < m_rows)
                ? *(const U128*)(x + (u64)gm * k_cols + k0 + (u64)col)
                : zero128;
            *(U128*)(&as[r][col]) = val;
        }
    } else {
        #pragma unroll
        for (u32 idx = tid; idx < QTC_BM * QTC_BK; idx += QTC_THREADS) {
            u32 r = idx / QTC_BK;
            u32 c = idx % QTC_BK;
            u32 gm = block_m + r;
            u64 gk = k0 + (u64)c;
            as[r][c] = (gm < m_rows && gk < (u64)k_cols) ? x[(u64)gm * k_cols + gk] : (u16)0u;
        }
    }
    if (!load_quant_tile_to_smem_bf16(
            &bs[0][0], QTC_STRIDE, QTC_BN, QTC_BK, QTC_THREADS, tid,
            w_base, block_n, n_rows, k0, k_cols, quant_kind, scale_offset)) {
        #pragma unroll
        for (u32 idx = tid; idx < QTC_BN * QTC_BK; idx += QTC_THREADS) {
            u32 r = idx / QTC_BK;
            u32 c = idx % QTC_BK;
            u32 gn = block_n + r;
            u64 gk = k0 + (u64)c;
            bs[r][c] = (gn < n_rows && gk < (u64)k_cols)
                ? decode_quant_elem_bf16(
                    w_base, gn, (u32)gk, k_cols, quant_kind, bits, group_size,
                    code_row_bytes, high_offset, high_row_bytes, scale_offset
                )
                : (u16)0u;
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
    __shared__ __align__(16) u16 As[QTC_STAGES][QTC_BM][QTC_STRIDE];
    __shared__ __align__(16) u16 Bs[QTC_STAGES][QTC_BN][QTC_STRIDE];

    const u32 tid = threadIdx.x;
    const u32 warp_id = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 warp_m = warp_id / QTC_WARPS_N;
    const u32 warp_n = warp_id % QTC_WARPS_N;

    const u32 block_n = blockIdx.x * QTC_BN;
    const u32 block_m = blockIdx.y * QTC_BM;

    const u32 group_id = lane >> 2;
    const u32 tid_in_group = lane & 3u;
    const u32 k_pair0 = tid_in_group * 2u;
    const u32 k_pair1 = k_pair0 + 8u;

    float acc[QTC_WM_TILES][QTC_WN_TILES][4];
    #pragma unroll
    for (u32 mt = 0u; mt < QTC_WM_TILES; ++mt) {
        #pragma unroll
        for (u32 nt = 0u; nt < QTC_WN_TILES; ++nt) {
            acc[mt][nt][0] = 0.0f;
            acc[mt][nt][1] = 0.0f;
            acc[mt][nt][2] = 0.0f;
            acc[mt][nt][3] = 0.0f;
        }
    }

    const bool x_vec_ok = ((k_cols & 7u) == 0u) && (((u64)x & 15u) == 0u);
    const u32 a_warp_base = warp_m * QTC_WM_TILES * 16u + group_id;
    const u32 b_warp_base = warp_n * QTC_WN_TILES * 8u + group_id;

#if QTC_STAGES == 2u
    qtc_load_tiles(
        As[0], Bs[0], x, w_base, block_m, block_n, m_rows, n_rows, 0ull, k_cols,
        tid, x_vec_ok, quant_kind, bits, group_size, code_row_bytes,
        high_offset, high_row_bytes, scale_offset
    );
    __syncthreads();
    u32 stage = 0u;
#endif

    for (u64 k0 = 0ull; k0 < (u64)k_cols; k0 += (u64)QTC_BK) {
#if QTC_STAGES == 2u
        u32 cur = stage;
        u32 next_stage = stage ^ 1u;
        u64 k_next = k0 + (u64)QTC_BK;
        if (k_next < (u64)k_cols) {
            qtc_load_tiles(
                As[next_stage], Bs[next_stage], x, w_base, block_m, block_n, m_rows, n_rows,
                k_next, k_cols, tid, x_vec_ok, quant_kind, bits, group_size,
                code_row_bytes, high_offset, high_row_bytes, scale_offset
            );
        }
#else
        u32 cur = 0u;
        qtc_load_tiles(
            As[0], Bs[0], x, w_base, block_m, block_n, m_rows, n_rows,
            k0, k_cols, tid, x_vec_ok, quant_kind, bits, group_size,
            code_row_bytes, high_offset, high_row_bytes, scale_offset
        );
        __syncthreads();
#endif

        if (quant_kind == 3u) {
            const u32 n_sub_groups = QTC_BK / group_size;
            const u32 subs_per_grp = group_size >> 4;
            for (u32 sg = 0u; sg < n_sub_groups; ++sg) {
                if ((u64)k0 + (u64)sg * (u64)group_size >= (u64)k_cols) {
                    break;
                }
                float g_acc[QTC_WM_TILES][QTC_WN_TILES][4];
                #pragma unroll
                for (u32 mt = 0u; mt < QTC_WM_TILES; ++mt) {
                    #pragma unroll
                    for (u32 nt = 0u; nt < QTC_WN_TILES; ++nt) {
                        g_acc[mt][nt][0] = 0.0f;
                        g_acc[mt][nt][1] = 0.0f;
                        g_acc[mt][nt][2] = 0.0f;
                        g_acc[mt][nt][3] = 0.0f;
                    }
                }
                for (u32 ks = 0u; ks < subs_per_grp; ++ks) {
                    u32 k_sub = sg * group_size + ks * 16u;
                    u32 a_frag[QTC_WM_TILES][4];
                    u32 b_frag[QTC_WN_TILES][2];
                    #pragma unroll
                    for (u32 mt = 0u; mt < QTC_WM_TILES; ++mt) {
                        u32 r0 = a_warp_base + mt * 16u;
                        a_frag[mt][0] = *(const u32*)(&As[cur][r0][k_sub + k_pair0]);
                        a_frag[mt][1] = *(const u32*)(&As[cur][r0 + 8u][k_sub + k_pair0]);
                        a_frag[mt][2] = *(const u32*)(&As[cur][r0][k_sub + k_pair1]);
                        a_frag[mt][3] = *(const u32*)(&As[cur][r0 + 8u][k_sub + k_pair1]);
                    }
                    #pragma unroll
                    for (u32 nt = 0u; nt < QTC_WN_TILES; ++nt) {
                        u32 bc = b_warp_base + nt * 8u;
                        b_frag[nt][0] = *(const u32*)(&Bs[cur][bc][k_sub + k_pair0]);
                        b_frag[nt][1] = *(const u32*)(&Bs[cur][bc][k_sub + k_pair1]);
                    }
                    #pragma unroll
                    for (u32 mt = 0u; mt < QTC_WM_TILES; ++mt) {
                        #pragma unroll
                        for (u32 nt = 0u; nt < QTC_WN_TILES; ++nt) {
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                                : "=f"(g_acc[mt][nt][0]), "=f"(g_acc[mt][nt][1]), "=f"(g_acc[mt][nt][2]), "=f"(g_acc[mt][nt][3])
                                : "r"(a_frag[mt][0]), "r"(a_frag[mt][1]), "r"(a_frag[mt][2]), "r"(a_frag[mt][3]),
                                  "r"(b_frag[nt][0]), "r"(b_frag[nt][1]),
                                  "f"(g_acc[mt][nt][0]), "f"(g_acc[mt][nt][1]), "f"(g_acc[mt][nt][2]), "f"(g_acc[mt][nt][3])
                            );
                        }
                    }
                }
                u32 g_idx = (u32)(k0 / (u64)group_size) + sg;
                const u8* s_plane = w_base + scale_offset;
                #pragma unroll
                for (u32 nt = 0u; nt < QTC_WN_TILES; ++nt) {
                    u32 n0 = block_n + (warp_n * QTC_WN_TILES + nt) * 8u + tid_in_group * 2u;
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
                    #pragma unroll
                    for (u32 mt = 0u; mt < QTC_WM_TILES; ++mt) {
                        acc[mt][nt][0] += g_acc[mt][nt][0] * s0;
                        acc[mt][nt][1] += g_acc[mt][nt][1] * s1;
                        acc[mt][nt][2] += g_acc[mt][nt][2] * s0;
                        acc[mt][nt][3] += g_acc[mt][nt][3] * s1;
                    }
                }
            }
        } else {
            #pragma unroll
            for (u32 k_sub = 0u; k_sub < QTC_BK; k_sub += 16u) {
                u32 a_frag[QTC_WM_TILES][4];
                u32 b_frag[QTC_WN_TILES][2];
                #pragma unroll
                for (u32 mt = 0u; mt < QTC_WM_TILES; ++mt) {
                    u32 r0 = a_warp_base + mt * 16u;
                    a_frag[mt][0] = *(const u32*)(&As[cur][r0][k_sub + k_pair0]);
                    a_frag[mt][1] = *(const u32*)(&As[cur][r0 + 8u][k_sub + k_pair0]);
                    a_frag[mt][2] = *(const u32*)(&As[cur][r0][k_sub + k_pair1]);
                    a_frag[mt][3] = *(const u32*)(&As[cur][r0 + 8u][k_sub + k_pair1]);
                }
                #pragma unroll
                for (u32 nt = 0u; nt < QTC_WN_TILES; ++nt) {
                    u32 bc = b_warp_base + nt * 8u;
                    b_frag[nt][0] = *(const u32*)(&Bs[cur][bc][k_sub + k_pair0]);
                    b_frag[nt][1] = *(const u32*)(&Bs[cur][bc][k_sub + k_pair1]);
                }
                #pragma unroll
                for (u32 mt = 0u; mt < QTC_WM_TILES; ++mt) {
                    #pragma unroll
                    for (u32 nt = 0u; nt < QTC_WN_TILES; ++nt) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=f"(acc[mt][nt][0]), "=f"(acc[mt][nt][1]), "=f"(acc[mt][nt][2]), "=f"(acc[mt][nt][3])
                            : "r"(a_frag[mt][0]), "r"(a_frag[mt][1]), "r"(a_frag[mt][2]), "r"(a_frag[mt][3]),
                              "r"(b_frag[nt][0]), "r"(b_frag[nt][1]),
                              "f"(acc[mt][nt][0]), "f"(acc[mt][nt][1]), "f"(acc[mt][nt][2]), "f"(acc[mt][nt][3])
                        );
                    }
                }
            }
        }
        __syncthreads();
#if QTC_STAGES == 2u
        stage = next_stage;
#endif
    }

    const u32 n_base = block_n + warp_n * QTC_WN_TILES * 8u + tid_in_group * 2u;
    const float nv_coeff = (quant_kind == 4u || quant_kind == 5u) ? *((const float*)(w_base + coeff_offset)) : 1.0f;
    const float nv_mult = (quant_kind == 5u || flag_arg != 0) ? nv_coeff : (1.0f / nv_coeff);

    #pragma unroll
    for (u32 nt = 0u; nt < QTC_WN_TILES; ++nt) {
        u32 n0 = n_base + nt * 8u;
        u32 n1 = n0 + 1u;
        float mult0 = 1.0f, mult1 = 1.0f;
        if (quant_kind == 1u) {
            if (n0 < n_rows) {
                mult0 = (flag_arg != 0) ? ((const float*)(w_base + scale_offset))[n0]
                                        : bf16_to_f32(((const u16*)(w_base + scale_offset))[n0]);
            }
            if (n1 < n_rows) {
                mult1 = (flag_arg != 0) ? ((const float*)(w_base + scale_offset))[n1]
                                        : bf16_to_f32(((const u16*)(w_base + scale_offset))[n1]);
            }
        } else if (quant_kind == 4u || quant_kind == 5u) {
            mult0 = nv_mult;
            mult1 = nv_mult;
        }
        #pragma unroll
        for (u32 mt = 0u; mt < QTC_WM_TILES; ++mt) {
            u32 m0 = block_m + (warp_m * QTC_WM_TILES + mt) * 16u + group_id;
            u32 m1 = m0 + 8u;
            float v00 = acc[mt][nt][0] * mult0;
            float v01 = acc[mt][nt][1] * mult1;
            float v10 = acc[mt][nt][2] * mult0;
            float v11 = acc[mt][nt][3] * mult1;
            if (out_f32 != 0) {
                float* out_f = (float*)out;
                if (m0 < m_rows) {
                    if (n0 < n_rows) { u64 i = (u64)m0 * n_rows + n0; out_f[i] = ((add_to_out != 0) ? out_f[i] : 0.0f) + v00; }
                    if (n1 < n_rows) { u64 i = (u64)m0 * n_rows + n1; out_f[i] = ((add_to_out != 0) ? out_f[i] : 0.0f) + v01; }
                }
                if (m1 < m_rows) {
                    if (n0 < n_rows) { u64 i = (u64)m1 * n_rows + n0; out_f[i] = ((add_to_out != 0) ? out_f[i] : 0.0f) + v10; }
                    if (n1 < n_rows) { u64 i = (u64)m1 * n_rows + n1; out_f[i] = ((add_to_out != 0) ? out_f[i] : 0.0f) + v11; }
                }
            } else {
                u16* out_b = (u16*)out;
                if (m0 < m_rows) {
                    if (n0 < n_rows) { u64 i = (u64)m0 * n_rows + n0; float p = (add_to_out != 0) ? bf16_to_f32(out_b[i]) : 0.0f; out_b[i] = f32_to_bf16_rn(p + v00); }
                    if (n1 < n_rows) { u64 i = (u64)m0 * n_rows + n1; float p = (add_to_out != 0) ? bf16_to_f32(out_b[i]) : 0.0f; out_b[i] = f32_to_bf16_rn(p + v01); }
                }
                if (m1 < m_rows) {
                    if (n0 < n_rows) { u64 i = (u64)m1 * n_rows + n0; float p = (add_to_out != 0) ? bf16_to_f32(out_b[i]) : 0.0f; out_b[i] = f32_to_bf16_rn(p + v10); }
                    if (n1 < n_rows) { u64 i = (u64)m1 * n_rows + n1; float p = (add_to_out != 0) ? bf16_to_f32(out_b[i]) : 0.0f; out_b[i] = f32_to_bf16_rn(p + v11); }
                }
            }
        }
    }
}
