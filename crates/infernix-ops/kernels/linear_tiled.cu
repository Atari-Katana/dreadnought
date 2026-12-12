// Shared-memory tiled Tensor Core BF16 GEMM (`Y[M, N] = X[M, K] @ W[N, K]^T`)
// using PTX `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` for sm_80+ / sm_120a.

#ifndef TC_BM
#define TC_BM 32u
#endif
#ifndef TC_BN
#define TC_BN 64u
#endif
#ifndef TC_BK
#define TC_BK 64u
#endif
#ifndef TC_WARPS_M
#define TC_WARPS_M 2u
#endif
#ifndef TC_WARPS_N
#define TC_WARPS_N 2u
#endif

#define TC_THREADS (32u * (TC_WARPS_M) * (TC_WARPS_N))
#define TC_WM_TILES ((TC_BM) / (16u * (TC_WARPS_M)))
#define TC_WN_TILES ((TC_BN) / (8u * (TC_WARPS_N)))
#define TC_STRIDE ((TC_BK) + 8u)
#define TC_SMEM_BYTES_2 (2u * 2u * ((TC_BM) + (TC_BN)) * (TC_STRIDE))
#if TC_SMEM_BYTES_2 <= 49152u
#define TC_STAGES 2u
#else
#define TC_STAGES 1u
#endif

struct __align__(16) U128 {
    u32 w0;
    u32 w1;
    u32 w2;
    u32 w3;
};

__device__ __forceinline__ void bf16_tc_load_tile(
    u16 (*As_stage)[TC_STRIDE],
    u16 (*Bs_stage)[TC_STRIDE],
    const u16* __restrict__ x,
    const u16* __restrict__ w,
    u32 block_m,
    u32 block_n,
    u32 m_rows,
    u32 n_rows,
    u32 k_cols,
    u64 k0,
    u32 tid,
    bool vec_aligned
) {
    const u32 vec_per_row = TC_BK / 8u;
    const U128 zero128 = {0u, 0u, 0u, 0u};
    if (vec_aligned && ((u64)k_cols - k0 >= (u64)TC_BK)) {
        #pragma unroll
        for (u32 v = tid; v < TC_BM * vec_per_row; v += TC_THREADS) {
            u32 r = v / vec_per_row;
            u32 col = (v % vec_per_row) * 8u;
            u32 gm = block_m + r;
            U128 val = (gm < m_rows)
                ? *(const U128*)(x + (u64)gm * k_cols + k0 + (u64)col)
                : zero128;
            *(U128*)(&As_stage[r][col]) = val;
        }
        #pragma unroll
        for (u32 v = tid; v < TC_BN * vec_per_row; v += TC_THREADS) {
            u32 r = v / vec_per_row;
            u32 col = (v % vec_per_row) * 8u;
            u32 gn = block_n + r;
            U128 val = (gn < n_rows)
                ? *(const U128*)(w + (u64)gn * k_cols + k0 + (u64)col)
                : zero128;
            *(U128*)(&Bs_stage[r][col]) = val;
        }
    } else {
        #pragma unroll
        for (u32 idx = tid; idx < TC_BM * TC_BK; idx += TC_THREADS) {
            u32 r = idx / TC_BK;
            u32 c = idx % TC_BK;
            u32 gm = block_m + r;
            u64 gk = k0 + (u64)c;
            As_stage[r][c] = (gm < m_rows && gk < (u64)k_cols)
                ? x[(u64)gm * k_cols + gk]
                : (u16)0u;
        }
        #pragma unroll
        for (u32 idx = tid; idx < TC_BN * TC_BK; idx += TC_THREADS) {
            u32 r = idx / TC_BK;
            u32 c = idx % TC_BK;
            u32 gn = block_n + r;
            u64 gk = k0 + (u64)c;
            Bs_stage[r][c] = (gn < n_rows && gk < (u64)k_cols)
                ? w[(u64)gn * k_cols + gk]
                : (u16)0u;
        }
    }
}

// Shared memory stride = TC_BK + 8 u16: 16-byte aligned and 0 bank conflicts on MMA fragment loads.
extern "C" __global__ void linear_bf16_tiled_kernel(
    const u16* __restrict__ x,
    const u16* __restrict__ w,
    void* __restrict__ out,
    u32 m_rows,
    u32 n_rows,
    u32 k_cols,
    int out_f32
) {
    __shared__ __align__(16) u16 As[TC_STAGES][TC_BM][TC_STRIDE];
    __shared__ __align__(16) u16 Bs[TC_STAGES][TC_BN][TC_STRIDE];

    const u32 tid = threadIdx.x;
    const u32 warp_id = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 warp_m = warp_id / TC_WARPS_N;
    const u32 warp_n = warp_id % TC_WARPS_N;

    const u32 block_n = blockIdx.x * TC_BN;
    const u32 block_m = blockIdx.y * TC_BM;

    const u32 group_id = lane >> 2;
    const u32 tid_in_group = lane & 3u;
    const u32 k_pair0 = tid_in_group * 2u;
    const u32 k_pair1 = k_pair0 + 8u;

    float acc[TC_WM_TILES][TC_WN_TILES][4];
    #pragma unroll
    for (u32 mt = 0u; mt < TC_WM_TILES; ++mt) {
        #pragma unroll
        for (u32 nt = 0u; nt < TC_WN_TILES; ++nt) {
            acc[mt][nt][0] = 0.0f;
            acc[mt][nt][1] = 0.0f;
            acc[mt][nt][2] = 0.0f;
            acc[mt][nt][3] = 0.0f;
        }
    }

    const bool vec_aligned =
        ((k_cols & 7u) == 0u) && (((u64)x & 15u) == 0u) && (((u64)w & 15u) == 0u);
    const u32 num_tiles = (k_cols + TC_BK - 1u) / TC_BK;

#if TC_STAGES == 2u
    if (num_tiles > 0u) {
        bf16_tc_load_tile(
            As[0], Bs[0], x, w, block_m, block_n, m_rows, n_rows, k_cols, 0ull, tid, vec_aligned
        );
        __syncthreads();
    }
    for (u32 tile = 0u; tile < num_tiles; ++tile) {
        u32 cur = tile & 1u;
        if (tile + 1u < num_tiles) {
            u32 nxt = cur ^ 1u;
            u64 next_k0 = (u64)(tile + 1u) * (u64)TC_BK;
            bf16_tc_load_tile(
                As[nxt], Bs[nxt], x, w, block_m, block_n, m_rows, n_rows, k_cols, next_k0, tid, vec_aligned
            );
        }
#else
    for (u32 tile = 0u; tile < num_tiles; ++tile) {
        u32 cur = 0u;
        u64 k0 = (u64)tile * (u64)TC_BK;
        bf16_tc_load_tile(
            As[0], Bs[0], x, w, block_m, block_n, m_rows, n_rows, k_cols, k0, tid, vec_aligned
        );
        __syncthreads();
#endif

        #pragma unroll
        for (u32 k_sub = 0u; k_sub < TC_BK; k_sub += 16u) {
            u32 a_frag[TC_WM_TILES][4];
            u32 b_frag[TC_WN_TILES][2];
            #pragma unroll
            for (u32 mt = 0u; mt < TC_WM_TILES; ++mt) {
                u32 a_row0 = (warp_m * TC_WM_TILES + mt) * 16u + group_id;
                u32 a_row1 = a_row0 + 8u;
                a_frag[mt][0] = *(const u32*)(&As[cur][a_row0][k_sub + k_pair0]);
                a_frag[mt][1] = *(const u32*)(&As[cur][a_row1][k_sub + k_pair0]);
                a_frag[mt][2] = *(const u32*)(&As[cur][a_row0][k_sub + k_pair1]);
                a_frag[mt][3] = *(const u32*)(&As[cur][a_row1][k_sub + k_pair1]);
            }
            #pragma unroll
            for (u32 nt = 0u; nt < TC_WN_TILES; ++nt) {
                u32 b_col = (warp_n * TC_WN_TILES + nt) * 8u + group_id;
                b_frag[nt][0] = *(const u32*)(&Bs[cur][b_col][k_sub + k_pair0]);
                b_frag[nt][1] = *(const u32*)(&Bs[cur][b_col][k_sub + k_pair1]);
            }
            #pragma unroll
            for (u32 mt = 0u; mt < TC_WM_TILES; ++mt) {
                #pragma unroll
                for (u32 nt = 0u; nt < TC_WN_TILES; ++nt) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, "
                        "{%4, %5, %6, %7}, "
                        "{%8, %9}, "
                        "{%10, %11, %12, %13};\n"
                        : "=f"(acc[mt][nt][0]), "=f"(acc[mt][nt][1]), "=f"(acc[mt][nt][2]), "=f"(acc[mt][nt][3])
                        : "r"(a_frag[mt][0]), "r"(a_frag[mt][1]), "r"(a_frag[mt][2]), "r"(a_frag[mt][3]),
                          "r"(b_frag[nt][0]), "r"(b_frag[nt][1]),
                          "f"(acc[mt][nt][0]), "f"(acc[mt][nt][1]), "f"(acc[mt][nt][2]), "f"(acc[mt][nt][3])
                    );
                }
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (u32 mt = 0u; mt < TC_WM_TILES; ++mt) {
        u32 m0 = block_m + (warp_m * TC_WM_TILES + mt) * 16u + group_id;
        u32 m1 = m0 + 8u;
        u32 n_base = block_n + warp_n * TC_WN_TILES * 8u + tid_in_group * 2u;

        if (out_f32 != 0) {
            float* out_f = (float*)out;
            #pragma unroll
            for (u32 nt = 0u; nt < TC_WN_TILES; ++nt) {
                u32 n0 = n_base + nt * 8u;
                u32 n1 = n0 + 1u;
                if (m0 < m_rows) {
                    if (n0 < n_rows) out_f[(u64)m0 * n_rows + n0] = acc[mt][nt][0];
                    if (n1 < n_rows) out_f[(u64)m0 * n_rows + n1] = acc[mt][nt][1];
                }
                if (m1 < m_rows) {
                    if (n0 < n_rows) out_f[(u64)m1 * n_rows + n0] = acc[mt][nt][2];
                    if (n1 < n_rows) out_f[(u64)m1 * n_rows + n1] = acc[mt][nt][3];
                }
            }
        } else {
            u16* out_b = (u16*)out;
            #pragma unroll
            for (u32 nt = 0u; nt < TC_WN_TILES; ++nt) {
                u32 n0 = n_base + nt * 8u;
                u32 n1 = n0 + 1u;
                if (m0 < m_rows) {
                    if (n0 < n_rows) out_b[(u64)m0 * n_rows + n0] = f32_to_bf16_rn(acc[mt][nt][0]);
                    if (n1 < n_rows) out_b[(u64)m0 * n_rows + n1] = f32_to_bf16_rn(acc[mt][nt][1]);
                }
                if (m1 < m_rows) {
                    if (n0 < n_rows) out_b[(u64)m1 * n_rows + n0] = f32_to_bf16_rn(acc[mt][nt][2]);
                    if (n1 < n_rows) out_b[(u64)m1 * n_rows + n1] = f32_to_bf16_rn(acc[mt][nt][3]);
                }
            }
        }
    }
}
