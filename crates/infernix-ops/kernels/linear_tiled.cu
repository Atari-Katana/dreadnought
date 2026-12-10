// Shared-memory tiled Tensor Core BF16 GEMM (`Y[M, N] = X[M, K] @ W[N, K]^T`)
// using PTX `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` for sm_80+ / sm_120a.

struct __align__(16) U128 {
    u32 w0;
    u32 w1;
    u32 w2;
    u32 w3;
};

// Tile dimensions: BM=32, BN=64, BK=64, 4 warps (128 threads, 2x2 warp grid).
// Shared memory stride = 64 + 8 = 72 u16 (144 bytes): 16-byte aligned and 0 bank conflicts on MMA fragment loads.
extern "C" __global__ void linear_bf16_tiled_kernel(
    const u16* __restrict__ x,
    const u16* __restrict__ w,
    void* __restrict__ out,
    u32 m_rows,
    u32 n_rows,
    u32 k_cols,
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

    const bool vec_aligned =
        ((k_cols & 7u) == 0u) && (((u64)x & 15u) == 0u) && (((u64)w & 15u) == 0u);
    const u32 load_row_base = tid >> 3;
    const u32 load_col = (tid & 7u) * 8u;
    const U128 zero128 = {0u, 0u, 0u, 0u};

    for (u64 k0 = 0ull; k0 < (u64)k_cols; k0 += 64ull) {
        if (vec_aligned && ((u64)k_cols - k0 >= 64ull)) {
            #pragma unroll
            for (u32 it = 0u; it < 2u; ++it) {
                u32 r = load_row_base + it * 16u;
                u32 gm = block_m + r;
                U128 val = (gm < m_rows)
                    ? *(const U128*)(x + (u64)gm * k_cols + k0 + (u64)load_col)
                    : zero128;
                *(U128*)(&As[r][load_col]) = val;
            }
            #pragma unroll
            for (u32 it = 0u; it < 4u; ++it) {
                u32 r = load_row_base + it * 16u;
                u32 gn = block_n + r;
                U128 val = (gn < n_rows)
                    ? *(const U128*)(w + (u64)gn * k_cols + k0 + (u64)load_col)
                    : zero128;
                *(U128*)(&Bs[r][load_col]) = val;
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
            #pragma unroll
            for (u32 idx = tid; idx < 64u * 64u; idx += 128u) {
                u32 r = idx >> 6;
                u32 c = idx & 63u;
                u32 gn = block_n + r;
                u64 gk = k0 + (u64)c;
                Bs[r][c] = (gn < n_rows && gk < (u64)k_cols)
                    ? w[(u64)gn * k_cols + gk]
                    : (u16)0u;
            }
        }

        __syncthreads();

        #pragma unroll
        for (u32 k_sub = 0u; k_sub < 64u; k_sub += 16u) {
            u32 a0 = *(const u32*)(&As[a_row0][k_sub + k_pair0]);
            u32 a1 = *(const u32*)(&As[a_row1][k_sub + k_pair0]);
            u32 a2 = *(const u32*)(&As[a_row0][k_sub + k_pair1]);
            u32 a3 = *(const u32*)(&As[a_row1][k_sub + k_pair1]);

            #pragma unroll
            for (u32 nt = 0u; nt < 4u; ++nt) {
                u32 b_col = warp_n * 32u + nt * 8u + group_id;
                u32 b0 = *(const u32*)(&Bs[b_col][k_sub + k_pair0]);
                u32 b1 = *(const u32*)(&Bs[b_col][k_sub + k_pair1]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, "
                    "{%4, %5, %6, %7}, "
                    "{%8, %9}, "
                    "{%10, %11, %12, %13};\n"
                    : "=f"(acc[nt][0]), "=f"(acc[nt][1]), "=f"(acc[nt][2]), "=f"(acc[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(b0), "r"(b1),
                      "f"(acc[nt][0]), "f"(acc[nt][1]), "f"(acc[nt][2]), "f"(acc[nt][3])
                );
            }
        }

        __syncthreads();
    }

    const u32 m0 = block_m + warp_m * 16u + group_id;
    const u32 m1 = m0 + 8u;
    const u32 n_base = block_n + warp_n * 32u + tid_in_group * 2u;

    if (out_f32 != 0) {
        float* out_f = (float*)out;
        #pragma unroll
        for (u32 nt = 0u; nt < 4u; ++nt) {
            u32 n0 = n_base + nt * 8u;
            u32 n1 = n0 + 1u;
            if (m0 < m_rows) {
                if (n0 < n_rows) out_f[(u64)m0 * n_rows + n0] = acc[nt][0];
                if (n1 < n_rows) out_f[(u64)m0 * n_rows + n1] = acc[nt][1];
            }
            if (m1 < m_rows) {
                if (n0 < n_rows) out_f[(u64)m1 * n_rows + n0] = acc[nt][2];
                if (n1 < n_rows) out_f[(u64)m1 * n_rows + n1] = acc[nt][3];
            }
        }
    } else {
        u16* out_b = (u16*)out;
        #pragma unroll
        for (u32 nt = 0u; nt < 4u; ++nt) {
            u32 n0 = n_base + nt * 8u;
            u32 n1 = n0 + 1u;
            if (m0 < m_rows) {
                if (n0 < n_rows) out_b[(u64)m0 * n_rows + n0] = f32_to_bf16_rn(acc[nt][0]);
                if (n1 < n_rows) out_b[(u64)m0 * n_rows + n1] = f32_to_bf16_rn(acc[nt][1]);
            }
            if (m1 < m_rows) {
                if (n0 < n_rows) out_b[(u64)m1 * n_rows + n0] = f32_to_bf16_rn(acc[nt][2]);
                if (n1 < n_rows) out_b[(u64)m1 * n_rows + n1] = f32_to_bf16_rn(acc[nt][3]);
            }
        }
    }
}
