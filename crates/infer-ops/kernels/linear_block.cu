// FP8 row-scale, NVFP4 BlockScaleK16M128x4, MXFP8 g32_rows16, and NVFP4 Rg16 GEMV/GEMM kernels.

extern "C" __global__ void linear_fp8_row_kernel(
    const u16* __restrict__ x,
    const u8* __restrict__ w_base,
    void* __restrict__ out,
    u32 m_rows,
    u32 n_rows,
    u32 k_cols,
    u64 scale_offset,
    int scale_is_f32,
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
    float acc = dot_fp8_row_warp(x_row, w_base, n, k_cols, scale_offset, scale_is_f32, lane);
    if (lane == 0u) {
        if (out_f32 != 0) {
            ((float*)out)[warp_id] = acc;
        } else {
            ((u16*)out)[warp_id] = f32_to_bf16_rn(acc);
        }
    }
}

extern "C" __global__ void linear_nvfp4_block_scale_kernel(
    const u16* __restrict__ x,
    const u8* __restrict__ w_base,
    void* __restrict__ out,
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
    u64 total = (u64)m_rows * (u64)n_rows;
    if (warp_id >= total) {
        return;
    }
    u32 m = (u32)(warp_id / (u64)n_rows);
    u32 n = (u32)(warp_id % (u64)n_rows);

    const u16* x_row = x + (u64)m * (u64)k_cols;
    float acc = dot_nvfp4_block_warp(
        x_row, w_base, n, k_cols, scale_offset, coeff_offset, multiply_coeff, lane
    );
    if (lane == 0u) {
        if (out_f32 != 0) {
            ((float*)out)[warp_id] = acc;
        } else {
            ((u16*)out)[warp_id] = f32_to_bf16_rn(acc);
        }
    }
}

extern "C" __global__ void linear_nvfp4_block_scale_2row_kernel(
    const u16* __restrict__ x,
    const u8* __restrict__ w_base,
    void* __restrict__ out,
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
                ((float*)out)[o0] = a0;
                ((float*)out)[o0 + 1ull] = a1;
            } else {
                ((u16*)out)[o0] = f32_to_bf16_rn(a0);
                ((u16*)out)[o0 + 1ull] = f32_to_bf16_rn(a1);
            }
        }
    } else {
        float acc = dot_nvfp4_block_warp(
            x_row, w_base, n0, k_cols, scale_offset, coeff_offset, multiply_coeff, lane
        );
        if (lane == 0u) {
            u64 o0 = (u64)m * (u64)n_rows + (u64)n0;
            if (out_f32 != 0) {
                ((float*)out)[o0] = acc;
            } else {
                ((u16*)out)[o0] = f32_to_bf16_rn(acc);
            }
        }
    }
}

extern "C" __global__ void linear_fp8_g32_rows16_kernel(
    const u16* __restrict__ x,
    const u8* __restrict__ w_base,
    void* __restrict__ out,
    u32 m_rows,
    u32 n_rows,
    u32 k_cols,
    u64 scale_offset,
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
    float acc = dot_fp8_g32_warp(x_row, w_base, n, k_cols, scale_offset, lane);
    if (lane == 0u) {
        if (out_f32 != 0) {
            ((float*)out)[warp_id] = acc;
        } else {
            ((u16*)out)[warp_id] = f32_to_bf16_rn(acc);
        }
    }
}

extern "C" __global__ void linear_nvfp4_rg16_kernel(
    const u16* __restrict__ x,
    const u8* __restrict__ w_base,
    void* __restrict__ out,
    u32 m_rows,
    u32 n_rows,
    u32 k_cols,
    u64 coeff_offset,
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
    float acc = dot_nvfp4_rg16_warp(x_row, w_base, n, k_cols, coeff_offset, lane);
    if (lane == 0u) {
        if (out_f32 != 0) {
            ((float*)out)[warp_id] = acc;
        } else {
            ((u16*)out)[warp_id] = f32_to_bf16_rn(acc);
        }
    }
}
