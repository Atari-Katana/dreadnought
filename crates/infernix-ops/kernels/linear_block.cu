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
    const u8* c_row = w_base + (u64)n * (u64)k_cols;

    float scale;
    if (scale_is_f32 != 0) {
        const float* s_ptr = (const float*)(w_base + scale_offset);
        scale = s_ptr[n];
    } else {
        const u16* s_ptr = (const u16*)(w_base + scale_offset);
        scale = bf16_to_f32(s_ptr[n]);
    }

    float acc = 0.0f;
    for (u32 c = lane; c < k_cols; c += 32u) {
        acc += bf16_to_f32(x_row[c]) * e4m3fn_to_f32(c_row[c]);
    }
    acc = warp_reduce_sum(acc) * scale;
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
    const u8* c_row = w_base + (u64)n * (u64)(k_cols >> 1);
    const u8* scales = w_base + scale_offset;
    float coeff = *((const float*)(w_base + coeff_offset));

    u32 inner = n % 128u;
    u32 tile_row_base = (n / 128u) * (k_cols / 64u);
    u32 inner_off = (inner % 32u) * 16u + (inner / 32u) * 4u;

    float acc = 0.0f;
    for (u32 c = lane; c < k_cols; c += 32u) {
        u8 b = c_row[c >> 1];
        u32 nib = (c & 1u) ? (b >> 4) : (b & 0x0Fu);
        u32 g = c >> 4;
        u64 s_off = (u64)(tile_row_base + (g >> 2)) * 512u + (u64)(inner_off + (g & 3u));
        float w = e2m1_to_f32(nib) * e4m3fn_to_f32(scales[s_off]);
        acc += bf16_to_f32(x_row[c]) * w;
    }
    acc = warp_reduce_sum(acc);
    acc = (multiply_coeff != 0) ? (acc * coeff) : (acc / coeff);
    if (lane == 0u) {
        if (out_f32 != 0) {
            ((float*)out)[warp_id] = acc;
        } else {
            ((u16*)out)[warp_id] = f32_to_bf16_rn(acc);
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
    const u8* c_row = w_base + (u64)n * (u64)k_cols;
    const u8* scales = w_base + scale_offset;

    u32 groups = k_cols >> 5;
    u64 tile_base = (u64)(n >> 4) * (u64)groups * 16u + (u64)(n & 15u);

    float acc = 0.0f;
    for (u32 c = lane; c < k_cols; c += 32u) {
        u32 g = c >> 5;
        float w = e4m3fn_to_f32(c_row[c]) * ue8m0_to_f32(scales[tile_base + (u64)g * 16u]);
        acc += bf16_to_f32(x_row[c]) * w;
    }
    acc = warp_reduce_sum(acc);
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
    float mult = *((const float*)(w_base + coeff_offset));
    u32 grp = n >> 4;
    u32 r_in = n & 15u;
    u32 half = r_in >> 3;
    u32 row_half = r_in & 7u;
    u32 b_count = k_cols >> 4;

    float acc = 0.0f;
    for (u32 c = lane; c < k_cols; c += 32u) {
        u32 blk = c >> 4;
        u32 kin = c & 15u;
        u32 q = kin >> 2;
        u32 kk = kin & 3u;
        const u8* unit = w_base + ((u64)grp * (u64)b_count + blk) * 144u;
        u8 b = unit[q * 32u + row_half * 4u + kk];
        u32 nib = (half != 0u) ? (b >> 4) : (b & 0x0Fu);
        float w = e2m1_to_f32(nib) * e4m3fn_to_f32(unit[128u + r_in]);
        acc += bf16_to_f32(x_row[c]) * w;
    }
    acc = warp_reduce_sum(acc) * mult;
    if (lane == 0u) {
        if (out_f32 != 0) {
            ((float*)out)[warp_id] = acc;
        } else {
            ((u16*)out)[warp_id] = f32_to_bf16_rn(acc);
        }
    }
}
