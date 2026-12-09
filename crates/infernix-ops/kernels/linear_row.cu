// Dense BF16 and RowSplit Q2/Q4/Q5/Q6/Q8 GEMV/GEMM kernels (warp-per-output).

extern "C" __global__ void linear_bf16_kernel(
    const u16* __restrict__ x,
    const u16* __restrict__ w,
    void* __restrict__ out,
    u32 m_rows,
    u32 n_rows,
    u32 k_cols,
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
    const u16* w_row = w + (u64)n * (u64)k_cols;
    float acc = 0.0f;
    for (u32 c = lane; c < k_cols; c += 32u) {
        acc += bf16_to_f32(x_row[c]) * bf16_to_f32(w_row[c]);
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

__device__ __forceinline__ int sign_extend_i32(u32 val, u32 bits) {
    u32 sign = 1u << (bits - 1u);
    return (val & sign) ? ((int)val - (int)(1u << bits)) : (int)val;
}

extern "C" __global__ void linear_row_split_kernel(
    const u16* __restrict__ x,
    const u8* __restrict__ w_base,
    void* __restrict__ out,
    u32 m_rows,
    u32 n_rows,
    u32 k_cols,
    u32 bits,
    u32 group_size,
    u64 code_row_bytes,
    u64 high_offset,
    u64 high_row_bytes,
    u64 scale_offset,
    u64 scale_row_bytes,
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
    const u8* c_row = w_base + (u64)n * code_row_bytes;
    const u8* h_row = w_base + high_offset + (u64)n * high_row_bytes;
    const u8* s_row = w_base + scale_offset + (u64)n * scale_row_bytes;

    float acc = 0.0f;
    for (u32 c = lane; c < k_cols; c += 32u) {
        u32 g = c / group_size;
        u32 elem = c % group_size;
        u16 s_bits = (u16)s_row[g * 2u] | ((u16)s_row[g * 2u + 1u] << 8);
        float scale = fp16_to_f32(s_bits);

        int code = 0;
        if (bits == 8u) {
            code = (int)((signed char)c_row[c]);
        } else if (bits == 2u) {
            u8 b = c_row[g * 16u + (elem >> 2)];
            u32 u = (b >> ((elem & 3u) * 2u)) & 0x03u;
            code = sign_extend_i32(u, 2u);
        } else if (bits == 4u) {
            u8 b = c_row[g * 32u + (elem >> 1)];
            u32 u = (elem & 1u) ? (b >> 4) : (b & 0x0Fu);
            code = sign_extend_i32(u, 4u);
        } else if (bits == 5u) {
            u8 b = c_row[g * 32u + (elem >> 1)];
            u32 lo = (elem & 1u) ? (b >> 4) : (b & 0x0Fu);
            u32 hi = (h_row[g * 8u + (elem >> 3)] >> (elem & 7u)) & 0x01u;
            code = sign_extend_i32(lo | (hi << 4), 5u);
        } else {
            // bits == 6
            u8 b = c_row[g * 32u + (elem >> 1)];
            u32 lo = (elem & 1u) ? (b >> 4) : (b & 0x0Fu);
            u32 bp = elem * 2u;
            u32 hi = (h_row[g * 16u + (bp >> 3)] >> (bp & 7u)) & 0x03u;
            code = sign_extend_i32(lo | (hi << 4), 6u);
        }
        acc += bf16_to_f32(x_row[c]) * ((float)code * scale);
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
