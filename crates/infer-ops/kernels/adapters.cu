// Adapter, softcap, 2D slice/scatter, and grouped-head repeat/scale CUDA kernels.

extern "C" __global__ void direction_cut_bf16_kernel(
    u16* __restrict__ x,
    const float* __restrict__ u,
    u32 tokens,
    u32 hidden,
    float alpha
) {
    u32 t = blockIdx.x;
    if (t >= tokens) {
        return;
    }
    __shared__ float warp_sums[32];
    float local = 0.0f;
    u64 row_off = (u64)t * hidden;
    for (u32 h = threadIdx.x; h < hidden; h += blockDim.x) {
        local += bf16_to_f32(x[row_off + h]) * u[h];
    }
    float wsum = warp_reduce_sum(local);
    u32 warp_id = threadIdx.x >> 5;
    u32 lane_id = threadIdx.x & 31u;
    if (lane_id == 0u) {
        warp_sums[warp_id] = wsum;
    }
    __syncthreads();

    if (warp_id == 0u) {
        u32 n_warps = (blockDim.x + 31u) >> 5;
        float v = (lane_id < n_warps) ? warp_sums[lane_id] : 0.0f;
        float tot = warp_reduce_sum(v);
        if (lane_id == 0u) {
            warp_sums[0] = tot;
        }
    }
    __syncthreads();
    float dot = warp_sums[0] * alpha;

    for (u32 h = threadIdx.x; h < hidden; h += blockDim.x) {
        float val = bf16_to_f32(x[row_off + h]) - dot * u[h];
        x[row_off + h] = f32_to_bf16_rn(val);
    }
}

extern "C" __global__ void lora_add_bf16_kernel(
    const u16* __restrict__ u,
    const u16* __restrict__ b,
    u16* __restrict__ out,
    u32 tokens,
    u32 out_dim,
    u32 rank,
    float scale
) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = (u64)tokens * out_dim;
    if (idx >= total) {
        return;
    }
    u32 t = (u32)(idx / out_dim);
    u32 o = (u32)(idx % out_dim);
    const u16* u_row = u + (u64)t * rank;
    const u16* b_row = b + (u64)o * rank;
    float acc = 0.0f;
    for (u32 r = 0; r < rank; ++r) {
        acc += bf16_to_f32(u_row[r]) * bf16_to_f32(b_row[r]);
    }
    out[idx] = f32_to_bf16_rn(bf16_to_f32(out[idx]) + scale * acc);
}

extern "C" __global__ void tanh_softcap_bf16_kernel(
    const u16* __restrict__ x,
    u16* __restrict__ out,
    u64 n,
    float cap
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = f32_to_bf16_rn(cap * tanhf(bf16_to_f32(x[i]) / cap));
    }
}

extern "C" __global__ void tanh_softcap_f32_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    u64 n,
    float cap
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = cap * tanhf(x[i] / cap);
    }
}

extern "C" __global__ void slice_2d_bf16_kernel(
    const u16* __restrict__ src,
    u16* __restrict__ dst,
    u32 rows,
    u32 src_cols,
    u32 dst_cols,
    u32 col_offset
) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = (u64)rows * dst_cols;
    if (idx < total) {
        u32 r = (u32)(idx / dst_cols);
        u32 c = (u32)(idx % dst_cols);
        dst[idx] = src[(u64)r * src_cols + col_offset + c];
    }
}

extern "C" __global__ void scatter_2d_bf16_kernel(
    const u16* __restrict__ src,
    u16* __restrict__ dst,
    u32 rows,
    u32 src_cols,
    u32 dst_cols,
    u32 col_offset
) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = (u64)rows * src_cols;
    if (idx < total) {
        u32 r = (u32)(idx / src_cols);
        u32 c = (u32)(idx % src_cols);
        dst[(u64)r * dst_cols + col_offset + c] = src[idx];
    }
}

extern "C" __global__ void repeat_heads_scale_bf16_kernel(
    const u16* __restrict__ src,
    u16* __restrict__ dst,
    u32 tokens,
    u32 src_heads,
    u32 dst_heads,
    u32 head_dim,
    float scale
) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = (u64)tokens * dst_heads * head_dim;
    if (idx >= total) {
        return;
    }
    u32 d = (u32)(idx % head_dim);
    u64 rem = idx / head_dim;
    u32 vh = (u32)(rem % dst_heads);
    u32 t = (u32)(rem / dst_heads);
    u32 group = dst_heads / src_heads;
    u32 kh = vh / group;
    float val = bf16_to_f32(src[((u64)t * src_heads + kh) * head_dim + d]) * scale;
    dst[idx] = f32_to_bf16_rn(val);
}
