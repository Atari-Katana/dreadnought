// Elementwise, cast, embedding gather, and row L2-normalization CUDA kernels.

extern "C" __global__ void residual_add_bf16_kernel(
    const u16* __restrict__ a,
    const u16* __restrict__ b,
    u16* __restrict__ out,
    u64 n
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = f32_to_bf16_rn(bf16_to_f32(a[i]) + bf16_to_f32(b[i]));
    }
}

extern "C" __global__ void add_bias_bf16_kernel(
    const u16* __restrict__ x,
    const u16* __restrict__ bias,
    u16* __restrict__ out,
    u64 rows,
    u32 cols
) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = rows * (u64)cols;
    if (idx < total) {
        u32 c = (u32)(idx % (u64)cols);
        out[idx] = f32_to_bf16_rn(bf16_to_f32(x[idx]) + bf16_to_f32(bias[c]));
    }
}

extern "C" __global__ void silu_and_mul_bf16_kernel(
    const u16* __restrict__ gate,
    const u16* __restrict__ up,
    u16* __restrict__ out,
    u64 n
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = silu_f32(bf16_to_f32(gate[i]));
        float u = bf16_to_f32(up[i]);
        out[i] = f32_to_bf16_rn(g * u);
    }
}

extern "C" __global__ void sigmoid_gate_mul_bf16_kernel(
    const u16* __restrict__ x,
    const u16* __restrict__ z,
    u16* __restrict__ out,
    u64 n
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float xv = bf16_to_f32(x[i]);
        float zv = bf16_to_f32(z[i]);
        out[i] = f32_to_bf16_rn(xv * sigmoid_f32(zv));
    }
}

extern "C" __global__ void gelu_bf16_kernel(
    const u16* __restrict__ x,
    u16* __restrict__ out,
    u64 n
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = f32_to_bf16_rn(gelu_tanh_f32(bf16_to_f32(x[i])));
    }
}

extern "C" __global__ void cast_bf16_to_f32_kernel(
    const u16* __restrict__ src,
    float* __restrict__ dst,
    u64 n
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = bf16_to_f32(src[i]);
    }
}

extern "C" __global__ void cast_f32_to_bf16_kernel(
    const float* __restrict__ src,
    u16* __restrict__ dst,
    u64 n
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = f32_to_bf16_rn(src[i]);
    }
}

extern "C" __global__ void embed_gather_bf16_kernel(
    const u16* __restrict__ table,
    const int* __restrict__ token_ids,
    u16* __restrict__ out,
    u32 num_tokens,
    u32 hidden_dim,
    u32 vocab_size
) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = (u64)num_tokens * (u64)hidden_dim;
    if (idx >= total) {
        return;
    }
    u32 t = (u32)(idx / (u64)hidden_dim);
    u32 d = (u32)(idx % (u64)hidden_dim);
    int tok = token_ids[t];
    if (tok < 0 || (u32)tok >= vocab_size) {
        out[idx] = 0;
        return;
    }
    out[idx] = table[(u64)tok * (u64)hidden_dim + d];
}

extern "C" __global__ void l2norm_bf16_kernel(
    const u16* __restrict__ x,
    u16* __restrict__ out,
    u64 rows,
    u32 dim,
    float eps
) {
    __shared__ float s_warps[32];
    u64 row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    u32 num_warps = blockDim.x >> 5;

    const u16* row_in = x + row * (u64)dim;
    u16* row_out = out + row * (u64)dim;

    float sum_sq = 0.0f;
    for (u32 c = tid; c < dim; c += blockDim.x) {
        float v = bf16_to_f32(row_in[c]);
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0u) {
        s_warps[warp] = sum_sq;
    }
    __syncthreads();

    float total_sq = (tid < num_warps) ? s_warps[tid] : 0.0f;
    if (warp == 0u) {
        total_sq = warp_reduce_sum(total_sq);
        if (lane == 0u) {
            s_warps[0] = rsqrtf(total_sq + eps);
        }
    }
    __syncthreads();

    float inv = s_warps[0];
    for (u32 c = tid; c < dim; c += blockDim.x) {
        row_out[c] = f32_to_bf16_rn(bf16_to_f32(row_in[c]) * inv);
    }
}
