// RMSNorm, LayerNorm, RoPE 1D, and MRoPE 3D CUDA kernels.

extern "C" __global__ void rmsnorm_bf16_kernel(
    const u16* __restrict__ x,
    const u16* __restrict__ weight,
    const u16* __restrict__ z,
    u16* __restrict__ out,
    u64 rows,
    u32 dim,
    float eps,
    int epilogue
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
    const u16* row_z = (z != nullptr) ? (z + row * (u64)dim) : nullptr;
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
            s_warps[0] = rsqrtf(total_sq / (float)dim + eps);
        }
    }
    __syncthreads();

    float inv = s_warps[0];
    for (u32 c = tid; c < dim; c += blockDim.x) {
        float xv = bf16_to_f32(row_in[c]);
        float wv = bf16_to_f32(weight[c]);
        if (epilogue == 1) {
            wv += 1.0f;
        }
        float val = xv * inv * wv;
        if (epilogue == 2 && row_z != nullptr) {
            val *= silu_f32(bf16_to_f32(row_z[c]));
        } else if (epilogue == 3 && row_z != nullptr) {
            val *= sigmoid_f32(bf16_to_f32(row_z[c]));
        }
        row_out[c] = f32_to_bf16_rn(val);
    }
}

extern "C" __global__ void layer_norm_bf16_kernel(
    const u16* __restrict__ x,
    const u16* __restrict__ weight,
    const u16* __restrict__ bias,
    u16* __restrict__ out,
    u64 rows,
    u32 dim,
    float eps
) {
    __shared__ float s_warps[32];
    __shared__ float s_stats[2];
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

    float sum = 0.0f;
    for (u32 c = tid; c < dim; c += blockDim.x) {
        sum += bf16_to_f32(row_in[c]);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0u) {
        s_warps[warp] = sum;
    }
    __syncthreads();
    float mean_sum = (tid < num_warps) ? s_warps[tid] : 0.0f;
    if (warp == 0u) {
        mean_sum = warp_reduce_sum(mean_sum);
        if (lane == 0u) {
            s_stats[0] = mean_sum / (float)dim;
        }
    }
    __syncthreads();
    float mean = s_stats[0];

    float var_sum = 0.0f;
    for (u32 c = tid; c < dim; c += blockDim.x) {
        float d = bf16_to_f32(row_in[c]) - mean;
        var_sum += d * d;
    }
    var_sum = warp_reduce_sum(var_sum);
    if (lane == 0u) {
        s_warps[warp] = var_sum;
    }
    __syncthreads();
    float total_var = (tid < num_warps) ? s_warps[tid] : 0.0f;
    if (warp == 0u) {
        total_var = warp_reduce_sum(total_var);
        if (lane == 0u) {
            s_stats[1] = rsqrtf(total_var / (float)dim + eps);
        }
    }
    __syncthreads();
    float inv = s_stats[1];

    for (u32 c = tid; c < dim; c += blockDim.x) {
        float val = (bf16_to_f32(row_in[c]) - mean) * inv * bf16_to_f32(weight[c]);
        if (bias != nullptr) {
            val += bf16_to_f32(bias[c]);
        }
        row_out[c] = f32_to_bf16_rn(val);
    }
}

extern "C" __global__ void rope_1d_bf16_kernel(
    const int* __restrict__ positions,
    u16* __restrict__ q,
    u16* __restrict__ k,
    u32 tokens,
    u32 q_heads,
    u32 k_heads,
    u32 head_dim,
    u32 rotary_dim,
    float theta
) {
    u32 half = rotary_dim >> 1;
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total_pairs = (u64)tokens * (u64)(q_heads + k_heads) * (u64)half;
    if (idx >= total_pairs) {
        return;
    }

    u32 p = (u32)(idx % (u64)half);
    u64 h_idx = idx / (u64)half;
    u32 total_heads = q_heads + k_heads;
    u32 h = (u32)(h_idx % (u64)total_heads);
    u32 t = (u32)(h_idx / (u64)total_heads);

    float pos = (float)positions[t];
    float inv_freq = powf(theta, -(float)(2u * p) / (float)rotary_dim);
    float s, c;
    sincosf(pos * inv_freq, &s, &c);

    u16* base = (h < q_heads)
        ? (q + ((u64)t * (u64)q_heads + h) * (u64)head_dim)
        : (k + ((u64)t * (u64)k_heads + (h - q_heads)) * (u64)head_dim);

    float x0 = bf16_to_f32(base[p]);
    float x1 = bf16_to_f32(base[p + half]);
    base[p] = f32_to_bf16_rn(x0 * c - x1 * s);
    base[p + half] = f32_to_bf16_rn(x1 * c + x0 * s);
}

extern "C" __global__ void mrope_3d_bf16_kernel(
    const int* __restrict__ positions_3xt,
    u16* __restrict__ q,
    u16* __restrict__ k,
    u32 tokens,
    u32 q_heads,
    u32 k_heads,
    u32 head_dim,
    u32 rotary_dim,
    float theta,
    int interleaved,
    u32 sec0,
    u32 sec1,
    u32 sec2
) {
    u32 half = rotary_dim >> 1;
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total_pairs = (u64)tokens * (u64)(q_heads + k_heads) * (u64)half;
    if (idx >= total_pairs) {
        return;
    }

    u32 p = (u32)(idx % (u64)half);
    u64 h_idx = idx / (u64)half;
    u32 total_heads = q_heads + k_heads;
    u32 h = (u32)(h_idx % (u64)total_heads);
    u32 t = (u32)(h_idx / (u64)total_heads);

    u32 axis = 0u;
    if (interleaved != 0) {
        u32 rem = p % 3u;
        if (rem == 1u && p < sec1 * 3u) {
            axis = 1u;
        } else if (rem == 2u && p < sec2 * 3u) {
            axis = 2u;
        } else {
            axis = 0u;
        }
    } else {
        if (p < sec0) {
            axis = 0u;
        } else if (p < sec0 + sec1) {
            axis = 1u;
        } else {
            axis = 2u;
        }
    }

    float pos = (float)positions_3xt[(u64)axis * (u64)tokens + t];
    float inv_freq = powf(theta, -(float)(2u * p) / (float)rotary_dim);
    float s, c;
    sincosf(pos * inv_freq, &s, &c);

    u16* base = (h < q_heads)
        ? (q + ((u64)t * (u64)q_heads + h) * (u64)head_dim)
        : (k + ((u64)t * (u64)k_heads + (h - q_heads)) * (u64)head_dim);

    float x0 = bf16_to_f32(base[p]);
    float x1 = bf16_to_f32(base[p + half]);
    base[p] = f32_to_bf16_rn(x0 * c - x1 * s);
    base[p + half] = f32_to_bf16_rn(x1 * c + x0 * s);
}
