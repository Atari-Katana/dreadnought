// RMSNorm, LayerNorm, RoPE 1D, and MRoPE 3D CUDA kernels.

struct __align__(16) NV128 {
    u32 w0;
    u32 w1;
    u32 w2;
    u32 w3;
};

__device__ __forceinline__ float nv128_sum_sq(NV128 v) {
    float a0 = bf16_lo_to_f32(v.w0), a1 = bf16_hi_to_f32(v.w0);
    float a2 = bf16_lo_to_f32(v.w1), a3 = bf16_hi_to_f32(v.w1);
    float a4 = bf16_lo_to_f32(v.w2), a5 = bf16_hi_to_f32(v.w2);
    float a6 = bf16_lo_to_f32(v.w3), a7 = bf16_hi_to_f32(v.w3);
    return a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 + a4 * a4 + a5 * a5 + a6 * a6 + a7 * a7;
}

__device__ __forceinline__ float rms_apply_scalar(
    float xv,
    float inv,
    float wv,
    int epilogue,
    bool has_z,
    float zv
) {
    if (epilogue == 1) {
        wv += 1.0f;
    }
    float val = xv * inv * wv;
    if (epilogue == 2 && has_z) {
        val *= silu_f32(zv);
    } else if (epilogue == 3 && has_z) {
        val *= sigmoid_f32(zv);
    }
    return val;
}

__device__ __forceinline__ NV128 nv128_rms_apply(
    NV128 xv,
    NV128 wv,
    NV128 zv,
    bool has_z,
    float inv,
    int epilogue
) {
    NV128 out;
    out.w0 = f32x2_to_bf16x2(
        rms_apply_scalar(bf16_lo_to_f32(xv.w0), inv, bf16_lo_to_f32(wv.w0), epilogue, has_z, bf16_lo_to_f32(zv.w0)),
        rms_apply_scalar(bf16_hi_to_f32(xv.w0), inv, bf16_hi_to_f32(wv.w0), epilogue, has_z, bf16_hi_to_f32(zv.w0))
    );
    out.w1 = f32x2_to_bf16x2(
        rms_apply_scalar(bf16_lo_to_f32(xv.w1), inv, bf16_lo_to_f32(wv.w1), epilogue, has_z, bf16_lo_to_f32(zv.w1)),
        rms_apply_scalar(bf16_hi_to_f32(xv.w1), inv, bf16_hi_to_f32(wv.w1), epilogue, has_z, bf16_hi_to_f32(zv.w1))
    );
    out.w2 = f32x2_to_bf16x2(
        rms_apply_scalar(bf16_lo_to_f32(xv.w2), inv, bf16_lo_to_f32(wv.w2), epilogue, has_z, bf16_lo_to_f32(zv.w2)),
        rms_apply_scalar(bf16_hi_to_f32(xv.w2), inv, bf16_hi_to_f32(wv.w2), epilogue, has_z, bf16_hi_to_f32(zv.w2))
    );
    out.w3 = f32x2_to_bf16x2(
        rms_apply_scalar(bf16_lo_to_f32(xv.w3), inv, bf16_lo_to_f32(wv.w3), epilogue, has_z, bf16_lo_to_f32(zv.w3)),
        rms_apply_scalar(bf16_hi_to_f32(xv.w3), inv, bf16_hi_to_f32(wv.w3), epilogue, has_z, bf16_hi_to_f32(zv.w3))
    );
    return out;
}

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

    bool vec_ok = ((dim & 7u) == 0u) && (((u64)row_in & 15u) == 0u)
               && (((u64)weight & 15u) == 0u) && (((u64)row_out & 15u) == 0u)
               && (row_z == nullptr || (((u64)row_z & 15u) == 0u));

    if (vec_ok) {
        u32 nvec = dim >> 3;
        const NV128* vx = (const NV128*)row_in;
        const NV128* vw = (const NV128*)weight;
        const NV128* vz = (const NV128*)row_z;
        NV128* vo = (NV128*)row_out;
        const NV128 zero_z = {0u, 0u, 0u, 0u};

        float sum_sq = 0.0f;
        if (nvec <= blockDim.x * 4u) {
            NV128 x_cache[4];
            u32 k = 0u;
            for (u32 v = tid; v < nvec; v += blockDim.x) {
                NV128 xv = vx[v];
                x_cache[k++] = xv;
                sum_sq += nv128_sum_sq(xv);
            }
            sum_sq = warp_reduce_sum(sum_sq);
            if (lane == 0u) s_warps[warp] = sum_sq;
            __syncthreads();
            float total_sq = (tid < num_warps) ? s_warps[tid] : 0.0f;
            if (warp == 0u) {
                total_sq = warp_reduce_sum(total_sq);
                if (lane == 0u) s_warps[0] = rsqrtf(total_sq / (float)dim + eps);
            }
            __syncthreads();
            float inv = s_warps[0];
            k = 0u;
            for (u32 v = tid; v < nvec; v += blockDim.x) {
                NV128 zv = (vz != nullptr) ? vz[v] : zero_z;
                vo[v] = nv128_rms_apply(x_cache[k++], vw[v], zv, vz != nullptr, inv, epilogue);
            }
        } else {
            for (u32 v = tid; v < nvec; v += blockDim.x) {
                sum_sq += nv128_sum_sq(vx[v]);
            }
            sum_sq = warp_reduce_sum(sum_sq);
            if (lane == 0u) s_warps[warp] = sum_sq;
            __syncthreads();
            float total_sq = (tid < num_warps) ? s_warps[tid] : 0.0f;
            if (warp == 0u) {
                total_sq = warp_reduce_sum(total_sq);
                if (lane == 0u) s_warps[0] = rsqrtf(total_sq / (float)dim + eps);
            }
            __syncthreads();
            float inv = s_warps[0];
            for (u32 v = tid; v < nvec; v += blockDim.x) {
                NV128 zv = (vz != nullptr) ? vz[v] : zero_z;
                vo[v] = nv128_rms_apply(vx[v], vw[v], zv, vz != nullptr, inv, epilogue);
            }
        }
        return;
    }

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
        float zv = (row_z != nullptr) ? bf16_to_f32(row_z[c]) : 0.0f;
        row_out[c] = f32_to_bf16_rn(rms_apply_scalar(xv, inv, wv, epilogue, row_z != nullptr, zv));
    }
}

extern "C" __global__ void rmsnorm_f32_in_bf16_kernel(
    const float* __restrict__ x,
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

    const float* row_in = x + row * (u64)dim;
    const u16* row_z = (z != nullptr) ? (z + row * (u64)dim) : nullptr;
    u16* row_out = out + row * (u64)dim;

    float sum_sq = 0.0f;
    for (u32 c = tid; c < dim; c += blockDim.x) {
        float v = row_in[c];
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0u) s_warps[warp] = sum_sq;
    __syncthreads();

    float total_sq = (tid < num_warps) ? s_warps[tid] : 0.0f;
    if (warp == 0u) {
        total_sq = warp_reduce_sum(total_sq);
        if (lane == 0u) s_warps[0] = rsqrtf(total_sq / (float)dim + eps);
    }
    __syncthreads();

    float inv = s_warps[0];
    for (u32 c = tid; c < dim; c += blockDim.x) {
        float xv = row_in[c];
        float wv = bf16_to_f32(weight[c]);
        float zv = (row_z != nullptr) ? bf16_to_f32(row_z[c]) : 0.0f;
        row_out[c] = f32_to_bf16_rn(rms_apply_scalar(xv, inv, wv, epilogue, row_z != nullptr, zv));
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
    u64 total_pairs = (u64)tokens * (u64)half;
    if (idx >= total_pairs) {
        return;
    }

    u32 p = (u32)(idx % (u64)half);
    u32 t = (u32)(idx / (u64)half);

    float pos = (float)positions[t];
    float inv_freq = powf(theta, -(float)(2u * p) / (float)rotary_dim);
    float s, c;
    sincosf(pos * inv_freq, &s, &c);

    u16* q_t = q + (u64)t * (u64)q_heads * (u64)head_dim + p;
    for (u32 h = 0u; h < q_heads; ++h) {
        u16* base = q_t + (u64)h * (u64)head_dim;
        float x0 = bf16_to_f32(base[0]);
        float x1 = bf16_to_f32(base[half]);
        base[0] = f32_to_bf16_rn(x0 * c - x1 * s);
        base[half] = f32_to_bf16_rn(x1 * c + x0 * s);
    }
    u16* k_t = k + (u64)t * (u64)k_heads * (u64)head_dim + p;
    for (u32 h = 0u; h < k_heads; ++h) {
        u16* base = k_t + (u64)h * (u64)head_dim;
        float x0 = bf16_to_f32(base[0]);
        float x1 = bf16_to_f32(base[half]);
        base[0] = f32_to_bf16_rn(x0 * c - x1 * s);
        base[half] = f32_to_bf16_rn(x1 * c + x0 * s);
    }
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
    u64 total_pairs = (u64)tokens * (u64)half;
    if (idx >= total_pairs) {
        return;
    }

    u32 p = (u32)(idx % (u64)half);
    u32 t = (u32)(idx / (u64)half);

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

    u16* q_t = q + (u64)t * (u64)q_heads * (u64)head_dim + p;
    for (u32 h = 0u; h < q_heads; ++h) {
        u16* base = q_t + (u64)h * (u64)head_dim;
        float x0 = bf16_to_f32(base[0]);
        float x1 = bf16_to_f32(base[half]);
        base[0] = f32_to_bf16_rn(x0 * c - x1 * s);
        base[half] = f32_to_bf16_rn(x1 * c + x0 * s);
    }
    u16* k_t = k + (u64)t * (u64)k_heads * (u64)head_dim + p;
    for (u32 h = 0u; h < k_heads; ++h) {
        u16* base = k_t + (u64)h * (u64)head_dim;
        float x0 = bf16_to_f32(base[0]);
        float x1 = bf16_to_f32(base[half]);
        base[0] = f32_to_bf16_rn(x0 * c - x1 * s);
        base[half] = f32_to_bf16_rn(x1 * c + x0 * s);
    }
}
