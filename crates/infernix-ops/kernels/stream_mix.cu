// Hyper-Connection residual stream mixing, Block Attention Residual blending, and MoE scale-add kernels.

extern "C" __global__ void gated_blend_bf16_kernel(
    const u16* __restrict__ x,
    const u16* __restrict__ m,
    const u16* __restrict__ f,
    const u16* __restrict__ g,
    u16* __restrict__ out,
    u64 n
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float wf = 1.0f - tanhf(bf16_to_f32(f[i]));
        float wg = tanhf(bf16_to_f32(g[i]));
        out[i] = f32_to_bf16_rn(wf * bf16_to_f32(x[i]) + wg * bf16_to_f32(m[i]));
    }
}

extern "C" __global__ void weighted_sum_streams_bf16_kernel(
    const u16* __restrict__ streams,
    const float* __restrict__ weights,
    u16* __restrict__ out,
    u32 tokens,
    u32 n_streams,
    u32 hidden
) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = (u64)tokens * hidden;
    if (idx >= total) {
        return;
    }
    u32 t = (u32)(idx / hidden);
    u32 h = (u32)(idx % hidden);
    float acc = 0.0f;
    u64 t_base = (u64)t * n_streams * hidden;
    u64 w_base = (u64)t * n_streams;
    for (u32 s = 0; s < n_streams; ++s) {
        acc += weights[w_base + s] * bf16_to_f32(streams[t_base + (u64)s * hidden + h]);
    }
    out[idx] = f32_to_bf16_rn(acc);
}

extern "C" __global__ void broadcast_streams_bf16_kernel(
    const u16* __restrict__ delta,
    const float* __restrict__ weights,
    u16* __restrict__ streams,
    u32 tokens,
    u32 n_streams,
    u32 hidden
) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = (u64)tokens * n_streams * hidden;
    if (idx >= total) {
        return;
    }
    u32 sh = n_streams * hidden;
    u32 t = (u32)(idx / sh);
    u32 rem = (u32)(idx % sh);
    u32 s = rem / hidden;
    u32 h = rem % hidden;
    float cur = bf16_to_f32(streams[idx]);
    float d = bf16_to_f32(delta[(u64)t * hidden + h]);
    streams[idx] = f32_to_bf16_rn(cur + weights[(u64)t * n_streams + s] * d);
}

extern "C" __global__ void init_streams_bf16_kernel(
    const u16* __restrict__ src,
    u16* __restrict__ streams,
    u32 tokens,
    u32 n_streams,
    u32 hidden
) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = (u64)tokens * n_streams * hidden;
    if (idx >= total) {
        return;
    }
    u32 sh = n_streams * hidden;
    u32 t = (u32)(idx / sh);
    u32 h = (u32)(idx % hidden);
    streams[idx] = src[(u64)t * hidden + h];
}

extern "C" __global__ void hc_gates_bf16_kernel(
    const u16* __restrict__ z,
    u16* __restrict__ mix_out,
    float* __restrict__ inject_out,
    u32 tokens,
    u32 rank,
    u32 n_streams
) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u32 z_cols = rank + n_streams;
    u64 total = (u64)tokens * z_cols;
    if (idx >= total) {
        return;
    }
    u32 t = (u32)(idx / z_cols);
    u32 c = (u32)(idx % z_cols);
    float inv_s = 1.0f / (float)n_streams;
    float zv = bf16_to_f32(z[idx]) * inv_s;
    if (c < rank) {
        mix_out[(u64)t * rank + c] = f32_to_bf16_rn(silu_f32(zv));
    } else if (inject_out != nullptr) {
        u32 s = c - rank;
        inject_out[(u64)t * n_streams + s] = 2.0f * sigmoid_f32(zv);
    }
}

extern "C" __global__ void hc_mix_collapse_bf16_kernel(
    const u16* __restrict__ up,
    const u16* __restrict__ rn,
    u16* __restrict__ out,
    u32 tokens,
    u32 n_streams,
    u32 hidden
) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = (u64)tokens * hidden;
    if (idx >= total) {
        return;
    }
    u32 t = (u32)(idx / hidden);
    u32 d = (u32)(idx % hidden);
    float acc = 0.0f;
    u64 base = (u64)t * n_streams * hidden;
    for (u32 s = 0; s < n_streams; ++s) {
        u64 off = base + (u64)s * hidden + d;
        acc += sigmoid_f32(bf16_to_f32(up[off])) * bf16_to_f32(rn[off]);
    }
    out[idx] = f32_to_bf16_rn(acc / (float)n_streams);
}

extern "C" __global__ void sigmoid_scalar_scale_add_bf16_kernel(
    const u16* __restrict__ src,
    const u16* __restrict__ score_bf16,
    u16* __restrict__ dst_inout,
    u32 tokens,
    u32 hidden
) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = (u64)tokens * hidden;
    if (idx < total) {
        u32 t = (u32)(idx / hidden);
        float w = sigmoid_f32(bf16_to_f32(score_bf16[t]));
        float cur = bf16_to_f32(dst_inout[idx]);
        dst_inout[idx] = f32_to_bf16_rn(cur + w * bf16_to_f32(src[idx]));
    }
}

extern "C" __global__ void block_residual_mix_bf16_kernel(
    const u16* __restrict__ blocks,
    const float* __restrict__ query_f32,
    u16* __restrict__ out,
    u32 tokens,
    u32 n_blocks,
    u32 hidden,
    float eps
) {
    u32 t = blockIdx.x;
    if (t >= tokens || n_blocks == 0u || n_blocks > 64u) {
        return;
    }
    __shared__ float warp_a[8];
    __shared__ float warp_b[8];
    __shared__ float scores[64];

    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 n_warps = (blockDim.x + 31u) >> 5;

    for (u32 b = 0u; b < n_blocks; ++b) {
        const u16* row = blocks + ((u64)b * tokens + t) * hidden;
        float ss = 0.0f;
        float dot = 0.0f;
        for (u32 h = threadIdx.x; h < hidden; h += blockDim.x) {
            float v = bf16_to_f32(row[h]);
            ss += v * v;
            dot += v * query_f32[h];
        }
        float wa = warp_reduce_sum(ss);
        float wb = warp_reduce_sum(dot);
        if (lane == 0u) {
            warp_a[warp] = wa;
            warp_b[warp] = wb;
        }
        __syncthreads();
        if (warp == 0u) {
            float va = (lane < n_warps) ? warp_a[lane] : 0.0f;
            float vb = (lane < n_warps) ? warp_b[lane] : 0.0f;
            float tot_ss = warp_reduce_sum(va);
            float tot_dot = warp_reduce_sum(vb);
            if (lane == 0u) {
                float inv_rms = rsqrtf(tot_ss / (float)hidden + eps);
                scores[b] = tot_dot * inv_rms;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0u) {
        float m = INFERNIX_NEG_INF;
        for (u32 b = 0u; b < n_blocks; ++b) {
            m = fmaxf(m, scores[b]);
        }
        float s = 0.0f;
        for (u32 b = 0u; b < n_blocks; ++b) {
            float e = expf(scores[b] - m);
            scores[b] = e;
            s += e;
        }
        float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
        for (u32 b = 0u; b < n_blocks; ++b) {
            scores[b] *= inv_s;
        }
    }
    __syncthreads();

    u64 out_off = (u64)t * hidden;
    for (u32 h = threadIdx.x; h < hidden; h += blockDim.x) {
        float acc = 0.0f;
        for (u32 b = 0u; b < n_blocks; ++b) {
            const u16* row = blocks + ((u64)b * tokens + t) * hidden;
            acc += scores[b] * bf16_to_f32(row[h]);
        }
        out[out_off + h] = f32_to_bf16_rn(acc);
    }
}
