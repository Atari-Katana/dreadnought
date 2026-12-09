// Token bitmask constraint, deterministic argmax, and exact single-block GPU categorical sampler.

extern "C" __global__ void apply_token_mask_f32_kernel(
    float* __restrict__ logits,
    const u32* __restrict__ bitmask,
    u32 vocab_size
) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vocab_size) {
        return;
    }
    u32 word = bitmask[i >> 5];
    if (((word >> (i & 31u)) & 1u) == 0u) {
        logits[i] = INFERNIX_NEG_INF;
    }
}

extern "C" __global__ void argmax_f32_kernel(
    const float* __restrict__ logits,
    int* __restrict__ out_token,
    u32 vocab_size
) {
    __shared__ float s_max[32];
    __shared__ int s_idx[32];

    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    u32 num_warps = blockDim.x >> 5;

    float best_v = INFERNIX_NEG_INF;
    int best_i = 0;
    for (u32 i = tid; i < vocab_size; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v || (v == best_v && (int)i < best_i)) {
            best_v = v;
            best_i = (int)i;
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, offset);
        int oi = __shfl_down_sync(0xffffffffu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        s_max[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0u) {
        float fv = (tid < num_warps) ? s_max[tid] : INFERNIX_NEG_INF;
        int fi = (tid < num_warps) ? s_idx[tid] : 0;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, fv, offset);
            int oi = __shfl_down_sync(0xffffffffu, fi, offset);
            if (ov > fv || (ov == fv && oi < fi)) {
                fv = ov;
                fi = oi;
            }
        }
        if (lane == 0u) {
            *out_token = fi;
        }
    }
}

__device__ __forceinline__ float block_reduce_sum_f32(
    float v, float* s_warps, u32 tid, u32 lane, u32 warp, u32 num_warps
) {
    v = warp_reduce_sum(v);
    if (lane == 0u) {
        s_warps[warp] = v;
    }
    __syncthreads();
    if (warp == 0u) {
        float x = (tid < num_warps) ? s_warps[tid] : 0.0f;
        x = warp_reduce_sum(x);
        if (lane == 0u) {
            s_warps[0] = x;
        }
    }
    __syncthreads();
    return s_warps[0];
}

__device__ __forceinline__ u32 block_reduce_sum_u32(
    u32 v, u32* s_warps_u32, u32 tid, u32 lane, u32 warp, u32 num_warps
) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (lane == 0u) {
        s_warps_u32[warp] = v;
    }
    __syncthreads();
    if (warp == 0u) {
        u32 x = (tid < num_warps) ? s_warps_u32[tid] : 0u;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            x += __shfl_down_sync(0xffffffffu, x, off);
        }
        if (lane == 0u) {
            s_warps_u32[0] = x;
        }
    }
    __syncthreads();
    return s_warps_u32[0];
}

extern "C" __global__ void sample_logits_f32_kernel(
    const float* __restrict__ logits,
    int* __restrict__ out_token,
    u32 vocab_size,
    float temperature,
    u32 top_k,
    float top_p,
    float min_p,
    u64 seed
) {
    __shared__ float s_warps[32];
    __shared__ int s_idx[32];
    __shared__ u32 s_counts[32];

    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    u32 num_warps = blockDim.x >> 5;

    float local_max = INFERNIX_NEG_INF;
    float local_min = INFERNIX_POS_INF;
    int local_argmax = 0;
    for (u32 i = tid; i < vocab_size; i += blockDim.x) {
        float v = logits[i];
        if (v > local_max || (v == local_max && (int)i < local_argmax)) {
            local_max = v;
            local_argmax = (int)i;
        }
        if (v != INFERNIX_NEG_INF && v < local_min) {
            local_min = v;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, local_max, off);
        int oi = __shfl_down_sync(0xffffffffu, local_argmax, off);
        if (ov > local_max || (ov == local_max && oi < local_argmax)) {
            local_max = ov;
            local_argmax = oi;
        }
        float omin = __shfl_down_sync(0xffffffffu, local_min, off);
        local_min = fminf(local_min, omin);
    }
    if (lane == 0u) {
        s_warps[warp] = local_max;
        s_idx[warp] = local_argmax;
        s_counts[warp] = __float_as_uint(local_min);
    }
    __syncthreads();
    if (warp == 0u) {
        float fv = (tid < num_warps) ? s_warps[tid] : INFERNIX_NEG_INF;
        int fi = (tid < num_warps) ? s_idx[tid] : 0;
        float fmin = (tid < num_warps) ? __uint_as_float(s_counts[tid]) : INFERNIX_POS_INF;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, fv, off);
            int oi = __shfl_down_sync(0xffffffffu, fi, off);
            if (ov > fv || (ov == fv && oi < fi)) {
                fv = ov;
                fi = oi;
            }
            float omin = __shfl_down_sync(0xffffffffu, fmin, off);
            fmin = fminf(fmin, omin);
        }
        if (lane == 0u) {
            s_warps[0] = fv;
            s_idx[0] = fi;
            s_counts[0] = __float_as_uint(fmin);
        }
    }
    __syncthreads();

    float max_logit = s_warps[0];
    int argmax_tok = s_idx[0];
    float min_logit = __uint_as_float(s_counts[0]);
    if (temperature <= 0.0f || top_k == 1u || max_logit == INFERNIX_NEG_INF) {
        if (tid == 0u) {
            *out_token = argmax_tok;
        }
        return;
    }

    float min_p_threshold = (min_p > 0.0f) ? (max_logit + temperature * logf(min_p)) : INFERNIX_NEG_INF;
    float top_k_threshold = INFERNIX_NEG_INF;
    if (top_k > 0u && top_k < vocab_size && max_logit > min_logit) {
        float lo = min_logit;
        float hi = max_logit;
        for (int iter = 0; iter < 32; ++iter) {
            float mid = 0.5f * (lo + hi);
            u32 cnt = 0u;
            for (u32 i = tid; i < vocab_size; i += blockDim.x) {
                if (logits[i] >= mid) {
                    cnt += 1u;
                }
            }
            u32 total_ge = block_reduce_sum_u32(cnt, s_counts, tid, lane, warp, num_warps);
            if (total_ge >= top_k) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        top_k_threshold = lo - 1e-5f * (1.0f + fabsf(lo));
    }

    float logit_cutoff = fmaxf(min_p_threshold, top_k_threshold);
    float inv_temp = 1.0f / temperature;

    float top_p_exp_cutoff = 0.0f;
    if (top_p > 0.0f && top_p < 1.0f) {
        float local_sum = 0.0f;
        for (u32 i = tid; i < vocab_size; i += blockDim.x) {
            float l = logits[i];
            if (l != INFERNIX_NEG_INF && l >= logit_cutoff) {
                local_sum += expf((l - max_logit) * inv_temp);
            }
        }
        float total_exp = block_reduce_sum_f32(local_sum, s_warps, tid, lane, warp, num_warps);
        if (total_exp > 0.0f) {
            float target = top_p * total_exp;
            float lo = 0.0f;
            float hi = 1.0f;
            for (int iter = 0; iter < 32; ++iter) {
                float mid = 0.5f * (lo + hi);
                float mass = 0.0f;
                for (u32 i = tid; i < vocab_size; i += blockDim.x) {
                    float l = logits[i];
                    if (l != INFERNIX_NEG_INF && l >= logit_cutoff) {
                        float w = expf((l - max_logit) * inv_temp);
                        if (w >= mid) {
                            mass += w;
                        }
                    }
                }
                float total_mass = block_reduce_sum_f32(mass, s_warps, tid, lane, warp, num_warps);
                if (total_mass >= target) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            top_p_exp_cutoff = lo;
        }
    }

    float best_g = INFERNIX_NEG_INF;
    int best_tok = argmax_tok;
    for (u32 i = tid; i < vocab_size; i += blockDim.x) {
        float l = logits[i];
        if (l == INFERNIX_NEG_INF || l < logit_cutoff) {
            continue;
        }
        if (top_p_exp_cutoff > 0.0f && expf((l - max_logit) * inv_temp) < top_p_exp_cutoff) {
            continue;
        }
        u64 z = seed ^ ((u64)i * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        float u = ((float)((z >> 40) & 0xFFFFFFu) + 0.5f) / 16777216.0f;
        float gumbel = -logf(-logf(u));
        float score = (l - max_logit) * inv_temp + gumbel;
        if (score > best_g || (score == best_g && (int)i < best_tok)) {
            best_g = score;
            best_tok = (int)i;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_g, off);
        int oi = __shfl_down_sync(0xffffffffu, best_tok, off);
        if (ov > best_g || (ov == best_g && oi < best_tok)) {
            best_g = ov;
            best_tok = oi;
        }
    }
    if (lane == 0u) {
        s_warps[warp] = best_g;
        s_idx[warp] = best_tok;
    }
    __syncthreads();
    if (warp == 0u) {
        float fv = (tid < num_warps) ? s_warps[tid] : INFERNIX_NEG_INF;
        int fi = (tid < num_warps) ? s_idx[tid] : argmax_tok;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, fv, off);
            int oi = __shfl_down_sync(0xffffffffu, fi, off);
            if (ov > fv || (ov == fv && oi < fi)) {
                fv = ov;
                fi = oi;
            }
        }
        if (lane == 0u) {
            *out_token = fi;
        }
    }
}
