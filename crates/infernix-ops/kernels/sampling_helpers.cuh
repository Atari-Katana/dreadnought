// Shared device helpers for vectorized argmax and histogram-compacted categorical sampling.
// Concatenated before `sampling.cu` by `moe_sampling.rs`.

#ifndef INFERNIX_SAMPLING_HELPERS_CUH
#define INFERNIX_SAMPLING_HELPERS_CUH

struct __align__(16) SVec4 {
    float x;
    float y;
    float z;
    float w;
};

__device__ __forceinline__ void argmax_step(float v, int i, float& best_v, int& best_i) {
    if (v > best_v || (v == best_v && i < best_i)) {
        best_v = v;
        best_i = i;
    }
}

__device__ __forceinline__ float splitmix_gumbel_score(
    int tok,
    float l,
    float max_logit,
    float inv_temp,
    u64 seed
) {
    u64 z = seed ^ ((u64)tok * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    float u = ((float)((z >> 40) & 0xFFFFFFu) + 0.5f) / 16777216.0f;
    float gumbel = -logf(-logf(u));
    return (l - max_logit) * inv_temp + gumbel;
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

__device__ __forceinline__ float block_log_sum_exp_shifted(
    const float* __restrict__ logits,
    u32 vocab_size,
    float max_v,
    float* s_warps,
    u32 tid,
    u32 lane,
    u32 warp,
    u32 num_warps
) {
    float sum_e = 0.0f;
    __syncthreads();
    if (((u64)logits & 15u) == 0u) {
        u32 nvec = vocab_size >> 2;
        const SVec4* lv = (const SVec4*)logits;
        for (u32 v = tid; v < nvec; v += blockDim.x) {
            SVec4 q = lv[v];
            sum_e += expf(q.x - max_v) + expf(q.y - max_v) + expf(q.z - max_v) + expf(q.w - max_v);
        }
        for (u32 i = (nvec << 2) + tid; i < vocab_size; i += blockDim.x) {
            sum_e += expf(logits[i] - max_v);
        }
    } else {
        for (u32 i = tid; i < vocab_size; i += blockDim.x) {
            sum_e += expf(logits[i] - max_v);
        }
    }
    float tot = block_reduce_sum_f32(sum_e, s_warps, tid, lane, warp, num_warps);
    return max_v + logf(tot);
}

__device__ __forceinline__ float block_reduce_min_f32(
    float v, float* s_warps, u32 tid, u32 lane, u32 warp, u32 num_warps
) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fminf(v, __shfl_down_sync(0xffffffffu, v, off));
    }
    if (lane == 0u) s_warps[warp] = v;
    __syncthreads();
    if (warp == 0u) {
        float x = (tid < num_warps) ? s_warps[tid] : INFERNIX_POS_INF;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            x = fminf(x, __shfl_down_sync(0xffffffffu, x, off));
        }
        if (lane == 0u) s_warps[0] = x;
    }
    __syncthreads();
    return s_warps[0];
}

__device__ __forceinline__ int sample_compacted_smem(
    const float* __restrict__ s_cand_l,
    const int* __restrict__ s_cand_i,
    float* __restrict__ s_cand_w,
    u32 cand_n,
    u32 vocab_size,
    float max_logit,
    float lo_init,
    float min_p_threshold,
    float temperature,
    u32 top_k,
    float top_p,
    u64 seed,
    int argmax_tok,
    float* __restrict__ s_warps,
    int* __restrict__ s_idx,
    u32* __restrict__ s_counts,
    u32 tid,
    u32 lane,
    u32 warp,
    u32 num_warps
) {
    float top_k_threshold = INFERNIX_NEG_INF;
    if (top_k > 0u && top_k < vocab_size && cand_n >= top_k && max_logit > lo_init) {
        float lo = lo_init;
        float hi = max_logit;
        for (int iter = 0; iter < SAMPLE_TOPK_ITERS; ++iter) {
            float mid = 0.5f * (lo + hi);
            u32 cnt = 0u;
            for (u32 c = tid; c < cand_n; c += blockDim.x) {
                if (s_cand_l[c] >= mid) {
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
    float local_sum = 0.0f;
    for (u32 c = tid; c < cand_n; c += blockDim.x) {
        float l = s_cand_l[c];
        float w = (l >= logit_cutoff) ? expf((l - max_logit) * inv_temp) : 0.0f;
        s_cand_w[c] = w;
        local_sum += w;
    }

    float top_p_exp_cutoff = 0.0f;
    if (top_p > 0.0f && top_p < 1.0f) {
        float total_exp = block_reduce_sum_f32(local_sum, s_warps, tid, lane, warp, num_warps);
        if (total_exp > 0.0f) {
            float target = top_p * total_exp;
            float lo = 0.0f;
            float hi = 1.0f;
            for (int iter = 0; iter < SAMPLE_TOPP_ITERS; ++iter) {
                float mid = 0.5f * (lo + hi);
                float mass = 0.0f;
                for (u32 c = tid; c < cand_n; c += blockDim.x) {
                    float w = s_cand_w[c];
                    if (w >= mid) {
                        mass += w;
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
    } else {
        __syncthreads();
    }

    float best_g = INFERNIX_NEG_INF;
    int best_tok = argmax_tok;
    for (u32 c = tid; c < cand_n; c += blockDim.x) {
        float w = s_cand_w[c];
        if (w == 0.0f || (top_p_exp_cutoff > 0.0f && w < top_p_exp_cutoff)) {
            continue;
        }
        float score = splitmix_gumbel_score(s_cand_i[c], s_cand_l[c], max_logit, inv_temp, seed);
        argmax_step(score, s_cand_i[c], best_g, best_tok);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_g, off);
        int oi = __shfl_down_sync(0xffffffffu, best_tok, off);
        argmax_step(ov, oi, best_g, best_tok);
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
            argmax_step(ov, oi, fv, fi);
        }
        if (lane == 0u) {
            s_idx[0] = fi;
        }
    }
    __syncthreads();
    return s_idx[0];
}

__device__ __forceinline__ int sample_global_fallback(
    const float* __restrict__ logits,
    u32 vocab_size,
    float max_logit,
    float lo_bound,
    float min_p_threshold,
    float temperature,
    u32 top_k,
    float top_p,
    u64 seed,
    int argmax_tok,
    float* __restrict__ s_warps,
    int* __restrict__ s_idx,
    u32* __restrict__ s_counts,
    u32 tid,
    u32 lane,
    u32 warp,
    u32 num_warps
) {
    bool aligned = ((u64)logits & 15u) == 0u;
    u32 nvec = vocab_size >> 2;
    const SVec4* lv = (const SVec4*)logits;

    float top_k_threshold = INFERNIX_NEG_INF;
    if (top_k > 0u && top_k < vocab_size) {
        if (lo_bound >= max_logit) {
            top_k_threshold = max_logit - 1e-5f * (1.0f + fabsf(max_logit));
        } else {
            float lo = lo_bound;
            float hi = max_logit;
            for (int iter = 0; iter < SAMPLE_TOPK_ITERS; ++iter) {
                float mid = 0.5f * (lo + hi);
                u32 cnt = 0u;
                if (aligned) {
                    for (u32 v = tid; v < nvec; v += blockDim.x) {
                        SVec4 q = lv[v];
                        cnt += (u32)(q.x >= mid) + (u32)(q.y >= mid)
                             + (u32)(q.z >= mid) + (u32)(q.w >= mid);
                    }
                    for (u32 i = (nvec << 2) + tid; i < vocab_size; i += blockDim.x) {
                        cnt += (u32)(logits[i] >= mid);
                    }
                } else {
                    for (u32 i = tid; i < vocab_size; i += blockDim.x) {
                        cnt += (u32)(logits[i] >= mid);
                    }
                }
                u32 total_ge = block_reduce_sum_u32(cnt, s_counts, tid, lane, warp, num_warps);
                if (total_ge >= top_k) lo = mid; else hi = mid;
            }
            top_k_threshold = lo - 1e-5f * (1.0f + fabsf(lo));
        }
    }

    float logit_cutoff = fmaxf(min_p_threshold, top_k_threshold);
    float inv_temp = 1.0f / temperature;
    float top_p_exp_cutoff = 0.0f;
    if (top_p > 0.0f && top_p < 1.0f && lo_bound < max_logit) {
        float local_sum = 0.0f;
        if (aligned) {
            for (u32 v = tid; v < nvec; v += blockDim.x) {
                SVec4 q = lv[v];
                if (q.x >= logit_cutoff && q.x != INFERNIX_NEG_INF) local_sum += expf((q.x - max_logit) * inv_temp);
                if (q.y >= logit_cutoff && q.y != INFERNIX_NEG_INF) local_sum += expf((q.y - max_logit) * inv_temp);
                if (q.z >= logit_cutoff && q.z != INFERNIX_NEG_INF) local_sum += expf((q.z - max_logit) * inv_temp);
                if (q.w >= logit_cutoff && q.w != INFERNIX_NEG_INF) local_sum += expf((q.w - max_logit) * inv_temp);
            }
            for (u32 i = (nvec << 2) + tid; i < vocab_size; i += blockDim.x) {
                float l = logits[i];
                if (l >= logit_cutoff && l != INFERNIX_NEG_INF) local_sum += expf((l - max_logit) * inv_temp);
            }
        } else {
            for (u32 i = tid; i < vocab_size; i += blockDim.x) {
                float l = logits[i];
                if (l >= logit_cutoff && l != INFERNIX_NEG_INF) local_sum += expf((l - max_logit) * inv_temp);
            }
        }
        float total_exp = block_reduce_sum_f32(local_sum, s_warps, tid, lane, warp, num_warps);
        if (total_exp > 0.0f) {
            float target = top_p * total_exp;
            float lo = 0.0f;
            float hi = 1.0f;
            for (int iter = 0; iter < SAMPLE_TOPP_ITERS; ++iter) {
                float mid = 0.5f * (lo + hi);
                float mass = 0.0f;
                for (u32 i = tid; i < vocab_size; i += blockDim.x) {
                    float l = logits[i];
                    if (l != INFERNIX_NEG_INF && l >= logit_cutoff) {
                        float w = expf((l - max_logit) * inv_temp);
                        if (w >= mid) mass += w;
                    }
                }
                float total_mass = block_reduce_sum_f32(mass, s_warps, tid, lane, warp, num_warps);
                if (total_mass >= target) lo = mid; else hi = mid;
            }
            top_p_exp_cutoff = lo;
        }
    }

    float best_g = INFERNIX_NEG_INF;
    int best_tok = argmax_tok;
    if (aligned) {
        for (u32 v = tid; v < nvec; v += blockDim.x) {
            SVec4 q = lv[v];
            int base = (int)(v << 2);
            float ls[4] = {q.x, q.y, q.z, q.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float l = ls[k];
                if (l != INFERNIX_NEG_INF && l >= logit_cutoff) {
                    if (top_p_exp_cutoff <= 0.0f || expf((l - max_logit) * inv_temp) >= top_p_exp_cutoff) {
                        float score = splitmix_gumbel_score(base + k, l, max_logit, inv_temp, seed);
                        argmax_step(score, base + k, best_g, best_tok);
                    }
                }
            }
        }
        for (u32 i = (nvec << 2) + tid; i < vocab_size; i += blockDim.x) {
            float l = logits[i];
            if (l != INFERNIX_NEG_INF && l >= logit_cutoff) {
                if (top_p_exp_cutoff <= 0.0f || expf((l - max_logit) * inv_temp) >= top_p_exp_cutoff) {
                    float score = splitmix_gumbel_score((int)i, l, max_logit, inv_temp, seed);
                    argmax_step(score, (int)i, best_g, best_tok);
                }
            }
        }
    } else {
        for (u32 i = tid; i < vocab_size; i += blockDim.x) {
            float l = logits[i];
            if (l == INFERNIX_NEG_INF || l < logit_cutoff) continue;
            if (top_p_exp_cutoff > 0.0f && expf((l - max_logit) * inv_temp) < top_p_exp_cutoff) continue;
            float score = splitmix_gumbel_score((int)i, l, max_logit, inv_temp, seed);
            argmax_step(score, (int)i, best_g, best_tok);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_g, off);
        int oi = __shfl_down_sync(0xffffffffu, best_tok, off);
        argmax_step(ov, oi, best_g, best_tok);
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
            argmax_step(ov, oi, fv, fi);
        }
        if (lane == 0u) s_idx[0] = fi;
    }
    __syncthreads();
    return s_idx[0];
}

#endif
