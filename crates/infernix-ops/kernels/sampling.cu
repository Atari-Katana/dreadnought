// Token bitmask constraint, deterministic argmax, and fast histogram-compacted GPU sampler.

#ifndef SAMPLE_TOPK_ITERS
#define SAMPLE_TOPK_ITERS 32
#endif
#ifndef SAMPLE_TOPP_ITERS
#define SAMPLE_TOPP_ITERS 32
#endif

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
    float* __restrict__ out_logprob,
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
    if (((u64)logits & 15u) == 0u) {
        u32 nvec = vocab_size >> 2;
        const SVec4* lv = (const SVec4*)logits;
        for (u32 v = tid; v < nvec; v += blockDim.x) {
            SVec4 q = lv[v];
            int base = (int)(v << 2);
            argmax_step(q.x, base, best_v, best_i);
            argmax_step(q.y, base + 1, best_v, best_i);
            argmax_step(q.z, base + 2, best_v, best_i);
            argmax_step(q.w, base + 3, best_v, best_i);
        }
        for (u32 i = (nvec << 2) + tid; i < vocab_size; i += blockDim.x) {
            argmax_step(logits[i], (int)i, best_v, best_i);
        }
    } else {
        for (u32 i = tid; i < vocab_size; i += blockDim.x) {
            argmax_step(logits[i], (int)i, best_v, best_i);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, offset);
        int oi = __shfl_down_sync(0xffffffffu, best_i, offset);
        argmax_step(ov, oi, best_v, best_i);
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
            argmax_step(ov, oi, fv, fi);
        }
        if (lane == 0u) {
            s_max[0] = fv;
            *out_token = fi;
        }
    }
    if (out_logprob == nullptr) {
        return;
    }
    __syncthreads();
    float max_v = s_max[0];
    float lse = block_log_sum_exp_shifted(logits, vocab_size, max_v, s_max, tid, lane, warp, num_warps);
    if (tid == 0u) {
        *out_logprob = max_v - lse;
    }
}

extern "C" __global__ void sample_logits_f32_kernel(
    const float* __restrict__ logits,
    int* __restrict__ out_token,
    float* __restrict__ out_logprob,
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
    __shared__ u32 s_hist[256];
    __shared__ float s_cand_l[2048];
    __shared__ int s_cand_i[2048];
    __shared__ float s_cand_w[2048];
    __shared__ u32 s_cand_n;
    __shared__ u32 s_est_n;
    __shared__ float s_lo;
    __shared__ float s_lse;

    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    u32 num_warps = blockDim.x >> 5;
    bool aligned = ((u64)logits & 15u) == 0u;
    u32 nvec = vocab_size >> 2;
    const SVec4* lv = (const SVec4*)logits;

    float local_max = INFERNIX_NEG_INF;
    float local_min = INFERNIX_POS_INF;
    int local_argmax = 0;
    if (aligned) {
        for (u32 v = tid; v < nvec; v += blockDim.x) {
            SVec4 q = lv[v];
            int base = (int)(v << 2);
            argmax_step(q.x, base, local_max, local_argmax);
            argmax_step(q.y, base + 1, local_max, local_argmax);
            argmax_step(q.z, base + 2, local_max, local_argmax);
            argmax_step(q.w, base + 3, local_max, local_argmax);
            if (q.x != INFERNIX_NEG_INF && q.x < local_min) local_min = q.x;
            if (q.y != INFERNIX_NEG_INF && q.y < local_min) local_min = q.y;
            if (q.z != INFERNIX_NEG_INF && q.z < local_min) local_min = q.z;
            if (q.w != INFERNIX_NEG_INF && q.w < local_min) local_min = q.w;
        }
        for (u32 i = (nvec << 2) + tid; i < vocab_size; i += blockDim.x) {
            float v = logits[i];
            argmax_step(v, (int)i, local_max, local_argmax);
            if (v != INFERNIX_NEG_INF && v < local_min) local_min = v;
        }
    } else {
        for (u32 i = tid; i < vocab_size; i += blockDim.x) {
            float v = logits[i];
            argmax_step(v, (int)i, local_max, local_argmax);
            if (v != INFERNIX_NEG_INF && v < local_min) local_min = v;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, local_max, off);
        int oi = __shfl_down_sync(0xffffffffu, local_argmax, off);
        argmax_step(ov, oi, local_max, local_argmax);
        local_min = fminf(local_min, __shfl_down_sync(0xffffffffu, local_min, off));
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
            argmax_step(ov, oi, fv, fi);
            fmin = fminf(fmin, __shfl_down_sync(0xffffffffu, fmin, off));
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
        if (out_logprob != nullptr && max_logit != INFERNIX_NEG_INF) {
            __syncthreads();
            float lse = block_log_sum_exp_shifted(logits, vocab_size, max_logit, s_warps, tid, lane, warp, num_warps);
            if (tid == 0u) *out_logprob = max_logit - lse;
        }
        if (tid == 0u) {
            *out_token = argmax_tok;
            if (out_logprob != nullptr && max_logit == INFERNIX_NEG_INF) *out_logprob = 0.0f;
        }
        return;
    }

    float min_p_threshold = (min_p > 0.0f) ? (max_logit + temperature * logf(min_p)) : INFERNIX_NEG_INF;
    float lo = fmaxf(min_logit, min_p_threshold);
    float hi = max_logit;
    bool use_hist = (top_k > 0u) && (top_k < vocab_size) && (hi > lo);
    bool need_lp = (out_logprob != nullptr);

    if (tid < 256u) s_hist[tid] = 0u;
    if (tid == 0u) {
        s_cand_n = 0u;
        s_est_n = vocab_size;
        s_lo = lo;
    }
    __syncthreads();

    if (use_hist || need_lp) {
        float sum_e = 0.0f;
        float scale = use_hist ? (255.0f / (hi - lo)) : 0.0f;
        if (aligned) {
            for (u32 v = tid; v < nvec; v += blockDim.x) {
                SVec4 q = lv[v];
                if (need_lp) {
                    sum_e += expf(q.x - max_logit) + expf(q.y - max_logit)
                           + expf(q.z - max_logit) + expf(q.w - max_logit);
                }
                if (use_hist) {
                    float ls[4] = {q.x, q.y, q.z, q.w};
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        if (ls[k] >= lo && ls[k] != INFERNIX_NEG_INF) {
                            int b = (int)((ls[k] - lo) * scale);
                            b = (b < 0) ? 0 : ((b > 255) ? 255 : b);
                            atomicAdd(&s_hist[b], 1u);
                        }
                    }
                }
            }
            for (u32 i = (nvec << 2) + tid; i < vocab_size; i += blockDim.x) {
                float val = logits[i];
                if (need_lp) sum_e += expf(val - max_logit);
                if (use_hist && val >= lo && val != INFERNIX_NEG_INF) {
                    int b = (int)((val - lo) * scale);
                    b = (b < 0) ? 0 : ((b > 255) ? 255 : b);
                    atomicAdd(&s_hist[b], 1u);
                }
            }
        } else {
            for (u32 i = tid; i < vocab_size; i += blockDim.x) {
                float val = logits[i];
                if (need_lp) sum_e += expf(val - max_logit);
                if (use_hist && val >= lo && val != INFERNIX_NEG_INF) {
                    int b = (int)((val - lo) * scale);
                    b = (b < 0) ? 0 : ((b > 255) ? 255 : b);
                    atomicAdd(&s_hist[b], 1u);
                }
            }
        }
        if (need_lp) {
            float lse = max_logit + logf(block_reduce_sum_f32(sum_e, s_warps, tid, lane, warp, num_warps));
            if (tid == 0u) s_lse = lse;
        } else {
            __syncthreads();
        }
        if (use_hist && tid == 0u) {
            u32 cum = 0u;
            int b = 255;
            for (; b >= 0; --b) {
                cum += s_hist[b];
                if (cum >= top_k) break;
            }
            if (b > 0) {
                float lo_raw = lo + ((float)b / 255.0f) * (hi - lo);
                s_lo = lo_raw - 1e-6f * (1.0f + fabsf(hi - lo));
            }
            s_est_n = cum;
        }
        __syncthreads();
        lo = s_lo;
    }

    if (use_hist && s_est_n > 2048u && hi > lo) {
        if (tid < 256u) s_hist[tid] = 0u;
        __syncthreads();
        float scale = 255.0f / (hi - lo);
        if (aligned) {
            for (u32 v = tid; v < nvec; v += blockDim.x) {
                SVec4 q = lv[v];
                float ls[4] = {q.x, q.y, q.z, q.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (ls[k] >= lo && ls[k] != INFERNIX_NEG_INF) {
                        int b = (int)((ls[k] - lo) * scale);
                        b = (b < 0) ? 0 : ((b > 255) ? 255 : b);
                        atomicAdd(&s_hist[b], 1u);
                    }
                }
            }
            for (u32 i = (nvec << 2) + tid; i < vocab_size; i += blockDim.x) {
                float val = logits[i];
                if (val >= lo && val != INFERNIX_NEG_INF) {
                    int b = (int)((val - lo) * scale);
                    b = (b < 0) ? 0 : ((b > 255) ? 255 : b);
                    atomicAdd(&s_hist[b], 1u);
                }
            }
        } else {
            for (u32 i = tid; i < vocab_size; i += blockDim.x) {
                float val = logits[i];
                if (val >= lo && val != INFERNIX_NEG_INF) {
                    int b = (int)((val - lo) * scale);
                    b = (b < 0) ? 0 : ((b > 255) ? 255 : b);
                    atomicAdd(&s_hist[b], 1u);
                }
            }
        }
        __syncthreads();
        if (tid == 0u) {
            u32 cum = 0u;
            int b = 255;
            for (; b >= 0; --b) {
                cum += s_hist[b];
                if (cum >= top_k) break;
            }
            if (b > 0) {
                float lo_raw = lo + ((float)b / 255.0f) * (hi - lo);
                s_lo = lo_raw - 1e-6f * (1.0f + fabsf(hi - lo));
            }
            s_est_n = cum;
        }
        __syncthreads();
        lo = s_lo;
    }

    float cand_min = INFERNIX_POS_INF;
    if (aligned) {
        for (u32 v = tid; v < nvec; v += blockDim.x) {
            SVec4 q = lv[v];
            int base = (int)(v << 2);
            float ls[4] = {q.x, q.y, q.z, q.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float l = ls[k];
                if (l >= lo && l != INFERNIX_NEG_INF) {
                    cand_min = fminf(cand_min, l);
                    u32 pos = atomicAdd(&s_cand_n, 1u);
                    if (pos < 2048u) {
                        s_cand_l[pos] = l;
                        s_cand_i[pos] = base + k;
                    }
                }
            }
        }
        for (u32 i = (nvec << 2) + tid; i < vocab_size; i += blockDim.x) {
            float l = logits[i];
            if (l >= lo && l != INFERNIX_NEG_INF) {
                cand_min = fminf(cand_min, l);
                u32 pos = atomicAdd(&s_cand_n, 1u);
                if (pos < 2048u) {
                    s_cand_l[pos] = l;
                    s_cand_i[pos] = (int)i;
                }
            }
        }
    } else {
        for (u32 i = tid; i < vocab_size; i += blockDim.x) {
            float l = logits[i];
            if (l >= lo && l != INFERNIX_NEG_INF) {
                cand_min = fminf(cand_min, l);
                u32 pos = atomicAdd(&s_cand_n, 1u);
                if (pos < 2048u) {
                    s_cand_l[pos] = l;
                    s_cand_i[pos] = (int)i;
                }
            }
        }
    }
    __syncthreads();

    u32 cand_n = s_cand_n;
    int tok;
    if (cand_n > 0u && cand_n <= 2048u) {
        tok = sample_compacted_smem(
            s_cand_l, s_cand_i, s_cand_w, cand_n, vocab_size, max_logit, lo,
            min_p_threshold, temperature, top_k, top_p, seed, argmax_tok,
            s_warps, s_idx, s_counts, tid, lane, warp, num_warps
        );
    } else {
        float blk_cand_min = block_reduce_min_f32(cand_min, s_warps, tid, lane, warp, num_warps);
        float lo_bound = (blk_cand_min >= max_logit && (!use_hist || cand_n >= top_k))
            ? max_logit
            : lo;
        tok = sample_global_fallback(
            logits, vocab_size, max_logit, lo_bound, min_p_threshold, temperature,
            top_k, top_p, seed, argmax_tok, s_warps, s_idx, s_counts, tid, lane, warp, num_warps
        );
    }

    if (tid == 0u) {
        *out_token = tok;
        if (need_lp) {
            *out_logprob = logits[tok] - s_lse;
        }
    }
}
