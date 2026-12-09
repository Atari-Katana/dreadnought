// Sparse MoE router top-k and weighted combine CUDA kernels.

extern "C" __global__ void moe_router_topk_f32_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int* __restrict__ expert_ids,
    float* __restrict__ expert_weights,
    u32 tokens,
    u32 num_experts,
    u32 top_k,
    int use_sigmoid,
    int renorm
) {
    __shared__ float s_scores[1024];
    __shared__ float s_pick[1024];
    __shared__ float s_warps[32];

    u32 t = blockIdx.x;
    if (t >= tokens) {
        return;
    }
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    u32 num_warps = blockDim.x >> 5;

    const float* row = logits + (u64)t * (u64)num_experts;

    if (use_sigmoid != 0) {
        for (u32 e = tid; e < num_experts; e += blockDim.x) {
            float prob = sigmoid_f32(row[e]);
            s_scores[e] = prob;
            s_pick[e] = (bias != nullptr) ? (prob + bias[e]) : prob;
        }
        __syncthreads();
    } else {
        float local_max = INFERNIX_NEG_INF;
        for (u32 e = tid; e < num_experts; e += blockDim.x) {
            local_max = fmaxf(local_max, row[e]);
        }
        local_max = warp_reduce_max(local_max);
        if (lane == 0u) {
            s_warps[warp] = local_max;
        }
        __syncthreads();
        float max_v = (tid < num_warps) ? s_warps[tid] : INFERNIX_NEG_INF;
        if (warp == 0u) {
            max_v = warp_reduce_max(max_v);
            if (lane == 0u) {
                s_warps[0] = max_v;
            }
        }
        __syncthreads();
        float row_max = s_warps[0];

        float local_sum = 0.0f;
        for (u32 e = tid; e < num_experts; e += blockDim.x) {
            float ev = expf(row[e] - row_max);
            s_scores[e] = ev;
            local_sum += ev;
        }
        local_sum = warp_reduce_sum(local_sum);
        if (lane == 0u) {
            s_warps[warp] = local_sum;
        }
        __syncthreads();
        float sum_v = (tid < num_warps) ? s_warps[tid] : 0.0f;
        if (warp == 0u) {
            sum_v = warp_reduce_sum(sum_v);
            if (lane == 0u) {
                s_warps[0] = (sum_v > 0.0f) ? (1.0f / sum_v) : 0.0f;
            }
        }
        __syncthreads();
        float inv_sum = s_warps[0];
        for (u32 e = tid; e < num_experts; e += blockDim.x) {
            float prob = s_scores[e] * inv_sum;
            s_scores[e] = prob;
            s_pick[e] = (bias != nullptr) ? (prob + bias[e]) : prob;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float picked_sum = 0.0f;
        for (u32 k = 0u; k < top_k; ++k) {
            int best_e = 0;
            float best_p = INFERNIX_NEG_INF;
            for (u32 e = 0u; e < num_experts; ++e) {
                if (s_pick[e] > best_p) {
                    best_p = s_pick[e];
                    best_e = (int)e;
                }
            }
            s_pick[best_e] = INFERNIX_NEG_INF;
            float w = s_scores[best_e];
            expert_ids[(u64)t * (u64)top_k + k] = best_e;
            expert_weights[(u64)t * (u64)top_k + k] = w;
            picked_sum += w;
        }
        if (renorm != 0 && picked_sum > 0.0f) {
            for (u32 k = 0u; k < top_k; ++k) {
                expert_weights[(u64)t * (u64)top_k + k] /= picked_sum;
            }
        }
    }
}

extern "C" __global__ void moe_weighted_combine_bf16_kernel(
    const u16* __restrict__ expert_outputs,
    const float* __restrict__ expert_weights,
    u16* __restrict__ out,
    u32 tokens,
    u32 top_k,
    u32 hidden_dim
) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = (u64)tokens * (u64)hidden_dim;
    if (idx >= total) {
        return;
    }
    u32 d = (u32)(idx % (u64)hidden_dim);
    u32 t = (u32)(idx / (u64)hidden_dim);

    float acc = 0.0f;
    for (u32 k = 0u; k < top_k; ++k) {
        float w = expert_weights[(u64)t * (u64)top_k + k];
        u64 src = ((u64)t * (u64)top_k + k) * (u64)hidden_dim + d;
        acc += w * bf16_to_f32(expert_outputs[src]);
    }
    out[idx] = f32_to_bf16_rn(acc);
}
