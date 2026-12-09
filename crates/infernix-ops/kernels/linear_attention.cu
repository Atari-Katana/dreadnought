// Causal conv1d + SiLU, GDN gating, and Gated DeltaNet FP32 state recurrence kernels.

extern "C" __global__ void causal_conv1d_silu_out_kernel(
    const u16* __restrict__ x,
    const u16* __restrict__ weight,
    const u16* __restrict__ state_in,
    u16* __restrict__ out,
    u32 channels,
    u32 tokens
) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = (u64)tokens * (u64)channels;
    if (idx >= total) {
        return;
    }
    u32 c = (u32)(idx % (u64)channels);
    u32 t = (u32)(idx / (u64)channels);
    u64 c64 = (u64)channels;

    u16 x0 = (t >= 3u) ? x[(u64)(t - 3u) * c64 + c] : state_in[(u64)t * c64 + c];
    u16 x1 = (t >= 2u) ? x[(u64)(t - 2u) * c64 + c] : state_in[(u64)(t + 1u) * c64 + c];
    u16 x2 = (t >= 1u) ? x[(u64)(t - 1u) * c64 + c] : state_in[(u64)(t + 2u) * c64 + c];
    u16 x3 = x[idx];

    float acc = bf16_to_f32(weight[c]) * bf16_to_f32(x0)
        + bf16_to_f32(weight[c64 + c]) * bf16_to_f32(x1)
        + bf16_to_f32(weight[2u * c64 + c]) * bf16_to_f32(x2)
        + bf16_to_f32(weight[3u * c64 + c]) * bf16_to_f32(x3);

    out[idx] = f32_to_bf16_rn(silu_f32(acc));
}

extern "C" __global__ void causal_conv1d_state_next_kernel(
    const u16* __restrict__ x,
    const u16* __restrict__ state_in,
    u16* __restrict__ state_out,
    u32 channels,
    u32 tokens
) {
    u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) {
        return;
    }
    u64 c64 = (u64)channels;
    u16 vals[3];
    for (int s = 0; s < 3; ++s) {
        int src_t = (int)tokens - 3 + s;
        if (src_t >= 0) {
            vals[s] = x[(u64)src_t * c64 + c];
        } else {
            vals[s] = state_in[(u64)(3 + src_t) * c64 + c];
        }
    }
    for (int s = 0; s < 3; ++s) {
        state_out[(u64)s * c64 + c] = vals[s];
    }
}

extern "C" __global__ void gdn_gating_f32_kernel(
    const u16* __restrict__ a,
    const u16* __restrict__ b,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    u32 heads,
    u64 total,
    int a_direct
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    u32 h = (u32)(i % (u64)heads);
    float sp = softplus_f32(bf16_to_f32(a[i]) + dt_bias[h]);
    float coeff = (a_direct != 0) ? a_log[h] : -expf(a_log[h]);
    g_out[i] = coeff * sp;
    beta_out[i] = sigmoid_f32(bf16_to_f32(b[i]));
}

extern "C" __global__ void gated_delta_rule_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    float* __restrict__ state_inout,
    float* __restrict__ out,
    u32 heads,
    u32 tokens,
    u32 d_k,
    u32 d_v
) {
    // Shared buffers hold k_t and q_t up to d_k <= 512 each.
    __shared__ float s_k[512];
    __shared__ float s_q[512];

    u32 h = blockIdx.x;
    if (h >= heads) {
        return;
    }

    float* st = state_inout + (u64)h * (u64)d_k * (u64)d_v;

    for (u32 t = 0u; t < tokens; ++t) {
        u64 th_k = ((u64)t * (u64)heads + h) * (u64)d_k;
        u64 th_v = ((u64)t * (u64)heads + h) * (u64)d_v;
        u64 th_s = (u64)t * (u64)heads + h;

        for (u32 i = threadIdx.x; i < d_k; i += blockDim.x) {
            s_k[i] = k[th_k + i];
            s_q[i] = q[th_k + i];
        }
        __syncthreads();

        float decay = expf(g[th_s]);
        float beta_t = beta[th_s];

        for (u32 j = threadIdx.x; j < d_v; j += blockDim.x) {
            float v_hat = 0.0f;
            for (u32 i = 0u; i < d_k; ++i) {
                float s_val = st[(u64)i * (u64)d_v + j] * decay;
                st[(u64)i * (u64)d_v + j] = s_val;
                v_hat += s_val * s_k[i];
            }
            float delta = beta_t * (v[th_v + j] - v_hat);
            float out_val = 0.0f;
            for (u32 i = 0u; i < d_k; ++i) {
                u64 idx = (u64)i * (u64)d_v + j;
                float s_new = st[idx] + s_k[i] * delta;
                st[idx] = s_new;
                out_val += s_new * s_q[i];
            }
            out[th_v + j] = out_val;
        }
        __syncthreads();
    }
}
