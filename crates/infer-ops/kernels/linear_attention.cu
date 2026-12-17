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

extern "C" __global__ void gated_delta_rule_dk128_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    float* __restrict__ state_inout,
    float* __restrict__ out,
    u32 heads,
    u32 tokens,
    u32 d_v
) {
    __shared__ __align__(16) float s_k[128];
    __shared__ __align__(16) float s_q[128];

    u32 h = blockIdx.x;
    if (h >= heads) {
        return;
    }
    u32 j = blockIdx.y * 32u + threadIdx.x;
    bool active = (j < d_v);
    float* st = state_inout + (u64)h * 128ull * (u64)d_v + (active ? j : 0u);

    float st_r[128];
    if (active) {
        #pragma unroll
        for (u32 i = 0u; i < 128u; ++i) {
            st_r[i] = st[(u64)i * (u64)d_v];
        }
    }

    for (u32 t = 0u; t < tokens; ++t) {
        u64 th_k = ((u64)t * (u64)heads + h) * 128ull;
        u64 th_v = ((u64)t * (u64)heads + h) * (u64)d_v;
        u64 th_s = (u64)t * (u64)heads + h;

        #pragma unroll
        for (u32 o = 0u; o < 128u; o += 32u) {
            u32 idx_k = o + threadIdx.x;
            s_k[idx_k] = k[th_k + idx_k];
            s_q[idx_k] = q[th_k + idx_k];
        }
        __syncwarp();

        if (active) {
            float decay = expf(g[th_s]);
            float beta_t = beta[th_s];
            float v_hat = 0.0f;
            #pragma unroll
            for (u32 i = 0u; i < 128u; ++i) {
                float s_val = st_r[i] * decay;
                st_r[i] = s_val;
                v_hat += s_val * s_k[i];
            }
            float delta = beta_t * (v[th_v + j] - v_hat);
            float out_val = 0.0f;
            #pragma unroll
            for (u32 i = 0u; i < 128u; ++i) {
                float s_new = st_r[i] + s_k[i] * delta;
                st_r[i] = s_new;
                out_val += s_new * s_q[i];
            }
            out[th_v + j] = out_val;
        }
        __syncwarp();
    }

    if (active) {
        #pragma unroll
        for (u32 i = 0u; i < 128u; ++i) {
            st[(u64)i * (u64)d_v] = st_r[i];
        }
    }
}

extern "C" __global__ void gdn_conv1d_silu_direct_kernel(
    const u16* __restrict__ q_in,
    const u16* __restrict__ k_in,
    const u16* __restrict__ v_in,
    const u16* __restrict__ weight,
    u16* __restrict__ state_inout,
    u16* __restrict__ q_conv_bf16,
    u16* __restrict__ k_conv_bf16,
    float* __restrict__ v_conv_f32,
    u32 kw,
    u32 vw,
    u32 tokens
) {
    u32 cc = 2u * kw + vw;
    u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cc) {
        return;
    }
    u64 cc64 = (u64)cc;
    float w0 = bf16_to_f32(weight[c]);
    float w1 = bf16_to_f32(weight[cc64 + c]);
    float w2 = bf16_to_f32(weight[2ull * cc64 + c]);
    float w3 = bf16_to_f32(weight[3ull * cc64 + c]);

    u16 r0 = state_inout[c];
    u16 r1 = state_inout[cc64 + c];
    u16 r2 = state_inout[2ull * cc64 + c];
    float x0 = bf16_to_f32(r0);
    float x1 = bf16_to_f32(r1);
    float x2 = bf16_to_f32(r2);

    const u16* src_p;
    u64 src_stride;
    if (c < kw) {
        src_p = q_in + c;
        src_stride = kw;
    } else if (c < 2u * kw) {
        src_p = k_in + (c - kw);
        src_stride = kw;
    } else {
        src_p = v_in + (c - 2u * kw);
        src_stride = vw;
    }

    if (tokens == 1u) {
        u16 r3 = src_p[0];
        float x3 = bf16_to_f32(r3);
        float acc = fmaf(w3, x3, fmaf(w2, x2, fmaf(w1, x1, w0 * x0)));
        u16 y_bf = f32_to_bf16_rn(silu_f32(acc));
        if (c < kw) {
            q_conv_bf16[c] = y_bf;
        } else if (c < 2u * kw) {
            k_conv_bf16[c - kw] = y_bf;
        } else {
            v_conv_f32[c - 2u * kw] = bf16_to_f32(y_bf);
        }
        state_inout[c] = r1;
        state_inout[cc64 + c] = r2;
        state_inout[2ull * cc64 + c] = r3;
        return;
    }

    for (u32 t = 0u; t < tokens; ++t) {
        u16 r3 = src_p[(u64)t * src_stride];
        float x3 = bf16_to_f32(r3);
        float acc = fmaf(w3, x3, fmaf(w2, x2, fmaf(w1, x1, w0 * x0)));
        u16 y_bf = f32_to_bf16_rn(silu_f32(acc));
        if (c < kw) {
            q_conv_bf16[(u64)t * kw + c] = y_bf;
        } else if (c < 2u * kw) {
            k_conv_bf16[(u64)t * kw + (c - kw)] = y_bf;
        } else {
            v_conv_f32[(u64)t * vw + (c - 2u * kw)] = bf16_to_f32(y_bf);
        }
        r0 = r1;
        r1 = r2;
        r2 = r3;
        x0 = x1;
        x1 = x2;
        x2 = x3;
    }

    state_inout[c] = r0;
    state_inout[cc64 + c] = r1;
    state_inout[2ull * cc64 + c] = r2;
}

extern "C" __global__ void gdn_qk_norm_repeat_f32_kernel(
    const u16* __restrict__ q_conv_bf16,
    const u16* __restrict__ k_conv_bf16,
    float* __restrict__ q_out_f32,
    float* __restrict__ k_out_f32,
    u32 tokens,
    u32 kh,
    u32 vh,
    u32 kd,
    float q_scale,
    float eps
) {
    u64 warp_id = ((u64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    u32 lane = threadIdx.x & 31u;
    u64 warps_per_qk = (u64)tokens * (u64)kh;
    if (warp_id >= 2ull * warps_per_qk) {
        return;
    }
    bool is_k = (warp_id >= warps_per_qk);
    u64 tk = is_k ? (warp_id - warps_per_qk) : warp_id;
    u32 s = (u32)(tk % (u64)kh);
    u32 t = (u32)(tk / (u64)kh);
    u32 group = vh / kh;

    const u16* src = (is_k ? k_conv_bf16 : q_conv_bf16) + ((u64)t * kh + s) * kd;
    float* dst_base = (is_k ? k_out_f32 : q_out_f32) + ((u64)t * vh + (u64)s * group) * kd;
    float h_scale = is_k ? 1.0f : q_scale;

    if (kd <= 128u) {
        float vals[4];
        u32 idx = 0u;
        float sq = 0.0f;
        for (u32 c = lane; c < kd; c += 32u) {
            float v = bf16_to_f32(src[c]);
            vals[idx++] = v;
            sq += v * v;
        }
        sq = warp_broadcast_f32(warp_reduce_sum(sq), 0);
        float inv = rsqrtf(sq + eps);
        idx = 0u;
        for (u32 c = lane; c < kd; c += 32u) {
            float nv = bf16_to_f32(f32_to_bf16_rn(vals[idx++] * inv)) * h_scale;
            float ov = bf16_to_f32(f32_to_bf16_rn(nv));
            for (u32 g = 0u; g < group; ++g) {
                dst_base[(u64)g * kd + c] = ov;
            }
        }
    } else {
        float sq = 0.0f;
        for (u32 c = lane; c < kd; c += 32u) {
            float v = bf16_to_f32(src[c]);
            sq += v * v;
        }
        sq = warp_broadcast_f32(warp_reduce_sum(sq), 0);
        float inv = rsqrtf(sq + eps);
        for (u32 c = lane; c < kd; c += 32u) {
            float nv = bf16_to_f32(f32_to_bf16_rn(bf16_to_f32(src[c]) * inv)) * h_scale;
            float ov = bf16_to_f32(f32_to_bf16_rn(nv));
            for (u32 g = 0u; g < group; ++g) {
                dst_base[(u64)g * kd + c] = ov;
            }
        }
    }
}
