// Standalone NVRTC CUDA kernel for fused multi-token Gated DeltaNet linear-chain recurrence.
// 4 warps/block (1 warp per vi row), coalesced float4 register-resident fast path for s_k == 128
// that keeps the SSM state in registers across all B tokens, with __shared__ q/k cache and
// general coalesced fallback for arbitrary s_k <= 256.
//
// Launch configuration:
//   gridDim.x  = num_v_heads * ((s_v + 3) / 4)
//   blockDim.x = 128

extern "C" __global__ void dn_q35_deltanet_linear_chain_f32(
    const float* __restrict__ conv_out_batch, // [B, conv_channels]
    const float* __restrict__ alpha_batch,    // [B, num_v_heads]
    const float* __restrict__ beta_batch,     // [B, num_v_heads]
    const float* __restrict__ ssm_a,          // [num_v_heads]
    const float* __restrict__ dt_bias,        // [num_v_heads]
    float* __restrict__ committed_ssm_state,  // [num_v_heads, s_v, s_k]
    float* __restrict__ node_ssm_base,        // [cap, num_v_heads, s_v, s_k] (used when save_snapshots != 0)
    float* __restrict__ out_o_batch,          // [B, num_v_heads, s_v]
    int num_k_heads,
    int num_v_heads,
    int s_k,
    int s_v,
    int conv_channels,
    int B,
    int start_node_idx,
    int save_snapshots
) {
    const int blocks_per_head = (s_v + 3) >> 2;
    const int hv = (int)blockIdx.x / blocks_per_head;
    if (hv >= num_v_heads || B <= 0) {
        return;
    }
    const int vi_block = (int)blockIdx.x - hv * blocks_per_head;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vi = vi_block * 4 + warp;

    const int hk = hv % num_k_heads;
    const float q_scale = rsqrtf((float)s_k);
    const float ssm_a_hv = ssm_a[hv];
    const float dt_bias_hv = dt_bias[hv];

    __shared__ float sh_q[256];
    __shared__ float sh_k[256];

    if (s_k == 128) {
        float* s_row = committed_ssm_state + ((size_t)hv * (size_t)s_v + (size_t)vi) * (size_t)128;
        float4 sv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (vi < s_v) {
            sv = *((const float4*)(s_row + lane * 4));
        }

        for (int t = 0; t < B; ++t) {
            const float* conv_out = conv_out_batch + (size_t)t * (size_t)conv_channels;
            const float* q_head = conv_out + (size_t)hk * (size_t)128;
            const float* k_head = conv_out + (size_t)(num_k_heads + hk) * (size_t)128;
            const float* v_head = conv_out + (size_t)(2 * num_k_heads) * (size_t)128 + (size_t)hv * (size_t)s_v;

            for (int i = tid; i < 128; i += (int)blockDim.x) {
                sh_q[i] = q_head[i];
                sh_k[i] = k_head[i];
            }
            __syncthreads();

            if (vi < s_v) {
                const size_t ab_idx = (size_t)t * (size_t)num_v_heads + (size_t)hv;
                const float b_val = dn_q35_sigmoid(beta_batch[ab_idx]);
                const float decay = expf(dn_q35_softplus(alpha_batch[ab_idx] + dt_bias_hv) * ssm_a_hv);

                const float4 kv = *((const float4*)(sh_k + lane * 4));
                const float4 qv = *((const float4*)(sh_q + lane * 4));

                sv.x *= decay;
                sv.y *= decay;
                sv.z *= decay;
                sv.w *= decay;

                float sk = sv.x * kv.x + sv.y * kv.y + sv.z * kv.z + sv.w * kv.w;
                sk = dn_q35_warp_sum(sk);
                sk = __shfl_sync(0xffffffffu, sk, 0);

                const float delta = b_val * (v_head[vi] - sk);
                sv.x += kv.x * delta;
                sv.y += kv.y * delta;
                sv.z += kv.z * delta;
                sv.w += kv.w * delta;

                if (save_snapshots != 0) {
                    float* snap_row = node_ssm_base
                        + (((size_t)(start_node_idx + t) * (size_t)num_v_heads + (size_t)hv) * (size_t)s_v + (size_t)vi)
                        * (size_t)128;
                    *((float4*)(snap_row + lane * 4)) = sv;
                }

                float ov = (sv.x * qv.x + sv.y * qv.y + sv.z * qv.z + sv.w * qv.w) * q_scale;
                ov = dn_q35_warp_sum(ov);
                if (lane == 0) {
                    out_o_batch[((size_t)t * (size_t)num_v_heads + (size_t)hv) * (size_t)s_v + (size_t)vi] = ov;
                }
            }
            __syncthreads();
        }

        if (save_snapshots == 0 && vi < s_v) {
            *((float4*)(s_row + lane * 4)) = sv;
        }
    } else {
        float* s_row = committed_ssm_state + ((size_t)hv * (size_t)s_v + (size_t)vi) * (size_t)s_k;

        for (int t = 0; t < B; ++t) {
            const float* conv_out = conv_out_batch + (size_t)t * (size_t)conv_channels;
            const float* q_head = conv_out + (size_t)hk * (size_t)s_k;
            const float* k_head = conv_out + (size_t)(num_k_heads + hk) * (size_t)s_k;
            const float* v_head = conv_out + (size_t)(2 * num_k_heads) * (size_t)s_k + (size_t)hv * (size_t)s_v;

            for (int i = tid; i < s_k; i += (int)blockDim.x) {
                sh_q[i] = q_head[i];
                sh_k[i] = k_head[i];
            }
            __syncthreads();

            if (vi < s_v) {
                const size_t ab_idx = (size_t)t * (size_t)num_v_heads + (size_t)hv;
                const float b_val = dn_q35_sigmoid(beta_batch[ab_idx]);
                const float decay = expf(dn_q35_softplus(alpha_batch[ab_idx] + dt_bias_hv) * ssm_a_hv);

                const float* prev_row = s_row;
                float* dst_row = s_row;
                if (save_snapshots != 0) {
                    if (t > 0) {
                        prev_row = node_ssm_base
                            + (((size_t)(start_node_idx + t - 1) * (size_t)num_v_heads + (size_t)hv) * (size_t)s_v + (size_t)vi)
                            * (size_t)s_k;
                    }
                    dst_row = node_ssm_base
                        + (((size_t)(start_node_idx + t) * (size_t)num_v_heads + (size_t)hv) * (size_t)s_v + (size_t)vi)
                        * (size_t)s_k;
                }

                float sk = 0.0f;
                for (int ki = lane; ki < s_k; ki += 32) {
                    const float s_decayed = prev_row[ki] * decay;
                    dst_row[ki] = s_decayed;
                    sk += s_decayed * sh_k[ki];
                }
                sk = dn_q35_warp_sum(sk);
                sk = __shfl_sync(0xffffffffu, sk, 0);

                const float delta = b_val * (v_head[vi] - sk);
                float ov = 0.0f;
                for (int ki = lane; ki < s_k; ki += 32) {
                    const float s_new = dst_row[ki] + sh_k[ki] * delta;
                    dst_row[ki] = s_new;
                    ov += s_new * (sh_q[ki] * q_scale);
                }
                ov = dn_q35_warp_sum(ov);
                if (lane == 0) {
                    out_o_batch[((size_t)t * (size_t)num_v_heads + (size_t)hv) * (size_t)s_v + (size_t)vi] = ov;
                }
            }
            __syncthreads();
        }
    }
}
