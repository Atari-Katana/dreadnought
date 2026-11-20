// Standalone NVRTC CUDA kernel for Gated DeltaNet single-token recurrence step.
// 4 warps/block (1 warp per vi row), coalesced float4 register-resident fast path for s_k == 128,
// with __shared__ q/k cache and general coalesced fallback for arbitrary s_k <= 256.
//
// Launch configuration:
//   gridDim.x  = num_v_heads * ((s_v + 3) / 4)
//   blockDim.x = 128

extern "C" __global__ void dn_q35_deltanet_step_f32(
    const float* __restrict__ conv_out,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    float* __restrict__ out_o,
    int num_k_heads,
    int num_v_heads,
    int s_k,
    int s_v
) {
    const int blocks_per_head = (s_v + 3) >> 2;
    const int hv = (int)blockIdx.x / blocks_per_head;
    if (hv >= num_v_heads) {
        return;
    }
    const int vi_block = (int)blockIdx.x - hv * blocks_per_head;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vi = vi_block * 4 + warp;

    const int hk = hv % num_k_heads;
    const float* q_head = conv_out + (size_t)hk * (size_t)s_k;
    const float* k_head = conv_out + (size_t)(num_k_heads + hk) * (size_t)s_k;
    const float* v_head = conv_out + (size_t)(2 * num_k_heads) * (size_t)s_k + (size_t)hv * (size_t)s_v;

    __shared__ float sh_q[256];
    __shared__ float sh_k[256];
    for (int i = tid; i < s_k; i += (int)blockDim.x) {
        sh_q[i] = q_head[i];
        sh_k[i] = k_head[i];
    }
    __syncthreads();

    if (vi >= s_v) {
        return;
    }

    const float b_val = dn_q35_sigmoid(beta[hv]);
    const float decay = expf(dn_q35_softplus(alpha[hv] + dt_bias[hv]) * ssm_a[hv]);
    const float q_scale = rsqrtf((float)s_k);
    float* s_row = ssm_state + ((size_t)hv * (size_t)s_v + (size_t)vi) * (size_t)s_k;

    if (s_k == 128) {
        float4 sv = *((const float4*)(s_row + lane * 4));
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

        *((float4*)(s_row + lane * 4)) = sv;

        float ov = (sv.x * qv.x + sv.y * qv.y + sv.z * qv.z + sv.w * qv.w) * q_scale;
        ov = dn_q35_warp_sum(ov);
        if (lane == 0) {
            out_o[(size_t)hv * (size_t)s_v + (size_t)vi] = ov;
        }
    } else {
        float sk = 0.0f;
        for (int ki = lane; ki < s_k; ki += 32) {
            const float s_decayed = s_row[ki] * decay;
            s_row[ki] = s_decayed;
            sk += s_decayed * sh_k[ki];
        }
        sk = dn_q35_warp_sum(sk);
        sk = __shfl_sync(0xffffffffu, sk, 0);

        const float delta = b_val * (v_head[vi] - sk);
        float ov = 0.0f;
        for (int ki = lane; ki < s_k; ki += 32) {
            const float s_new = s_row[ki] + sh_k[ki] * delta;
            s_row[ki] = s_new;
            ov += s_new * (sh_q[ki] * q_scale);
        }
        ov = dn_q35_warp_sum(ov);
        if (lane == 0) {
            out_o[(size_t)hv * (size_t)s_v + (size_t)vi] = ov;
        }
    }
}
