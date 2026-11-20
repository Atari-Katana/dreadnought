// Standalone NVRTC CUDA kernels for Qwen3.5 Full-Attention Q/gate split,
// per-head Q/K RMSNorm, partial NeoX RoPE, and FP16 KV-cache storage.
// Assumes helper device functions from common_math.cu (dn_q35_warp_sum,
// dn_q35_f32_to_f16) are already present in the translation unit.

__device__ __forceinline__ void dn_q35_full_attn_rmsnorm_rope_smem(
    float* s_vec,
    float* warp_sums,
    float* inv_rms_sh,
    float local_sq,
    const float* __restrict__ norm_w,
    int head_dim,
    int rope_dim,
    unsigned int pos,
    float rope_theta,
    float eps
) {
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;

    const float w_sum = dn_q35_warp_sum(local_sq);
    if (lane == 0) {
        warp_sums[warp_id] = w_sum;
    }
    __syncthreads();

    if (tid == 0) {
        float total_sq = 0.0f;
        const int num_warps = ((int)blockDim.x + 31) >> 5;
        for (int w = 0; w < num_warps; ++w) {
            total_sq += warp_sums[w];
        }
        *inv_rms_sh = rsqrtf(total_sq / (float)head_dim + eps);
    }
    __syncthreads();

    const float inv_rms = *inv_rms_sh;
    for (int d = tid; d < head_dim; d += (int)blockDim.x) {
        s_vec[d] = s_vec[d] * inv_rms * norm_w[d];
    }
    __syncthreads();

    const int half = rope_dim >> 1;
    const float pos_f = (float)pos;
    for (int i = tid; i < half; i += (int)blockDim.x) {
        const float freq = 1.0f / powf(rope_theta, (float)(2 * i) / (float)rope_dim);
        const float angle = pos_f * freq;
        float sin_a, cos_a;
        sincosf(angle, &sin_a, &cos_a);
        const float x0 = s_vec[i];
        const float x1 = s_vec[i + half];
        s_vec[i] = x0 * cos_a - x1 * sin_a;
        s_vec[i + half] = x0 * sin_a + x1 * cos_a;
    }
    __syncthreads();
}

// Launch: gridDim.x = num_q_heads, blockDim.x = 256 (head_dim = 256).
extern "C" __global__ void dn_q35_split_q_gate_norm_rope_f32(
    const float* __restrict__ qg_full,
    const float* __restrict__ q_norm_w,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    int num_q_heads,
    int head_dim,
    int rope_dim,
    unsigned int pos,
    float rope_theta,
    float eps
) {
    const int head = (int)blockIdx.x;
    if (head >= num_q_heads) {
        return;
    }

    __shared__ float s_q[512];
    __shared__ float warp_sums[32];
    __shared__ float inv_rms_sh;

    const int tid = (int)threadIdx.x;
    const unsigned long long head_off = (unsigned long long)head * (unsigned long long)head_dim;
    const float* q_src = qg_full + head_off * 2ULL;
    const float* g_src = q_src + head_dim;
    float* q_dst = q_out + head_off;
    float* gate_dst = gate_out + head_off;

    float sq = 0.0f;
    for (int d = tid; d < head_dim; d += (int)blockDim.x) {
        const float qv = q_src[d];
        sq += qv * qv;
        s_q[d] = qv;
        gate_dst[d] = g_src[d];
    }

    dn_q35_full_attn_rmsnorm_rope_smem(
        s_q,
        warp_sums,
        &inv_rms_sh,
        sq,
        q_norm_w,
        head_dim,
        rope_dim,
        pos,
        rope_theta,
        eps
    );

    for (int d = tid; d < head_dim; d += (int)blockDim.x) {
        q_dst[d] = s_q[d];
    }
}

// Launch: gridDim.x = num_kv_heads, blockDim.x = 256.
extern "C" __global__ void dn_q35_k_norm_rope_store_f16(
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ k_norm_w,
    unsigned short* __restrict__ kv_k_dst,
    unsigned short* __restrict__ kv_v_dst,
    int num_kv_heads,
    int head_dim,
    int rope_dim,
    unsigned int pos,
    float rope_theta,
    float eps,
    int dst_slot
) {
    const int kh = (int)blockIdx.x;
    if (kh >= num_kv_heads) {
        return;
    }

    __shared__ float s_k[512];
    __shared__ float warp_sums[32];
    __shared__ float inv_rms_sh;

    const int tid = (int)threadIdx.x;
    const unsigned long long kh_off = (unsigned long long)kh * (unsigned long long)head_dim;
    const float* k_src = k_raw + kh_off;
    const float* v_src = v_raw + kh_off;

    const unsigned long long dst_off =
        (unsigned long long)dst_slot * (unsigned long long)num_kv_heads * (unsigned long long)head_dim
        + kh_off;
    unsigned short* k_dst = kv_k_dst + dst_off;
    unsigned short* v_dst = kv_v_dst + dst_off;

    float sq = 0.0f;
    for (int d = tid; d < head_dim; d += (int)blockDim.x) {
        const float kv = k_src[d];
        sq += kv * kv;
        s_k[d] = kv;
        v_dst[d] = dn_q35_f32_to_f16(v_src[d]);
    }

    dn_q35_full_attn_rmsnorm_rope_smem(
        s_k,
        warp_sums,
        &inv_rms_sh,
        sq,
        k_norm_w,
        head_dim,
        rope_dim,
        pos,
        rope_theta,
        eps
    );

    for (int d = tid; d < head_dim; d += (int)blockDim.x) {
        k_dst[d] = dn_q35_f32_to_f16(s_k[d]);
    }
}
