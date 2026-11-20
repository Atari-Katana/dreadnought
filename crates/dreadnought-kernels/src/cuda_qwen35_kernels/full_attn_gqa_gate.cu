// Standalone NVRTC kernel for Qwen3.5 gated GQA full attention over FP16 KV cache.
// Assumes common_math.cu helpers (dn_q35_f16_to_f32, dn_q35_warp_sum,
// dn_q35_sigmoid) are prepended in the same translation unit (no #include).

extern "C" __global__ void dn_q35_gqa_attn_gated_f16kv_f32(
    const float* __restrict__ q_vec,
    const float* __restrict__ gate_vec,
    const unsigned short* __restrict__ prefix_k,
    const unsigned short* __restrict__ prefix_v,
    int prefix_len,
    const unsigned short* __restrict__ tree_k,
    const unsigned short* __restrict__ tree_v,
    const int* __restrict__ ancestor_indices,
    int num_ancestors,
    int cur_tree_node,
    float* __restrict__ out_attn,
    int num_q_heads,
    int num_kv_heads,
    int head_dim)
{
    const int qh = (int)blockIdx.x;
    if (qh >= num_q_heads) {
        return;
    }

    const int d = (int)threadIdx.x;
    const bool active = (d < head_dim);
    const int q_per_kv = num_q_heads / num_kv_heads;
    const int kvh = qh / q_per_kv;
    const int kv_dim = num_kv_heads * head_dim;
    const unsigned long long kvh_off = (unsigned long long)kvh * (unsigned long long)head_dim;
    const unsigned long long q_off = (unsigned long long)qh * (unsigned long long)head_dim + (unsigned long long)d;

    const float q_d = active ? q_vec[q_off] : 0.0f;
    const float scale = rsqrtf((float)head_dim);

    __shared__ float warp_sums[8];
    const int lane = d & 31;
    const int warp_id = d >> 5;

    float m_prev = 0.0f;
    float l_prev = 0.0f;
    float acc_d = 0.0f;

    const int p_len = (prefix_len > 0) ? prefix_len : 0;
    const int n_anc = (num_ancestors > 0) ? num_ancestors : 0;
    const int total_keys = p_len + n_anc + 1;

    for (int step = 0; step < total_keys; ++step) {
        const unsigned short* k_src;
        const unsigned short* v_src;
        int src_pos;
        if (step < p_len) {
            k_src = prefix_k;
            v_src = prefix_v;
            src_pos = step;
        } else if (step < p_len + n_anc) {
            k_src = tree_k;
            v_src = tree_v;
            src_pos = ancestor_indices[step - p_len];
        } else {
            k_src = tree_k;
            v_src = tree_v;
            src_pos = cur_tree_node;
        }

        const unsigned long long kv_idx =
            (unsigned long long)src_pos * (unsigned long long)kv_dim + kvh_off + (unsigned long long)d;

        const float k_d = active ? dn_q35_f16_to_f32(k_src[kv_idx]) : 0.0f;
        const float v_d = active ? dn_q35_f16_to_f32(v_src[kv_idx]) : 0.0f;

        const float w_sum = dn_q35_warp_sum(q_d * k_d);
        if (lane == 0) {
            warp_sums[warp_id] = w_sum;
        }
        __syncthreads();

        float dot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            dot += warp_sums[w];
        }
        __syncthreads();

        const float score = dot * scale;
        const float m_new = (step == 0) ? score : fmaxf(m_prev, score);
        const float alpha = (step == 0) ? 0.0f : expf(m_prev - m_new);
        const float p = expf(score - m_new);

        acc_d = acc_d * alpha + p * v_d;
        l_prev = l_prev * alpha + p;
        m_prev = m_new;
    }

    if (active) {
        const float l_sum = (l_prev > 0.0f) ? l_prev : 1.0f;
        out_attn[q_off] = (acc_d / l_sum) * dn_q35_sigmoid(gate_vec[q_off]);
    }
}
