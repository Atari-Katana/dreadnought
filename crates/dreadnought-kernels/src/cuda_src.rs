/// Parameterized NVRTC source bundle for Dreadnought 1.0 hot-swappable kernels.
/// Macros `HEAD_DIM` and `TOKENS_PER_PAGE` can be overridden per model/RSI mutation via `CompileOptions`.
pub const DREADNOUGHT_NVRTC_SOURCE: &str = r#"
#ifndef HEAD_DIM
#define HEAD_DIM 128
#endif
#ifndef TOKENS_PER_PAGE
#define TOKENS_PER_PAGE 16
#endif

#define NEG_INF (__int_as_float(0xff800000))

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// 1. Fused RMSNorm + Split-Half Rotary Position Embedding (RoPE)
// Grid: (num_tokens, num_heads), Block: (HEAD_DIM / 2)
extern "C" __global__ void fused_rmsnorm_rope_f32(
    const float* __restrict__ x,          // [num_tokens, num_heads, HEAD_DIM]
    const float* __restrict__ norm_weight,// [HEAD_DIM]
    const unsigned int* __restrict__ pos, // [num_tokens]
    float* __restrict__ out,              // [num_tokens, num_heads, HEAD_DIM]
    const float eps,
    const float rope_theta,
    const int num_heads)
{
    const int tok_idx = blockIdx.x;
    const int head_idx = blockIdx.y;
    const int half_dim = HEAD_DIM / 2;
    const int tid = threadIdx.x;
    if (tid >= half_dim) return;

    const int base = (tok_idx * num_heads + head_idx) * HEAD_DIM;
    const float x0 = x[base + tid];
    const float x1 = x[base + tid + half_dim];

    __shared__ float warp_sums[8];
    float local_sq = x0 * x0 + x1 * x1;
    float w_sum = warp_reduce_sum(local_sq);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    if (lane == 0) {
        warp_sums[warp_id] = w_sum;
    }
    __syncthreads();

    float total_sq = 0.0f;
    const int num_warps = (half_dim + 31) >> 5;
    for (int w = 0; w < num_warps; ++w) {
        total_sq += warp_sums[w];
    }
    const float inv_rms = rsqrtf(total_sq / ((float)HEAD_DIM) + eps);

    const float n0 = x0 * inv_rms * norm_weight[tid];
    const float n1 = x1 * inv_rms * norm_weight[tid + half_dim];

    const float exponent = (2.0f * (float)tid) / ((float)HEAD_DIM);
    const float inv_freq = powf(rope_theta, -exponent);
    const float angle = ((float)pos[tok_idx]) * inv_freq;
    float sin_a, cos_a;
    __sincosf(angle, &sin_a, &cos_a);

    out[base + tid]            = n0 * cos_a - n1 * sin_a;
    out[base + tid + half_dim] = n1 * cos_a + n0 * sin_a;
}

// 2. Fused Packed u32 Vocabulary Bitmask Application
// Grid: (ceil(vocab_size / 256), num_rows), Block: (256)
extern "C" __global__ void apply_vocab_bitmask_f32(
    float* __restrict__ logits,                // [num_rows, vocab_size]
    const unsigned int* __restrict__ bitmasks, // [num_mask_rows, stride_words]
    const int* __restrict__ row_to_mask_idx,   // [num_rows] (-1 = unconstrained)
    const int vocab_size,
    const int stride_words)
{
    const int tok = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (tok >= vocab_size) return;

    const int mask_row = row_to_mask_idx[row];
    if (mask_row < 0) return;

    const unsigned int word = bitmasks[mask_row * stride_words + (tok >> 5)];
    const unsigned int allowed = (word >> (tok & 31)) & 1u;
    if (!allowed) {
        logits[row * vocab_size + tok] = NEG_INF;
    }
}

// 3. Single-Pass Paged Prefix + 64-Bit Speculative Tree Attention (GQA Online Softmax)
// Grid: (total_tree_nodes, num_q_heads), Block: (HEAD_DIM)
extern "C" __global__ void paged_tree_attention_f32(
    const float* __restrict__ q,                 // [total_nodes, num_q_heads, HEAD_DIM]
    const float* __restrict__ kv_slab,           // [num_pages, 2, TOKENS_PER_PAGE, num_kv_heads, HEAD_DIM]
    const float* __restrict__ tree_k,            // [total_nodes, num_kv_heads, HEAD_DIM]
    const float* __restrict__ tree_v,            // [total_nodes, num_kv_heads, HEAD_DIM]
    const unsigned int* __restrict__ page_table, // [total_table_pages]
    const unsigned int* __restrict__ page_indptr,// [num_seqs + 1]
    const unsigned int* __restrict__ prefix_lens,// [num_seqs]
    const unsigned int* __restrict__ tree_indptr,// [num_seqs + 1]
    const unsigned int* __restrict__ node_to_seq,// [total_nodes]
    const unsigned long long* __restrict__ anc_mask, // [total_nodes] 64-bit ancestor bitmask
    float* __restrict__ out,                     // [total_nodes, num_q_heads, HEAD_DIM]
    const float sm_scale,
    const int num_q_heads,
    const int num_kv_heads)
{
    const int global_node = blockIdx.x;
    const int q_head = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= HEAD_DIM) return;

    const int gqa_group = num_q_heads / num_kv_heads;
    const int kv_head = q_head / gqa_group;
    const int seq_idx = node_to_seq[global_node];
    const float q_val = q[(global_node * num_q_heads + q_head) * HEAD_DIM + d];

    __shared__ float red_buf[8];
    const int lane = d & 31;
    const int warp_id = d >> 5;
    const int num_warps = (HEAD_DIM + 31) >> 5;

    float m_i = NEG_INF;
    float l_i = 0.0f;
    float acc_o = 0.0f;

    // Region A: Attend over Shared Paged Prefix in KvSlabAllocator
    const unsigned int prefix_len = prefix_lens[seq_idx];
    const unsigned int pt_base = page_indptr[seq_idx];
    const int plane_elems = TOKENS_PER_PAGE * num_kv_heads * HEAD_DIM;

    for (unsigned int pos = 0; pos < prefix_len; ++pos) {
        const unsigned int page_id = page_table[pt_base + (pos / TOKENS_PER_PAGE)];
        const unsigned int page_off = pos % TOKENS_PER_PAGE;
        const size_t k_idx = ((size_t)page_id * 2 * plane_elems)
            + ((page_off * num_kv_heads + kv_head) * HEAD_DIM + d);
        const size_t v_idx = k_idx + plane_elems;

        float prod = q_val * kv_slab[k_idx];
        float w_sum = warp_reduce_sum(prod);
        if (lane == 0) red_buf[warp_id] = w_sum;
        __syncthreads();
        float dot = 0.0f;
        for (int w = 0; w < num_warps; ++w) dot += red_buf[w];
        __syncthreads();

        const float score = dot * sm_scale;
        const float m_new = fmaxf(m_i, score);
        const float alpha = expf(m_i - m_new);
        const float p = expf(score - m_new);
        acc_o = acc_o * alpha + p * kv_slab[v_idx];
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    // Region B: Attend over Packed DraftTree Scratch Gated by 64-Bit `anc_mask`
    const unsigned int tree_start = tree_indptr[seq_idx];
    const unsigned int tree_end = tree_indptr[seq_idx + 1];
    const unsigned int tree_count = tree_end - tree_start;
    const unsigned long long my_mask = anc_mask[global_node];

    for (unsigned int local_j = 0; local_j < tree_count; ++local_j) {
        if (((my_mask >> local_j) & 1ULL) == 0ULL) {
            continue;
        }
        const unsigned int cand_node = tree_start + local_j;
        const size_t tk_idx = (cand_node * num_kv_heads + kv_head) * HEAD_DIM + d;

        float prod = q_val * tree_k[tk_idx];
        float w_sum = warp_reduce_sum(prod);
        if (lane == 0) red_buf[warp_id] = w_sum;
        __syncthreads();
        float dot = 0.0f;
        for (int w = 0; w < num_warps; ++w) dot += red_buf[w];
        __syncthreads();

        const float score = dot * sm_scale;
        const float m_new = fmaxf(m_i, score);
        const float alpha = expf(m_i - m_new);
        const float p = expf(score - m_new);
        acc_o = acc_o * alpha + p * tree_v[tk_idx];
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    out[(global_node * num_q_heads + q_head) * HEAD_DIM + d] = (l_i > 0.0f) ? (acc_o / l_i) : 0.0f;
}
"#;
