// Standalone NVRTC CUDA kernels for Qwen3.5 Gated DeltaNet causal depthwise
// conv1d + SiLU and per-head Q/K L2 normalization.
// Assumes helper device functions from common_math.cu (specifically dn_q35_silu)
// are prepended in the same NVRTC translation unit. No #include headers.

// Causal depthwise 1D convolution step + history shift + SiLU activation.
// Grid: (ceil(conv_channels / blockDim.x), 1, 1), Block: e.g. (128 or 256, 1, 1).
// conv_hist: [conv_channels, k_conv - 1], conv_w: [conv_channels, k_conv].
extern "C" __global__ void dn_q35_conv1d_step_silu_f32(
    const float* __restrict__ qkv_mixed,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_hist,
    float* __restrict__ conv_out,
    int conv_channels,
    int k_conv
) {
    const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= conv_channels || k_conv <= 0) return;

    const int hist_len = k_conv - 1;
    const size_t h_base = (size_t)c * (size_t)hist_len;
    const size_t w_base = (size_t)c * (size_t)k_conv;
    const float x_cur = qkv_mixed[c];

    float acc = 0.0f;
    for (int j = 0; j < hist_len; ++j) {
        acc += conv_hist[h_base + j] * conv_w[w_base + j];
    }
    acc += x_cur * conv_w[w_base + hist_len];

    // Shift history left by 1 and push new qkv_mixed[c].
    for (int j = 0; j < hist_len - 1; ++j) {
        conv_hist[h_base + j] = conv_hist[h_base + j + 1];
    }
    if (hist_len > 0) {
        conv_hist[h_base + hist_len - 1] = x_cur;
    }

    conv_out[c] = dn_q35_silu(acc);
}

// Per-key-head L2 normalization for convolved Q and K slices in conv_out.
// Grid: (2 * num_k_heads, 1, 1), Block: (128, 1, 1) or (min(s_k, 256), 1, 1).
// First num_k_heads blocks normalize Q at offset 0;
// next num_k_heads blocks normalize K at offset num_k_heads * s_k.
extern "C" __global__ void dn_q35_l2_norm_qk_f32(
    float* __restrict__ conv_out,
    int num_k_heads,
    int s_k,
    float eps
) {
    const int head_idx = (int)blockIdx.x;
    if (head_idx >= 2 * num_k_heads) return;

    const int tid = (int)threadIdx.x;
    const int bdim = (int)blockDim.x;
    float* head = conv_out + (size_t)head_idx * (size_t)s_k;

    float local_ss = 0.0f;
    for (int i = tid; i < s_k; i += bdim) {
        const float v = head[i];
        local_ss += v * v;
    }

    __shared__ float smem[1024];
    smem[tid] = local_ss;
    __syncthreads();

    for (int s = 512; s > 0; s >>= 1) {
        if (s < bdim) {
            if (tid < s && (tid + s) < bdim) {
                smem[tid] += smem[tid + s];
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        smem[0] = rsqrtf(smem[0] + eps);
    }
    __syncthreads();

    const float inv = smem[0];
    for (int i = tid; i < s_k; i += bdim) {
        head[i] *= inv;
    }
}
