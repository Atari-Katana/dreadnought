// Standalone NVRTC-compilable CUDA C kernel for Qwen3.5 DeltaNet gated RMSNorm.
// Assumes helper device functions from common_math.cu (specifically dn_q35_silu)
// are prepended in the same NVRTC translation unit (no #include directives).

// Computes per-head RMSNorm of `head_o` with shared `ssm_norm_w` and `eps`,
// then multiplies elementwise by `dn_q35_silu(z)` into `gated_out`.
// Launch configuration: gridDim.x = num_v_heads, blockDim.x = 128.
extern "C" __global__ void dn_q35_gated_rmsnorm_f32(
    const float* __restrict__ head_o,
    const float* __restrict__ ssm_norm_w,
    const float* __restrict__ z,
    float* __restrict__ gated_out,
    int num_v_heads,
    int s_v,
    float eps
) {
    const int hv = (int)blockIdx.x;
    if (hv >= num_v_heads || s_v <= 0) {
        return;
    }

    __shared__ float smem[128];
    const int tid = (int)threadIdx.x;
    const unsigned long long base = (unsigned long long)hv * (unsigned long long)s_v;
    const float* ho = head_o + base;
    const float* zh = z + base;
    float* out = gated_out + base;

    float ss = 0.0f;
    for (int i = tid; i < s_v; i += (int)blockDim.x) {
        const float v = ho[i];
        ss += v * v;
    }
    if (tid < 128) {
        smem[tid] = ss;
    }
    __syncthreads();

    for (int stride = (int)blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride && (tid + stride) < 128) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        smem[0] = rsqrtf(smem[0] / (float)s_v + eps);
    }
    __syncthreads();

    const float inv_rms = smem[0];
    for (int i = tid; i < s_v; i += (int)blockDim.x) {
        const float normed = ho[i] * inv_rms * ssm_norm_w[i];
        out[i] = normed * dn_q35_silu(zh[i]);
    }
}
