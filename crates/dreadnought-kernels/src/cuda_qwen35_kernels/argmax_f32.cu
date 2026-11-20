// Standalone NVRTC CUDA batched argmax kernel for Qwen 3.5.
// Contains no #include directives; concatenated after common_math.cu at compile time.

extern "C" __global__ void dn_q35_argmax_batch_f32(
    const float* __restrict__ logits,
    unsigned int* __restrict__ out_tokens,
    int vocab_size,
    int B
) {
    const int b = (int)blockIdx.x;
    if (b >= B || vocab_size <= 0) {
        return;
    }

    const int tid = (int)threadIdx.x;
    const float* row = logits + (unsigned long long)b * (unsigned long long)vocab_size;

    float best_val = -3.402823466e+38f;
    unsigned int best_idx = 0u;

    for (int i = tid; i < vocab_size; i += 256) {
        const float val = __ldg(&row[i]);
        const unsigned int idx = (unsigned int)i;
        if (val > best_val || (val == best_val && idx < best_idx)) {
            best_val = val;
            best_idx = idx;
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_val = __shfl_down_sync(0xffffffffu, best_val, offset);
        const unsigned int other_idx = __shfl_down_sync(0xffffffffu, best_idx, offset);
        if (other_val > best_val || (other_val == best_val && other_idx < best_idx)) {
            best_val = other_val;
            best_idx = other_idx;
        }
    }

    __shared__ float sh_val[8];
    __shared__ unsigned int sh_idx[8];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        sh_val[warp] = best_val;
        sh_idx[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0) {
        best_val = (lane < 8) ? sh_val[lane] : -3.402823466e+38f;
        best_idx = (lane < 8) ? sh_idx[lane] : 0xffffffffu;

        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            const float other_val = __shfl_down_sync(0xffffffffu, best_val, offset);
            const unsigned int other_idx = __shfl_down_sync(0xffffffffu, best_idx, offset);
            if (other_val > best_val || (other_val == best_val && other_idx < best_idx)) {
                best_val = other_val;
                best_idx = other_idx;
            }
        }

        if (tid == 0) {
            out_tokens[b] = best_idx;
        }
    }
}
