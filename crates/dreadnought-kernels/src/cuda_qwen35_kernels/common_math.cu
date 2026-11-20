// Standalone NVRTC CUDA math helpers and basic elementwise/norm kernels for Qwen 3.5.
// Contains no #include directives; prepended to kernel translation units at compile time.

__device__ __constant__ unsigned char DN_Q35_KMASK[8] = {1, 2, 4, 8, 16, 32, 64, 128};

// Branchless, zero-memory-lookup SWAR 4-byte sign negation for non-zero bytes in [1..127]
// (eliminates __constant__ cache warp serialization on random per-lane sign nibbles).
__device__ __forceinline__ int dn_q35_neg4_nonzero(unsigned int g, unsigned int sb4) {
    const unsigned int add_m = (sb4 * 0x00204081u) & 0x01010101u;
    const unsigned int xor_m = add_m * 0xFFu;
    return (int)((g ^ xor_m) + add_m);
}

__device__ __forceinline__ int dn_q35_dp4a(int a, int b, int c) {
    int out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

__device__ __forceinline__ float dn_q35_f16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ unsigned short dn_q35_f32_to_f16(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float dn_q35_bf16_to_f32(unsigned short b) {
    return __uint_as_float(((unsigned int)b) << 16);
}

__device__ __forceinline__ unsigned short dn_q35_read_u16_le(const unsigned char* p) {
    return (unsigned short)p[0] | ((unsigned short)p[1] << 8);
}

__device__ __forceinline__ unsigned int dn_q35_read_u32_le(const unsigned char* p) {
    return (unsigned int)p[0]
        | ((unsigned int)p[1] << 8)
        | ((unsigned int)p[2] << 16)
        | ((unsigned int)p[3] << 24);
}

__device__ __forceinline__ float dn_q35_warp_sum(float val) {
    val += __shfl_down_sync(0xffffffffu, val, 16);
    val += __shfl_down_sync(0xffffffffu, val, 8);
    val += __shfl_down_sync(0xffffffffu, val, 4);
    val += __shfl_down_sync(0xffffffffu, val, 2);
    val += __shfl_down_sync(0xffffffffu, val, 1);
    return val;
}

__device__ __forceinline__ void dn_q35_unpack_k4_scale_min(
    int j,
    const unsigned char* q,
    unsigned char* sc,
    unsigned char* m
) {
    if (j < 4) {
        *sc = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ float dn_q35_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float dn_q35_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float dn_q35_softplus(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

extern "C" __global__ void dn_q35_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int dim,
    float eps
) {
    if (dim <= 0) {
        return;
    }

    __shared__ float smem[32];
    const int tid = (int)threadIdx.x;
    const int stride = (int)blockDim.x;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += stride) {
        const float v = x[i];
        ss += v * v;
    }

    ss = dn_q35_warp_sum(ss);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        smem[warp] = ss;
    }
    __syncthreads();

    if (warp == 0) {
        const int nwarps = (stride + 31) >> 5;
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        v = dn_q35_warp_sum(v);
        if (lane == 0) {
            smem[0] = rsqrtf(v / (float)dim + eps);
        }
    }
    __syncthreads();

    const float inv_rms = smem[0];
    for (int i = tid; i < dim; i += stride) {
        out[i] = x[i] * inv_rms * w[i];
    }
}

extern "C" __global__ void dn_q35_residual_add_f32(
    float* __restrict__ a,
    const float* __restrict__ b,
    int n
) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        a[i] += b[i];
    }
}

extern "C" __global__ void dn_q35_swiglu_f32(
    float* __restrict__ gate,
    const float* __restrict__ up,
    int n
) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        gate[i] = dn_q35_silu(gate[i]) * up[i];
    }
}

// Register-resident batched GEMV accumulator helpers (B <= 8, zero .local memory spills).
#define DN_BATCH_ACC_INIT \
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

#define DN_BATCH_DOT8_ONE(t, acc_var, x, K, x_off, w0, w1, w2, w3, w4, w5, w6, w7) \
    if (B > (t)) { \
        const float* _xb = (x) + (unsigned long long)(t) * (unsigned long long)(K) + (x_off); \
        const float4 _x0 = *((const float4*)_xb); \
        const float4 _x1 = *((const float4*)(_xb + 4)); \
        acc_var += (w0) * _x0.x + (w1) * _x0.y + (w2) * _x0.z + (w3) * _x0.w \
                 + (w4) * _x1.x + (w5) * _x1.y + (w6) * _x1.z + (w7) * _x1.w; \
    }

#define DN_BATCH_DOT8_ALL(x, K, x_off, w0, w1, w2, w3, w4, w5, w6, w7) \
    do { \
        DN_BATCH_DOT8_ONE(0, a0, x, K, x_off, w0, w1, w2, w3, w4, w5, w6, w7) \
        if (B > 1) { \
            DN_BATCH_DOT8_ONE(1, a1, x, K, x_off, w0, w1, w2, w3, w4, w5, w6, w7) \
            DN_BATCH_DOT8_ONE(2, a2, x, K, x_off, w0, w1, w2, w3, w4, w5, w6, w7) \
            DN_BATCH_DOT8_ONE(3, a3, x, K, x_off, w0, w1, w2, w3, w4, w5, w6, w7) \
            if (B > 4) { \
                DN_BATCH_DOT8_ONE(4, a4, x, K, x_off, w0, w1, w2, w3, w4, w5, w6, w7) \
                DN_BATCH_DOT8_ONE(5, a5, x, K, x_off, w0, w1, w2, w3, w4, w5, w6, w7) \
                DN_BATCH_DOT8_ONE(6, a6, x, K, x_off, w0, w1, w2, w3, w4, w5, w6, w7) \
                DN_BATCH_DOT8_ONE(7, a7, x, K, x_off, w0, w1, w2, w3, w4, w5, w6, w7) \
            } \
        } \
    } while (0)

#define DN_BATCH_STORE_ONE(t, acc_var, y, N, row, lane) \
    if (B > (t)) { \
        const float _s = dn_q35_warp_sum(acc_var); \
        if ((lane) == 0) { \
            (y)[(unsigned long long)(t) * (unsigned long long)(N) + (unsigned long long)(row)] = _s; \
        } \
    }

#define DN_BATCH_STORE_ALL(y, N, row, lane) \
    do { \
        DN_BATCH_STORE_ONE(0, a0, y, N, row, lane) \
        if (B > 1) { \
            DN_BATCH_STORE_ONE(1, a1, y, N, row, lane) \
            DN_BATCH_STORE_ONE(2, a2, y, N, row, lane) \
            DN_BATCH_STORE_ONE(3, a3, y, N, row, lane) \
            if (B > 4) { \
                DN_BATCH_STORE_ONE(4, a4, y, N, row, lane) \
                DN_BATCH_STORE_ONE(5, a5, y, N, row, lane) \
                DN_BATCH_STORE_ONE(6, a6, y, N, row, lane) \
                DN_BATCH_STORE_ONE(7, a7, y, N, row, lane) \
            } \
        } \
    } while (0)
